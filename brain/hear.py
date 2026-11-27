"""Speech in: Silero VAD, faster-whisper, and YAMNet sound events."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from common.config import AudioConfig, STTConfig
from common.interfaces import STT
from common.schemas import Event, Transcript

LOGGER = logging.getLogger(__name__)


class FasterWhisperSTT(STT):
    """faster-whisper speech to text on CPU."""

    def __init__(self, cfg: STTConfig, model: Any | None = None) -> None:
        self.cfg = cfg
        self._model = model

    def _ensure(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self.cfg.model,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
            )
        return self._model

    def transcribe(self, audio_chunk: np.ndarray) -> Transcript:
        """Transcribe one mono float32 audio chunk."""
        audio = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        model = self._ensure()
        segments, info = model.transcribe(
            audio,
            language=self.cfg.language or None,
            beam_size=self.cfg.beam_size,
            vad_filter=False,
        )
        texts: list[str] = []
        logprobs: list[float] = []
        start = None
        end = None
        for segment in segments:
            if segment.text.strip():
                texts.append(segment.text.strip())
            logprobs.append(float(segment.avg_logprob))
            start = segment.start if start is None else min(start, segment.start)
            end = segment.end if end is None else max(end, segment.end)
        confidence = float(np.exp(np.mean(logprobs))) if logprobs else None
        return Transcript(
            text=" ".join(texts).strip(),
            start=float(start or 0.0),
            end=float(end or 0.0),
            language=info.language,
            confidence=confidence,
        )


class SileroVAD:
    """Silero voice activity detection used to gate Whisper."""

    def __init__(self, cfg: STTConfig, model: Any | None = None) -> None:
        self.cfg = cfg
        self._model = model

    def _ensure(self) -> Any:
        if self._model is None:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad()
        return self._model

    def segments(self, audio: np.ndarray, sample_rate: int) -> list[dict[str, float]]:
        """Return speech segments in seconds."""
        from silero_vad import get_speech_timestamps

        clip = np.asarray(audio, dtype=np.float32).reshape(-1)
        if clip.size == 0:
            return []
        return get_speech_timestamps(
            clip,
            self._ensure(),
            sampling_rate=sample_rate,
            return_seconds=True,
            threshold=self.cfg.vad_threshold,
            min_speech_duration_ms=self.cfg.min_speech_ms,
            min_silence_duration_ms=self.cfg.min_silence_ms,
        )


class YamNetClassifier:
    """YAMNet AudioSet classifier through the MediaPipe AudioClassifier."""

    def __init__(self, cfg: STTConfig, classifier: Any | None = None) -> None:
        self.cfg = cfg
        self._classifier = classifier

    def _ensure(self) -> Any:
        if self._classifier is None:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import audio

            options = audio.AudioClassifierOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(self.cfg.yamnet_model)),
                running_mode=audio.RunningMode.AUDIO_CLIPS,
                max_results=8,
                score_threshold=self.cfg.yamnet_min_score,
            )
            self._classifier = audio.AudioClassifier.create_from_options(options)
        return self._classifier

    def classify(self, audio: np.ndarray, sample_rate: int) -> list[dict[str, Any]]:
        """Return YAMNet categories sorted by best score."""
        from mediapipe.tasks.python.components.containers.audio_data import AudioData

        clip = np.asarray(audio, dtype=np.float32).reshape(-1)
        if clip.size == 0:
            return []
        data = AudioData.create_from_array(clip, sample_rate=sample_rate)
        results = self._ensure().classify(data)
        best: dict[str, float] = {}
        for result in results:
            for classification in result.classifications:
                for category in classification.categories:
                    name = category.category_name or category.display_name
                    if not name:
                        continue
                    best[name] = max(best.get(name, 0.0), float(category.score))
        return [
            {"label": label, "score": score}
            for label, score in sorted(best.items(), key=lambda item: item[1], reverse=True)
        ]


def create_sound_classifier(cfg: STTConfig) -> YamNetClassifier | None:
    """Create the YAMNet classifier when its model file is present."""
    if not Path(cfg.yamnet_model).is_file():
        return None
    return YamNetClassifier(cfg)


class MicAudioSource:
    """Laptop microphone capture through sounddevice."""

    def __init__(self, cfg: AudioConfig) -> None:
        self.cfg = cfg

    def capture(self, seconds: float) -> np.ndarray:
        """Record a fixed duration and return mono float32 samples."""
        import sounddevice as sd

        frames = max(1, int(seconds * self.cfg.sample_rate))
        device = None if self.cfg.input_device == "default" else self.cfg.input_device
        recording = sd.rec(
            frames,
            samplerate=self.cfg.sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
        return np.asarray(recording, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        return


@dataclass
class HearingResult:
    """One hearing pass: transcripts plus sound events."""

    transcripts: list[Transcript] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    loud: bool = False
    sound: list[dict[str, Any]] = field(default_factory=list)


class Hearing:
    """Gate speech with VAD, transcribe it, and classify non-speech sound."""

    def __init__(
        self,
        stt_cfg: STTConfig,
        audio_cfg: AudioConfig,
        stt: STT | None = None,
        vad: SileroVAD | None = None,
        sounds: YamNetClassifier | None = None,
        source: MicAudioSource | None = None,
    ) -> None:
        self.stt_cfg = stt_cfg
        self.audio_cfg = audio_cfg
        self.stt = stt if stt is not None else FasterWhisperSTT(stt_cfg)
        self.vad = vad if vad is not None else SileroVAD(stt_cfg)
        self.sounds = sounds if sounds is not None else create_sound_classifier(stt_cfg)
        self.source = source if source is not None else MicAudioSource(audio_cfg)
        self._muted = False

    def set_muted(self, muted: bool) -> None:
        """Mute hearing, used while the assistant speaks."""
        self._muted = muted

    def _match_sound(self, sound: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
        for canonical, keywords in self.stt_cfg.sound_map.items():
            for item in sound[:8]:
                label = str(item["label"]).lower()
                if any(keyword in label for keyword in keywords):
                    return canonical, item
        return None

    def process(self, audio: np.ndarray, ts: float | None = None) -> HearingResult:
        """Process one audio buffer and return transcripts and events."""
        if self._muted:
            return HearingResult()
        clip = np.asarray(audio, dtype=np.float32).reshape(-1)
        if clip.size == 0:
            return HearingResult()
        sample_rate = self.audio_cfg.sample_rate
        try:
            segments = self.vad.segments(clip, sample_rate)
        except Exception:
            LOGGER.exception("vad failed")
            segments = []

        if not segments:
            rms = float(np.sqrt(np.mean(np.square(clip))))
            peak = float(np.max(np.abs(clip)))
            sound: list[dict[str, Any]] = []
            if self.sounds is not None:
                try:
                    sound = self.sounds.classify(clip, sample_rate)
                except Exception:
                    LOGGER.exception("yamnet failed")
            loud = rms >= self.stt_cfg.loud_rms or peak >= self.stt_cfg.loud_peak
            matched = self._match_sound(sound)
            events: list[Event] = []
            if loud or matched is not None:
                detail: dict[str, Any] = {
                    "rms": round(rms, 4),
                    "peak": round(peak, 4),
                    "top": sound[0] if sound else None,
                }
                if matched is not None:
                    detail["class"] = matched[0]
                    detail["yamnet"] = matched[1]
                events.append(
                    Event(
                        id=uuid4().hex[:12],
                        ts=ts if ts is not None else time.time(),
                        type="loud_sound",
                        detail=detail,
                    )
                )
            return HearingResult(transcripts=[], events=events, loud=loud, sound=sound)

        transcripts: list[Transcript] = []
        for segment in segments:
            start = float(segment["start"])
            end = float(segment["end"])
            if end - start < 0.1:
                continue
            chunk = clip[int(start * sample_rate) : int(end * sample_rate)]
            if chunk.size == 0:
                continue
            try:
                transcript = self.stt.transcribe(chunk)
            except Exception:
                LOGGER.exception("stt failed")
                continue
            if transcript.text:
                transcripts.append(transcript)

        if self.stt_cfg.wake_phrase:
            phrase = self.stt_cfg.wake_phrase.lower()
            filtered: list[Transcript] = []
            for transcript in transcripts:
                if phrase in transcript.text.lower():
                    cleaned = transcript.text.lower().replace(phrase, "", 1).strip()
                    filtered.append(
                        Transcript(
                            text=cleaned,
                            start=transcript.start,
                            end=transcript.end,
                            language=transcript.language,
                            confidence=transcript.confidence,
                        )
                    )
            transcripts = filtered

        return HearingResult(transcripts=transcripts, events=[], loud=False, sound=[])

    def listen(self, seconds: float | None = None) -> HearingResult:
        """Record from the microphone and process the result."""
        duration = seconds if seconds is not None else self.stt_cfg.max_utterance_s
        return self.process(self.source.capture(duration))


def create_hearing(stt_cfg: STTConfig, audio_cfg: AudioConfig) -> Hearing:
    """Build a Hearing instance from config."""
    return Hearing(stt_cfg, audio_cfg)

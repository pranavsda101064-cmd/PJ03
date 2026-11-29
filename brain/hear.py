"""Speech in: Silero VAD, faster-whisper, and YAMNet sound events."""

from __future__ import annotations

import csv
import logging
import threading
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
    """YAMNet AudioSet classifier run directly through LiteRT, no cloud client."""

    def __init__(self, cfg: STTConfig, interpreter: Any | None = None) -> None:
        self.cfg = cfg
        self._interpreter = interpreter
        self._input: dict[str, Any] | None = None
        self._output: dict[str, Any] | None = None
        self._labels: list[str] | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> Any:
        if self._interpreter is None:
            from ai_edge_litert.interpreter import Interpreter

            self._interpreter = Interpreter(model_path=str(self.cfg.yamnet_model))
            self._interpreter.allocate_tensors()
            self._input = self._interpreter.get_input_details()[0]
            self._output = self._interpreter.get_output_details()[0]
        if self._labels is None:
            labels: list[str] = []
            label_path = Path(self.cfg.yamnet_labels)
            if label_path.is_file():
                with label_path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.reader(handle)
                    next(reader, None)
                    for row in reader:
                        if len(row) >= 3:
                            labels.append(row[2])
            self._labels = labels
        return self._interpreter

    @staticmethod
    def _resample(audio: np.ndarray, sample_rate: int, target: int = 16000) -> np.ndarray:
        if sample_rate == target or audio.size == 0:
            return audio
        duration = audio.size / sample_rate
        new_size = max(1, int(duration * target))
        old_positions = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        new_positions = np.linspace(0.0, 1.0, new_size, endpoint=False)
        return np.interp(new_positions, old_positions, audio).astype(np.float32)

    def classify(self, audio: np.ndarray, sample_rate: int) -> list[dict[str, Any]]:
        """Return YAMNet categories sorted by best score, computed locally."""
        clip = self._resample(np.asarray(audio, dtype=np.float32).reshape(-1), sample_rate)
        if clip.size == 0:
            return []
        interpreter = self._ensure()
        assert self._input is not None and self._output is not None
        window = int(self._input["shape"][0]) or 15600
        best = np.zeros(int(self._output["shape"][-1]), dtype=np.float32)
        with self._lock:
            for start in range(0, max(clip.size, 1), window):
                chunk = clip[start : start + window]
                if chunk.size < window:
                    chunk = np.pad(chunk, (0, window - chunk.size))
                interpreter.set_tensor(self._input["index"], chunk.reshape(self._input["shape"]).astype(np.float32))
                interpreter.invoke()
                scores = interpreter.get_tensor(self._output["index"]).reshape(-1)
                best = np.maximum(best, scores[: best.size])
        labels = self._labels or []
        results: list[dict[str, Any]] = []
        for index in np.argsort(best)[::-1][:8]:
            score = float(best[int(index)])
            if score < self.cfg.yamnet_min_score:
                continue
            label = labels[int(index)] if int(index) < len(labels) else str(int(index))
            results.append({"label": label, "score": score})
        return results


def create_sound_classifier(cfg: STTConfig) -> YamNetClassifier | None:
    """Create the YAMNet classifier when its model and labels are present."""
    if not Path(cfg.yamnet_model).is_file() or not Path(cfg.yamnet_labels).is_file():
        return None
    return YamNetClassifier(cfg)


class MicAudioSource:
    """Laptop microphone capture through sounddevice."""

    def __init__(self, cfg: AudioConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
        if source_rate == target_rate or audio.size == 0:
            return audio
        duration = audio.size / source_rate
        new_size = max(1, int(duration * target_rate))
        old_positions = np.linspace(0.0, 1.0, audio.size, endpoint=False)
        new_positions = np.linspace(0.0, 1.0, new_size, endpoint=False)
        return np.interp(new_positions, old_positions, audio).astype(np.float32)

    def capture(self, seconds: float) -> np.ndarray:
        """Record a fixed duration and return mono float32 at the config sample rate."""
        import sounddevice as sd

        device = None if self.cfg.input_device == "default" else self.cfg.input_device
        sample_rate = self.cfg.sample_rate
        frames = max(1, int(seconds * sample_rate))
        try:
            recording = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=device,
            )
            sd.wait()
            audio = np.asarray(recording, dtype=np.float32).reshape(-1)
        except Exception:
            info = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
            actual_rate = int(info.get("default_samplerate") or sample_rate)
            frames = max(1, int(seconds * actual_rate))
            recording = sd.rec(
                frames,
                samplerate=actual_rate,
                channels=1,
                dtype="float32",
                device=device,
            )
            sd.wait()
            audio = self._resample(np.asarray(recording, dtype=np.float32).reshape(-1), actual_rate, sample_rate)
        if self.cfg.input_gain != 1.0:
            audio = np.clip(audio * self.cfg.input_gain, -1.0, 1.0)
        return audio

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

    def process_audio(
        self,
        audio: np.ndarray,
        sample_rate: int,
        ts: float | None = None,
    ) -> HearingResult:
        """Resample a buffer to the config rate and process it."""
        clip = np.asarray(audio, dtype=np.float32).reshape(-1)
        if clip.size == 0:
            return HearingResult()
        target = int(self.audio_cfg.sample_rate)
        if sample_rate != target:
            clip = MicAudioSource._resample(clip, int(sample_rate), target)
        return self.process(clip, ts=ts)

    def process_file(self, path: str | Path, ts: float | None = None) -> HearingResult:
        """Read an audio file locally, resample it, and process it."""
        try:
            import soundfile as sf

            data, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception:
            LOGGER.exception("failed to read audio file %s", path)
            return HearingResult()
        clip = np.asarray(data, dtype=np.float32)
        if clip.ndim == 2:
            clip = clip.mean(axis=1)
        return self.process_audio(clip.reshape(-1), int(sample_rate), ts=ts)

    def listen(self, seconds: float | None = None) -> HearingResult:
        """Record from the microphone and process the result."""
        duration = seconds if seconds is not None else self.stt_cfg.max_utterance_s
        return self.process(self.source.capture(duration))


def create_hearing(stt_cfg: STTConfig, audio_cfg: AudioConfig) -> Hearing:
    """Build a Hearing instance from config."""
    return Hearing(stt_cfg, audio_cfg)

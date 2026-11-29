"""Speech out with Kokoro on CPU, a queue, interrupts, and an echo guard."""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from common.config import TTSConfig
from common.interfaces import TTS

LOGGER = logging.getLogger(__name__)


class KokoroEngine:
    """Kokoro synthesis through kokoro-onnx on CPU."""

    def __init__(self, cfg: TTSConfig, kokoro: Any | None = None) -> None:
        self.cfg = cfg
        self._kokoro = kokoro

    def _ensure(self) -> Any:
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            self._kokoro = Kokoro(self.cfg.model_path, self.cfg.voices_path)
        return self._kokoro

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Return mono float32 samples and the sample rate."""
        kokoro = self._ensure()
        samples, sample_rate = kokoro.create(
            text,
            voice=self.cfg.voice,
            speed=self.cfg.speed,
            lang=self.cfg.lang,
        )
        return np.asarray(samples, dtype=np.float32).reshape(-1), int(sample_rate)


class SoundDevicePlayer:
    """Playback through sounddevice, interruptible."""

    def play(self, samples: np.ndarray, sample_rate: int) -> None:
        import sounddevice as sd

        sd.play(np.asarray(samples, dtype=np.float32), samplerate=sample_rate)

    def stop(self) -> None:
        import sounddevice as sd

        sd.stop()

    def is_active(self) -> bool:
        import sounddevice as sd

        stream = sd.get_stream()
        return bool(stream is not None and stream.active)


@dataclass
class Utterance:
    """One queued sentence and its completion state."""

    text: str
    done: threading.Event = field(default_factory=threading.Event)
    interrupted: bool = False


class Speaker(TTS):
    """Queue based Kokoro speaker that can be interrupted mid sentence."""

    def __init__(
        self,
        cfg: TTSConfig,
        engine: KokoroEngine | None = None,
        player: Any | None = None,
        hearing: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.engine = engine if engine is not None else KokoroEngine(cfg)
        self.player = player if player is not None else SoundDevicePlayer()
        self.hearing = hearing
        self.spoken: list[str] = []
        self._queue: queue.Queue[Utterance] = queue.Queue(maxsize=max(1, cfg.queue_max))
        self._stop = threading.Event()
        self._interrupt = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._playing = False

    def set_listener(self, hearing: Any) -> None:
        """Attach the hearing object to mute while speaking."""
        self.hearing = hearing

    def synthesize_wav(self, text: str) -> bytes:
        """Render text to mono 16 bit WAV bytes without playing or queueing it."""
        clean = str(text or "").strip()
        if not clean:
            return b""
        try:
            samples, sample_rate = self.engine.synthesize(clean)
        except Exception:
            LOGGER.exception("synthesize failed for %r", clean)
            return b""
        try:
            import soundfile as sf

            clip = np.asarray(samples, dtype=np.float32).reshape(-1)
            if clip.size == 0:
                return b""
            buffer = io.BytesIO()
            sf.write(buffer, clip, int(sample_rate), format="WAV", subtype="PCM_16")
            return buffer.getvalue()
        except Exception:
            LOGGER.exception("wav encoding failed for %r", clean)
            return b""

    def _mute(self, muted: bool) -> None:
        if self.hearing is not None:
            try:
                self.hearing.set_muted(muted)
            except Exception:
                LOGGER.exception("failed to mute hearing")

    def _ensure_started(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="speaker", daemon=True)
                self._thread.start()

    def enqueue(self, text: str) -> Utterance:
        """Queue text for speaking and return its utterance handle."""
        utterance = Utterance(text=text)
        self._ensure_started()
        self._queue.put(utterance)
        return utterance

    def speak(self, text: str) -> None:
        """Speak text, blocking until it finishes or is interrupted."""
        utterance = self.enqueue(text)
        utterance.done.wait()

    def interrupt(self) -> None:
        """Stop the current utterance and drop everything still queued."""
        self._interrupt.set()
        try:
            self.player.stop()
        except Exception:
            LOGGER.exception("player stop failed")
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            pending.interrupted = True
            pending.done.set()

    @property
    def busy(self) -> bool:
        """Whether a sentence is being synthesized or played."""
        with self._lock:
            return self._playing

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until the queue is empty and playback has stopped."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                playing = self._playing
            if self._queue.empty() and not playing:
                return True
            time.sleep(0.01)
        return False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                utterance = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if utterance.interrupted:
                utterance.done.set()
                continue
            self._interrupt.clear()
            self._mute(True)
            with self._lock:
                self._playing = True
            try:
                samples, sample_rate = self.engine.synthesize(utterance.text)
                if self._interrupt.is_set():
                    utterance.interrupted = True
                else:
                    self.player.play(samples, sample_rate)
                    while self.player.is_active():
                        if self._interrupt.is_set():
                            self.player.stop()
                            utterance.interrupted = True
                            break
                        time.sleep(0.01)
                    if self._interrupt.is_set():
                        utterance.interrupted = True
                if not utterance.interrupted and not self._interrupt.is_set():
                    self.spoken.append(utterance.text)
            except Exception:
                LOGGER.exception("speak failed for %r", utterance.text)
            finally:
                with self._lock:
                    self._playing = False
                self._mute(False)
                utterance.done.set()

    def close(self) -> None:
        """Stop the worker and the player."""
        self._stop.set()
        self.interrupt()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        try:
            self.player.stop()
        except Exception:
            pass

    def __enter__(self) -> "Speaker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def create_speaker(cfg: TTSConfig, hearing: Any | None = None) -> Speaker:
    """Build a Speaker from config."""
    return Speaker(cfg, hearing=hearing)

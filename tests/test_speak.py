"""Tests for the queue based Kokoro speaker."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from brain.hear import Hearing
from brain.speak import KokoroEngine, Speaker, create_speaker
from common.config import load_brain
from common.schemas import Transcript

ROOT = Path(__file__).resolve().parent.parent
KOKORO_MODEL = ROOT / "models" / "kokoro-v1.0.onnx"
KOKORO_VOICES = ROOT / "models" / "voices-v1.0.bin"


class FakeEngine:
    def __init__(self, duration=0.2):
        self.duration = duration
        self.calls = 0
        self.texts = []

    def synthesize(self, text):
        self.calls += 1
        self.texts.append(text)
        samples = np.full(int(self.duration * 24000), 0.1, dtype=np.float32)
        return samples, 24000


class FakePlayer:
    def __init__(self, duration=0.05):
        self.duration = duration
        self.end = 0.0
        self.plays = 0
        self.stop_calls = 0
        self.sample_rate = None

    def play(self, samples, sample_rate):
        self.plays += 1
        self.sample_rate = sample_rate
        self.end = time.monotonic() + self.duration

    def stop(self):
        self.stop_calls += 1
        self.end = 0.0

    def is_active(self):
        return time.monotonic() < self.end


class FakeVAD:
    def segments(self, audio, sample_rate):
        return [{"start": 0.0, "end": 1.0}]


class FakeSTT:
    def __init__(self, text="echo text"):
        self.text = text
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return Transcript(text=self.text, start=0.0, end=1.0, language="en", confidence=0.9)


class FakeSounds:
    def classify(self, audio, sample_rate):
        return []


def wait_until(predicate, timeout=2.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def make_speaker(engine=None, player=None, hearing=None):
    cfg = load_brain().tts
    return Speaker(cfg, engine=engine or FakeEngine(0.05), player=player or FakePlayer(0.05), hearing=hearing)


def test_speak_blocks_until_played():
    engine = FakeEngine(0.05)
    player = FakePlayer(0.05)
    speaker = make_speaker(engine=engine, player=player)
    try:
        speaker.speak("hello")
    finally:
        speaker.close()
    assert speaker.spoken == ["hello"]
    assert engine.calls == 1
    assert player.sample_rate == 24000


def test_interrupt_stops_current_and_allows_next():
    engine = FakeEngine(0.5)
    player = FakePlayer(0.5)
    speaker = make_speaker(engine=engine, player=player)
    try:
        first = speaker.enqueue("one")
        assert wait_until(lambda: player.is_active())
        speaker.interrupt()
        assert first.done.wait(2.0)
        assert first.interrupted is True
        assert speaker.spoken == []
        player.duration = 0.05
        second = speaker.enqueue("two")
        assert second.done.wait(2.0)
        assert speaker.spoken == ["two"]
    finally:
        speaker.close()


def test_three_queued_and_interrupted():
    engine = FakeEngine(0.05)
    player = FakePlayer(0.5)
    speaker = make_speaker(engine=engine, player=player)
    try:
        utterances = [speaker.enqueue(text) for text in ("one", "two", "three")]
        assert wait_until(lambda: player.is_active())
        speaker.interrupt()
        for utterance in utterances:
            assert utterance.done.wait(2.0)
        assert sum(utterance.interrupted for utterance in utterances) >= 1
        assert len(speaker.spoken) < 3
    finally:
        speaker.close()


def test_echo_guard_mutes_hearing_with_real_hearing():
    cfg = load_brain()
    hearing = Hearing(
        cfg.stt,
        cfg.audio,
        stt=FakeSTT("echo text"),
        vad=FakeVAD(),
        sounds=FakeSounds(),
    )
    player = FakePlayer(0.4)
    speaker = Speaker(cfg.tts, engine=FakeEngine(0.4), player=player, hearing=hearing)
    thread = threading.Thread(target=speaker.speak, args=("hello",))
    thread.start()
    try:
        assert wait_until(lambda: player.is_active())
        during = hearing.process(np.zeros(16000, dtype=np.float32))
        thread.join(3.0)
        after = hearing.process(np.zeros(16000, dtype=np.float32))
    finally:
        speaker.close()
    assert during.transcripts == []
    assert after.transcripts


def test_synthesize_wav_returns_valid_wav_without_playing():
    import io

    import soundfile as sf

    engine = FakeEngine(0.1)
    player = FakePlayer()
    speaker = make_speaker(engine=engine, player=player)
    try:
        data = speaker.synthesize_wav("hello")
    finally:
        speaker.close()
    assert data
    samples, sample_rate = sf.read(io.BytesIO(data), dtype="float32")
    assert sample_rate == 24000
    assert samples.ndim == 1
    assert samples.size > 0
    assert engine.calls == 1
    assert player.plays == 0
    assert speaker.spoken == []


def test_synthesize_wav_empty_text_skips_engine():
    engine = FakeEngine(0.1)
    speaker = make_speaker(engine=engine, player=FakePlayer())
    try:
        assert speaker.synthesize_wav("   ") == b""
    finally:
        speaker.close()
    assert engine.calls == 0


def test_create_speaker():
    cfg = load_brain().tts
    speaker = create_speaker(cfg)
    try:
        assert isinstance(speaker, Speaker)
    finally:
        speaker.close()


@pytest.mark.skipif(
    not (KOKORO_MODEL.is_file() and KOKORO_VOICES.is_file()),
    reason="kokoro model files not present",
)
def test_real_kokoro_synthesis():
    cfg = load_brain().tts
    engine = KokoroEngine(cfg)
    started = time.perf_counter()
    samples, sample_rate = engine.synthesize("Hello, I am ready.")
    elapsed = time.perf_counter() - started
    assert sample_rate == 24000
    assert samples.size > 0
    audio_seconds = samples.size / sample_rate
    real_time_factor = elapsed / audio_seconds
    print("tts_audio_s", round(audio_seconds, 2), "synth_s", round(elapsed, 2), "rtf", round(real_time_factor, 2))
    assert real_time_factor < 6.0

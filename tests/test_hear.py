"""Tests for hearing: VAD gate, Whisper transcripts, and sound events."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from brain.hear import Hearing, YamNetClassifier, create_sound_classifier
from common.config import load_brain
from common.schemas import Transcript

ROOT = Path(__file__).resolve().parent.parent
JFK = ROOT / "tests" / "data" / "jfk.wav"
YAMNET = ROOT / "models" / "yamnet.tflite"


class FakeVAD:
    def __init__(self, segments):
        self._segments = segments

    def segments(self, audio, sample_rate):
        return self._segments


class FakeSTT:
    def __init__(self, text="hello world"):
        self.text = text
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return Transcript(text=self.text, start=0.0, end=1.0, language="en", confidence=0.9)


class FakeSounds:
    def __init__(self, results):
        self._results = results
        self.calls = 0

    def classify(self, audio, sample_rate):
        self.calls += 1
        return list(self._results)


def build(stt=None, vad=None, sounds=None):
    cfg = load_brain()
    return cfg, Hearing(cfg.stt, cfg.audio, stt=stt, vad=vad, sounds=sounds)


def test_silence_produces_nothing():
    _, hearing = build(stt=FakeSTT(), vad=FakeVAD([]), sounds=FakeSounds([]))
    result = hearing.process(np.zeros(16000, dtype=np.float32), ts=1.0)
    assert result.transcripts == []
    assert result.events == []
    assert result.loud is False


def test_speech_is_transcribed():
    stt = FakeSTT("hello world")
    _, hearing = build(stt=stt, vad=FakeVAD([{"start": 0.0, "end": 0.5}]), sounds=FakeSounds([]))
    result = hearing.process(np.zeros(16000, dtype=np.float32), ts=1.0)
    assert stt.calls == 1
    assert len(result.transcripts) == 1
    assert result.transcripts[0].text == "hello world"


def test_loud_clap_triggers_event():
    _, hearing = build(stt=FakeSTT(), vad=FakeVAD([]), sounds=FakeSounds([{"label": "Clapping", "score": 0.8}]))
    audio = np.zeros(16000, dtype=np.float32)
    audio[:400] = 0.9
    result = hearing.process(audio, ts=2.0)
    assert result.loud is True
    assert len(result.events) == 1
    assert result.events[0].type == "loud_sound"
    assert result.events[0].ts == 2.0


def test_sound_alias_matches():
    _, hearing = build(stt=FakeSTT(), vad=FakeVAD([]), sounds=FakeSounds([{"label": "Dog bark", "score": 0.7}]))
    audio = np.zeros(16000, dtype=np.float32)
    audio[:10] = 0.9
    result = hearing.process(audio, ts=3.0)
    assert result.events
    assert result.events[0].detail.get("class") == "dog_bark"


def test_mute_blocks_hearing():
    stt = FakeSTT()
    _, hearing = build(stt=stt, vad=FakeVAD([{"start": 0.0, "end": 0.5}]), sounds=FakeSounds([]))
    hearing.set_muted(True)
    muted = hearing.process(np.zeros(16000, dtype=np.float32))
    assert muted.transcripts == []
    assert stt.calls == 0
    hearing.set_muted(False)
    hearing.process(np.zeros(16000, dtype=np.float32))
    assert stt.calls == 1


def test_wake_phrase_filters_and_strips():
    cfg = load_brain()
    cfg.stt.wake_phrase = "hey pj"
    hearing = Hearing(
        cfg.stt,
        cfg.audio,
        stt=FakeSTT("hey pj what time is it"),
        vad=FakeVAD([{"start": 0.0, "end": 0.5}]),
        sounds=FakeSounds([]),
    )
    result = hearing.process(np.zeros(16000, dtype=np.float32))
    assert len(result.transcripts) == 1
    assert result.transcripts[0].text == "what time is it"


def test_process_audio_resamples_to_config_rate():
    class RecordingVAD:
        def __init__(self):
            self.rates = []
            self.sizes = []

        def segments(self, audio, sample_rate):
            self.rates.append(sample_rate)
            self.sizes.append(int(audio.size))
            return [{"start": 0.0, "end": 0.1}]

    cfg = load_brain()
    vad = RecordingVAD()
    stt = FakeSTT("hello world")
    hearing = Hearing(cfg.stt, cfg.audio, stt=stt, vad=vad, sounds=FakeSounds([]))
    audio = np.zeros(8000, dtype=np.float32)
    result = hearing.process_audio(audio, 8000, ts=5.0)
    assert vad.rates == [cfg.audio.sample_rate]
    assert vad.sizes == [16000]
    assert stt.calls == 1
    assert result.transcripts[0].text == "hello world"


def test_process_file_reads_and_transcribes(tmp_path):
    import soundfile as sf

    cfg = load_brain()
    path = tmp_path / "clip.wav"
    sf.write(str(path), np.zeros(8000, dtype=np.float32), 8000, subtype="PCM_16")
    stt = FakeSTT("from file")
    hearing = Hearing(cfg.stt, cfg.audio, stt=stt, vad=FakeVAD([{"start": 0.0, "end": 0.2}]), sounds=FakeSounds([]))
    result = hearing.process_file(path)
    assert stt.calls == 1
    assert result.transcripts[0].text == "from file"


def test_sound_classifier_absent_when_model_missing():
    cfg = load_brain()
    cfg.stt.yamnet_model = "models/does_not_exist.tflite"
    assert create_sound_classifier(cfg.stt) is None


@pytest.mark.skipif(not YAMNET.is_file(), reason="yamnet model not present")
def test_real_yamnet_classifies_noise():
    cfg = load_brain()
    classifier = YamNetClassifier(cfg.stt)
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal(16000) * 0.2).astype(np.float32)
    results = classifier.classify(noise, 16000)
    assert results
    assert results[0]["score"] > 0


@pytest.mark.skipif(not JFK.is_file(), reason="speech sample not present")
def test_real_whisper_transcribes_speech():
    import soundfile as sf

    cfg = load_brain()
    hearing = Hearing(cfg.stt, cfg.audio)
    audio, sample_rate = sf.read(str(JFK), dtype="float32", always_2d=False)
    assert sample_rate == cfg.audio.sample_rate
    result = hearing.process(audio, ts=4.0)
    text = " ".join(transcript.text for transcript in result.transcripts).lower()
    assert "country" in text
    assert result.loud is False

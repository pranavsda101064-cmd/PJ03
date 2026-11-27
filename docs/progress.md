# PJ03 Progress

## Owner setup answers (section 10)

- Laptop OS: Windows 11 native.
- Phone: Android, RTSP app.
- Mic for T9: laptop mic.
- Jetson: not in hand yet, develop and test on the laptop.
- Voice mode: push to talk.
- TTS voice: af_heart.

## Environment decisions

- Python: 3.13.14 in a repo local `.venv`. Python 3.15 was rejected after a PyPI wheel check: faiss-cpu and onnxruntime have no cp315 wheels, and kokoro-onnx caps below 3.14. Python 3.13 is the only version that supports the full stack.
- TTS: kokoro-onnx 0.6.1 (already proven on this machine) instead of the `kokoro` package, which caps below 3.13. Same TTS interface.
- GPU: RTX 3050 Ti Laptop, 4096 MiB, driver 596.36.
- Ollama: v0.20.7 installed. qwen2.5vl:3b present. qwen2.5:3b still to be pulled in T11.
- Repo: https://github.com/pranavsda101064-cmd/PJ03.git, branch main, identity pranavsda101064-cmd / pranavsda101064@gmail.com.

## T1 Scaffold

What was built:
- Repo skeleton from section 4, pyproject.toml with pytest config, .gitignore.
- common/schemas.py: Detection, Track, FaceResult, PoseResult, Event, ZoneSummary, State, Transcript, ToolCall, LLMReply, MemoryHit.
- common/interfaces.py: CameraSource, Detector, Tracker, FaceMatcher, PoseEstimator, STT, TTS, LLMBackend, MemoryStore.
- common/config.py: typed pydantic loaders for all four YAML configs.
- common/logging_setup.py and common/timing.py: logging helpers, FPSMeter, Stopwatch, LatencyTracker.
- configs/network.yaml, perception.yaml, brain.yaml, memory.yaml.
- tests/test_schemas.py and tests/test_configs.py.

Test output:

```
============================= test session starts =============================
platform win32 -- Python 3.13.14, pytest-9.2.0, pluggy-1.7.0
rootdir: D:\Hackthon\pj03
configfile: pyproject.toml
testpaths: tests
plugins: timeout-2.4.0
collected 17 items

tests\test_configs.py .....                                              [ 29%]
tests\test_schemas.py ............                                       [100%]

============================= 17 passed in 0.86s ==============================
```

Known issues:
- Python 3.15 not used because the dependency set does not support it (documented above).
- MediaPipe, ultralytics, faiss-cpu install and runtime smoke tests happen in their own tasks (T4, T5, T6, T13).
- qwen2.5:3b pull is deferred to T11.

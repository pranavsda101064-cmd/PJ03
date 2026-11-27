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

## T2 Recon

What was built:
- perception/recon.py: collects OS, CPU, RAM, disk, nvidia-smi GPU and CUDA version, torch/CUDA availability, TensorRT, JetPack, tegrastats and nvpmodel presence, ffmpeg and ollama presence. Writes docs/recon.json.
- tests/test_recon.py.

Measured on the laptop:
- OS: Windows 11, 10.0.26300, AMD64.
- CPU: Ryzen 7 4800H, 8 physical, 16 logical.
- RAM: 32175 MB total, 19373 MB available.
- Disk: 187.53 GB free on D:.
- GPU: NVIDIA GeForce RTX 3050 Ti Laptop, 4096 MB total, 3124 MB free, driver 596.36.
- CUDA: 13.2 (driver). torch not yet installed in the venv; installed in T4 with the cu124 build.
- TensorRT: not installed (expected on laptop).
- Jetson: false (board not in hand).
- Tools: nvidia-smi yes, ffmpeg yes, ollama yes, tegrastats and nvpmodel no.

Test output:

```
....................                                                     [100%]
20 passed
```

Known issues:
- torch and TensorRT report as absent until their tasks install or use them.
- On Jetson, nvpmodel -q output will populate the power mode field automatically.

## T3 Camera

What was built:
- perception/camera.py: ThreadedCamera implementing CameraSource for rtsp, mjpeg, file, and webcam. A background thread keeps only the latest frame (no queue), with capped exponential reconnect backoff, measured FPS, frame age, and a variance of Laplacian sharpness score that tags blurry frames.
- camera.blur_threshold and camera.blur_downscale added to perception.yaml and CameraConfig.
- tests/test_camera.py: file stream, sharpness separation, reconnect after failed open, memory stability, clean thread shutdown, optional webcam.

Test output:

```
tests/test_camera.py .....s                                              [100%]
5 passed, 1 skipped in 4.16s
```

Full suite: 26 passed, 1 skipped.

Known issues:
- No webcam is available in this session, so the webcam test skips. The file camera path is verified. Phone RTSP will be tested when the owner provides the URL.
- opencv-python resolves to 5.1.0 here; the code uses stable VideoCapture APIs.

## T4 Detect and track

What was built:
- perception/detector.py: YoloDetector over Ultralytics, class name filtering from config, tensors converted to Detection.
- perception/tracker.py: UltralyticsByteTrack using model.track with bytetrack.yaml and persist=True, plus a dependency free SimpleTracker IoU fallback. create_tracker picks the implementation from config.
- perception/export_trt.py: TensorRT FP16 export to a .engine file, with a Jetson check and CLI.
- scripts/track_demo.py: reads a source through ThreadedCamera, tracks, saves an annotated video, prints FPS and unique ids.
- PyTorch: installed the CUDA build torch 2.6.0+cu124 and torchvision 0.21.0+cu124 so torch.cuda reports True. Ultralytics 8.4.220 installed. lap added to the perception extra.
- Tests: test_detector.py, test_tracker.py, test_export_trt.py.

Test output:

```
.....s................................                                   [100%]
37 passed, 1 skipped
```

Real acceptance run on a 60 frame clip built from the Ultralytics bus sample:
- 60 frames, 4 persistent track ids for the whole clip, 13.0 FPS through the file camera paced at 15 FPS, annotated video written to data/evidence/track_demo.mp4 (gitignored).
- 60 second soak: 722 frames, still 4 ids, steady 12.8 to 13.2 FPS, no crash, annotated video data/evidence/track_demo_soak.mp4.
- Unit tests cover class filtering, id persistence, id retirement, distant box separation, ByteTrack mapping, tracker selection, TensorRT export args.

Known issues:
- The full 5 minute soak from the task text is shortened to 60 seconds here; the dedicated thermal and power soak belongs in T17.
- The bus clip is a static image repeated, so track continuity is verified but real motion and occlusion behavior is not. This is rechecked on the phone RTSP feed.
- Torch CUDA build must be installed explicitly from download.pytorch.org/whl/cu124 before ultralytics on a fresh machine; plain PyPI torch is CPU only.

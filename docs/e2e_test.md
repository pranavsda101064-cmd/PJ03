# PJ03 End-to-End Test Report

Date: 2026-11-28
Host: ASUS ROG laptop, Windows 11, Ryzen 7 4800H, RTX 3050 Ti 4 GB, 32 GB RAM
Commit before this test run: ca4f94f

Scope: camera was intentionally ignored for this run. The phone RTSP source is still the placeholder. All other subsystems were exercised: hearing, speaking, LLM, memory, agent tools, admin gate, perception pipeline on a file, dashboard, orchestrator, recovery, and offline audit.

## Preflight

- pytest: 162 passed, 1 skipped.
- All model files present: YOLO detect and pose weights, YuNet, SFace, Kokoro, voices, YAMNet, YAMNet labels.
- Ollama running with qwen2.5:3b and moondream.
- Audio devices present. No admin enrolment.

## Voice path

Automated file voice, tests/data/jfk.wav:
- Transcript: "and so my fellow america ask not what your country can do for you, ask what you can do for your country."
- STT wall time: 12.195 s for 11 s audio on CPU.
- remember tool: "I've remembered that your keys are in the blue bag."
- search_memory tool: "Your keys should be in the blue bag."
- TTS: 2.771 s synthesis for 3.29 s audio, real time factor 0.84, then real speaker playback 4.822 s.
- Memory count after the turn: 1.

Live microphone:
- Captured 10 to 12 s on the Realtek array and the ASUS AI input with input gain applied.
- Peak levels were 0.017 to 0.057 and VAD found no speech. Raw and amplified captures transcribed nothing, including at 20x gain.
- Windows microphone privacy is Allow, and the endpoints report OK, but no voice reached the capture. This is an environment or endpoint mute issue, not a code path failure. The file voice path proves STT to agent to TTS.
- Action for the owner: check the physical mic mute key, Windows input level, and the selected input endpoint, then rerun the live check.

## Live stack

Services started with `python -m orchestrator.run --role all` and offline environment variables.

Perception:
- Health: status degraded, camera connected false, reconnects increasing, FPS 0. This is expected because the RTSP placeholder is unreachable.
- State: zero tracks, admin_present false, no zones.
- Snapshot: HTTP 503 because no frame arrived.
- Events and zones: empty and stable.

Brain:
- Health: status ok, ollama true, jetson true, no_eyes false, memory 2.
- Spoken reply through POST /chat with speak true: "Good morning." returned in 6.3 s and played on the speakers.

Agent tools through the brain API:
- "Who is in front of the camera?" used get_scene_state and answered no one is present.
- "List the last five events." used list_recent_events and reported no events.
- "Remember that my spare battery is in the drawer." used remember.
- "Where is my spare battery?" used search_memory and answered battery in drawer plus keys in blue bag.
- "Set the zone named desk ..." called set_zone but the admin gate refused it. GET /zones stayed empty, so fail closed worked.
- One memory question also triggered ask_about_view first because the model chose it; the memory guard still forced search_memory, so the correct memory was used. Latency was 17.4 s on that turn.

Memory persistence:
- After force killing and restarting the brain child, /memory/search still returned the spare battery and keys notes.

## Dashboard

- Streamlit server started and returned HTTP 200 on 127.0.0.1:8501. Usage analytics disabled in .streamlit/config.toml.
- AppTest against the live stack: 0 exceptions, 4 tabs, live metrics Perception degraded, Brain ok, Ollama up, benchmark metrics loaded.
- Fixed a mixed type Arrow error in the benchmark table by stringifying values.

## Orchestrator and recovery

- Initial run with the old pose backend exposed a startup grace issue: brain startup exceeded the health threshold and restarted in a loop. Added startup_grace_s 30 s.
- Recovery test: perception child 6772 to 14504, brain child 14960 to 1612, both recovered automatically. Memory survived.
- Idle soak: 304.3 s, 58 health checks, 0 failures, VRAM 348 MB idle.

## Offline audit and the MediaPipe telemetry issue

First 10 minute audit:
- One 7 s connection from a direct Whisper diagnostic that bypassed the offline flags. Fixed by enforcing HF offline in brain/__init__.py.
- With flags set, traced STT, VAD, TTS, and BGE loads made zero outbound connections.

Second audit during the live stack:
- 110 samples from the perception process to www.googleapis.com (172.217.114.4 and 172.217.116.4).
- Cause: MediaPipe Tasks native library includes Google Play Clearcut telemetry. Strings in libmediapipe.dll reference play.googleapis.com/log and ClearcutLogger. There is no exposed disable option in BaseOptions.
- Fix:
  - Pose backend switched from MediaPipe to YOLO pose, the R2 fallback, with YOLO_OFFLINE=1 set in perception/__init__.py.
  - YAMNet switched from MediaPipe AudioClassifier to ai-edge-litert running models/yamnet.tflite directly with models/yamnet_class_map.csv labels.
  - The optional MediaPipe backend test is gated behind PJ03_TEST_MEDIAPIPE=1.
- New backend tests: 21 passed, including real YOLO pose and real LiteRT YAMNet.
- New file perception run: 4 person tracks, 6.8 FPS end to end, camera 9.4 FPS, 8 events, latency 23.5 ms.
- LiteRT YAMNet on white noise: Static, Noise, White noise, Silence.
- Streamlit server on the new stack: HTTP 200.
- Clean audit result: see below.

## Clean audit result

- Audit duration: 600.7 s, 598 samples.
- Flagged non-loopback connections: 0.
- Exercised during the audit: orchestrator with perception and brain, file camera perception with YOLO detector, tracker, and YOLO pose, LiteRT YAMNet, Streamlit server, dashboard AppTest, and brain chat and memory.
- Environment: HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, HF_HUB_DISABLE_TELEMETRY, YOLO_OFFLINE, and Streamlit analytics off.
- Conclusion: after the MediaPipe telemetry fix, no outbound non-loopback connections were observed for python, streamlit, or ollama processes in 10 minutes.

## Final performance after the fixes

Full benchmark with the YOLO pose backend:
- Detect 57.09 FPS, track 57.78 FPS, pose 21.55 FPS on CPU, end to end 3.28 FPS with face every frame.
- LLM TTFT 0.35 s.
- VRAM text model 2423 MB delta, vision model 2280 MB delta.
- Speech end to reply audio ready 7.27 s.

Full test suite: 165 passed, 2 skipped (webcam absent and the optional MediaPipe test disabled).

## Laptop-only run

The whole system was then configured to run on the laptop alone, with no phone and no Jetson.

Changes:
- All API hosts bound to 127.0.0.1.
- Camera source is a local clip, data/evidence/laptop_camera.mp4, generated by scripts/make_sample_video.py. No camera device exists on this laptop.
- YOLO detector and tracker run on CPU (detector.device cpu, imgsz 480) to reserve VRAM for Ollama.
- Pose throttled to 2 Hz.
- New orchestrator role laptop starts perception, brain, and dashboard together.
- Added scripts/run_laptop.ps1, scripts/talk.py, scripts/audio_check.py, and scripts/make_sample_video.py.
- Input gain raised to 10 and VAD threshold lowered to 0.35.

Live results with `python -m orchestrator.run --role laptop`:
- Perception: status ok, 11.7 to 12.2 pipeline FPS, camera 13.5 to 13.8 FPS, latency 31 to 42 ms, 2 stable tracks (1 person plus a background person in the sample), center zone count 2, 7 events with evidence and clips.
- Snapshot: HTTP 200, image/jpeg, 57 KB annotated.
- Brain: status ok, ollama true, jetson true, no_eyes false.
- Vision: "What is in the image?" routed to ask_about_view and returned a correct Messi description in 12.3 s. Direct moondream call returned a description in 3.8 s.
- Admin gate: set_zone refused with a deterministic reply, "I can only do that when the enrolled admin is in front of the camera." Zones stayed unchanged.
- Dashboard: 4 tabs, 0 exceptions, live metrics Perception ok, Camera FPS 13.5, Events 7, Tracks 2, Brain ok, Ollama up.
- Recovery: perception restarted (19080 to 24720), brain restarted (17216 to 25924), dashboard restarted (12104 to 16672).
- Microphone: default, ASUS, and Realtek WASAPI inputs measured 0.001 to 0.018 peak even with gain and 48 kHz fallback. No speech reached the capture. This remains an environment or endpoint mute issue. File voice is verified.
- Zero-cloud audit for the laptop role: 300.5 s, 299 samples, 0 non-loopback connections.
- Laptop CPU benchmark: detect 25.43 FPS, track 28.17 FPS, pose 20.32 FPS, LLM TTFT 0.393 s, VRAM text 2359 MB delta, vision 2284 MB delta, STT real time factor 0.572, TTS 0.423, speech to audio ready 7.21 s.
- The benchmark combined step is 2.19 FPS (457 ms) because it runs face on every frame and pose without throttle. The live laptop pipeline measured 11.7 FPS at 41 ms with production throttling.

## Remaining gaps

- No camera device is present on this laptop. The interim source is a local clip, so live vision needs a USB webcam or an enabled built-in camera.
- Live microphone capture is blocked by the environment or endpoint mute. File voice is verified.
- Phone RTSP camera was ignored. A real phone URL and the full all-role run with frames remain to be tested.
- Jetson hardware tasks and benchmarks are pending.
- YOLO pose on CPU is slower than the MediaPipe backend (21.55 FPS versus about 30 FPS), and end to end perception is 3.28 FPS with face every frame. Production throttles face and pose, so live FPS is higher.


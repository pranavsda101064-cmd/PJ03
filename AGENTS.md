# AGENTS.md

PJ03: Local Edge-AI Assistant (build blueprint for OpenCode)

Owner: Pranav N (KANON). Fully offline. Zero cloud calls. Built one task at a time.

Read all of it before writing any code.

## 0. How you (OpenCode) must work

- Build ONE task at a time, in the order in section 6. Never start the next task until the current one passes its acceptance test.
- After each task: run the test, print the result, write a short entry in docs/progress.md (task id, what was built, test output, known issues), then STOP and wait for the owner to say "next".
- No cloud calls at runtime. No OpenAI, no Anthropic API, no online TTS or STT. Downloading model weights and pip/apt packages at setup time is fine. Anything that needs internet at runtime is a bug.
- Everything is config driven. No hardcoded IPs, ports, model names, paths or thresholds in code. All of it lives in configs/*.yaml.
- Every device-specific piece sits behind an interface (section 5) so the same code runs on the laptop today and on the Jetson later.
- Never silently pick a risky option. If something in section 9 (risks) bites, say so, use the listed fallback, and note it in docs/progress.md.
- Keep files small, typed (Python type hints), with docstrings. Add a test for each module. Use pytest.
- Do not invent results. Benchmarks must be measured, never estimated.
- Do not write comments or docs with em dashes. Plain punctuation only.

## 1. What PJ03 is

A local multimodal assistant with four abilities:

| Ability | Meaning |
|---|---|
| See | Detect and track objects and people, understand zones |
| Know you | Recognise the admin by face, treat everyone else as unknown |
| Talk | Speech in (hear) and speech out (speak), back and forth about surroundings |
| Remember | Store events and conversations, searchable by meaning |

Design principle: three devices, each with one job.

| Device | Job | Role name |
|---|---|---|
| Phone | Camera and microphone only | Sensor |
| Jetson Orin Nano | Fast perception: eyes and reflexes | Perception node |
| ASUS ROG laptop | Reasoning, memory, voice | Brain node |

Key facts: 18 tasks, 3 devices, 0 cloud calls, 4 GB VRAM on the laptop so only ONE heavy model is loaded on the GPU at a time.

## 2. Hardware and constraints

Brain node (ROG laptop): Ryzen 7 4800H, RTX 3050 Ti with 4 GB VRAM, 32 GB RAM. Windows 11 native (owner confirmed). Kokoro TTS already works here (via kokoro-onnx). Ollama is installed here.

Perception node (Jetson Orin Nano): The owner is still arranging hands-on access. Until the board is in hand, build and test every Jetson task on the laptop (CPU or GPU) using the same code and configs. When the Jetson arrives, only config changes and a TensorRT export should be needed.

Sensor (Android): streams video (and mic audio) over the local network. Support at least these inputs behind one CameraSource interface: RTSP URL, HTTP MJPEG URL, local video file, local webcam index.

Network: all three devices on the same local Wi-Fi or hotspot. Static or configured IPs in configs/network.yaml.

Hard constraint: 4 GB VRAM. Only one of {Qwen2.5 3B text, Qwen2.5-VL 3B} is resident on the GPU at a time. Everything else (Whisper, YAMNet, Kokoro, BGE-small, FAISS) runs on CPU by default so it never fights for VRAM. The ModelManager (T11) enforces this with a lock and unloads the other model before loading.

Environment decisions recorded during setup:

- Laptop OS: Windows 11 native.
- Python: 3.13 (the only version that supports the full dependency set, including kokoro-onnx which caps below 3.14, plus faiss-cpu and onnxruntime that lack 3.15 wheels).
- TTS engine: kokoro-onnx (the `kokoro` package caps below 3.13, so the proven onnx build is used behind the same TTS interface).
- Phone: Android, RTSP app.
- Mic for T9: laptop mic.
- Jetson: not in hand yet, develop on laptop.
- Voice mode: push to talk.
- TTS voice: af_heart.
- Vision: Ollama qwen3-vl:8b-instruct is the active vision model (Ollama 0.40.19). It uses about 1.5 GB VRAM with the rest offloaded to CPU, so warm answers are 7 to 29 s. moondream and qwen2.5vl:3b remain installed as fallbacks.
- Agent reliability: deterministic guards force search_memory for past questions, ask_about_view for image/history questions, and get_scene_state for who/what/count questions, and the admin gate returns a fixed refusal. This keeps the smaller text model from hallucinating tool results.
- AirLLM Qwen3-VL-8B deep mode is experimental and not started by default. brain/airllm_qwen3vl.py has a custom streamer for the Qwen3-VL layout, but the 17.5 GB HF weight download is incomplete on this network.
- Pose: YOLO pose (yolo11n-pose.pt) on CPU by default. MediaPipe Tasks ships a Google Clearcut telemetry client in libmediapipe.dll, so MediaPipe is not used at runtime. The MediaPipe backend remains optional and is tested only with PJ03_TEST_MEDIAPIPE=1.
- Sound events: YAMNet runs directly on ai-edge-litert with models/yamnet.tflite and models/yamnet_class_map.csv, not the MediaPipe AudioClassifier, for the same zero-cloud reason.
- Offline enforcement: brain/__init__.py sets HF_HUB_OFFLINE, TRANSFORMERS_OFFLINE, and HF_HUB_DISABLE_TELEMETRY. perception/__init__.py sets YOLO_OFFLINE. Streamlit analytics are off in .streamlit/config.toml.
- Laptop dev networking: network.yaml jetson_url points at http://127.0.0.1:8001 so the brain can reach the local perception node. Change it to the Jetson LAN IP on the board.
- Audio: audio.input_gain is configurable for quiet microphones.
- Single-laptop mode: perception and brain bind 127.0.0.1, the detector runs on CPU at imgsz 480 to keep VRAM for Ollama, pose is throttled to 2 Hz, and the interim camera is a local clip. The orchestrator role laptop starts perception, brain, and dashboard together. Switch camera to webcam and the detector to GPU on the Jetson.
- Laptop keep_alive is 60 so text and vision models stay warm between follow-up questions. ModelManager still keeps only one model resident and unloads the other on a swap.
- Dashboard: the default UI is a local FastAPI server plus vanilla HTML, CSS, and JavaScript in dashboard/server.py and dashboard/static. It polls local endpoints for the annotated view, state, events, memory, and benchmarks. The Streamlit page in dashboard/app.py remains as a legacy option.
- Media ingest: the dashboard can upload images or videos and switch to RTSP or MJPEG feeds at runtime. Videos are re-encoded to H.264 with ffmpeg so OpenCV always reads them, images become looping mp4 clips, and switching the source resets tracking state and chat context.
- Detector classes are empty in perception.yaml, which means all COCO classes. This is required so arbitrary uploads such as animals are detected and tracked.
- Vision: moondream returns empty text for some question forms, so VisionQA shapes questions into imperative prompts and falls back to a general image description. Color questions may return a description with an explicit note that the exact color was not readable.

## 3. Model stack (chosen)

| Task area | Model | Runs on | Notes |
|---|---|---|---|
| Object detect | YOLO nano (Ultralytics, COCO) | Jetson | Export to TensorRT FP16 on Jetson |
| Tracking | ByteTrack | Jetson | Use the Ultralytics built-in tracker config |
| Admin face | YuNet (detect) + SFace (embed) | Jetson | Both are OpenCV Zoo ONNX models |
| Behaviour | MediaPipe Pose | Jetson | See risk R2 for fallback |
| Hear | faster-whisper (start with small int8, fall back to base) + YAMNet for sound events | Laptop CPU | Add Silero VAD to gate Whisper so it only runs on speech |
| Speak | Kokoro TTS (kokoro-onnx build) | Laptop CPU | Already working for the owner |
| Brain | Qwen2.5 3B Instruct (Q4, GGUF) | Laptop GPU | Conversation, reasoning, tool choice |
| Vision Q&A | Qwen2.5-VL 3B (Q4) | Laptop GPU | Only loaded when a visual question needs it |
| Memory embed | BGE-small | Laptop CPU | |
| Memory index | FAISS (CPU, flat or IVF) | Laptop CPU | Metadata in SQLite |

Serving the LLMs: recommended default is Ollama (qwen2.5:3b and qwen2.5vl:3b) with keep_alive: 0 so a model unloads right after use. Keep this behind an LLMBackend interface so llama.cpp server can replace it via config. Do not hardwire Ollama calls outside the backend class.

Optional later, NOT part of the 18 tasks: Depth Anything V2 Small and FastSAM, triggered only on demand. Do not build these unless the owner asks.

## 4. Repository layout

```
pj03/
  AGENTS.md
  README.md
  pyproject.toml
  configs/
    network.yaml        # IPs, ports, auth token
    perception.yaml     # camera source, yolo, tracker, face, pose, zones, thresholds
    brain.yaml          # model names, backend, vram policy, audio devices
    memory.yaml         # embed model, index path, retention
  common/
    schemas.py          # pydantic models shared by both nodes (events, state, messages)
    interfaces.py       # abstract classes from section 5
    config.py           # typed YAML loaders
    logging_setup.py
    timing.py           # latency and FPS helpers
  perception/           # runs on Jetson (and on laptop in dev)
    recon.py            # T2
    camera.py           # T3
    detector.py         # T4
    tracker.py          # T4
    face.py             # T5
    pose.py             # T6
    events.py           # T7
    api.py              # T8
    main.py
  brain/                # runs on laptop
    hear.py             # T9
    speak.py            # T10
    llm.py              # T11  (LLMBackend, ModelManager)
    vision_qa.py        # T12
    memory.py           # T13
    agent.py            # T14  (tool calling)
    admin_gate.py       # T15
    main.py
  orchestrator/
    run.py              # T16 (start, supervise, recover)
  bench/
    benchmark.py        # T17
  dashboard/            # T18, last and optional
  data/
    admin_faces/        # admin enrolment images (never committed)
    evidence/           # saved snapshots and short clips
    db/                 # sqlite + faiss files
  docs/
    progress.md
  tests/
```

data/admin_faces/, data/evidence/, and data/db/ go in .gitignore.

## 5. Interfaces (write these first in T1)

```python
class CameraSource:        # perception/camera.py implements for RTSP, MJPEG, file, webcam
    def read(self) -> tuple[bool, "np.ndarray", float]: ...   # ok, BGR frame, timestamp
    def close(self) -> None: ...

class Detector:            # returns list[Detection]
    def detect(self, frame) -> list["Detection"]: ...

class Tracker:             # assigns stable track ids
    def update(self, detections, frame) -> list["Track"]: ...

class FaceMatcher:         # admin check
    def identify(self, frame, person_boxes) -> list["FaceResult"]: ...

class PoseEstimator:
    def estimate(self, frame, person_boxes) -> list["PoseResult"]: ...

class STT:                 # speech to text
    def transcribe(self, audio_chunk) -> "Transcript": ...

class TTS:
    def speak(self, text: str) -> None: ...

class LLMBackend:
    def chat(self, messages, tools=None, model=None) -> "LLMReply": ...
    def unload(self, model: str) -> None: ...

class MemoryStore:
    def add(self, text: str, meta: dict) -> str: ...
    def search(self, query: str, k: int = 5, filters: dict | None = None) -> list["MemoryHit"]: ...
```

Shared schemas (common/schemas.py, pydantic)

```python
Detection: {label: str, conf: float, box: [x1,y1,x2,y2]}
Track:     {track_id: int, label: str, conf: float, box: [...], zone: str|None, age_frames: int}
FaceResult:{track_id: int, is_admin: bool, score: float}
PoseResult:{track_id: int, posture: "standing|sitting|lying|walking|unknown", gesture: str|None}
Event:     {id: str, ts: float, type: str, track_id: int|None, label: str|None,
            zone: str|None, detail: dict, evidence_path: str|None}
State:     {ts: float, fps: float, latency_ms: float, tracks: [Track], admin_present: bool,
            zones: {name: {count: int, labels: [str]}}, last_events: [Event]}
```

Event types to support: person_enter, person_exit, object_enter_zone, object_exit_zone, admin_seen, admin_lost, unknown_person, posture_change, gesture, loud_sound (from brain side, via YAMNet).

## 6. The 18 tasks

Each task has a goal, the files, and an acceptance test. Do them in order.

### T1 Scaffold (foundation)

Create the layout in section 4, pyproject.toml, .gitignore, pytest config.
Write common/interfaces.py, common/schemas.py, common/config.py, common/logging_setup.py, common/timing.py.
Create all four YAML configs with sensible defaults and comments.
Test: pytest runs, schema round trip (object to JSON to object) passes, configs load without error.

### T2 Recon (check hardware)

perception/recon.py: prints OS, CPU, RAM, GPU, CUDA, TensorRT availability, JetPack version if on Jetson, free disk, and whether tegrastats or nvidia-smi exists. Writes docs/recon.json.
Same script for the laptop (brain side reports VRAM total and free).
Test: runs on the laptop and produces valid JSON. On the Jetson later it must also report power mode (nvpmodel -q).

### T3 Camera (phone stream in)

perception/camera.py: implement CameraSource for RTSP, HTTP MJPEG, video file, webcam. Background thread that always keeps the LATEST frame (drop old frames, never build a queue). Auto reconnect with backoff. Report measured FPS and frame age.
Add a sharpness check (variance of Laplacian) that tags blurry frames.
Test: open a video file and a webcam, hold 30 seconds, no memory growth, reconnect works when the source is killed and restored. Phone stream tested when the owner provides the URL.

### T4 Detect and track (YOLO + ByteTrack)

perception/detector.py and tracker.py. Use Ultralytics YOLO nano with the built-in ByteTrack config. Keep only configured classes (default: person plus a short list of common objects, set in perception.yaml).
Add export_trt.py that exports the model to TensorRT FP16 when running on Jetson. On laptop use PyTorch or ONNX.
Test: on a sample video, persistent track ids across frames, FPS printed, no crash for 5 minutes. Save an annotated output video.

### T5 Admin face (YuNet + SFace)

perception/face.py: detect faces inside person boxes with YuNet, embed with SFace, compare by cosine similarity against enrolled admin embeddings.
Add scripts/enroll_admin.py: takes 10 to 20 photos from webcam or a folder in data/admin_faces/, stores averaged and individual embeddings.
Match logic: require N consecutive matching frames (config, default 3) before flipping a track to is_admin=true. Run face check every few frames per track, not every frame. Cache result per track id.
Test: enrol the owner, show that the owner is recognised, a different face is unknown, and a photo of the owner on a phone screen is flagged in the docs as a known spoofing weakness (see R5, no liveness in v1).

### T6 Behaviour (MediaPipe pose)

perception/pose.py: for person boxes, estimate pose and classify posture (standing, sitting, lying, walking using track motion) and a few gestures (raised hand, wave, thumbs up if easy). Throttle to a few Hz per person.
Test: on a sample video, posture labels are sensible and FPS impact is measured and logged. If MediaPipe will not install on Jetson, use fallback in R2.

### T7 Events (zones and evidence)

perception/events.py: user defined polygon zones in perception.yaml. Generate the event types in section 5 with debouncing (an event must hold for a config number of frames). Save a JPEG snapshot for every event to data/evidence/ and keep a rolling short clip buffer (last 10 seconds, saved on important events only).
Test: replay a video with a person crossing a zone and confirm exactly one enter and one exit event with evidence files.

### T8 Jetson API (state and snapshot)

perception/api.py (FastAPI) plus perception/main.py that wires T3 to T7 in one loop.
Endpoints:
- GET /health returns status, fps, uptime
- GET /state returns State
- GET /snapshot returns the latest frame as JPEG (optionally annotated, ?annotated=1)
- GET /events?since=<ts>&limit= returns events
- WS /events/stream pushes new events live
- POST /zones and GET /zones manage zones at runtime

Simple bearer token from network.yaml. Bind to the LAN address only.
Test: curl each endpoint, websocket receives an event within 500 ms of it happening, API stays responsive while the loop runs at full speed.

### T9 Hear (Whisper + YAMNet)

brain/hear.py: capture audio. Mic source must be configurable: laptop mic, or a phone mic stream if available. Silero VAD gates speech. faster-whisper transcribes only speech segments. YAMNet runs on non-speech audio and emits loud_sound and a few sound classes (door knock, alarm, glass, dog bark, siren).
Optional wake phrase (config). Default is push to talk or always listening with VAD, owner to choose (push to talk chosen).
Test: speak a sentence and get a transcript with timing, clap loudly and get a loud_sound event, silence produces no transcripts.

### T10 Speak (Kokoro)

brain/speak.py: Kokoro on CPU (kokoro-onnx). Queue based, can be interrupted, never speaks while the mic is capturing the owner (mute listening during playback to avoid echo loops). Voice and speed in brain.yaml.
Test: speak three queued sentences, interrupt one, confirm hear does not transcribe the assistant's own voice.

### T11 Brain (Qwen2.5 3B text) and ModelManager

brain/llm.py: implement LLMBackend (Ollama default) and ModelManager.
ModelManager rules: only one GPU model resident. acquire("text") or acquire("vision") unloads the other first, with a lock, and logs load and unload time. Report VRAM before and after using nvidia-smi.
System prompt kept in brain/prompts/system.md: short, direct, spoken style, no markdown in voice replies, admits when it does not know, never invents what the camera sees.
Test: 10 turn chat works, switching text to vision to text works with no out of memory error, VRAM never exceeds 4 GB.

### T12 Vision Q&A (Qwen2.5-VL 3B)

brain/vision_qa.py: takes a question, fetches /snapshot from the Jetson, downscales the image (config, default longest side 640 to save VRAM), asks Qwen2.5-VL, returns the answer. Uses ModelManager so it swaps with the text model.
Cache: if the same question is asked within a few seconds on an unchanged scene, reuse the answer.
Test: "what is on the table" style question about a live frame returns a sensible answer in a measured time, then a text question right after still works.

### T13 Memory (BGE-small + FAISS)

brain/memory.py: implement MemoryStore. Embed with BGE-small (CPU). Store vectors in FAISS and metadata in SQLite (ts, type, source, text, evidence_path).
What gets stored: perception events turned into short sentences (for example "Unknown person entered the front zone at 14:32"), conversation highlights, and anything the owner says to remember.
Support time filters ("yesterday", "last hour") by metadata, then semantic rank.
Test: add 50 mixed memories, search by meaning returns the right ones, restart the process and the memory is still there.

### T14 Agent (tool calling)

brain/agent.py: Qwen2.5 3B picks tools via structured output. Keep the toolset small and reliable:
- get_scene_state() reads Jetson /state
- ask_about_view(question) runs T12
- search_memory(query, time_range) runs T13
- remember(text) writes T13
- list_recent_events(n) reads Jetson /events
- set_zone(name, polygon) calls Jetson POST /zones (admin only)
- speak(text) runs T10

Validate every tool call against a JSON schema. On a malformed call, retry once, then answer without tools. Hard cap of 3 tool calls per user turn.
Test: 20 scripted prompts covering each tool, at least 85 percent route to the correct tool, no infinite loops.

### T15 Admin gate

brain/admin_gate.py: sensitive tools (set_zone, deleting memories, changing config, anything that exposes evidence images) only run when the Jetson reports admin_present=true for a track that is also in front of the camera when the request is spoken. Unknown people get read only, polite answers about general things and a refusal for private data.
Log every gated decision with reason.
Test: with the owner present, the sensitive tool runs. With an unknown person only, the same request is refused. If the face feed drops, default to deny.

### T16 Orchestrate (run and recover)

orchestrator/run.py: starts perception and brain processes (or checks they are up on their devices), health checks every few seconds, restarts crashed services with backoff, handles the Jetson being unreachable (brain keeps working with a "no eyes" notice, then resumes), graceful shutdown.
Single command to start the whole system per device: python -m orchestrator.run --role perception|brain|all.
Test: kill each service in turn and confirm recovery without manual action, pull the network and restore it, system resumes.

### T17 Benchmark (FPS, latency, VRAM)

bench/benchmark.py: measure and write docs/benchmarks.md and docs/benchmarks.json:
- Perception: FPS per stage (detect, track, face, pose), end to end latency, CPU and GPU use, RAM, temperature, and power (on Jetson read tegrastats).
- Brain: time to first token, tokens per second, VRAM per model, model swap time, STT real time factor, TTS real time factor, memory search latency.
- End to end: speech ends to first spoken word.

Must run the same script on laptop and Jetson so numbers compare directly. Always report the power mode and clocks used.
Test: produces the report with real measured numbers and no placeholders.

### T18 Dashboard (last, optional)

dashboard/: a small local web page. Live annotated view, current state, event timeline with evidence thumbnails, memory search box, health of each device, and the latest benchmark numbers. No external CDN, no cloud fonts (offline).
Build ONLY if the owner says go.

## 7. Config examples (starting values)

configs/network.yaml

```yaml
perception:  { host: 0.0.0.0, port: 8001 }
brain:       { host: 0.0.0.0, port: 8002 }
jetson_url:  "http://JETSON_IP:8001"
auth_token:  "change-me"
```

configs/perception.yaml

```yaml
camera: { type: rtsp, url: "rtsp://PHONE_IP:PORT/stream", target_fps: 15, reconnect_s: 2 }
detector: { weights: yolo11n.pt, imgsz: 640, conf: 0.35, classes: [person, cup, bottle, laptop, cell phone, backpack] }
tracker: { type: bytetrack }
face: { check_every_n_frames: 5, consecutive_matches: 3, threshold: 0.363 }   # SFace cosine default
pose: { max_hz: 5 }
zones: {}   # name: [[x,y],...] in relative 0..1 coordinates
events: { debounce_frames: 5, evidence_dir: data/evidence, clip_seconds: 10 }
```

configs/brain.yaml

```yaml
llm: { backend: ollama, text_model: "qwen2.5:3b", vision_model: "qwen2.5vl:3b", keep_alive: 0, vram_budget_gb: 3.6 }
vision: { max_side: 640 }
stt: { model: small, compute_type: int8, device: cpu, vad: silero }
tts: { engine: kokoro-onnx, voice: af_heart, speed: 1.0 }
audio: { input_device: default, output_device: default }
agent: { max_tool_calls: 3 }
```

Model names, voice names, and thresholds above are starting points. If a name does not exist when you pull it, find the closest valid one, change the config, and record it in docs/progress.md.

## 8. Performance targets (aims, not promises)

These are targets to check against in T17, not claims.

| Item | Target |
|---|---|
| Perception loop on Jetson | 15 FPS or better with detect + track |
| Event to API push | under 500 ms |
| Speech end to first spoken word | under 4 s for simple replies |
| Vision Q&A answer | under 15 s including model swap |
| Laptop VRAM | never above 4 GB |
| Cloud calls | 0 |

## 9. Known risks and fallbacks

- R1 VRAM: 3B text plus 3B VL will not fit together in 4 GB. Fallback if even one is too tight: use Qwen2.5 1.5B for text and Qwen2.5-VL 3B at Q4 with a smaller image size.
- R2 MediaPipe on Jetson (aarch64): may not install cleanly. Fallback: YOLO pose model (nano) for keypoints, same PoseEstimator interface.
- R3 OpenCV CUDA: the stock pip OpenCV has no CUDA, so YuNet and SFace run on CPU. This is acceptable at the throttled rate in T5. Do not spend time building OpenCV with CUDA unless the benchmark shows face is the bottleneck.
- R4 Phone stream lag: phone streams often add 300 ms to 2 s latency. Always drop old frames and report frame age in /health.
- R5 Face spoofing: no liveness detection in v1. Document it. The admin gate is convenience security, not strong authentication.
- R6 Echo loops: the assistant hearing its own voice. Mute listening during TTS playback (T10).
- R7 Thermals and power on Jetson: record nvpmodel mode and clocks in every benchmark.
- R8 Privacy: evidence images and face embeddings stay on device, are never uploaded, and are listed in .gitignore.

## 10. Things the owner has not told you yet (ask once at the start, then record answers in docs/progress.md)

- Laptop OS: Windows or Linux (WSL counts as Linux). Answered: Windows 11 native.
- Phone: Android or iPhone, and which camera streaming app will be used. Answered: Android, RTSP app.
- Where the mic comes from for T9: laptop mic or phone mic. Answered: laptop mic.
- Jetson JetPack version and whether the board is available yet. Answered: not yet, develop on laptop.
- Wake phrase or push to talk. Answered: push to talk.
- Preferred TTS voice from Kokoro. Answered: af_heart.

Until answered, use the defaults in section 7 and keep building on the laptop.

## 11. Definition of done for the whole project

- T1 to T17 pass their tests on the laptop, and T2 to T8 plus T17 also pass on the Jetson.
- python -m orchestrator.run --role all brings up a working system.
- The owner can say "who is at the door", "what is on my desk", "what happened an hour ago", and "remember that my keys are in the blue bag", and get correct spoken answers.
- docs/benchmarks.md contains real numbers from both devices.
- Zero outbound network calls at runtime (verify with a packet or connection log during a 10 minute run).

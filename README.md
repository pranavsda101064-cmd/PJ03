# PJ03

Local multimodal edge assistant for humans, animals, and scene understanding. Fully offline at runtime. No cloud calls.

PJ03 combines a fine-tuned detector, a species classifier, a local vision-language model, a task agent, local speech input and output, and a local dashboard.

Repository: https://github.com/pranavsda101064-cmd/PJ03

## What it does

- Detects people and animals in images, videos, webcams, RTSP, and MJPEG feeds
- Tracks objects with stable ids
- Classifies 92 animal species from detector crops
- Explains scenes and behaviour with Qwen3-VL 8B
- Answers questions and performs actions through a task model
- Supports push-to-talk voice input and spoken replies
- Stores events and conversations in semantic memory
- Runs a local command-center dashboard
- Auto-detects laptop or Jetson and selects the right profile

## Architecture

```text
Camera / webcam / image / video / RTSP
                |
                v
        YOLO11n detector + ByteTrack
                |
                v
       YOLO11n species classifier
                |
                v
   Behaviour engine + scene graph + events
                |
                v
   Qwen3-VL 8B vision understanding
                |
                v
   Qwen3 4B task and narration model
                |
                v
   Voice, dashboard actions, memory, APIs
```

## Devices

| Device | Job |
|---|---|
| Phone | Camera and microphone stream |
| Jetson Orin Nano | Fast perception: detect, track, classify, face, pose |
| Laptop | Reasoning, vision understanding, voice, memory, dashboard |

The same code runs on the laptop and Jetson. The auto profile chooses the role.

## Model stack

| Model | Role |
|---|---|
| YOLO11n detector v2 | 13-class human and animal detection |
| YOLO11n classifier | 92-class species classification |
| Qwen3-VL 8B | Main vision understanding and deep visual Q&A |
| Qwen3 4B Instruct | Tool calling, actions, narration, conversation |
| Faster-Whisper small | Speech to text |
| Silero VAD | Speech gating |
| YAMNet | Sound events such as loud noise, dog bark, alarm |
| Kokoro TTS | Spoken replies |
| YuNet | Face detection |
| SFace | Face embeddings and admin match |
| YOLO11n-pose | Posture and gestures |
| BGE-small-en-v1.5 | Memory embeddings |
| FAISS | Vector memory index |

Qwen3-VL 8B runs on CPU on the 4 GB laptop. It is slow but capable. AirLLM is supervised on port 8010 but its weights are incomplete, so it cannot answer yet.

## Measured results

Detector, held-out test split, 166 images and 634 instances:

- mAP50: 0.692
- mAP50-95: 0.480

Rare classes, expanded validation:

- Tiger mAP50: 0.813
- Lion mAP50: 0.748
- Deer mAP50: 0.711

Species classifier, 998-image test split:

- Top-1: 0.839
- Top-5: 0.975

Live tiger check:

- 1 tiger track
- Detector confidence: 0.866
- Species: tiger, confidence 0.832
- 9.3 FPS on CPU

Qwen3-VL 8B deep answer:

- About 98 seconds per answer on CPU
- Model: `qwen3-vl:8b-instruct`
- Backend: `ollama-deep`

These are measured results, not targets. The detector is not at 90 percent overall yet. Sheep, cow, zebra, and person are the weakest classes.

## Requirements

- Python 3.10 to 3.13
- Windows 11, Linux, or Jetson Linux
- 4 GB NVIDIA GPU or CPU fallback
- Ollama installed and running
- FFmpeg for media conversion and voice upload

Recommended Ollama models:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull qwen3-vl:8b-instruct
```

## Quick start on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[all,dev]"
```

Place runtime assets under `models/`. The trained detector and classifier are included in Git. The face, pose, YAMNet, and Kokoro assets are not all stored in Git.

Start with auto mode:

```powershell
.\scripts\run_auto.ps1
```

Or:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run --role auto
```

Open:

```text
http://127.0.0.1:8501
```

Laptop only:

```powershell
.\scripts\run_laptop.ps1
```

## Auto mode

`--role auto` does the following:

- On a Jetson: selects the `jetson` profile, starts perception, and uses the Jetson GPU.
- On a laptop with a reachable Jetson: starts the brain, AirLLM, and dashboard and points them at the Jetson.
- On a laptop without a Jetson: starts the full local stack.
- Probes webcam indices 0 to 7 before falling back to RTSP or a local file.

The USB-C Jetson candidate `192.168.55.1` and `pj03-jetson.local` are checked automatically.

Set a LAN Jetson address when needed:

```powershell
$env:PJ03_JETSON_URL = "http://JETSON_LAN_IP:8001"
.\scripts\run_auto.ps1
```

## Jetson setup

See [docs/jetson.md](docs/jetson.md).

Short version after installing NVIDIA JetPack PyTorch:

```bash
bash scripts/setup_jetson.sh --export-engines
python -m orchestrator.run --role auto
```

TensorRT engines must be built on the board. Do not copy engines between machines.

JetPack 6 and Python 3.10 are natively supported. JetPack 5 needs a Python 3.10 container or compatibility work.

## Webcam and live feeds

Camera source is `auto` by default:

1. Probe USB webcam indices 0 to 7
2. Try the configured RTSP or MJPEG URL
3. Fall back to the local sample file

The dashboard Source panel supports:

- Upload an image or video
- Switch to a webcam
- Connect an RTSP or MJPEG URL
- Use the built-in sample clip
- Analyze uploaded media as an offline job

Uploaded videos are re-encoded to H.264. Images are converted to looping clips. Switching source resets tracking and chat context.

## Voice

Dashboard voice uses push-to-talk. Hold the button, speak, release, and the reply is spoken back.

Local CLI options:

```powershell
.\.venv\Scripts\python.exe scripts\talk.py --seconds 6
.\.venv\Scripts\python.exe scripts\audio_check.py --all
```

Text question:

```powershell
.\.venv\Scripts\python.exe scripts\ask.py "What is in the image?"
```

Voice depends on the local microphone. The current laptop microphone has been unreliable, so use the Windows sound settings and `audio_check.py` if input is silent.

## Dashboard

The dashboard is a local FastAPI server with plain HTML, CSS, and JavaScript. No CDN and no external assets.

```powershell
.\.venv\Scripts\python.exe -m dashboard.server
```

Open `http://127.0.0.1:8501`.

It includes:

- Live annotated view
- Detector and species table
- Zone counts
- Analysis jobs and annotated video
- Scene report and behaviour timeline
- Event list with evidence thumbnails
- Memory search
- Chat and voice
- Deep 8B button
- AirLLM readiness
- Benchmarks
- Health chips with retries

## API

Perception on `:8001`:

- `GET /health`
- `GET /state`
- `GET /snapshot?annotated=1`
- `GET /events?since=&limit=`
- `GET /frames?count=&span_s=`
- `POST /source`
- `GET /source`
- `GET /zones`
- `POST /zones`
- `POST /jobs`
- `GET /jobs`
- `GET /jobs/{id}`
- `GET /jobs/{id}/report`
- `GET /jobs/{id}/video`
- `POST /jobs/{id}/cancel`
- `WS /events/stream`

Brain on `:8002`:

- `GET /health`
- `POST /chat`
- `POST /chat/reset`
- `POST /deep`
- `POST /voice`
- `GET /ui/pending`
- `GET /memory/search`

AirLLM on `:8010`:

- `GET /health`
- `POST /analyze`

All perception and brain endpoints require the bearer token from `configs/network.yaml`.

## Training

Detector and classifier training are documented in [docs/training.md](docs/training.md). Dataset sources and licenses are in [docs/datasets.md](docs/datasets.md).

Dataset prep:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --help
```

Detector training:

```powershell
.\.venv\Scripts\python.exe scripts\train_detector.py --config configs\training.yaml
```

Classifier training:

```powershell
.\.venv\Scripts\python.exe scripts\train_classifier.py
```

Evaluate:

```powershell
.\.venv\Scripts\python.exe scripts\eval_detector.py --weights models\detector_v2_best.pt --data data\datasets\detector_coco\data.yaml --split test
```

Datasets and training runs are ignored by Git.

## Project layout

```text
configs/          YAML configuration and platform profiles
common/           schemas, interfaces, config loaders, runtime detection
perception/       camera, detector, tracker, classifier, behaviour, jobs, API
brain/            LLM, VLM, agent, voice, memory, AirLLM
orchestrator/     process supervision and auto role
dashboard/        FastAPI command center and static UI
bench/            benchmarks
scripts/          setup, training, evaluation, helpers
tests/            pytest suite
docs/             progress, training, datasets, Jetson notes
models/           trained and runtime model assets
```

## Config profiles

Base configs stay in `configs/`.

Platform overrides are in:

- `configs/profiles/laptop.yaml`
- `configs/profiles/jetson.yaml`

`PJ03_PROFILE=auto` selects the profile. Explicit values:

```powershell
$env:PJ03_PROFILE = "jetson"
$env:PJ03_PROFILE = "laptop"
```

## Tests

Fast suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q -k "not real_vision_then_text and not ten_turns and not twenty_prompt"
```

Full suite including live Ollama tests may take several minutes.

## Offline guarantee

- No OpenAI, Anthropic, or other cloud API calls
- No cloud STT or TTS
- No external CDN in the dashboard
- Runtime model downloads are disabled
- Datasets and model weights are prepared at setup time, not at runtime

## Known limitations

- Qwen3-VL 8B on CPU is slow, about 98 seconds per deep answer.
- 4 GB VRAM cannot run the 8B VLM fully on GPU.
- AirLLM weights are incomplete and `weights_ready` is false.
- Detector test mAP50 is 0.692, not 90 percent.
- Sheep, cow, zebra, and person are the weakest detector classes.
- The species classifier has 60 images per class for many classes.
- The laptop microphone has been unreliable.
- TensorRT engines are device-specific and must be built on the Jetson.
- JetPack 5 needs a Python 3.10 container or compatibility patch.
- The admin gate is convenience security. There is no liveness detection.

## License and data

See the source repository for licensing. COCO, Open Images, and the owner-provided animal and elephant datasets are not redistributed in Git. Check each dataset license before redistribution.

## Status

PJ03 runs locally end to end:

- Perception and tracking
- Species classification
- Offline image and video analysis
- Scene reports and behaviour timelines
- Qwen3-VL 8B vision answers
- Agent tools and dashboard actions
- Local voice input and output
- Auto laptop and Jetson role selection
- Webcam auto-detection
- Tested on Windows 11 with an RTX 3050 Ti

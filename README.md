# PJ03

Local multimodal edge assistant. Fully offline. See AGENTS.md for the build blueprint.

## Layout

- `configs/` YAML configuration for both nodes
- `common/` shared schemas, interfaces, config loaders, logging, timing
- `perception/` perception node (also runs on the laptop in dev)
- `brain/` reasoning, voice, and memory node
- `dashboard/` local HTML UI and the legacy Streamlit page
- `orchestrator/` process supervision
- `bench/` benchmarks
- `tests/` pytest suite
- `docs/` progress and benchmark reports

## Run everything on this laptop

The laptop is the only machine. Perception, brain, dashboard, Ollama, memory, and voice all run locally.

```
.\.venv\Scripts\python.exe scripts\make_sample_video.py
.\scripts\run_laptop.ps1
```

Open http://127.0.0.1:8501. The script starts the laptop orchestrator role, which supervises perception on 127.0.0.1:8001, brain on 127.0.0.1:8002, and the dashboard on 127.0.0.1:8501.

Auto mode detects the machine, probes the webcam, and chooses the right role:

```powershell
.\scripts\run_auto.ps1
```

Or directly:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run --role auto
```

On a laptop with no Jetson it runs locally. On a laptop with a reachable Jetson it runs the brain and dashboard and uses the Jetson perception node. On a Jetson it runs perception only. Webcam sources are auto-probed before RTSP and file fallback.

Push to talk:
```
.\.venv\Scripts\python.exe scripts\talk.py --seconds 6
```

Text question:
```
.\.venv\Scripts\python.exe scripts\ask.py "What is in the image?"
```

Microphone check:
```
.\.venv\Scripts\python.exe scripts\audio_check.py --all
```

## Dashboard

The default dashboard is a lightweight local HTML, CSS, and JavaScript UI served by FastAPI. It polls local endpoints for the annotated view, state, events, memory, and benchmarks.

```
.\.venv\Scripts\python.exe -m dashboard.server
```

Open http://127.0.0.1:8501. The laptop role starts it with the rest of the stack. The legacy Streamlit page remains at dashboard/app.py but is not started by default.

## Upload media or connect a feed

In the Source panel you can:
- Upload an image or video. Images are converted to a looping clip. Videos are re-encoded to H.264 so OpenCV can always read them. The system annotates the media live.
- Connect an RTSP or MJPEG live feed by URL.
- Switch back to the laptop sample clip, or use webcam 0 if a camera exists.

Uploads are stored under data/uploads. The Live view shows the annotated frame and can download it. In Chat you can ask about the current media and follow up; tick Speak for spoken answers. Switching the source clears the chat context so old answers do not leak into a new video. The brain keeps history within a conversation.

## Development

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Deep vision (AirLLM Qwen3-VL 8B, experimental)

Status: experimental and not started by default. The active vision model is Ollama `qwen3-vl:8b-instruct`. This section is for the optional AirLLM path once its weights are fully downloaded.

AirLLM can stream Qwen3-VL-8B layer by layer on the 4 GB card. It is slower than the fast vision path.

Setup:
```
# weights are about 17.5 GB
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir D:\HuggingFace\Qwen3-VL-8B-Instruct
```

Config is in configs/airllm.yaml. You can run `python -m brain.airllm_service` manually and use the `/api/deep` endpoint. The download on this laptop is incomplete (8.79 GB of about 17.5 GB), so AirLLM cannot answer yet.

## Notes

- No camera is detected by Windows on this laptop. Perception uses `data/evidence/laptop_camera.mp4` as an interim source. When a webcam is available, set `camera.type: webcam` and `camera.index: 0` in configs/perception.yaml.
- The detector runs on CPU (`detector.device: cpu`) so Ollama keeps the 4 GB VRAM. All COCO classes are enabled so arbitrary uploads such as animals are detected.
- The microphone endpoints are present but currently capture near silence. Use audio_check and the Windows sound settings to unmute and raise the input level.
- Vision uses Ollama `qwen3-vl:8b-instruct` (about 6.2 GB). On the 4 GB card Ollama offloads some layers to CPU, so answers are slower but more capable than moondream. Ollama must be 0.12.7 or newer.

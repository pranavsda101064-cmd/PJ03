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

## Deep vision (AirLLM Qwen3-VL 8B)

AirLLM can stream Qwen3-VL-8B layer by layer on the 4 GB card. It is slower than the fast vision path, so it is a per-question Deep mode.

Setup:
```
# weights are about 17.5 GB
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct --local-dir D:\HuggingFace\Qwen3-VL-8B-Instruct
```

Config is in configs/airllm.yaml: model path, layer shard path on D:, image size, token limits, and timeout. The laptop orchestrator starts the AirLLM service on 127.0.0.1:8010. In Chat, tick Deep before sending. The answer shows load time, generation time, and peak VRAM.

The current download on this laptop is incomplete (8.79 GB of about 17.5 GB) because the local connection is about 1 MB/s and the CDN stalls. Until the safetensors files are complete, Deep returns a clear "weights incomplete" error. Normal chat and the fast vision path keep working. AirLLM is disk-bound: expect seconds per token even after the download finishes.

## Notes

- No camera is detected by Windows on this laptop. Perception uses `data/evidence/laptop_camera.mp4` as an interim source. When a webcam is available, set `camera.type: webcam` and `camera.index: 0` in configs/perception.yaml.
- The detector runs on CPU (`detector.device: cpu`) so Ollama keeps the 4 GB VRAM. All COCO classes are enabled so arbitrary uploads such as animals are detected.
- The microphone endpoints are present but currently capture near silence. Use audio_check and the Windows sound settings to unmute and raise the input level.

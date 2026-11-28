# PJ03

Local multimodal edge assistant. Fully offline. See AGENTS.md for the build blueprint.

## Layout

- `configs/` YAML configuration for both nodes
- `common/` shared schemas, interfaces, config loaders, logging, timing
- `perception/` Jetson perception node (also runs on laptop in dev)
- `brain/` laptop reasoning, voice, and memory node
- `orchestrator/` process supervision
- `bench/` benchmarks
- `tests/` pytest suite
- `docs/` progress and benchmark reports

## Upload media or connect a feed

In the dashboard Source tab you can:
- Upload an image or video. Images are converted to a looping clip. The system annotates it live.
- Connect an RTSP or MJPEG live feed by URL.
- Switch back to the laptop sample clip, or use webcam 0 if a camera exists.

Uploads are stored under data/uploads. The Live tab shows the annotated view and can download the annotated frame. The Chat tab lets you ask about the current media and follow up; turn on "Speak chat replies" for spoken answers. The brain keeps chat history, so follow-up questions work.

## Development

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

## Dashboard

```
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open http://127.0.0.1:8501. Streamlit analytics are disabled in .streamlit/config.toml, so the dashboard makes only local calls to the perception and brain nodes.

## Run everything on this laptop

The laptop is the only machine. Perception, brain, dashboard, Ollama, memory, and voice all run locally.

```
.\.venv\Scripts\python.exe scripts\make_sample_video.py
.\scripts\run_laptop.ps1
```

Open http://127.0.0.1:8501 for the dashboard. The script starts the laptop orchestrator role, which supervises perception on 127.0.0.1:8001, brain on 127.0.0.1:8002, and the dashboard on 127.0.0.1:8501.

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

Notes:
- No camera is detected by Windows on this laptop. Perception uses `data/evidence/laptop_camera.mp4` as an interim source. When a webcam is available, set `camera.type: webcam` and `camera.index: 0` in configs/perception.yaml.
- The detector runs on CPU (`detector.device: cpu`) so Ollama keeps the 4 GB VRAM.
- The microphone endpoints are present but currently capture near silence. Use audio_check and the Windows sound settings to unmute and raise the input level.

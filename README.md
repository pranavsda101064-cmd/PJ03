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

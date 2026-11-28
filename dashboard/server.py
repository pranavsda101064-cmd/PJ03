"""Local HTML dashboard server for PJ03."""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from common.config import load_airllm, load_network
from dashboard.media import IMAGE_SUFFIXES, image_to_video, save_upload

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024

network = load_network()
airllm_cfg = load_airllm()
HEADERS = {"Authorization": f"Bearer {network.auth_token}"}
PERCEPTION = network.jetson_url.rstrip("/")
BRAIN_HOST = "127.0.0.1" if network.brain.host in {"0.0.0.0", ""} else network.brain.host
BRAIN = f"http://{BRAIN_HOST}:{network.brain.port}"
AIRLLM = f"http://{airllm_cfg.host}:{airllm_cfg.port}"

app = FastAPI(title="PJ03 Dashboard")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


class ChatBody(BaseModel):
    text: str
    speak: bool = False


class DeepBody(BaseModel):
    question: str


class SourceBody(BaseModel):
    type: str | None = None
    path: str | None = None
    url: str | None = None
    index: int | None = None
    target_fps: int | None = None
    preset: str | None = None


def _switch_source(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Switch the perception source and clear chat context."""
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(PERCEPTION + "/source", headers=HEADERS, json=payload)
            if response.status_code >= 400:
                return None, response.text
            source = response.json().get("source")
            try:
                client.post(BRAIN + "/chat/reset", headers=HEADERS, timeout=5.0)
            except Exception:
                pass
            return source, None
    except Exception as exc:
        return None, str(exc)


def _transcode_video(path: Path) -> tuple[Path, str | None]:
    """Re-encode an uploaded video to H.264 for reliable OpenCV playback."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return path, "ffmpeg not found, using original"
    output = path.with_name(path.stem + "_h264.mp4")
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except Exception as exc:
        return path, str(exc)
    if result.returncode == 0 and output.is_file() and output.stat().st_size > 0:
        try:
            path.unlink()
        except OSError:
            pass
        return output, None
    return path, (result.stderr or "transcode failed")[-300:]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/health")
def api_health() -> JSONResponse:
    payload: dict[str, Any] = {"status": "ok"}
    try:
        with httpx.Client(timeout=2.0) as client:
            payload["perception"] = client.get(PERCEPTION + "/health", headers=HEADERS).json()
            payload["brain"] = client.get(BRAIN + "/health", headers=HEADERS).json()
    except Exception as exc:
        payload["error"] = str(exc)
    return JSONResponse(payload)


@app.get("/api/source")
def get_source() -> JSONResponse:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(PERCEPTION + "/source", headers=HEADERS)
            return JSONResponse(response.json(), status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/source")
def set_source(body: SourceBody) -> JSONResponse:
    payload = body.model_dump(exclude_none=True)
    preset = payload.pop("preset", None)
    if preset == "sample":
        sample = ROOT / "data" / "evidence" / "laptop_camera.mp4"
        if not sample.is_file():
            return JSONResponse({"error": "run scripts/make_sample_video.py first"}, status_code=400)
        payload = {"type": "file", "path": str(sample.resolve()), "target_fps": 15}
    elif preset == "webcam":
        payload = {"type": "webcam", "index": 0}
    if not payload.get("type"):
        return JSONResponse({"error": "source type is required"}, status_code=400)
    source, error = _switch_source(payload)
    if error:
        return JSONResponse({"error": error}, status_code=502)
    return JSONResponse({"source": source})


@app.post("/api/upload")
def upload(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in IMAGE_SUFFIXES and suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="unsupported file type")
    data = file.file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file is too large")
    path = save_upload(file.filename or "upload", data)
    note = None
    if suffix in IMAGE_SUFFIXES:
        try:
            media_path = image_to_video(path)
            note = "image converted to a looping video"
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"cannot convert image: {exc}") from exc
    else:
        media_path, note = _transcode_video(path)
    source, error = _switch_source(
        {"type": "file", "path": str(media_path.resolve()), "target_fps": 15}
    )
    if error:
        return JSONResponse({"error": error}, status_code=502)
    return JSONResponse({"source": source, "file": media_path.name, "note": note})


@app.get("/api/snapshot")
def snapshot(annotated: int = Query(default=1)) -> Response:
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(
                PERCEPTION + "/snapshot", headers=HEADERS, params={"annotated": annotated}
            )
            return Response(
                content=response.content,
                status_code=response.status_code,
                media_type=response.headers.get("content-type", "image/jpeg"),
            )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/state")
def state() -> JSONResponse:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(PERCEPTION + "/state", headers=HEADERS)
            return JSONResponse(response.json(), status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/events")
def events(since: float = 0.0, limit: int = 20) -> JSONResponse:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(
                PERCEPTION + "/events", headers=HEADERS, params={"since": since, "limit": limit}
            )
            return JSONResponse(response.json(), status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/evidence/{name}")
def evidence(name: str) -> Response:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(PERCEPTION + f"/evidence/{name}", headers=HEADERS)
            return Response(
                content=response.content,
                status_code=response.status_code,
                media_type=response.headers.get("content-type", "image/jpeg"),
            )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/chat")
def chat(body: ChatBody) -> JSONResponse:
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="text is required")
    try:
        with httpx.Client(timeout=300.0) as client:
            response = client.post(
                BRAIN + "/chat",
                headers=HEADERS,
                json={"text": body.text, "speak": body.speak},
            )
            return JSONResponse(response.json(), status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/deep")
def deep(body: DeepBody) -> JSONResponse:
    """Run one deep AirLLM vision question on the current snapshot."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    try:
        with httpx.Client(timeout=15.0) as client:
            snapshot = client.get(PERCEPTION + "/snapshot", headers=HEADERS)
        if snapshot.status_code != 200:
            return JSONResponse({"error": "no snapshot available"}, status_code=503)
        payload = {
            "question": body.question,
            "image_base64": base64.b64encode(snapshot.content).decode("ascii"),
        }
        with httpx.Client(timeout=airllm_cfg.timeout_s) as client:
            response = client.post(AIRLLM + "/analyze", json=payload)
        return JSONResponse(response.json(), status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/reset")
def reset_chat() -> JSONResponse:
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.post(BRAIN + "/chat/reset", headers=HEADERS)
            return JSONResponse({"status": "ok"}, status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/memory")
def memory(q: str = Query(min_length=1), k: int = 5) -> JSONResponse:
    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(
                BRAIN + "/memory/search", headers=HEADERS, params={"q": q, "k": k}
            )
            return JSONResponse(response.json(), status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.get("/api/benchmarks")
def benchmarks() -> JSONResponse:
    path = ROOT / "docs" / "benchmarks.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="no benchmarks yet")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PJ03 HTML dashboard")
    parser.add_argument("--host", default=network.dashboard.host)
    parser.add_argument("--port", type=int, default=network.dashboard.port)
    args = parser.parse_args(argv)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

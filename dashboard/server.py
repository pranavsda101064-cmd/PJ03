"""Local HTML dashboard server for PJ03."""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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


class AnalyzeBody(BaseModel):
    path: str
    kind: str | None = None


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


def _is_remote_perception() -> bool:
    """Return True when perception is not on this machine."""
    host = urlparse(PERCEPTION).hostname
    return host not in {None, "127.0.0.1", "localhost", "::1"}


def _forward_upload(path: Path, note: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """Send prepared media to a remote perception node and switch its source."""
    try:
        with path.open("rb") as handle:
            files = {"file": (path.name, handle, "video/mp4")}
            data = {"target_fps": "15"}
            with httpx.Client(timeout=600.0) as client:
                response = client.post(
                    PERCEPTION + "/upload",
                    headers=HEADERS,
                    files=files,
                    data=data,
                )
        if response.status_code >= 400:
            return None, response.text
        payload = response.json()
        if note and not payload.get("note"):
            payload["note"] = note
        return payload, None
    except Exception as exc:
        return None, str(exc)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def _health(url: str, timeout: float = 5.0) -> tuple[dict[str, Any], str | None]:
    """Fetch one health endpoint with a single retry."""
    last_error: str | None = None
    for attempt in range(2):
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.get(url, headers=HEADERS)
            if response.status_code == 200:
                data = response.json()
                return data if isinstance(data, dict) else {"status": "ok"}, None
            last_error = f"HTTP {response.status_code}"
        except Exception as exc:
            last_error = str(exc)
        if attempt == 0:
            time.sleep(0.25)
    return {"status": "down"}, last_error


@app.get("/api/health")
def api_health() -> JSONResponse:
    perception, perception_error = _health(PERCEPTION + "/health")
    brain, brain_error = _health(BRAIN + "/health")
    airllm, airllm_error = _health(AIRLLM + "/health", timeout=2.0)
    payload: dict[str, Any] = {
        "status": "ok"
        if perception.get("status") == "ok" and brain.get("status") == "ok"
        else "degraded",
        "perception": perception,
        "brain": brain,
        "airllm": airllm,
        "checked_at": round(time.time(), 3),
    }
    if perception_error:
        payload["perception_error"] = perception_error
    if brain_error:
        payload["brain_error"] = brain_error
    if airllm_error:
        payload["airllm_error"] = airllm_error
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
    if _is_remote_perception():
        payload, error = _forward_upload(media_path, note)
        if error:
            return JSONResponse({"error": error}, status_code=502)
        return JSONResponse(payload)
    source, error = _switch_source(
        {"type": "file", "path": str(media_path.resolve()), "target_fps": 15}
    )
    if error:
        return JSONResponse({"error": error}, status_code=502)
    return JSONResponse(
        {
            "source": source,
            "file": media_path.name,
            "path": str(media_path.resolve()),
            "note": note,
        }
    )


def _proxy_json(
    method: str,
    url: str,
    json_body: dict[str, Any] | None = None,
    timeout: float = 30.0,
    files: dict[str, tuple[str, bytes, str]] | None = None,
) -> JSONResponse:
    """Forward a request to a node and return its JSON response."""
    try:
        with httpx.Client(timeout=timeout) as client:
            kwargs: dict[str, Any] = {"headers": HEADERS}
            if json_body is not None:
                kwargs["json"] = json_body
            if files is not None:
                kwargs["files"] = files
            if method == "POST":
                response = client.post(url, **kwargs)
            else:
                response = client.get(url, **kwargs)
            try:
                payload = response.json()
            except Exception:
                payload = {"detail": response.text}
            return JSONResponse(payload, status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


def _proxy_binary(url: str, media_type: str, timeout: float = 60.0) -> Response:
    """Forward a request to a node and return its binary response."""
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url, headers=HEADERS)
            return Response(
                content=response.content,
                status_code=response.status_code,
                media_type=response.headers.get("content-type", media_type),
            )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)


@app.post("/api/analyze")
def analyze(body: AnalyzeBody) -> JSONResponse:
    """Queue an offline analysis job on the perception node."""
    payload = body.model_dump(exclude_none=True)
    if not str(payload.get("path", "")).strip():
        raise HTTPException(status_code=400, detail="path is required")
    return _proxy_json("POST", PERCEPTION + "/jobs", json_body=payload)


@app.get("/api/jobs")
def jobs() -> JSONResponse:
    return _proxy_json("GET", PERCEPTION + "/jobs", timeout=10.0)


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> JSONResponse:
    return _proxy_json("GET", PERCEPTION + f"/jobs/{job_id}", timeout=10.0)


@app.get("/api/jobs/{job_id}/report")
def job_report(job_id: str) -> JSONResponse:
    return _proxy_json("GET", PERCEPTION + f"/jobs/{job_id}/report", timeout=10.0)


@app.get("/api/jobs/{job_id}/video")
def job_video(job_id: str) -> Response:
    return _proxy_binary(PERCEPTION + f"/jobs/{job_id}/video", "video/mp4", timeout=120.0)


@app.get("/api/jobs/{job_id}/thumb")
def job_thumb(job_id: str) -> Response:
    return _proxy_binary(PERCEPTION + f"/jobs/{job_id}/thumb", "image/jpeg")


@app.post("/api/jobs/{job_id}/cancel")
def job_cancel(job_id: str) -> JSONResponse:
    return _proxy_json("POST", PERCEPTION + f"/jobs/{job_id}/cancel", timeout=10.0)


@app.get("/api/report/latest")
def report_latest(job_id: str | None = Query(default=None)) -> JSONResponse:
    """Return the latest completed report, or a specific job report."""
    if job_id:
        return _proxy_json("GET", PERCEPTION + f"/jobs/{job_id}/report", timeout=10.0)
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(PERCEPTION + "/jobs", headers=HEADERS)
            listing = response.json()
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=502)
    items = listing.get("jobs", []) if isinstance(listing, dict) else listing
    completed = [
        item
        for item in items
        if isinstance(item, dict) and item.get("status") == "done" and item.get("id")
    ]
    if not completed:
        raise HTTPException(status_code=404, detail="no completed analysis yet")
    completed.sort(key=lambda item: item.get("finished_ts") or item.get("created_ts") or 0.0)
    return _proxy_json(
        "GET", PERCEPTION + f"/jobs/{completed[-1]['id']}/report", timeout=10.0
    )


@app.post("/api/voice")
def voice(file: UploadFile = File(...)) -> JSONResponse:
    """Forward a recorded voice clip to the brain node."""
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="audio file is empty")
    files = {
        "file": (
            file.filename or "voice.webm",
            data,
            file.content_type or "application/octet-stream",
        )
    }
    return _proxy_json("POST", BRAIN + "/voice", timeout=300.0, files=files)


@app.get("/api/ui/pending")
def ui_pending() -> JSONResponse:
    """Return dashboard actions the agent wants the UI to run."""
    try:
        with httpx.Client(timeout=5.0) as client:
            response = client.get(BRAIN + "/ui/pending", headers=HEADERS)
            payload = response.json()
            if isinstance(payload, list):
                actions = payload
            elif isinstance(payload, dict):
                actions = payload.get("actions", [])
            else:
                actions = []
            return JSONResponse({"actions": actions}, status_code=response.status_code)
    except Exception as exc:
        return JSONResponse({"actions": [], "error": str(exc)}, status_code=502)


@app.get("/api/frames")
def frames(count: int = 8, span_s: float = 6.0) -> JSONResponse:
    return _proxy_json(
        "GET",
        PERCEPTION + f"/frames?count={count}&span_s={span_s}",
        timeout=15.0,
    )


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
    """Run one deep 8B vision question, preferring AirLLM and falling back to Ollama."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    airllm_error = None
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
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict):
                data["backend"] = "airllm"
            return JSONResponse(data, status_code=200)
        airllm_error = response.text
    except Exception as exc:
        airllm_error = str(exc)
    try:
        with httpx.Client(timeout=360.0) as client:
            response = client.post(
                BRAIN + "/deep",
                headers=HEADERS,
                json={"question": body.question},
            )
        data = response.json() if response.content else {}
        if response.status_code == 200 and isinstance(data, dict):
            data["backend"] = data.get("backend") or "ollama-deep"
            data["airllm_error"] = airllm_error
            return JSONResponse(data, status_code=200)
        return JSONResponse(
            {"error": data.get("detail") or "deep vision unavailable", "airllm_error": airllm_error},
            status_code=503,
        )
    except Exception as exc:
        return JSONResponse(
            {"error": str(exc), "airllm_error": airllm_error},
            status_code=502,
        )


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

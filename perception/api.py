"""FastAPI surface for the perception node."""

from __future__ import annotations

import asyncio
import json
import secrets
from pathlib import Path
from typing import Any, Literal

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from common.media import IMAGE_SUFFIXES, MAX_UPLOAD_BYTES, UPLOADS, VIDEO_SUFFIXES, prepare_media
from common.schemas import Event, FrameSample, JobStatus, State


class SourceRequest(BaseModel):
    """Request to switch the camera source at runtime."""

    type: Literal["file", "rtsp", "mjpeg", "webcam"]
    path: str | None = None
    url: str | None = None
    index: int | None = None
    target_fps: int | None = None


class JobRequest(BaseModel):
    """Request to analyse one local image or video file."""

    path: str
    kind: Literal["image", "video"] | None = None


def create_app(pipeline: Any, auth_token: str, jobs: Any | None = None) -> FastAPI:
    """Build the perception API bound to a pipeline instance."""
    app = FastAPI(title="PJ03 Perception", version="0.1.0")
    manager = jobs if jobs is not None else getattr(pipeline, "jobs", None)

    def require_jobs() -> Any:
        if manager is None:
            raise HTTPException(status_code=503, detail="job manager unavailable")
        return manager

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        token = authorization.split(" ", 1)[1].strip()
        if not secrets.compare_digest(token, auth_token):
            raise HTTPException(status_code=401, detail="invalid token")

    @app.get("/health")
    def health(_: None = Depends(require_token)) -> dict[str, Any]:
        return pipeline.health()

    @app.get("/state", response_model=State)
    def state(_: None = Depends(require_token)) -> State:
        return pipeline.get_state()

    @app.get("/snapshot")
    def snapshot(
        annotated: int = Query(default=0),
        _: None = Depends(require_token),
    ) -> Response:
        data = pipeline.snapshot(bool(annotated))
        if data is None:
            raise HTTPException(status_code=503, detail="no frame yet")
        return Response(content=data, media_type="image/jpeg")

    @app.get("/events", response_model=list[Event])
    def events(
        since: float = Query(default=0.0),
        limit: int = Query(default=100, ge=1, le=1000),
        _: None = Depends(require_token),
    ) -> list[Event]:
        return pipeline.get_events(since=since, limit=limit)

    @app.get("/frames")
    def frames(
        count: int = Query(default=6, ge=1, le=32),
        span_s: float = Query(default=6.0, ge=0.0, le=120.0),
        annotated: int = Query(default=0),
        _: None = Depends(require_token),
    ) -> dict[str, Any]:
        sampler = getattr(pipeline, "frame_samples", None)
        if not callable(sampler):
            return {"frames": []}
        samples: list[FrameSample] = sampler(count=count, span_s=span_s, annotated=bool(annotated))
        return {"frames": [sample.model_dump() for sample in samples]}

    @app.post("/jobs", response_model=JobStatus)
    def submit_job(body: JobRequest, _: None = Depends(require_token)) -> JobStatus:
        active = require_jobs()
        try:
            return active.submit(body.path, body.kind)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/jobs", response_model=list[JobStatus])
    def list_jobs(_: None = Depends(require_token)) -> list[JobStatus]:
        return require_jobs().list()

    @app.get("/jobs/{job_id}", response_model=JobStatus)
    def get_job(job_id: str, _: None = Depends(require_token)) -> JobStatus:
        status = require_jobs().get(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="job not found")
        return status

    @app.get("/jobs/{job_id}/report")
    def job_report(job_id: str, _: None = Depends(require_token)) -> dict[str, Any]:
        active = require_jobs()
        status = active.get(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="job not found")
        if status.report is not None:
            return status.report.model_dump()
        report_file = active.file(job_id, "report")
        if report_file is None:
            raise HTTPException(status_code=404, detail="report not ready")
        return json.loads(report_file.read_text(encoding="utf-8"))

    @app.get("/jobs/{job_id}/video")
    def job_video(job_id: str, _: None = Depends(require_token)) -> FileResponse:
        active = require_jobs()
        if active.get(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")
        path = active.file(job_id, "video")
        if path is None:
            raise HTTPException(status_code=404, detail="video not found")
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    @app.get("/jobs/{job_id}/thumb")
    def job_thumb(job_id: str, _: None = Depends(require_token)) -> FileResponse:
        active = require_jobs()
        if active.get(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")
        path = active.file(job_id, "thumb")
        if path is None:
            raise HTTPException(status_code=404, detail="thumb not found")
        return FileResponse(path, media_type="image/jpeg", filename=path.name)

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, _: None = Depends(require_token)) -> dict[str, bool]:
        active = require_jobs()
        if active.get(job_id) is None:
            raise HTTPException(status_code=404, detail="job not found")
        return {"cancelled": bool(active.cancel(job_id))}

    @app.get("/reports/latest")
    def latest_report(_: None = Depends(require_token)) -> dict[str, Any]:
        active = require_jobs()
        report = active.latest_report()
        if report is None:
            raise HTTPException(status_code=404, detail="no reports yet")
        return report.model_dump()

    @app.get("/zones")
    def get_zones(_: None = Depends(require_token)) -> dict[str, Any]:
        return {"zones": pipeline.get_zones()}

    @app.get("/source")
    def get_source(_: None = Depends(require_token)) -> dict[str, Any]:
        return {"source": pipeline.get_source()}

    @app.post("/source")
    def set_source(body: SourceRequest, _: None = Depends(require_token)) -> dict[str, Any]:
        try:
            return {"source": pipeline.set_source(body.model_dump(exclude_none=True))}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"source switch failed: {exc}") from exc

    @app.post("/upload")
    def upload(
        file: UploadFile = File(...),
        target_fps: int = Form(default=15),
        _: None = Depends(require_token),
    ) -> dict[str, Any]:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in IMAGE_SUFFIXES and suffix not in VIDEO_SUFFIXES:
            raise HTTPException(status_code=400, detail="unsupported file type")
        data = file.file.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty upload")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="file is too large")
        try:
            media_path = prepare_media(file.filename or "upload", data, UPLOADS)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"cannot prepare media: {exc}") from exc
        try:
            source = pipeline.set_source(
                {
                    "type": "file",
                    "path": str(media_path.resolve()),
                    "target_fps": max(1, min(60, int(target_fps))),
                }
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"source switch failed: {exc}") from exc
        note = "image converted to a looping video" if suffix in IMAGE_SUFFIXES else None
        return {
            "source": source,
            "file": media_path.name,
            "path": str(media_path.resolve()),
            "note": note,
        }

    @app.get("/evidence/{name}")
    def evidence(name: str, _: None = Depends(require_token)) -> Response:
        path = pipeline.evidence_file(name)
        if path is None:
            raise HTTPException(status_code=404, detail="evidence not found")
        return Response(content=path.read_bytes(), media_type="image/jpeg")

    @app.post("/zones")
    def set_zones(
        zones: dict[str, list[list[float]]] = Body(...),
        _: None = Depends(require_token),
    ) -> dict[str, Any]:
        for name, polygon in zones.items():
            if len(polygon) < 3:
                raise HTTPException(status_code=400, detail=f"zone {name} needs at least 3 points")
        return {"zones": pipeline.set_zones(zones)}

    @app.websocket("/events/stream")
    async def stream(websocket: WebSocket, since: float = 0.0, token: str = "") -> None:
        if not secrets.compare_digest(token, auth_token):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        last = since
        try:
            while True:
                new_events = pipeline.get_events(since=last, limit=100)
                for event in new_events:
                    await websocket.send_json(event.model_dump())
                if new_events:
                    last = max(event.ts for event in new_events)
                await asyncio.sleep(0.1)
        except WebSocketDisconnect:
            return

    return app

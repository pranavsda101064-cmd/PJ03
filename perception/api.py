"""FastAPI surface for the perception node."""

from __future__ import annotations

import asyncio
import secrets
from typing import Any, Literal

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from common.schemas import Event, State


class SourceRequest(BaseModel):
    """Request to switch the camera source at runtime."""

    type: Literal["file", "rtsp", "mjpeg", "webcam"]
    path: str | None = None
    url: str | None = None
    index: int | None = None
    target_fps: int | None = None


def create_app(pipeline: Any, auth_token: str) -> FastAPI:
    """Build the perception API bound to a pipeline instance."""
    app = FastAPI(title="PJ03 Perception", version="0.1.0")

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

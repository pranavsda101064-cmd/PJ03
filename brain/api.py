"""FastAPI surface for the brain node."""

from __future__ import annotations

import secrets
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    text: str = Field(min_length=1)
    speak: bool = True


class ListenRequest(BaseModel):
    seconds: float = Field(default=5.0, gt=0, le=60)


def create_app(
    agent: Any,
    manager: Any | None = None,
    perception: Any | None = None,
    memory: Any | None = None,
    hearing: Any | None = None,
    token: str = "change-me",
) -> FastAPI:
    """Build the brain API around an agent and its services."""
    app = FastAPI(title="PJ03 Brain", version="0.1.0")

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        supplied = authorization.split(" ", 1)[1].strip()
        if not secrets.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="invalid token")

    @app.get("/health")
    def health(_: None = Depends(require_token)) -> dict[str, Any]:
        ollama = False
        backend = getattr(manager, "backend", None) if manager is not None else None
        if backend is not None and hasattr(backend, "available"):
            try:
                ollama = bool(backend.available())
            except Exception:
                ollama = False
        eyes = False
        if perception is not None:
            try:
                perception.state(timeout=0.5)
                eyes = True
            except Exception:
                eyes = False
        memory_count = None
        if memory is not None and hasattr(memory, "count"):
            try:
                memory_count = int(memory.count())
            except Exception:
                memory_count = None
        return {
            "status": "ok",
            "ollama": ollama,
            "jetson": eyes,
            "no_eyes": not eyes,
            "memory_count": memory_count,
        }

    @app.post("/chat")
    def chat(body: ChatRequest, _: None = Depends(require_token)) -> dict[str, Any]:
        reply = agent.handle(body.text, speak=body.speak)
        return {"reply": reply.text, "tools": reply.tools, "spoken": reply.spoken}

    @app.post("/chat/reset")
    def reset_chat(_: None = Depends(require_token)) -> dict[str, Any]:
        reset = getattr(agent, "reset", None)
        if callable(reset):
            reset()
        return {"status": "ok"}

    @app.get("/memory/search")
    def memory_search(
        q: str = Query(min_length=1),
        k: int = Query(default=5, ge=1, le=20),
        _: None = Depends(require_token),
    ) -> dict[str, Any]:
        if memory is None or not hasattr(memory, "search"):
            raise HTTPException(status_code=503, detail="memory unavailable")
        try:
            hits = memory.search(q, k=k)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"memory search failed: {exc}") from exc
        return {"hits": [hit.model_dump() for hit in hits]}

    @app.post("/listen")
    def listen(body: ListenRequest, _: None = Depends(require_token)) -> dict[str, Any]:
        if hearing is None:
            raise HTTPException(status_code=503, detail="hearing unavailable")
        result = hearing.listen(body.seconds)
        text = " ".join(transcript.text for transcript in result.transcripts).strip()
        if not text:
            return {"transcripts": [], "reply": None}
        reply = agent.handle(text, speak=True)
        return {
            "transcripts": [transcript.model_dump() for transcript in result.transcripts],
            "reply": reply.text,
            "tools": reply.tools,
        }

    return app

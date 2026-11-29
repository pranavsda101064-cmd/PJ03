"""FastAPI surface for the brain node."""

from __future__ import annotations

import base64
import secrets
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    text: str = Field(min_length=1)
    speak: bool = True


class ListenRequest(BaseModel):
    seconds: float = Field(default=5.0, gt=0, le=60)


class DeepRequest(BaseModel):
    question: str = Field(min_length=1)


def _to_wav_16k(source: Path, target: Path) -> bool:
    """Convert source audio to 16 kHz mono WAV with ffmpeg, returning success."""
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(target),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            timeout=120,
            check=False,
        )
    except FileNotFoundError:
        return False
    except Exception:
        return False
    return completed.returncode == 0 and target.is_file() and target.stat().st_size > 0


def create_app(
    agent: Any,
    manager: Any | None = None,
    perception: Any | None = None,
    memory: Any | None = None,
    hearing: Any | None = None,
    token: str = "change-me",
    actions: Any | None = None,
    speaker: Any | None = None,
    vision: Any | None = None,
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

    @app.post("/deep")
    def deep(body: DeepRequest, _: None = Depends(require_token)) -> dict[str, Any]:
        if vision is None or not hasattr(vision, "ask_deep"):
            raise HTTPException(status_code=503, detail="deep vision unavailable")
        try:
            answer = vision.ask_deep(body.question)
            backend = "ollama-deep"
        except Exception as exc:
            try:
                answer = vision.ask(body.question)
                backend = "ollama-3b-fallback"
            except Exception:
                raise HTTPException(status_code=503, detail=f"deep vision failed: {exc}") from exc
        return {
            "text": answer.text,
            "model": answer.model,
            "elapsed_s": round(answer.elapsed_s, 2),
            "cached": answer.cached,
            "backend": backend,
        }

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

    @app.get("/ui/pending")
    def ui_pending(_: None = Depends(require_token)) -> dict[str, Any]:
        if actions is None:
            return {"actions": []}
        drained = actions.drain()
        return {"actions": [action.model_dump() for action in drained]}

    @app.post("/voice")
    async def voice(
        file: UploadFile = File(...),
        speak: bool = Form(default=True),
        _: None = Depends(require_token),
    ) -> dict[str, Any]:
        if hearing is None:
            raise HTTPException(status_code=503, detail="hearing unavailable")
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="empty audio upload")
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        with tempfile.TemporaryDirectory(prefix="pj03-voice-") as workdir:
            directory = Path(workdir)
            source = directory / f"upload{suffix}"
            source.write_bytes(contents)
            converted = directory / "audio16k.wav"
            audio_path = converted if _to_wav_16k(source, converted) else source
            try:
                result = hearing.process_file(str(audio_path))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"could not process audio: {exc}") from exc
        text = " ".join(transcript.text for transcript in result.transcripts).strip()
        if not text:
            return {
                "transcript": "",
                "reply": None,
                "tools": [],
                "audio_base64": None,
                "audio_mime": "audio/wav",
            }
        reply = agent.handle(text, speak=False)
        audio_base64: str | None = None
        if speak and speaker is not None and hasattr(speaker, "synthesize_wav"):
            try:
                audio_bytes = speaker.synthesize_wav(reply.text)
            except Exception:
                audio_bytes = b""
            if audio_bytes:
                audio_base64 = base64.b64encode(audio_bytes).decode("ascii")
        return {
            "transcript": text,
            "reply": reply.text,
            "tools": reply.tools,
            "audio_base64": audio_base64,
            "audio_mime": "audio/wav",
        }

    return app

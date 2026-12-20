"""Laptop voice node: microphone, Whisper, Kokoro, and a remote brain client."""

from __future__ import annotations

import argparse
import base64
import secrets
import tempfile
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from brain.api import _to_wav_16k
from brain.hear import Hearing
from brain.speak import Speaker
from common.config import load_brain, load_network
from common.logging_setup import configure_logging


class SpeakRequest(BaseModel):
    """Text to render or speak on the voice node."""

    text: str = Field(min_length=1)
    speak: bool = True


def create_voice_app(
    hearing: Any,
    speaker: Any,
    brain_url: str,
    token: str,
    client: httpx.Client | None = None,
) -> FastAPI:
    """Build a voice API that forwards reasoning to the remote brain."""
    app = FastAPI(title="PJ03 Voice", version="0.1.0")
    http = client if client is not None else httpx.Client(timeout=300.0)
    headers = {"Authorization": f"Bearer {token}"}

    def require_token(authorization: str | None = Header(default=None)) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        supplied = authorization.split(" ", 1)[1].strip()
        if not secrets.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="invalid token")

    def ask_brain(text: str) -> dict[str, Any]:
        response = http.post(
            brain_url.rstrip("/") + "/chat",
            headers=headers,
            json={"text": text, "speak": False},
        )
        response.raise_for_status()
        return response.json()

    def wav_base64(text: str, enabled: bool) -> str | None:
        if not enabled or speaker is None or not hasattr(speaker, "synthesize_wav"):
            return None
        try:
            audio = speaker.synthesize_wav(text)
        except Exception:
            return None
        return base64.b64encode(audio).decode("ascii") if audio else None

    @app.get("/health")
    def health(_: None = Depends(require_token)) -> dict[str, Any]:
        brain = False
        try:
            brain = http.get(brain_url.rstrip("/") + "/health", headers=headers, timeout=1.0).status_code == 200
        except Exception:
            brain = False
        return {
            "status": "ok" if brain else "degraded",
            "voice": True,
            "brain": brain,
        }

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
        try:
            reply = ask_brain(text)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"brain unavailable: {exc}") from exc
        reply_text = str(reply.get("reply", ""))
        return {
            "transcript": text,
            "reply": reply_text,
            "tools": reply.get("tools", []),
            "audio_base64": wav_base64(reply_text, speak),
            "audio_mime": "audio/wav",
        }

    @app.post("/speak")
    def speak(body: SpeakRequest, _: None = Depends(require_token)) -> dict[str, Any]:
        if speaker is None:
            raise HTTPException(status_code=503, detail="speaker unavailable")
        if body.speak:
            speaker.speak(body.text)
            return {"spoken": True, "audio_base64": None}
        return {"spoken": False, "audio_base64": wav_base64(body.text, True)}

    return app


def main(argv: list[str] | None = None) -> int:
    """Start the laptop voice node."""
    parser = argparse.ArgumentParser(description="PJ03 voice node")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    configure_logging()
    brain = load_brain()
    network = load_network()
    hearing = Hearing(brain.stt, brain.audio)
    speaker = Speaker(brain.tts, hearing=hearing)
    app = create_voice_app(
        hearing,
        speaker,
        brain_url=network.brain_url or f"http://127.0.0.1:{network.brain.port}",
        token=network.auth_token,
    )
    try:
        uvicorn.run(
            app,
            host=args.host or network.voice.host,
            port=args.port or network.voice.port,
            log_level=args.log_level,
        )
    finally:
        speaker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

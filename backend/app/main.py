from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

import anyio
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.app.models_config import load_models_config
from backend.app.personas_config import load_personas_config
from backend.app.openrouter_models import fetch_openrouter_models, recommend_free_models
from backend.app.poker_session import NewSessionRequest, PokerSession, create_session
from backend.app.settings import settings


app = FastAPI(title="AI Poker Backend", version="0.1.0")

_SESSION: PokerSession | None = None
_WS: set[WebSocket] = set()
_STEP_LOCK = asyncio.Lock()
_PIPER_TTS = None
_PIPER_ERR: str | None = None


def _get_piper_tts():
    """
    Lazy-load Piper to avoid blocking app startup / reload.
    """
    global _PIPER_TTS, _PIPER_ERR
    if _PIPER_TTS is not None:
        return _PIPER_TTS
    if _PIPER_ERR is not None:
        raise RuntimeError(_PIPER_ERR)
    try:
        from backend.app.tts_piper import PiperTTS  # local import on purpose

        _PIPER_TTS = PiperTTS(models_dir=Path(__file__).resolve().parents[1] / "tts" / "models" / "ru_RU")
        return _PIPER_TTS
    except Exception as e:
        _PIPER_ERR = f"Piper TTS is not available: {type(e).__name__}: {e}"
        raise RuntimeError(_PIPER_ERR) from e

_STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/")
def index():
    if not _STATIC_DIR.exists():
        raise HTTPException(status_code=404, detail="Static UI not found.")
    return FileResponse(_STATIC_DIR / "index.html")

@app.get("/health")
def health() -> dict[str, object]:
    k = settings.openrouter_api_key_clean
    return {
        "ok": True,
        "profile": settings.model_profile,
        "openrouter_configured": bool(k),
        "openrouter_base_url": settings.openrouter_base_url,
        # Safe diagnostics (do not reveal full secret)
        "openrouter_key_len": len(k),
        "openrouter_key_prefix": (k[:8] + "…") if k else "",
    }


@app.get("/models")
def models(profile: Literal["test", "prod"] | None = None) -> dict[str, object]:
    prof = profile or settings.model_profile
    loaded = load_models_config(settings.models_config_file, prof)
    return {
        "profile": loaded.profile,
        "models": [{"model_id": m.model_id, "display_name": m.display_name} for m in loaded.models],
    }


@app.get("/personas")
def personas() -> dict[str, object]:
    loaded = load_personas_config(settings.personas_config_file)
    return {
        "styles": [{"id": p.id, "display_name": p.display_name} for p in loaded.styles],
        "characters": [{"id": p.id, "display_name": p.display_name} for p in loaded.characters],
    }


@app.get("/openrouter/free_models")
def openrouter_free_models(limit: int = 12) -> dict[str, object]:
    """
    Convenience endpoint for UI: list recommended free model ids from OpenRouter catalog.
    This helps avoid stale hardcoded :free IDs.
    """
    limit = max(1, min(int(limit), 50))
    try:
        models = fetch_openrouter_models(base_url=settings.openrouter_base_url)
        rec = recommend_free_models(models, count=limit)
        return {
            "ok": True,
            "base_url": settings.openrouter_base_url,
            "models": [{"model_id": m.model_id, "display_name": m.name} for m in rec],
        }
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to fetch OpenRouter models: {e}") from e


@app.post("/session/new")
async def session_new(req: NewSessionRequest) -> dict[str, object]:
    global _SESSION
    try:
        _SESSION = create_session(req)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    await _broadcast({"type": "session_new", "state": _SESSION.state()})
    return _SESSION.state()


@app.get("/session/state")
def session_state() -> dict[str, object]:
    if _SESSION is None:
        raise HTTPException(status_code=404, detail="No active session. Create one via POST /session/new")
    return _SESSION.state()


@app.post("/session/step")
async def session_step(mode: Literal["action", "street"] = "action") -> dict[str, object]:
    if _SESSION is None:
        raise HTTPException(status_code=404, detail="No active session.")

    async with _STEP_LOCK:
        # Run step in a worker thread: LLM calls are blocking I/O.
        # While the thread runs, it can push "think" events via WebSocket.
        def notify_from_thread(message: dict[str, object]) -> None:
            anyio.from_thread.run(_broadcast, message)

        _SESSION.notify_ws = notify_from_thread
        try:
            if mode == "action":
                events = await anyio.to_thread.run_sync(_SESSION.step_action)
            else:
                events = await anyio.to_thread.run_sync(_SESSION.step_street)
        finally:
            _SESSION.notify_ws = None
    payload = {"type": "step", "mode": mode, "events": events, "state": _SESSION.state()}
    await _broadcast(payload)
    return payload


@app.post("/session/reset")
async def session_reset() -> dict[str, object]:
    """
    Hard reset: drop the active session (if any) and notify all clients.
    Useful for UI "Full restart" without restarting the server process.
    """
    global _SESSION
    async with _STEP_LOCK:
        _SESSION = None
    await _broadcast({"type": "snapshot", "state": None})
    return {"ok": True, "state": None}


@app.get("/tts/voices")
def tts_voices() -> dict[str, object]:
    tts = _get_piper_tts()
    voices = tts.list_voices()
    return {
        "ok": True,
        "provider": "piper",
        "voices": [{"voice_id": v.voice_id, "display_name": v.display_name} for v in voices],
    }


class TTSSpeakRequest(BaseModel):
    voice_id: str
    text: str


@app.post("/tts/speak")
def tts_speak(req: TTSSpeakRequest) -> Response:
    try:
        tts = _get_piper_tts()
        wav = tts.synthesize_wav_bytes(voice_id=req.voice_id, text=req.text)
    except Exception as e:
        # If Piper isn't available, return a 503; otherwise, treat as bad input.
        msg = str(e)
        if "Piper TTS is not available" in msg:
            raise HTTPException(status_code=503, detail=msg) from e
        raise HTTPException(status_code=400, detail=msg) from e
    return Response(content=wav, media_type="audio/wav")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _WS.add(ws)
    try:
        # Send initial snapshot
        if _SESSION is not None:
            await ws.send_json({"type": "snapshot", "state": _SESSION.state()})
        else:
            await ws.send_json({"type": "snapshot", "state": None})
        while True:
            # Client messages are optional; we just keep the socket alive.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _WS.discard(ws)


async def _broadcast(message: dict[str, object]) -> None:
    dead: list[WebSocket] = []
    for ws in list(_WS):
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        _WS.discard(ws)


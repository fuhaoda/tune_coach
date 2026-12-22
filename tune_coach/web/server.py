from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import asynccontextmanager
import io
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import ValidationError
from starlette.types import ASGIApp, Receive, Scope, Send

from tune_coach import __version__
from tune_coach.voice_shift import pitch_shift_formant, warm_up
from tune_coach.jianpu import TuningSystem
from tune_coach.realtime import compute_degree_shift_ratio
from tune_coach.web.schemas import (
    CalibrateCancelMessage,
    CalibrateStartMessage,
    InitMessage,
    SetConfigMessage,
    TransportPingMessage,
)
from tune_coach.web.session import SessionManager

ROOT_DIR = Path(__file__).resolve().parents[2]
WEB_DIST_DIR = Path(os.environ.get("TUNE_COACH_WEB_DIST", ROOT_DIR / "webapp" / "dist"))

MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_AUDIO_BYTES + 64 * 1024
MAX_SECONDS = 10


class UploadLimits:
    """Bound both chunked and fixed length uploads before multipart parsing."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.slots = threading.BoundedSemaphore(2)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        if not self.slots.acquire(blocking=False):
            await Response("Server busy", status_code=503)(scope, receive, send)
            return
        try:
            body = bytearray()
            while True:
                try:
                    message = await asyncio.wait_for(receive(), timeout=15)
                except asyncio.TimeoutError:
                    await Response("Upload timed out", status_code=408)(scope, receive, send)
                    return
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                    await Response("Upload too large", status_code=413)(scope, receive, send)
                    return
                body.extend(chunk)
                if not message.get("more_body", False):
                    break

            async def replay():
                nonlocal body
                if body is None:
                    return await receive()
                payload, body = bytes(body), None
                return {"type": "http.request", "body": payload}

            await self.app(scope, replay, send)
        finally:
            self.slots.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(asyncio.to_thread(warm_up))
    try:
        yield
    finally:
        await task


app = FastAPI(title="Tune Coach Web", version=__version__, lifespan=lifespan)
app.add_middleware(UploadLimits)
sessions = SessionManager()


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "version": __version__,
        "activeSessions": sessions.active_count,
        "frontendBuilt": WEB_DIST_DIR.exists(),
    }


@app.post("/api/voice/shift")
def shift_voice(
    audio: UploadFile = File(...),
    steps: int = Form(0, ge=-5, le=5),
    do_hz: float = Form(130.8),
    tuning: TuningSystem = Form(TuningSystem.JUST_INTONATION),
    key_semitone: int = Form(0, ge=0, le=11),
) -> Response:
    # A synchronous FastAPI route runs decoding, DSP and encoding off the
    # WebSocket event loop. Admission is bounded by UploadLimits above.
    if not 50 <= do_hz <= 800:
        raise HTTPException(status_code=422, detail="Base C must be 50–800 Hz")
    payload = audio.file.read(MAX_AUDIO_BYTES + 1)
    if len(payload) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large")
    if not payload:
        raise HTTPException(status_code=400, detail="Audio file is empty")
    try:
        waveform, sample_rate = _decode_audio(payload)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsupported audio") from exc
    ratio = compute_degree_shift_ratio(
        waveform,
        sample_rate,
        steps,
        do_hz=do_hz,
        tuning=tuning,
        key_semitone=key_semitone,
    )
    if not 0.5 <= ratio <= 2.0:
        raise HTTPException(status_code=422, detail="Shift exceeds one octave")
    shifted = pitch_shift_formant(waveform, sample_rate, ratio)
    return Response(content=_encode_wav(shifted, sample_rate), media_type="audio/wav")


@app.websocket("/ws/realtime")
async def realtime_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    session = sessions.create()
    await websocket.send_json({"type": "status", "message": "Connected."})

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            text = message.get("text")
            binary = message.get("bytes")

            if text is not None:
                for event in _handle_text_message(session, text):
                    await websocket.send_json(event)
            elif binary is not None:
                for event in session.process_audio_bytes(binary):
                    await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        sessions.remove(session.session_id)


@app.get("/", include_in_schema=False)
async def serve_root() -> Response:
    if not WEB_DIST_DIR.is_dir():
        return HTMLResponse("<h3>Tune Coach Web</h3><p>Run ./start_web.sh to build the frontend.</p>")
    return _static_file("index.html")


def _static_file(name: str) -> FileResponse:
    root = WEB_DIST_DIR.resolve()
    try:
        target = (root / name).resolve()
        if not Path(name).is_absolute() and target.is_relative_to(root) and target.is_file():
            return FileResponse(target)
    except (OSError, RuntimeError, ValueError):
        pass
    raise HTTPException(status_code=404, detail="Not found")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str) -> Response:
    if full_path.startswith(("api/", "ws/")):
        raise HTTPException(status_code=404, detail="Not found")
    return _static_file(full_path)


def _handle_text_message(session, text: str) -> list[dict[str, object]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [{"type": "error", "code": "invalid_json", "message": "Invalid JSON payload"}]

    if not isinstance(payload, dict):
        return [{"type": "error", "code": "invalid_payload", "message": "Expected JSON object"}]

    msg_type = payload.get("type")
    try:
        if msg_type == "init":
            msg = InitMessage.model_validate(payload)
            session.init(
                sample_rate=msg.sample_rate,
                tuning=msg.tuning,
                key_semitone=msg.key_semitone,
                do_hz=msg.do_hz,
            )
            return [{"type": "status", "message": "Session initialized."}]

        if msg_type == "set_config":
            msg = SetConfigMessage.model_validate(payload)
            session.set_config(tuning=msg.tuning, key_semitone=msg.key_semitone, do_hz=msg.do_hz)
            return [{"type": "status", "message": "Config updated."}]

        if msg_type == "calibrate_start":
            msg = CalibrateStartMessage.model_validate(payload)
            session.start_calibration(seconds=msg.seconds)
            return [{"type": "status", "message": "Calibration started."}]

        if msg_type == "calibrate_cancel":
            CalibrateCancelMessage.model_validate(payload)
            session.cancel_calibration()
            return [{"type": "status", "message": "Calibration canceled."}]

        if msg_type == "transport_ping":
            msg = TransportPingMessage.model_validate(payload)
            return [
                {
                    "type": "transport_pong",
                    "clientTs": msg.client_ts,
                    "serverTs": time.time(),
                }
            ]

    except ValidationError as exc:
        return [{"type": "error", "code": "invalid_message", "message": str(exc)}]

    return [{"type": "error", "code": "unknown_message", "message": f"Unknown type: {msg_type}"}]


def _decode_audio(payload: bytes) -> tuple[np.ndarray, int]:
    try:
        source = sf.SoundFile(io.BytesIO(payload))
    except sf.LibsndfileError:
        if not shutil.which("ffmpeg"):
            raise
        # Decode a bounded prefix from stdin only. No filenames or external
        # protocols from an upload are needed for microphone recordings.
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-format_whitelist",
            "aac,mp3,mov,matroska,webm,ogg,flac,wav",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-t",
            str(MAX_SECONDS + 0.1),
            "-f",
            "f32le",
            "pipe:1",
        ]
        result = subprocess.run(
            cmd,
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=12,
        )
        audio = np.frombuffer(result.stdout, dtype="<f4")
        sample_rate = 48000
    else:
        with source:
            sample_rate = int(source.samplerate)
            if not 8000 <= sample_rate <= 192000 or not 1 <= source.channels <= 2:
                raise HTTPException(status_code=422, detail="Unsupported channel count or sample rate")
            data = source.read(MAX_SECONDS * sample_rate + 1, dtype="float32", always_2d=True)
            audio = data.mean(axis=1)
    if audio.size > MAX_SECONDS * sample_rate:
        raise HTTPException(status_code=413, detail="Recording exceeds ten seconds")
    if not audio.size or not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) > 16:
        raise ValueError("Invalid audio samples")
    return audio, sample_rate


def _encode_wav(waveform: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    data = np.asarray(waveform, dtype=np.float32)
    sf.write(buf, data, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tune Coach locally")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the local site in a browser")
    args = parser.parse_args()
    if args.open:
        import webbrowser
        import urllib.request

        def open_when_ready():
            url = f"http://127.0.0.1:{args.port}"
            for _ in range(50):
                try:
                    with urllib.request.urlopen(url + "/api/health", timeout=0.5):
                        webbrowser.open(url)
                    return
                except OSError:
                    time.sleep(0.2)

        threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run(
        app,
        host=args.host,
        ws_max_size=65536,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()

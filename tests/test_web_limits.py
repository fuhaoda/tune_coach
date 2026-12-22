from __future__ import annotations

import io
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from tune_coach.web import server


def wav(seconds=0.25):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(round(48000 * seconds)), 48000, format="WAV")
    return {"audio": ("clip.wav", buf.getvalue(), "audio/wav")}


def test_only_existing_files_inside_web_root(tmp_path, monkeypatch):
    root = tmp_path / "dist"
    root.mkdir()
    (root / "index.html").write_text("home")
    (root / "assets").mkdir()
    (root / "assets/app.js").write_text("app")
    other = tmp_path / "other"
    other.write_text("private")
    (root / "external").symlink_to(other)
    monkeypatch.setattr(server, "WEB_DIST_DIR", root)
    client = TestClient(server.app)
    assert client.get("/").text == "home"
    assert client.get("/assets/app.js").text == "app"
    for path in ["/assets/missing.js", "/external", "/api/missing"]:
        assert client.get(path).status_code == 404
    for path in ["../other", str(other), str(root / "index.html")]:
        with pytest.raises(server.HTTPException) as exc:
            server._static_file(path)
        assert exc.value.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        {"key_semitone": -1},
        {"steps": 6},
        {"do_hz": "inf"},
        {"do_hz": "nan"},
        {"do_hz": 0},
        {"do_hz": 801},
        {"tuning": "other"},
    ],
)
def test_validate_parameters_before_decoding(monkeypatch, params):
    monkeypatch.setattr(server, "_decode_audio", lambda *_: pytest.fail("unexpected decode"))
    response = TestClient(server.app).post("/api/voice/shift", data=params, files=wav())
    assert response.status_code == 422


def test_size_duration_and_ratio_limits(monkeypatch):
    client = TestClient(server.app)
    path = "/api/voice/shift"
    assert client.post(path, files=wav(10.1)).status_code == 413
    monkeypatch.setattr(server, "compute_degree_shift_ratio", lambda *a, **k: 3)
    assert client.post(path, files=wav()).status_code == 422
    monkeypatch.setattr(server, "MAX_REQUEST_BYTES", 128)
    assert client.post(path, content=iter([b"1" * 80, b"2" * 80])).status_code == 413


def test_background_shift_does_not_block_websocket(monkeypatch):
    entered = threading.Event()
    allow = threading.Event()

    def slow_shift(audio, *args):
        entered.set()
        assert allow.wait(3)
        return audio

    monkeypatch.setattr(server, "pitch_shift_formant", slow_shift)
    monkeypatch.setattr(server, "warm_up", lambda: None)
    with TestClient(server.app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        with client.websocket_connect("/ws/realtime") as ws:
            assert ws.receive_json()["type"] == "status"
            job = pool.submit(client.post, "/api/voice/shift", files=wav())
            try:
                assert entered.wait(2)
                ws.send_json({"type": "transport_ping", "clientTs": 1})
                assert ws.receive_json()["type"] == "transport_pong"
            finally:
                allow.set()
            assert job.result(timeout=2).status_code == 200

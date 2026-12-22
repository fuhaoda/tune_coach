import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import sounddevice as sd
from PySide6 import QtCore, QtWidgets

from tune_coach import app
from tune_coach.audio import AudioInput


class Stream:
    def __init__(self, **settings):
        self.callback = settings["callback"]
        self.active = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.stop()


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setattr(sd, "query_devices", lambda **kw: {"index": 1, "default_samplerate": 48000})
    monkeypatch.setattr(sd, "check_input_settings", lambda **kw: None)
    monkeypatch.setattr(sd, "InputStream", Stream)
    monkeypatch.setattr(sd, "OutputStream", Stream)
    monkeypatch.setattr(app, "warm_up", lambda: None)
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = app.MainWindow()
    yield win
    win.close()
    application.processEvents()


def finish_open(win):
    win._input_job.result(timeout=3)
    win._finish_open()


def feed(win, count, hz=130.8, batch=4):
    phase = np.arange(count * 1024) * (2 * np.pi * hz / 48000)
    x = (0.2 * (np.sin(phase) + 0.5 * np.sin(2 * phase))).astype("float32")
    for i, block in enumerate(x.reshape(-1, 1024)):
        win._audio._stream.callback(block[:, None], 1024, None, None)
        if (i + 1) % batch == 0:
            win._on_tick()
    if count % batch:
        win._on_tick()


def test_activation_and_key_change_never_probe_devices(window, monkeypatch):
    calls = []
    monkeypatch.setattr(AudioInput, "refresh_default_input", lambda *a, **k: calls.append(1))
    for widget in (window, window.key_combo, window.tuning_combo):
        QtCore.QCoreApplication.sendEvent(widget, QtCore.QEvent(QtCore.QEvent.Type.WindowActivate))
    window.key_combo.setCurrentIndex(2)
    assert window._quantizer.root_hz == pytest.approx(146.82, abs=0.01)
    assert not calls


def test_input_is_consumed_once_and_recovers_after_stall(window):
    window._on_start()
    finish_open(window)
    window._on_record_start()
    feed(window, 24)
    assert len(window._times) == 24 and window._ys[-1] == 7
    window._on_tick()
    assert len(window._times) == 24
    window._on_record_stop()
    window._on_save_current()
    best = window._best_clip
    assert best.duration == pytest.approx(24 * 1024 / 48000)
    assert best.times[-1] == pytest.approx(best.duration)
    old = window._audio._stream
    window._audio._last_callback = 0
    window._next_check = 0
    window._on_tick()
    finish_open(window)
    assert not old.active
    assert window._audio._stream is not old
    assert window._best_clip is best
    feed(window, 1)
    assert np.isnan(window._ys[-1])


def test_async_calibration_and_failure_preserve_previous_base(window):
    window.key_combo.setCurrentIndex(2)
    window._on_calibrate()
    finish_open(window)
    feed(window, 188, 130.8 * 2 ** (2 / 12))
    assert window._quantizer.do_hz == pytest.approx(130.8, abs=0.02)
    assert window._quantizer.key_semitone == 2
    previous = window._quantizer
    window._on_calibrate()
    finish_open(window)
    feed(window, 188, 0)
    assert window._quantizer == previous and window.btn_start.isEnabled()
    assert "failed" in window.status.text()


def test_stop_ignores_late_background_playback(window, monkeypatch):
    window._on_start()
    finish_open(window)
    window._on_record_start()
    feed(window, 8)
    window._on_record_stop()
    ready = threading.Event()
    release = threading.Event()

    def render(*args):
        ready.set()
        release.wait(2)
        return args[0]

    monkeypatch.setattr(app, "render_clip", render)
    window.spin_shift.setValue(1)
    window._on_play()
    job = window._render_job
    assert ready.wait(2)
    window._on_stop()
    release.set()
    job.result(timeout=3)
    assert window._render_job is None and not window._synth.has_clip
    assert not window._clip_timer.isActive()


def test_click_and_clip_share_one_stream(window):
    output = window._synth
    output.play(np.full(2048, 0.25, "float32"), 48000)
    output.metronome.start()
    data = np.empty((512, 1), "float32")
    output._callback(data, len(data), None, None)
    assert np.ptp(data) > 0.1 and output.has_clip
    output.metronome.stop()
    output._callback(data, len(data), None, None)
    assert np.allclose(data, 0.25)
    old = output._stream
    old.active = False
    output.start()
    assert output._stream is not old and output._stream.active

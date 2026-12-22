import math

import numpy as np
import pytest

from tune_coach.jianpu import JianpuQuantizer, TuningSystem
from tune_coach.realtime import RealtimeEngine
from tune_coach.web.session import RealtimeSession


def tone(hz, sr, n):
    phase = np.arange(n) * (2 * np.pi * hz / sr)
    return (0.2 * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase))).astype("float32")


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
@pytest.mark.parametrize("freq", [65.4, 73.575, 130.8, 220.0, 261.6])
def test_native_rate_accuracy_and_latency(sr, freq):
    session = RealtimeSession("test")
    session.init(sample_rate=sr, tuning="Just Intonation", key_semitone=0, do_hz=130.8)
    audio = tone(freq, sr, sr * 2)
    events = []
    for i in range(0, audio.size, 128):
        events.extend(session.process_audio_bytes(audio[i : i + 128].tobytes()))
    voiced = [e for e in events if e.get("hz")]
    assert voiced[0]["t"] < 0.11
    assert abs(1200 * math.log2(np.median([e["hz"] for e in voiced]) / freq)) < 1.0
    assert session._samples + session._processing_buffer.size == audio.size
    assert session._clock == session._samples / sr
    assert session.engine.sample_rate == sr


@pytest.mark.parametrize("key", [0, 2, 5, 7])
def test_calibration_preserves_key_and_c_base(key):
    engine = RealtimeEngine(sample_rate=48000, key_semitone=key, do_hz=150)
    engine.start_calibration(0, 1)
    x = tone(130.8 * 2 ** (key / 12), 48000, 1024 * 55)
    events = [
        e
        for i, frame in enumerate(x.reshape(-1, 1024), 1)
        for e in engine.process_frame(frame, i * 1024 / 48000)
    ]
    (done,) = [e for e in events if e["type"] == "calibration_done"]
    assert done["doHz"] == pytest.approx(130.8, abs=0.02)
    assert engine.quantizer.key_semitone == key
    assert events[-1]["y"] == 7


def test_restart_clears_partial_block_and_live_state():
    session = RealtimeSession("test")
    session.process_audio_bytes(tone(130.8, 44100, 5000).tobytes())
    session.start_calibration()
    session.init(sample_rate=48000, tuning="Just Intonation", key_semitone=7, do_hz=130.8)
    events = session.process_audio_bytes(np.zeros(1024, "float32").tobytes())
    assert events[0]["y"] is None and events[0]["t"] == 1024 / 48000
    assert not session._processing_buffer.size
    assert session.process_audio_bytes(b"bad")[0]["type"] == "error"


def test_matching_degree_uses_selected_tuning_and_display_range():
    just = JianpuQuantizer(130.8)
    equal = JianpuQuantizer(130.8, tuning=TuningSystem.EQUAL_TEMPERAMENT)
    assert just.nearest_degree(169) == (4, 0)
    assert just.quantize_to_y(169) == 10
    assert equal.nearest_degree(169) == (3, 0)
    assert just.quantize_to_y(550) is None
    assert just.quantize_to_y(40) is None

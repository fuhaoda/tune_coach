"""Prepare an immutable playback result without touching the GUI or audio devices."""

from __future__ import annotations

import numpy as np

from tune_coach.jianpu import JianpuQuantizer
from tune_coach.realtime import compute_degree_shift_ratio
from tune_coach.voice_shift import pitch_shift_formant


def render_clip(audio: np.ndarray, sample_rate: int, steps: int, scale: JianpuQuantizer) -> np.ndarray:
    ratio = compute_degree_shift_ratio(
        audio,
        sample_rate,
        steps,
        do_hz=scale.do_hz,
        tuning=scale.tuning,
        key_semitone=scale.key_semitone,
    )
    shifted = pitch_shift_formant(audio, sample_rate, ratio)
    return apply_fade(_match_rms(shifted, audio, 6.0), 8.0, sample_rate)


def _match_rms(audio: np.ndarray, ref: np.ndarray, max_gain: float) -> np.ndarray:
    if audio.size == 0 or ref.size == 0:
        return audio
    rms_audio = _percentile_rms(audio, 90.0)
    rms_ref = _percentile_rms(ref, 90.0)
    if rms_audio < 1e-6 or rms_ref < 1e-6:
        return audio
    gain = rms_ref / rms_audio
    gain = float(max(0.3, min(max_gain, gain)))
    out = audio * gain
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out / peak * 0.99
    return out


def _percentile_rms(audio: np.ndarray, percentile: float) -> float:
    if audio.size == 0:
        return 0.0
    hop = 1024
    window = max(hop, 1024)
    x = audio.astype(np.float32, copy=False)
    rms_list: list[float] = []
    for i in range(0, len(x) - window + 1, hop):
        frame = x[i : i + window]
        rms = float(np.sqrt(np.mean(np.square(frame))))
        rms_list.append(rms)
    if not rms_list:
        return float(np.sqrt(np.mean(np.square(x))))
    return float(np.percentile(np.array(rms_list, dtype=np.float32), percentile))


def apply_fade(audio: np.ndarray, ms: float, sample_rate: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    n = int((ms / 1000.0) * sample_rate)
    n = max(1, min(n, audio.size // 2))
    out = audio.copy()
    fade_in = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, n, endpoint=False, dtype=np.float32)
    out[:n] *= fade_in
    out[-n:] *= fade_out
    return out

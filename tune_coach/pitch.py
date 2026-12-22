from __future__ import annotations

from functools import lru_cache
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PitchTrackerConfig:
    sample_rate: int = 44100
    window_size: int = 4096
    hop_size: int = 1024
    min_hz: float = 58.0
    max_hz: float = 1000.0
    silence_rms: float = 0.015  # ~-36 dBFS for float32 [-1,1]
    confidence_min: float = 0.35
    median_window: int = 3
    ema_alpha: float = 0.65


class PitchTracker:
    """
    Lightweight real-time pitch tracker (no aubio).

    Strategy:
    - Gate by RMS (noise threshold).
    - FFT-based autocorrelation on a Hann-windowed frame.
    - Peak picking within [sr/max_hz, sr/min_hz].
    - Confidence from normalized autocorr peak.
    - Median smoothing across last few frames.
    """

    def __init__(self, config: PitchTrackerConfig) -> None:
        self._cfg = config
        self._recent: list[float] = []
        self._ema: float | None = None
        self._buffer = np.zeros(self._cfg.window_size, dtype=np.float32)
        self._buf_fill = 0

    @classmethod
    def for_rate(cls, sample_rate: int) -> PitchTracker:
        # Four ~21 ms hops, including at high-rate browser audio settings.
        hop = max(128, round(1024 * sample_rate / 48000)) if sample_rate not in (44100, 48000) else 1024
        return cls(PitchTrackerConfig(sample_rate=sample_rate, hop_size=hop, window_size=4 * hop))

    @property
    def hop_size(self) -> int:
        return self._cfg.hop_size

    def reset(self) -> None:
        self._recent.clear()
        self._buf_fill = 0
        self._ema = None

    @property
    def silence_rms(self) -> float:
        return float(self._cfg.silence_rms)

    def process(self, mono_block: np.ndarray) -> float | None:
        if mono_block.size == 0:
            return None

        mono = mono_block.astype(np.float32, copy=False)
        rms = float(np.sqrt(np.mean(np.square(mono))))
        if rms < self._cfg.silence_rms:
            self.reset()
            return None

        # Push samples into a fixed-size window for FFT autocorrelation.
        self._push(mono)
        if self._buf_fill < self._cfg.window_size:
            return None

        # Estimate pitch + confidence from autocorrelation peak.
        pitch_hz, conf = _autocorr_pitch(
            self._buffer, self._cfg.sample_rate, self._cfg.min_hz, self._cfg.max_hz
        )
        if pitch_hz is None or conf < self._cfg.confidence_min:
            self._recent.clear()
            self._ema = None
            return None

        self._recent.append(pitch_hz)
        if len(self._recent) > self._cfg.median_window:
            self._recent.pop(0)
        # Median reduces spiky errors; EMA adds extra smoothing.
        median = float(np.median(np.array(self._recent, dtype=np.float32)))
        if self._ema is None or abs(median - self._ema) > self._ema * 0.04:
            self._ema = median
        else:
            alpha = float(self._cfg.ema_alpha)
            self._ema = alpha * median + (1.0 - alpha) * self._ema
        return float(self._ema)

    def _push(self, x: np.ndarray) -> None:
        # Keep only the last window_size samples by shifting a hop at a time.
        n = int(x.size)
        if n >= self._cfg.window_size:
            self._buffer[:] = x[-self._cfg.window_size :].astype(np.float32, copy=False)
            self._buf_fill = self._cfg.window_size
            return

        # Accept an arbitrary hardware period without discarding samples at
        # the window boundary. Window fill and hop size need not divide evenly.
        self._buffer[:-n] = self._buffer[n:]
        self._buffer[-n:] = x
        self._buf_fill = min(self._buf_fill + n, self._cfg.window_size)


@lru_cache(maxsize=12)
def _window_terms(n: int) -> tuple[np.ndarray, np.ndarray]:
    window = np.hanning(n).astype(np.float32)
    spec = np.fft.rfft(window, n=2 * n)
    corr = np.fft.irfft(spec * spec.conj(), n=2 * n)[:n]
    return window, corr[0] / np.maximum(corr, 1e-6)


def _autocorr_pitch(
    frame: np.ndarray, sample_rate: int, min_hz: float, max_hz: float
) -> tuple[float | None, float]:
    n = frame.size
    window, correction = _window_terms(n)
    x = (frame - np.mean(frame)) * window
    # Linear autocorrelation with Hann bias removed, especially important for C3.
    spec = np.fft.rfft(x, n=2 * n)
    r = np.fft.irfft(spec * spec.conj(), n=2 * n)[:n]
    if r[0] <= 1e-6:
        return None, 0.0
    lo = max(2, int(sample_rate / max_hz))
    hi = min(n // 2, int(np.ceil(sample_rate / min_hz)))
    if hi <= lo:
        return None, 0.0
    r = r[: hi + 2] * correction[: hi + 2] / r[0]
    peaks = np.flatnonzero((r[lo : hi + 1] > r[lo - 1 : hi]) & (r[lo : hi + 1] >= r[lo + 1 : hi + 2])) + lo
    if not peaks.size:
        return None, 0.0
    # Multiple periods have similar peaks. Prefer the shortest convincing period.
    best = np.max(r[peaks])
    if best <= 0:
        return None, 0.0
    i = int(peaks[r[peaks] >= 0.94 * best][0])
    a, b, c = map(float, r[i - 1 : i + 2])
    curvature = a - 2.0 * b + c
    delta = 0.5 * (a - c) / curvature if abs(curvature) > 1e-10 else 0.0
    hz = sample_rate / (i + delta)
    if not min_hz <= hz <= max_hz:
        return None, 0.0
    return float(hz), min(1.0, b)

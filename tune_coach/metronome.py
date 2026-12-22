"""An output-sample clock keeps the click aligned with local playback."""

from __future__ import annotations

import numpy as np


class Metronome:
    def __init__(self, sample_rate: int = 44100) -> None:
        self._sample_rate = sample_rate
        self._bpm = 96
        self._enabled = False
        self._next = 0.0
        self._tail = 0
        t = np.arange(round(sample_rate * 0.03)) / sample_rate
        self._click = (0.2 * np.sign(np.sin(2 * np.pi * 1600 * t)) * np.exp(-80 * t)).astype(np.float32)

    def set_bpm(self, bpm: int) -> None:
        self._bpm = max(50, min(160, bpm))

    def start(self) -> None:
        self._next = 0.0
        self._tail = 0
        self._enabled = True

    def stop(self) -> None:
        self._enabled = False

    def mix(self, out: np.ndarray) -> None:
        if not self._enabled:
            return
        if self._tail:
            n = min(self._tail, len(out))
            offset = len(self._click) - self._tail
            out[:n] += self._click[offset : offset + n]
            self._tail -= n
        while self._next < len(out):
            start = int(self._next)
            n = min(len(out) - start, len(self._click))
            out[start : start + n] += self._click[:n]
            self._tail = len(self._click) - n
            self._next += 60 * self._sample_rate / self._bpm
        self._next -= len(out)

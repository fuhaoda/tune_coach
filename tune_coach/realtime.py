from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tune_coach.calibration import _pick_do_hz
from tune_coach.jianpu import JianpuQuantizer, TuningSystem
from tune_coach.pitch import PitchTracker


@dataclass(frozen=True)
class EngineUiConfig:
    switch_confirm: int = 2
    silence_timeout: float = 0.075
    calibration_window_min: float = 0.5
    calibration_window_max: float = 1.5
    calibration_target_window: float = 1.0


class CalibrationCollector:
    def __init__(self, ui: EngineUiConfig) -> None:
        self._ui = ui
        self.active = False
        self._start_t = 0.0
        self._seconds = 4.0
        self._records: list[tuple[float, float, float | None]] = []

    def start(self, now: float, seconds: float) -> None:
        self.active = True
        self._start_t = float(now)
        self._seconds = float(seconds)
        self._records.clear()

    def cancel(self) -> None:
        self.active = False
        self._records.clear()

    def push(
        self,
        now: float,
        rms: float,
        hz: float | None,
        *,
        silence_rms: float,
    ) -> tuple[bool, float | None]:
        if not self.active:
            return False, None
        self._records.append((float(now - self._start_t), float(rms), hz))
        if (now - self._start_t) < self._seconds:
            return False, None

        self.active = False
        do_hz = _pick_do_hz(
            self._records,
            rms_min=max(float(silence_rms) * 1.4, 0.02),
            window_min=self._ui.calibration_window_min,
            window_max=self._ui.calibration_window_max,
            target_window=self._ui.calibration_target_window,
        )
        if do_hz is None:
            return True, None
        if not (50.0 <= float(do_hz) <= 800.0):
            return True, None
        return True, float(do_hz)


@dataclass
class RealtimeState:
    t: float
    hz: float | None
    y: float | None
    cent_y: float | None
    voiced: bool
    rms: float

    def to_event(self) -> dict[str, object]:
        return {
            "type": "pitch_update",
            "t": float(self.t),
            "hz": float(self.hz) if self.hz is not None else None,
            "y": float(self.y) if self.y is not None else None,
            "centY": float(self.cent_y) if self.cent_y is not None else None,
            "voiced": bool(self.voiced),
            "rms": float(self.rms),
        }


class RealtimeEngine:
    def __init__(
        self,
        *,
        sample_rate: int = 44_100,
        do_hz: float = 130.8,
        tuning: TuningSystem = TuningSystem.JUST_INTONATION,
        key_semitone: int = 0,
        ui: EngineUiConfig | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.ui = ui or EngineUiConfig()
        self.pitch = PitchTracker.for_rate(self.sample_rate)
        self.quantizer = JianpuQuantizer(do_hz=do_hz, tuning=tuning, key_semitone=key_semitone)
        self._calibration = CalibrationCollector(self.ui)
        self.reset()

    def reset(self) -> None:
        self.pitch.reset()
        self._current_y: int | None = None
        self._candidate_y: int | None = None
        self._candidate_count = 0
        self._last_voiced = -float("inf")
        self.cancel_calibration()

    def set_config(
        self,
        *,
        do_hz: float | None = None,
        tuning: TuningSystem | None = None,
        key_semitone: int | None = None,
    ) -> None:
        old = self.quantizer
        new = JianpuQuantizer(
            do_hz=old.do_hz if do_hz is None else do_hz,
            tuning=old.tuning if tuning is None else tuning,
            key_semitone=old.key_semitone if key_semitone is None else key_semitone,
        )
        if old != new:
            self.quantizer = new
            self.reset()

    def start_calibration(self, now: float, seconds: float = 4.0) -> None:
        self.reset()
        self._calibration.start(now, seconds)

    def cancel_calibration(self) -> None:
        self._calibration.cancel()

    def process_frame(self, frame: np.ndarray, now: float) -> list[dict[str, object]]:
        if not frame.size:
            return []
        hz = self.pitch.process(frame)
        rms = float(np.sqrt(np.mean(np.square(frame))))
        events: list[dict[str, object]] = []
        done, root = self._calibration.push(now, rms, hz, silence_rms=self.pitch.silence_rms)
        if done:
            base = self.quantizer.calibrated_base(root) if root else None
            if base is None or not 50.0 <= base <= 800.0:
                events.append(
                    {
                        "type": "error",
                        "code": "calibration_failed",
                        "message": "Calibration failed. Previous base C kept.",
                    }
                )
            else:
                self.set_config(do_hz=base)
                events.append({"type": "calibration_done", "doHz": base, "rootHz": root})

        # Emit one timestamped observation per hop, including silence. Do not
        # pair a delayed note with a newer frequency or wait for a display timer.
        observed = self.quantizer.quantize_to_y(hz) if hz else None
        if observed is None:
            self._candidate_y = None
            self._candidate_count = 0
            if hz is not None or now - self._last_voiced > self.ui.silence_timeout:
                self._current_y = None
        else:
            self._last_voiced = now
            if observed != self._candidate_y:
                self._candidate_y = observed
                self._candidate_count = 0
            self._candidate_count += 1
            if self._current_y is None or self._candidate_count >= self.ui.switch_confirm:
                self._current_y = observed

        cent = self.quantizer.continuous_y(hz) if hz else None
        state = RealtimeState(now, hz, self._current_y, cent, hz is not None, rms)
        events.append(state.to_event())
        return events


def estimate_recording_pitch(
    audio: np.ndarray, sample_rate: int, hop_size: int | None = None
) -> float | None:
    tracker = PitchTracker.for_rate(sample_rate)
    hop_size = hop_size or tracker.hop_size
    hz_list: list[float] = []
    for i in range(0, len(audio), hop_size):
        frame = audio[i : i + hop_size]
        if frame.size == 0:
            continue
        hz = tracker.process(frame)
        if hz is not None:
            hz_list.append(hz)
    if not hz_list:
        return None
    return float(np.median(np.array(hz_list, dtype=np.float32)))


def shift_degree(degree: int, steps: int) -> tuple[int, int]:
    idx = (degree - 1) + steps
    octave_shift = idx // 7
    new_idx = idx % 7
    return int(new_idx + 1), int(octave_shift)


def compute_degree_shift_ratio(
    audio: np.ndarray,
    sample_rate: int,
    steps: int,
    *,
    do_hz: float,
    tuning: TuningSystem,
    key_semitone: int,
) -> float:
    if steps == 0:
        return 1.0

    quantizer = JianpuQuantizer(
        do_hz=float(do_hz),
        tuning=tuning,
        key_semitone=int(key_semitone),
    )
    base_hz = estimate_recording_pitch(audio, sample_rate)
    if base_hz is None or base_hz <= 0:
        return float(2.0 ** ((2 * steps) / 12.0))

    nearest = quantizer.nearest_degree(base_hz)
    if nearest is None:
        return float(2.0 ** ((2 * steps) / 12.0))

    degree, octave = nearest
    new_degree, octave_shift = shift_degree(degree, steps)
    target = quantizer.degree_hz(new_degree, octave=octave + octave_shift)
    if target is None:
        return float(2.0 ** ((2 * steps) / 12.0))
    return float(target / base_hz)


def parse_tuning(text: str) -> TuningSystem:
    try:
        return TuningSystem(text)
    except ValueError:
        return TuningSystem.JUST_INTONATION

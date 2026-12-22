"""Backwards-compatible imports for the device-independent engine."""

from tune_coach.realtime import (
    CalibrationCollector,
    EngineUiConfig,
    RealtimeEngine,
    RealtimeState,
    compute_degree_shift_ratio,
    estimate_recording_pitch,
    parse_tuning,
    shift_degree,
)

__all__ = [
    "CalibrationCollector",
    "EngineUiConfig",
    "RealtimeEngine",
    "RealtimeState",
    "compute_degree_shift_ratio",
    "estimate_recording_pitch",
    "parse_tuning",
    "shift_degree",
]

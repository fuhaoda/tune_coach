import numpy as np
import pytest

from tune_coach import voice_shift as voice


def tone(seconds):
    return (0.3 * np.sin(2 * np.pi * 220 * np.arange(round(48000 * seconds)) / 48000)).astype("float32")


def peak(y):
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y)), 262144))
    return np.argmax(spectrum) * 48000 / 262144


@pytest.mark.parametrize("steps", [2, -2])
@pytest.mark.parametrize("internal", [False, True])
def test_shift_direction_and_duration(monkeypatch, steps, internal):
    monkeypatch.setattr(voice, "pyworld", None)
    if internal:
        monkeypatch.setattr(voice, "librosa", None)
    ratio = 2 ** (steps / 12)
    x = tone(0.5)
    shifted = voice.pitch_shift_formant(x, 48000, ratio)
    assert shifted.shape == x.shape
    assert peak(shifted) == pytest.approx(220 * ratio, abs=1)


@pytest.mark.parametrize("padding", [0, 19200])
def test_world_crops_padding_before_resampling(monkeypatch, padding):
    # Reproduce WORLD's extra synthesis frame even if the optional package
    # isn't installed. Its frequency must survive crop and sample-rate change.
    class World:
        cheaptrick = staticmethod(lambda *args: None)
        d4c = staticmethod(lambda *args: None)

        @staticmethod
        def synthesize(f0, sp, ap, sr):
            return np.sin(2 * np.pi * np.max(f0) * np.arange(round(0.405 * sr)) / sr)

    monkeypatch.setattr(voice, "pyworld", World)
    monkeypatch.setattr(voice, "_extract_f0", lambda *args: (np.full(81, 220.0), np.arange(81)))
    x = np.pad(tone(0.2 if padding else 0.3), padding)
    y = voice.pitch_shift_formant(x, 48000, 2 ** (2 / 12))
    assert len(y) == len(x)
    assert peak(y) == pytest.approx(246.94, abs=0.6)


def test_shift_guard():
    for invalid in (0, 2.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            voice.pitch_shift_formant(tone(0.2), 48000, invalid)

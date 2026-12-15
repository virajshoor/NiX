from __future__ import annotations

import numpy as np
import pytest
from conftest import background, make_recording

from nix.detect.config import EyeConfig, MuscleConfig
from nix.detect.eye import detect_eye
from nix.detect.faults import _linear_trend, detect_faults
from nix.detect.muscle import detect_muscle


def test_eye_with_zero_thresholds_returns_no_events():
    rec = make_recording(np.zeros((2, 500)), unit="mV")
    config = EyeConfig(sigma_threshold=0.0, saccade_sigma_threshold=0.0)
    assert detect_eye(rec, config) == []


def test_linear_trend_with_single_sample_returns_zeros():
    slopes, intercepts = _linear_trend(np.array([[1.0], [2.0]]), np.array([0.0]))
    np.testing.assert_allclose(slopes, 0.0)
    np.testing.assert_allclose(intercepts, 0.0)


def test_faults_skip_noise_band_at_low_sampling_rate():
    rec = make_recording(background(sfreq=10.0, duration=2.0), sfreq=10.0)
    labels = detect_faults(rec)
    assert not any(label.kind == "high_frequency_noise" for label in labels)


def test_faults_handle_empty_window_spectra(monkeypatch):
    rec = make_recording(background(duration=2.0))
    empty = (np.array([0.0]), np.zeros((0, rec.n_channels)), np.zeros((0, rec.n_channels)))
    monkeypatch.setattr("nix.detect.faults.window_band_powers", lambda *a, **k: empty)
    assert detect_faults(rec) == []


def test_muscle_skips_degenerate_band():
    rec = make_recording(background(), sfreq=100.0)
    assert detect_muscle(rec, MuscleConfig(band_hz=(20.0, 5.0))) == []


def test_muscle_handles_empty_window_times(monkeypatch):
    rec = make_recording(background(duration=2.0))
    empty = (np.array([]), np.zeros((0, rec.n_channels)), np.zeros((0, rec.n_channels)))
    monkeypatch.setattr("nix.detect.muscle.window_band_powers", lambda *a, **k: empty)
    assert detect_muscle(rec) == []


def test_muscle_discards_windows_that_end_before_they_start(monkeypatch):
    rec = make_recording(background(duration=5.0))
    times = np.array([0.0, 0.25, 0.5, 10.0])
    ratios = np.ones((4, rec.n_channels))
    powers = np.ones((4, rec.n_channels))
    powers[-1] = 1e9
    monkeypatch.setattr(
        "nix.detect.muscle.window_band_powers", lambda *a, **k: (times, ratios, powers)
    )
    assert detect_muscle(rec, MuscleConfig(min_windows=1)) == []


def test_eye_config_rejects_unknown_family_names():
    from nix.detect.config import DetectorConfig

    with pytest.raises(ValueError, match="unknown families"):
        DetectorConfig(families=("cardiac",))

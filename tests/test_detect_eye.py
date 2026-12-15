from __future__ import annotations

import numpy as np
import pytest
from conftest import SFREQ, background, make_recording

from nix.detect.config import EyeConfig
from nix.detect.eye import detect_eye, select_eye_channels, select_frontal_channels


def add_blink(data, center_s, amplitude=120.0, width_s=0.06, sfreq=SFREQ, channels=(0, 1)):
    t = np.arange(data.shape[1]) / sfreq
    pulse = amplitude * np.exp(-((t - center_s) ** 2) / (2 * width_s**2))
    for index in channels:
        data[index] += pulse
    return data


def test_detects_two_blinks():
    data = background()
    add_blink(data, 2.0)
    add_blink(data, 6.0)
    labels = detect_eye(make_recording(data))

    assert len(labels) == 2
    centers = sorted((lab.start + lab.end) / 2 for lab in labels)
    assert centers[0] == pytest.approx(2.0, abs=0.15)
    assert centers[1] == pytest.approx(6.0, abs=0.15)
    for lab in labels:
        assert lab.family == "eye"
        assert lab.kind == "blink"
        assert "Fp1" in lab.channels and "Fp2" in lab.channels
        assert 0.0 < lab.confidence <= 1.0


def test_clean_recording_produces_no_eye_labels():
    assert detect_eye(make_recording(background(seed=7))) == []


def test_blink_span_is_plausible():
    data = background()
    add_blink(data, 4.0)
    (lab,) = detect_eye(make_recording(data))
    assert 0.08 <= lab.duration <= 0.8
    assert lab.start <= 4.0 <= lab.end


def test_frontal_selection_by_name():
    rec = make_recording(background(n_channels=3), names=["Fp1", "Cz", "O1"])
    assert select_frontal_channels(rec) == ("Fp1",)


def test_eog_channels_are_preferred():
    rec = make_recording(background(n_channels=3), names=["EOG1", "Fp1", "Cz"])
    assert select_eye_channels(rec) == ("EOG1",)


def test_eog_detection_uses_eog_channel_only():
    data = background(n_channels=3)
    add_blink(data, 3.0, channels=(0,))
    rec = make_recording(data, names=["VEOG", "Fp1", "Cz"])
    labels = detect_eye(rec)
    assert labels
    assert all(lab.channels == ("VEOG",) for lab in labels)


def test_saccade_detected_for_sustained_step():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    data[0, t >= 6.0] += 80.0
    labels = detect_eye(make_recording(data))
    saccades = [lab for lab in labels if lab.kind == "saccade"]
    assert len(saccades) == 1
    assert saccades[0].start == pytest.approx(6.0, abs=0.2)
    assert "Fp1" in saccades[0].channels


def test_blink_is_not_also_reported_as_saccade():
    data = background()
    add_blink(data, 4.0)
    labels = detect_eye(make_recording(data))
    assert {lab.kind for lab in labels} == {"blink"}


def test_frontal_selection_falls_back_to_all():
    rec = make_recording(background(n_channels=2), names=["A1", "A2"])
    assert select_frontal_channels(rec) == ("A1", "A2")


def test_explicit_channel_override():
    data = background()
    add_blink(data, 3.0, channels=(2,))
    rec = make_recording(data)
    labels = detect_eye(rec, EyeConfig(channels=("Cz",)))
    assert labels
    assert all(lab.channels == ("Cz",) for lab in labels)


def test_short_recording_does_not_crash():
    rec = make_recording(background(duration=0.4))
    assert detect_eye(rec) == []


def test_amplitude_below_floor_is_ignored():
    data = np.zeros((2, int(5 * SFREQ)))
    add_blink(data, 2.5, amplitude=5.0)
    assert detect_eye(make_recording(data)) == []


def test_non_microvolt_unit_skips_absolute_floor():
    data = np.zeros((2, int(5 * SFREQ)))
    add_blink(data, 2.5, amplitude=5.0)
    rec = make_recording(data, unit="mV")
    labels = detect_eye(rec)
    assert len(labels) == 1

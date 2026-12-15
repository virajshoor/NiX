from __future__ import annotations

import numpy as np
import pytest
from conftest import SFREQ, background, make_recording

from nix.detect.faults import detect_faults


def kinds(labels, channel=None):
    return {lab.kind for lab in labels if channel is None or channel in lab.channels}


def test_clean_recording_has_no_faults():
    assert detect_faults(make_recording(background(seed=5))) == []


def test_flat_channel_detected():
    data = background()
    data[1] = 0.0
    labels = detect_faults(make_recording(data))
    assert "flat" in kinds(labels, "Fp2")
    lab = next(lab for lab in labels if lab.kind == "flat")
    assert lab.start == 0.0
    assert lab.end == pytest.approx(10.0)
    assert lab.confidence >= 0.9


def test_clipping_detected():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    data[2] = np.clip(100.0 * np.sin(2 * np.pi * 2.0 * t), -40.0, 40.0)
    labels = detect_faults(make_recording(data))
    assert "clipping" in kinds(labels, "Cz")


def test_drift_detected():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    data[3] += 150.0 * t / t[-1]
    labels = detect_faults(make_recording(data))
    assert "drift" in kinds(labels, "Pz")


def test_perfect_linear_ramp_is_drift_not_a_crash():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    data[3] = 200.0 * t / t[-1]
    labels = detect_faults(make_recording(data))
    assert "drift" in kinds(labels, "Pz")


def test_high_frequency_noise_detected():
    rng = np.random.default_rng(0)
    data = background()
    data[2] += rng.normal(scale=40.0, size=data.shape[1])
    labels = detect_faults(make_recording(data))
    assert "high_frequency_noise" in kinds(labels, "Cz")


def test_extreme_amplitude_detected():
    data = background()
    data[2] *= 50.0
    labels = detect_faults(make_recording(data))
    assert "extreme_amplitude" in kinds(labels, "Cz")


def test_flat_channel_is_not_double_reported():
    data = background()
    data[0] = 0.0
    labels = detect_faults(make_recording(data))
    channel_kinds = kinds(labels, "Fp1")
    assert channel_kinds == {"flat"}


def test_all_zero_recording_is_all_flat():
    rec = make_recording(np.zeros((3, 500)), names=["a", "b", "c"])
    labels = detect_faults(rec)
    assert {lab.channels[0] for lab in labels} == {"a", "b", "c"}
    assert kinds(labels) == {"flat"}


def test_short_recording_does_not_crash():
    rec = make_recording(background(duration=0.3))
    detect_faults(rec)

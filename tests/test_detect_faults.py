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


def test_line_noise_50hz_detected():
    data = background(seed=10)
    t = np.arange(data.shape[1]) / SFREQ
    data[2] += 15.0 * np.sin(2 * np.pi * 50.0 * t)
    labels = detect_faults(make_recording(data))
    line_labels = [lab for lab in labels if lab.kind == "line_noise"]
    assert len(line_labels) == 1
    lab = line_labels[0]
    assert lab.channels == ("Cz",)
    assert lab.start == 0.0
    assert lab.end == pytest.approx(10.0)
    assert lab.evidence["freq_hz"] == 50.0
    assert lab.evidence["median_ratio"] >= 5.0
    assert lab.evidence["fraction"] >= 0.5


def test_line_noise_60hz_detected():
    data = background(seed=11)
    t = np.arange(data.shape[1]) / SFREQ
    data[0] += 15.0 * np.sin(2 * np.pi * 60.0 * t)
    labels = detect_faults(make_recording(data))
    line_labels = [lab for lab in labels if lab.kind == "line_noise" and lab.channels == ("Fp1",)]
    assert len(line_labels) == 1
    assert line_labels[0].evidence["freq_hz"] == 60.0


def test_line_noise_picks_strongest_frequency():
    data = background(seed=12)
    t = np.arange(data.shape[1]) / SFREQ
    data[1] += 10.0 * np.sin(2 * np.pi * 50.0 * t) + 30.0 * np.sin(2 * np.pi * 60.0 * t)
    labels = detect_faults(make_recording(data))
    line_labels = [lab for lab in labels if lab.kind == "line_noise" and lab.channels == ("Fp2",)]
    assert len(line_labels) == 1
    assert line_labels[0].evidence["freq_hz"] == 60.0


def test_line_noise_skips_frequencies_near_or_above_nyquist():
    sfreq = 128.0
    data = background(duration=6.0, sfreq=sfreq, seed=13)
    t = np.arange(data.shape[1]) / sfreq
    data[0] += 20.0 * np.sin(2 * np.pi * 60.0 * t)
    labels = detect_faults(make_recording(data, sfreq=sfreq))
    assert "line_noise" not in kinds(labels, "Fp1")

    sfreq_low = 100.0
    data_low = background(duration=6.0, sfreq=sfreq_low, seed=14)
    labels_low = detect_faults(make_recording(data_low, sfreq=sfreq_low))
    assert "line_noise" not in kinds(labels_low)


def test_line_noise_short_recording_fallback():
    data = background(duration=1.0, seed=15)
    t = np.arange(data.shape[1]) / SFREQ
    data[2] += 20.0 * np.sin(2 * np.pi * 50.0 * t)
    labels = detect_faults(make_recording(data))
    assert "line_noise" in kinds(labels, "Cz")


def test_line_noise_scale_invariant_in_volts():
    data = background(seed=16) * 1e-6
    t = np.arange(data.shape[1]) / SFREQ
    data[2] += 15e-6 * np.sin(2 * np.pi * 50.0 * t)
    rec = make_recording(data)
    labels = detect_faults(rec)
    assert "line_noise" in kinds(labels, "Cz")
    assert "line_noise" not in kinds(labels, "Fp1")


def test_line_noise_no_false_positive_on_pure_alpha():
    t = np.arange(int(10.0 * SFREQ)) / SFREQ
    data = np.vstack([10e-6 * np.sin(2 * np.pi * 10.0 * t + i) for i in range(4)])
    labels = detect_faults(make_recording(data))
    assert "line_noise" not in kinds(labels)


def test_bridged_identical_channels_detected():
    data = background(seed=20)
    data[1] = data[0].copy()
    labels = detect_faults(make_recording(data))
    bridged = [lab for lab in labels if lab.kind == "bridged"]
    assert len(bridged) == 1
    assert bridged[0].channels == ("Fp1", "Fp2")
    assert bridged[0].evidence["correlation"] == pytest.approx(1.0)
    assert bridged[0].start == 0.0
    assert bridged[0].end == pytest.approx(10.0)


def test_bridged_near_duplicate_detected():
    rng = np.random.default_rng(21)
    data = background(seed=21)
    data[3] = data[2] + rng.normal(scale=0.5, size=data.shape[1])
    labels = detect_faults(make_recording(data))
    bridged = [lab for lab in labels if lab.kind == "bridged"]
    assert len(bridged) == 1
    assert bridged[0].channels == ("Cz", "Pz")
    assert bridged[0].evidence["correlation"] >= 0.995


def test_bridged_ignores_flat_channels():
    data = background(seed=22)
    data[0] = 0.0
    data[1] = 0.0
    labels = detect_faults(make_recording(data))
    assert "bridged" not in kinds(labels)


def test_bridged_ignores_inverted_channels():
    data = background(seed=23)
    data[1] = -data[0]
    labels = detect_faults(make_recording(data))
    assert "bridged" not in kinds(labels)


def test_bridged_ignores_simultaneous_spike_outlier():
    data = background(seed=24)
    data[0, 100] = 1e6
    data[1, 100] = 1e6
    labels = detect_faults(make_recording(data))
    assert "bridged" not in kinds(labels)


def test_bridged_single_channel_recording():
    data = background(n_channels=1, seed=25)
    labels = detect_faults(make_recording(data, names=["Fp1"]))
    assert "bridged" not in kinds(labels)

from __future__ import annotations

import numpy as np
import pytest
from conftest import SFREQ, background, make_recording

from nix.detect.config import MuscleConfig
from nix.detect.muscle import detect_muscle


def add_tone(data, start_s, end_s, freq=40.0, amplitude=25.0, sfreq=SFREQ, channel=2):
    t = np.arange(data.shape[1]) / sfreq
    mask = (t >= start_s) & (t < end_s)
    data[channel, mask] += amplitude * np.sin(2 * np.pi * freq * t[mask])
    return data


def test_detects_emg_burst():
    data = background()
    add_tone(data, 3.0, 5.0)
    labels = detect_muscle(make_recording(data))

    assert len(labels) == 1
    lab = labels[0]
    assert lab.family == "muscle"
    assert lab.kind == "emg"
    assert lab.channels == ("Cz",)
    assert lab.start == pytest.approx(3.0, abs=0.4)
    assert lab.end == pytest.approx(5.0, abs=0.4)


def test_clean_recording_produces_no_muscle_labels():
    assert detect_muscle(make_recording(background(seed=11))) == []


def test_burst_on_two_channels_produces_two_labels():
    data = background()
    add_tone(data, 2.0, 4.0, channel=0)
    add_tone(data, 2.0, 4.0, channel=1)
    labels = detect_muscle(make_recording(data))
    assert {lab.channels for lab in labels} == {("Fp1",), ("Fp2",)}


def test_short_burst_below_min_windows_is_ignored():
    data = background()
    add_tone(data, 3.0, 3.3)
    labels = detect_muscle(make_recording(data), MuscleConfig(min_windows=5))
    assert labels == []


def test_low_sampling_rate_skips_band():
    data = background(sfreq=40.0)
    rec = make_recording(data, sfreq=40.0)
    assert detect_muscle(rec) == []


def test_short_recording_does_not_crash():
    rec = make_recording(background(duration=0.3))
    assert detect_muscle(rec) == []

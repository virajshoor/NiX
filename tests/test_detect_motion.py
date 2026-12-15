from __future__ import annotations

import numpy as np
from conftest import SFREQ, background, make_recording

from nix.detect.config import MotionConfig
from nix.detect.motion import detect_motion


def add_step(data, at_s, amplitude=200.0, sfreq=SFREQ, channels=None):
    """Add a persistent step (head movement / cable tug) at ``at_s``."""
    index = int(at_s * sfreq)
    if channels is None:
        channels = range(data.shape[0])
    for channel in channels:
        data[channel, index:] += amplitude
    return data


def add_pop(data, at_s, amplitude=400.0, width_s=0.02, sfreq=SFREQ, channel=2):
    """Add a short electrode-pop transient."""
    t = np.arange(data.shape[1]) / sfreq
    data[channel] += amplitude * np.exp(-((t - at_s) ** 2) / (2 * width_s**2))
    return data


def test_detects_global_step():
    data = background()
    add_step(data, 5.0)
    labels = detect_motion(make_recording(data))
    assert labels
    first = labels[0]
    assert first.family == "motion"
    assert first.kind == "jump"
    assert first.start <= 5.0 <= first.end
    assert set(first.channels) == {"Fp1", "Fp2", "Cz", "Pz"}


def test_detects_single_channel_pop():
    data = background()
    add_pop(data, 4.0)
    labels = detect_motion(make_recording(data))
    assert len(labels) == 1
    assert labels[0].channels == ("Cz",)
    assert labels[0].start <= 4.0 <= labels[0].end


def test_clean_recording_produces_no_motion_labels():
    assert detect_motion(make_recording(background(seed=3))) == []


def test_confidence_increases_with_jump_size():
    small = background()
    add_step(small, 5.0, amplitude=20.0)
    large = background()
    add_step(large, 5.0, amplitude=200.0)
    small_conf = detect_motion(make_recording(small))[0].confidence
    large_conf = detect_motion(make_recording(large))[0].confidence
    assert large_conf > small_conf


def test_threshold_is_configurable():
    data = background()
    add_step(data, 5.0, amplitude=100.0)
    rec = make_recording(data)
    assert detect_motion(rec, MotionConfig(z_threshold=1e6)) == []


def test_very_short_recording_does_not_crash():
    rec = make_recording(np.zeros((2, 2)))
    assert detect_motion(rec) == []

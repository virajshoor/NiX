from __future__ import annotations

import numpy as np
from conftest import SFREQ, background, make_recording

from nix.detect import detect_artifacts, suppress_explained
from nix.detect.eye import detect_eye
from nix.labels import ArtifactLabel


def eye_label(start=2.0, end=2.3, channels=("Fp1", "Fp2")):
    return ArtifactLabel(
        family="eye",
        kind="blink",
        start=start,
        end=end,
        channels=channels,
        confidence=0.9,
        detector="eye_peak",
    )


def motion_label(start=2.1, end=2.15, channels=("Fp1",)):
    return ArtifactLabel(
        family="motion",
        kind="jump",
        start=start,
        end=end,
        channels=channels,
        confidence=0.4,
        detector="motion_derivative",
    )


def test_motion_overlapping_blink_is_suppressed():
    kept = suppress_explained([eye_label(), motion_label()])
    assert [lab.family for lab in kept] == ["eye"]


def test_motion_on_other_channels_is_kept():
    kept = suppress_explained([eye_label(), motion_label(channels=("Pz",))])
    assert {lab.family for lab in kept} == {"eye", "motion"}


def test_motion_outside_blink_span_is_kept():
    kept = suppress_explained([eye_label(), motion_label(start=5.0, end=5.1)])
    assert {lab.family for lab in kept} == {"eye", "motion"}


def test_other_families_are_untouched():
    muscle = ArtifactLabel(
        family="muscle",
        kind="emg",
        start=2.1,
        end=2.2,
        channels=("Fp1",),
        confidence=0.5,
        detector="muscle_bandpower",
    )
    kept = suppress_explained([eye_label(), muscle])
    assert {lab.family for lab in kept} == {"eye", "muscle"}


def test_blink_seen_on_two_channels_is_coalesced():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    data[0] += 120.0 * np.exp(-((t - 3.0) ** 2) / (2 * 0.06**2))
    data[1] += 120.0 * np.exp(-((t - 3.06) ** 2) / (2 * 0.06**2))
    labels = detect_eye(make_recording(data))
    assert len(labels) == 1
    assert labels[0].channels == ("Fp1", "Fp2")


def test_detect_artifacts_suppresses_blink_derivative_motion():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    data[0] += 120.0 * np.exp(-((t - 3.0) ** 2) / (2 * 0.06**2))
    labels = detect_artifacts(make_recording(data))
    eyes = [lab for lab in labels if lab.family == "eye"]
    motions = [lab for lab in labels if lab.family == "motion"]
    assert eyes
    for motion in motions:
        assert not any(
            motion.start <= eye.end + 0.05
            and eye.start <= motion.end + 0.05
            and set(motion.channels) & set(eye.channels)
            for eye in eyes
        )

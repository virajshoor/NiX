from __future__ import annotations

import numpy as np
import pytest
from conftest import SFREQ, background, make_recording

from nix.detect import DetectorConfig, detect_artifacts
from nix.detect.config import EyeConfig


def artifact_rich_recording():
    data = background()
    t = np.arange(data.shape[1]) / SFREQ
    blink = 120.0 * np.exp(-((t - 2.0) ** 2) / (2 * 0.06**2))
    data[0] += blink
    data[1] += blink
    burst = (t >= 5.0) & (t < 6.5)
    data[2, burst] += 25.0 * np.sin(2 * np.pi * 40.0 * t[burst])
    data[3, int(8.0 * SFREQ) :] += 200.0
    return make_recording(data)


def test_all_families_present():
    labels = detect_artifacts(artifact_rich_recording())
    families = {lab.family for lab in labels}
    assert {"eye", "muscle", "motion"} <= families


def test_labels_are_time_sorted():
    labels = detect_artifacts(artifact_rich_recording())
    starts = [lab.start for lab in labels]
    assert starts == sorted(starts)


def test_family_filter_restricts_detection():
    labels = detect_artifacts(artifact_rich_recording(), families=("motion",))
    assert labels
    assert {lab.family for lab in labels} == {"motion"}


def test_family_filter_accepts_a_single_string():
    labels = detect_artifacts(artifact_rich_recording(), families="motion")
    assert labels
    assert {lab.family for lab in labels} == {"motion"}


def test_unknown_family_raises():
    with pytest.raises(ValueError, match="unknown families"):
        detect_artifacts(artifact_rich_recording(), families=("cardiac",))


def test_config_families_restrict_detection():
    config = DetectorConfig(families=("fault",))
    labels = detect_artifacts(artifact_rich_recording(), config)
    assert {lab.family for lab in labels} <= {"fault"}


def test_merge_collapses_window_labels():
    rec = artifact_rich_recording()
    unmerged = detect_artifacts(rec, merge=False)
    merged = detect_artifacts(rec, merge=True)
    assert len(merged) <= len(unmerged)


def test_detection_does_not_mutate_recording():
    rec = artifact_rich_recording()
    before = rec.data.copy()
    detect_artifacts(rec)
    np.testing.assert_array_equal(rec.data, before)


def test_clean_recording_has_no_event_labels():
    labels = detect_artifacts(make_recording(background(seed=21)))
    assert [lab for lab in labels if lab.family != "fault"] == []


def test_eye_config_is_passed_through():
    config = DetectorConfig(eye=EyeConfig(channels=("Cz",)), families=("eye",))
    labels = detect_artifacts(artifact_rich_recording(), config)
    assert all(lab.channels == ("Cz",) for lab in labels)


def test_eye_config_accepts_a_single_channel_string():
    config = DetectorConfig(eye=EyeConfig(channels="Cz"), families=("eye",))
    labels = detect_artifacts(artifact_rich_recording(), config)
    assert all(lab.channels == ("Cz",) for lab in labels)


def test_detector_config_accepts_a_single_family_string():
    config = DetectorConfig(families="fault")
    assert config.families == ("fault",)


def test_empty_recording_rejected_by_schema():
    with pytest.raises(ValueError):
        make_recording(np.zeros((0, 10)))

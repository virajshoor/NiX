from __future__ import annotations

import numpy as np
import pytest
from conftest import SFREQ, background, make_recording

from nix.detect import DetectorConfig, detect_artifacts, suppress_faulty_channels
from nix.detect.config import EyeConfig
from nix.detect.motion import detect_motion
from nix.labels import ArtifactLabel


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


def test_suppress_faulty_channels_strips_and_drops():
    labels = [
        ArtifactLabel("fault", "flat", 0.0, 10.0, ("Fp1",), 0.99, "fault_channel"),
        ArtifactLabel("fault", "clipping", 0.0, 10.0, ("Cz",), 0.95, "fault_channel"),
        ArtifactLabel("fault", "drift", 0.0, 10.0, ("Pz",), 0.8, "fault_channel"),
        ArtifactLabel("fault", "line_noise", 0.0, 10.0, ("Fp2",), 0.8, "fault_channel"),
        ArtifactLabel("eye", "blink", 1.0, 1.3, ("Fp1", "Fp2"), 0.9, "eye_blink"),
        ArtifactLabel("muscle", "emg_burst", 2.0, 3.0, ("Cz",), 0.8, "muscle_band"),
        ArtifactLabel("motion", "jump", 4.0, 4.2, ("Fp1", "Cz"), 0.9, "motion_diff"),
        ArtifactLabel("motion", "jump", 5.0, 5.2, ("Pz",), 0.9, "motion_diff"),
        ArtifactLabel("muscle", "emg_burst", 6.0, 7.0, ("Fp2",), 0.8, "muscle_band"),
    ]
    gated = suppress_faulty_channels(labels)
    assert [(lab.family, lab.kind, lab.channels) for lab in gated] == [
        ("fault", "flat", ("Fp1",)),
        ("fault", "clipping", ("Cz",)),
        ("fault", "drift", ("Pz",)),
        ("fault", "line_noise", ("Fp2",)),
        ("eye", "blink", ("Fp2",)),
        ("motion", "jump", ("Pz",)),
        ("muscle", "emg_burst", ("Fp2",)),
    ]


def test_suppress_faulty_channels_without_flat_or_clipping_is_noop():
    labels = [
        ArtifactLabel("fault", "drift", 0.0, 10.0, ("Fp1",), 0.8, "fault_channel"),
        ArtifactLabel("eye", "blink", 1.0, 1.3, ("Fp1", "Fp2"), 0.9, "eye_blink"),
    ]
    gated = suppress_faulty_channels(labels)
    assert gated == labels
    assert gated is not labels


def test_detect_artifacts_gates_clipped_channel_events():
    data = background(seed=30)
    t = np.arange(data.shape[1]) / SFREQ
    data[2] = np.clip(100.0 * np.sin(2 * np.pi * 2.0 * t), -40.0, 40.0)
    data[2, int(5.0 * SFREQ) :] += 500.0
    rec = make_recording(data)

    direct_motion = detect_motion(rec)
    assert any("Cz" in lab.channels for lab in direct_motion)

    labels = detect_artifacts(rec)
    assert any(
        lab.family == "fault" and lab.kind == "clipping" and "Cz" in lab.channels for lab in labels
    )
    assert not any(lab.family != "fault" and "Cz" in lab.channels for lab in labels)

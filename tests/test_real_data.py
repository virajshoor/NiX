from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nix.detect import detect_artifacts
from nix.io import read_recording
from nix.labels import labels_from_json, labels_to_json

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
PHYSIONET_R01 = DATA / "S001R01.edf"
PHYSIONET_R03 = DATA / "S001R03.edf"
UCI_CSV = DATA / "eeg_eye_state_60s.csv"

requires_r01 = pytest.mark.skipif(not PHYSIONET_R01.exists(), reason="sample data missing")
requires_r03 = pytest.mark.skipif(not PHYSIONET_R03.exists(), reason="sample data missing")
requires_uci = pytest.mark.skipif(not UCI_CSV.exists(), reason="sample data missing")


def assert_labels_consistent(rec, labels):
    for label in labels:
        assert 0.0 <= label.start < label.end <= rec.duration + 1e-9
        for channel in label.channels:
            assert channel in rec.channel_names
        assert 0.0 <= label.confidence <= 1.0


@requires_r01
def test_physionet_baseline_reads():
    rec = read_recording(PHYSIONET_R01)
    assert rec.n_channels == 64
    assert rec.sfreq == pytest.approx(160.0)
    assert rec.duration == pytest.approx(61.0)
    assert rec.channel_names[0] == "Fc5"
    assert rec.channel_names[-1] == "Iz"
    assert np.isfinite(rec.data).all()


@requires_r01
def test_physionet_baseline_has_blinks_but_no_muscle():
    rec = read_recording(PHYSIONET_R01)
    labels = detect_artifacts(rec)
    families = [label.family for label in labels]
    assert "eye" in families
    assert "muscle" not in families
    assert 3 <= families.count("eye") <= 25
    assert_labels_consistent(rec, labels)


@requires_r01
def test_real_labels_round_trip_through_json():
    rec = read_recording(PHYSIONET_R01)
    labels = detect_artifacts(rec)
    restored = labels_from_json(labels_to_json(labels))
    assert [lab.to_dict() for lab in restored] == [lab.to_dict() for lab in labels]


@requires_r03
def test_physionet_motor_task_reads_and_detects():
    rec = read_recording(PHYSIONET_R03)
    assert rec.n_channels == 64
    assert rec.duration == pytest.approx(125.0)
    labels = detect_artifacts(rec)
    assert labels
    assert {label.family for label in labels} <= {"eye", "muscle", "motion", "fault"}
    assert_labels_consistent(rec, labels)


@requires_r03
def test_detection_does_not_mutate_real_data():
    rec = read_recording(PHYSIONET_R03)
    before = rec.data.copy()
    detect_artifacts(rec)
    np.testing.assert_array_equal(rec.data, before)


@requires_uci
def test_uci_csv_reads_with_time_column():
    rec = read_recording(UCI_CSV)
    assert rec.n_channels == 14
    assert rec.sfreq == pytest.approx(128.0, rel=1e-3)
    assert rec.duration == pytest.approx(60.0, rel=1e-3)
    assert rec.channel_names[:3] == ("AF3", "F7", "F3")


@requires_uci
def test_uci_csv_faults_are_not_montage_wide():
    rec = read_recording(UCI_CSV)
    labels = detect_artifacts(rec)
    assert_labels_consistent(rec, labels)
    noisy = [lab for lab in labels if lab.kind == "high_frequency_noise"]
    assert noisy == []


@requires_uci
def test_uci_csv_channel_selection():
    rec = read_recording(UCI_CSV).select(["AF3", "F7"])
    labels = detect_artifacts(rec)
    assert_labels_consistent(rec, labels)
    assert all(set(label.channels) <= {"AF3", "F7"} for label in labels)

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from conftest import background, make_recording

from nix.evaluate import MATCH_TOLERANCE_S, EvalReport, evaluate, inject_artifacts


def eight_channel_recording(duration=12.0):
    data = background(n_channels=8, duration=duration)
    names = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]
    return make_recording(data, names=names)


def test_injection_does_not_mutate_input_and_is_deterministic():
    rec = eight_channel_recording()
    before = rec.data.copy()
    first, truth_first = inject_artifacts(rec, seed=7)
    second, truth_second = inject_artifacts(rec, seed=7)
    np.testing.assert_array_equal(rec.data, before)
    np.testing.assert_array_equal(first.data, second.data)
    assert [lab.to_dict() for lab in truth_first] == [lab.to_dict() for lab in truth_second]


def test_injected_labels_are_in_bounds_and_reference_real_channels():
    rec = eight_channel_recording()
    injected, truth = inject_artifacts(rec, n_blinks=2, n_muscle=2, n_motion=2, n_faults=2)
    assert truth
    for label in truth:
        assert 0.0 <= label.start < label.end <= injected.duration + 1e-9
        assert set(label.channels) <= set(injected.channel_names)
        assert label.detector == "injection"


def test_evaluate_recovers_injected_artifacts():
    rec = eight_channel_recording()
    report = evaluate(rec, n_blinks=2, n_muscle=2, n_motion=2, n_faults=1, seed=3)
    by_family = {metrics.family: metrics for metrics in report.families}

    assert by_family["eye"].injected == 2
    assert by_family["eye"].recall >= 0.5
    assert by_family["muscle"].recall >= 0.5
    assert by_family["motion"].recall >= 0.5
    assert by_family["fault"].recall == 1.0
    assert by_family["fault"].precision == 1.0


def test_evaluate_reports_baseline_counts_on_clean_data():
    rec = eight_channel_recording()
    report = evaluate(rec, n_blinks=1, n_muscle=0, n_motion=0, n_faults=0, seed=1)
    assert report.baseline_counts["eye"] == 0
    assert report.baseline_counts["muscle"] == 0
    assert report.brier is not None


def test_eval_report_json_and_table_round_trip():
    rec = eight_channel_recording()
    report = evaluate(rec, n_blinks=1, n_muscle=1, n_motion=1, n_faults=1, seed=2)
    payload = json.loads(report.to_json())
    assert payload["seed"] == 2
    assert {item["family"] for item in payload["families"]} == {
        "eye",
        "muscle",
        "motion",
        "fault",
    }
    table = report.format_table()
    for family in ("eye", "muscle", "motion", "fault"):
        assert family in table
    assert "confidence calibration" in table


def test_family_restriction_limits_report():
    rec = eight_channel_recording()
    from nix.detect import DetectorConfig

    report = evaluate(rec, DetectorConfig(families=("eye",)), n_blinks=1, seed=0)
    assert [metrics.family for metrics in report.families] == ["eye"]


def test_report_dataclass_is_frozen():
    report = EvalReport(seed=0, baseline_counts={}, families=(), brier=None, ece=None)
    with pytest.raises(FrozenInstanceError):
        report.seed = 1  # type: ignore[misc]


def test_match_tolerance_is_exported():
    assert MATCH_TOLERANCE_S == pytest.approx(0.1)

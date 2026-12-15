from __future__ import annotations

import numpy as np
from conftest import background, make_recording

from nix.evaluate import (
    _event_times,
    _match,
    _pick_channel,
    _relevant,
    evaluate,
    inject_artifacts,
)
from nix.labels import ArtifactLabel


def label(family="eye", kind="blink", start=1.0, end=1.3, channels=("Fp1",)):
    return ArtifactLabel(
        family=family,
        kind=kind,
        start=start,
        end=end,
        channels=channels,
        confidence=0.8,
        detector="test",
    )


def test_pick_channel_prefers_unused_candidates():
    rng = np.random.default_rng(0)
    used = {0}
    channel = _pick_channel(rng, [0, 1], used, [0, 1, 2])
    assert channel == 1
    assert 1 in used


def test_pick_channel_falls_back_when_all_candidates_are_used():
    rng = np.random.default_rng(0)
    used = {0, 1}
    channel = _pick_channel(rng, [0, 1], used, [0, 1, 2])
    assert channel == 2


def test_event_times_returns_fewer_when_gap_is_impossible():
    rng = np.random.default_rng(0)
    times = _event_times(rng, count=3, duration=2.5, margin=0.5, gap=100.0)
    assert len(times) == 1


def test_event_times_returns_empty_for_short_recording():
    rng = np.random.default_rng(0)
    assert _event_times(rng, count=3, duration=0.5, margin=0.5, gap=1.0) == []


def test_injections_skip_muscle_at_low_sampling_rate():
    rec = make_recording(background(n_channels=4, sfreq=40.0, duration=8.0), sfreq=40.0)
    _, truth = inject_artifacts(rec, n_blinks=1, n_muscle=2, n_motion=1, n_faults=0, seed=0)
    assert not any(item.family == "muscle" for item in truth)


def test_three_fault_kinds_are_injected():
    rec = make_recording(background(n_channels=8, duration=12.0))
    _, truth = inject_artifacts(rec, n_blinks=0, n_muscle=0, n_motion=0, n_faults=3, seed=0)
    kinds = {item.kind for item in truth if item.family == "fault"}
    assert kinds == {"flat", "clipping", "drift"}


def test_evaluate_without_detections_has_no_calibration():
    rec = make_recording(background(seed=5))
    report = evaluate(rec, n_blinks=0, n_muscle=0, n_motion=0, n_faults=0, seed=0)
    assert report.brier is None
    assert report.ece is None


def test_relevant_ignores_faults_on_other_channels():
    truth = [label(family="fault", kind="flat", start=0.0, end=10.0, channels=("Cz",))]
    detected = [
        label(family="fault", kind="flat", start=0.0, end=10.0, channels=("Pz",)),
        label(family="fault", kind="flat", start=0.0, end=10.0, channels=("Cz",)),
    ]
    relevant = _relevant(detected, truth, tolerance=0.1)
    assert [item.channels for item in relevant] == [("Cz",)]


def test_relevant_ignores_other_families_and_far_events():
    truth = [label(start=1.0, end=1.3)]
    detected = [
        label(family="muscle", kind="emg", start=1.0, end=1.3),
        label(start=5.0, end=5.3),
        label(start=1.1, end=1.4),
    ]
    relevant = _relevant(detected, truth, tolerance=0.1)
    assert len(relevant) == 1
    assert relevant[0].start == 1.1


def test_match_is_one_to_one_and_returns_unmatched():
    truth = [label(start=1.0, end=1.3), label(start=2.0, end=2.3)]
    detected = [
        label(start=1.0, end=1.3),
        label(start=1.05, end=1.35),
        label(start=2.0, end=2.3),
    ]
    pairs, unmatched = _match(truth, detected, tolerance=0.1)
    assert len(pairs) == 2
    assert len(unmatched) == 1
    assert unmatched[0].start == 1.05


def test_match_requires_channel_overlap():
    pairs, unmatched = _match([label(channels=("Fp1",))], [label(channels=("Cz",))], tolerance=0.1)
    assert pairs == []
    assert len(unmatched) == 1

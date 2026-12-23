from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nix.detect.config import DetectorConfig, EyeConfig
from nix.labels import (
    FAMILIES,
    ArtifactLabel,
    artifact_mask,
    clean_intervals,
    labels_from_json,
    labels_to_envelope_json,
    labels_to_json,
    merge_labels,
)
from nix.recording import Recording

_FAMILIES = st.sampled_from(["eye", "muscle", "motion", "fault"])
_KINDS = st.sampled_from(["blink", "emg", "jump", "flat"])


@st.composite
def labels(draw, max_labels=12):
    count = draw(st.integers(min_value=0, max_value=max_labels))
    result = []
    for _ in range(count):
        start = draw(
            st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False)
        )
        duration = draw(st.floats(min_value=0.001, max_value=10.0, allow_nan=False))
        result.append(
            ArtifactLabel(
                family=draw(_FAMILIES),
                kind=draw(_KINDS),
                start=start,
                end=start + duration,
                channels=draw(st.sampled_from([("Fp1",), ("Fp1", "Fp2"), ("Cz",)])),
                confidence=draw(st.floats(min_value=0.0, max_value=1.0)),
                detector="property",
                evidence={"value": draw(st.integers())},
            )
        )
    return result


@given(labels())
@settings(max_examples=75, deadline=None)
def test_merge_is_idempotent_and_covers_inputs(inputs):
    merged = merge_labels(inputs, max_gap=0.15)
    again = merge_labels(merged, max_gap=0.15)
    assert [lab.to_dict() for lab in again] == [lab.to_dict() for lab in merged]

    for label in inputs:
        assert any(
            out.family == label.family
            and out.kind == label.kind
            and out.channels == label.channels
            and out.start <= label.start
            and out.end >= label.end
            for out in merged
        )


@given(labels())
@settings(max_examples=75, deadline=None)
def test_merged_output_is_sorted_and_valid(inputs):
    merged = merge_labels(inputs, max_gap=0.15)
    assert [lab.start for lab in merged] == sorted(lab.start for lab in merged)
    for label in merged:
        assert 0.0 <= label.start < label.end
        assert 0.0 <= label.confidence <= 1.0


@given(labels())
@settings(max_examples=75, deadline=None)
def test_json_round_trip_is_lossless(inputs):
    restored = labels_from_json(labels_to_json(inputs))
    assert [lab.to_dict() for lab in restored] == [lab.to_dict() for lab in inputs]


@given(st.floats(max_value=-1e-9, allow_nan=False, allow_infinity=False))
def test_merge_rejects_negative_gap(gap):
    with pytest.raises(ValueError, match="max_gap"):
        merge_labels([], max_gap=gap)


@given(st.integers(min_value=2, max_value=100), st.integers(min_value=0, max_value=99))
def test_slice_keeps_the_requested_samples(n_samples, first):
    first = min(first, n_samples - 1)
    data = np.zeros((1, n_samples))
    rec = Recording(data=data, sfreq=10.0, channel_names=("a",))
    sliced = rec.slice(first / 10.0)
    assert sliced.n_samples == n_samples - first
    assert sliced.duration == pytest.approx(sliced.n_samples / 10.0)


@given(
    st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_detector_config_round_trips(sigma_threshold, merge_gap_s):
    config = DetectorConfig(eye=EyeConfig(sigma_threshold=sigma_threshold), merge_gap_s=merge_gap_s)
    assert DetectorConfig.from_dict(config.to_dict()) == config


# ---------------------------------------------------------------------------
# artifact_mask / clean_intervals properties
# ---------------------------------------------------------------------------


@st.composite
def small_recording(draw):
    n_channels = draw(st.integers(min_value=1, max_value=4))
    n_samples = draw(st.integers(min_value=10, max_value=80))
    sfreq = draw(st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False))
    names = tuple(f"ch{i}" for i in range(n_channels))
    return Recording(data=np.zeros((n_channels, n_samples)), sfreq=sfreq, channel_names=names)


@st.composite
def labels_for(draw, rec):
    count = draw(st.integers(min_value=0, max_value=10))
    available = list(rec.channel_names) + ["other", "foreign"]
    result = []
    for _ in range(count):
        start = draw(
            st.floats(
                min_value=0.0, max_value=rec.duration * 2.0, allow_nan=False, allow_infinity=False
            )
        )
        end = draw(
            st.floats(
                min_value=start,
                max_value=rec.duration * 2.0 + 1.0,
                allow_nan=False,
                allow_infinity=False,
            )
        )
        if end <= start:
            end = start + draw(st.floats(min_value=0.001, max_value=1.0, allow_nan=False))
        result.append(
            ArtifactLabel(
                family=draw(_FAMILIES),
                kind=draw(_KINDS),
                start=start,
                end=end,
                channels=tuple(
                    draw(st.lists(st.sampled_from(available), min_size=1, max_size=3, unique=True))
                ),
                confidence=0.5,
                detector="property",
            )
        )
    return result


@st.composite
def recording_with_labels(draw):
    rec = draw(small_recording())
    labs = draw(labels_for(rec))
    return rec, labs


@given(recording_with_labels())
@settings(max_examples=100, deadline=None)
def test_artifact_mask_shapes_and_consistency(rec_and_labels):
    rec, labs = rec_and_labels
    per_channel = artifact_mask(rec, labs)
    any_channel = artifact_mask(rec, labs, per_channel=False)
    assert per_channel.shape == (rec.n_channels, rec.n_samples)
    assert per_channel.dtype == bool
    assert any_channel.shape == (rec.n_samples,)
    assert np.array_equal(any_channel, per_channel.any(axis=0))


@given(recording_with_labels())
@settings(max_examples=100, deadline=None)
def test_artifact_mask_is_sound_and_complete(rec_and_labels):
    rec, labs = rec_and_labels
    mask = artifact_mask(rec, labs)
    present = set(rec.channel_names)
    # Completeness: every sample inside a label's mapped span is marked.
    for lab in labs:
        lo = max(0, math.floor(lab.start * rec.sfreq))
        hi = min(rec.n_samples, math.ceil(lab.end * rec.sfreq))
        for name in lab.channels:
            if name in present:
                assert mask[rec.channel_names.index(name), lo:hi].all()
    # Soundness: every marked sample lies within some label's mapped span.
    for idx in range(rec.n_channels):
        for t in np.nonzero(mask[idx])[0]:
            assert any(
                rec.channel_names[idx] in lab.channels
                and math.floor(lab.start * rec.sfreq) <= t < math.ceil(lab.end * rec.sfreq)
                for lab in labs
            )


@given(recording_with_labels())
@settings(max_examples=100, deadline=None)
def test_artifact_mask_family_filter_matches_manual_filter(rec_and_labels):
    rec, labs = rec_and_labels
    expected = [lab for lab in labs if lab.family == "eye"]
    filtered = artifact_mask(rec, labs, families="eye")
    assert np.array_equal(filtered, artifact_mask(rec, expected))
    assert np.array_equal(filtered, artifact_mask(rec, labs, families=["eye"]))
    assert np.array_equal(filtered, artifact_mask(rec, labs, families=("eye",)))


@given(recording_with_labels())
@settings(max_examples=100, deadline=None)
def test_artifact_mask_repeated_labels_are_idempotent(rec_and_labels):
    rec, labs = rec_and_labels
    once = artifact_mask(rec, labs)
    assert np.array_equal(once, artifact_mask(rec, labs + labs))
    assert clean_intervals(rec, labs) == clean_intervals(rec, labs + labs)


@given(recording_with_labels())
@settings(max_examples=100, deadline=None)
def test_artifact_mask_never_mutates_recording(rec_and_labels):
    rec, labs = rec_and_labels
    before = rec.data.copy()
    artifact_mask(rec, labs)
    artifact_mask(rec, labs, per_channel=False)
    assert np.array_equal(rec.data, before)


@given(
    small_recording(),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=8).filter(
        lambda s: s not in FAMILIES
    ),
)
@settings(max_examples=50, deadline=None)
def test_artifact_mask_rejects_unknown_family(rec, bad_family):
    with pytest.raises(ValueError, match="unknown family"):
        artifact_mask(rec, [], families=bad_family)


def _merged_spans(rec, labs):
    """Reference union-of-spans helper used by the clean-interval properties."""
    duration = rec.duration
    spans = []
    for lab in labs:
        start = max(0.0, lab.start)
        end = min(duration, lab.end)
        if end > start:
            spans.append((start, end))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


@given(
    recording_with_labels(),
    st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_clean_intervals_partition_the_recording(rec_and_labels, min_duration_s):
    rec, labs = rec_and_labels
    intervals = clean_intervals(rec, labs, min_duration_s=min_duration_s)
    starts = [s for s, _ in intervals]
    assert starts == sorted(starts)
    for i in range(len(intervals) - 1):
        assert intervals[i][1] <= intervals[i + 1][0]
    for s, e in intervals:
        assert 0.0 <= s < e <= rec.duration
        assert e - s >= min_duration_s
        for lab in labs:
            a = max(0.0, lab.start)
            b = min(rec.duration, lab.end)
            assert not (e > a and s < b)
    union = _merged_spans(rec, labs)
    union_measure = sum(e - s for s, e in union)
    kept = sum(e - s for s, e in intervals)
    dropped_bound = min_duration_s * (len(union) + 1)
    assert kept <= rec.duration - union_measure + 1e-9
    assert kept >= rec.duration - union_measure - dropped_bound - 1e-9


@given(
    recording_with_labels(),
    st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_clean_intervals_family_filter_and_determinism(rec_and_labels, min_duration_s):
    rec, labs = rec_and_labels
    eye_only = [lab for lab in labs if lab.family == "eye"]
    filtered = clean_intervals(rec, labs, families="eye", min_duration_s=min_duration_s)
    assert filtered == clean_intervals(rec, eye_only, min_duration_s=min_duration_s)
    assert filtered == clean_intervals(rec, labs, families="eye", min_duration_s=min_duration_s)


@given(labels())
@settings(max_examples=75, deadline=None)
def test_envelope_round_trip_preserves_labels(inputs):
    rec = Recording(data=np.zeros((2, 100)), sfreq=10.0, channel_names=("a", "b"))
    text = labels_to_envelope_json(rec, inputs)
    payload = json.loads(text)
    assert payload["schema_version"] == "1.0"
    assert payload["labels"] == [lab.to_dict() for lab in inputs]
    restored = labels_from_json(text)
    assert [lab.to_dict() for lab in restored] == [lab.to_dict() for lab in inputs]

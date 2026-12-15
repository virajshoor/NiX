from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nix.detect.config import DetectorConfig, EyeConfig
from nix.labels import ArtifactLabel, labels_from_json, labels_to_json, merge_labels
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

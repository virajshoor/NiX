from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

import nix
from nix.labels import (
    FAMILIES,
    SCHEMA_VERSION,
    ArtifactLabel,
    artifact_mask,
    clean_intervals,
    labels_from_json,
    labels_to_envelope,
    labels_to_envelope_json,
    labels_to_json,
    merge_labels,
)
from nix.recording import Recording


def label(**overrides):
    payload = {
        "family": "eye",
        "kind": "blink",
        "start": 1.0,
        "end": 1.3,
        "channels": ("Fp1", "Fp2"),
        "confidence": 0.8,
        "detector": "eye_peak",
        "evidence": {"amplitude": 42.0},
    }
    payload.update(overrides)
    return ArtifactLabel(**payload)


def make_recording(n_channels: int = 3, n_samples: int = 500, sfreq: float = 100.0):
    return Recording(
        data=np.zeros((n_channels, n_samples)),
        sfreq=sfreq,
        channel_names=tuple(f"ch{i}" for i in range(n_channels)),
    )


def test_valid_label_properties():
    lab = label()
    assert lab.duration == pytest.approx(0.3)
    assert lab.channels == ("Fp1", "Fp2")


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"family": "cardiac"}, "unknown family"),
        ({"kind": ""}, "kind"),
        ({"start": -1.0}, "invalid span"),
        ({"end": 1.0}, "invalid span"),
        ({"channels": ()}, "at least one channel"),
        ({"confidence": 1.5}, "confidence"),
    ],
)
def test_rejects_invalid_labels(overrides, message):
    with pytest.raises(ValueError, match=message):
        label(**overrides)


def test_evidence_is_copied():
    evidence = {"amplitude": 1.0}
    lab = label(evidence=evidence)
    evidence["amplitude"] = 2.0
    assert lab.evidence["amplitude"] == 1.0


def test_json_round_trip():
    labels = [label(), label(family="fault", kind="flat", channels=("Cz",), confidence=1.0)]
    restored = labels_from_json(labels_to_json(labels))
    assert [lab.to_dict() for lab in restored] == [lab.to_dict() for lab in labels]


def test_json_is_sorted_and_numpy_safe():
    lab = label(evidence={"amplitude": np.float64(3.5), "channels": np.array(["Fp1"])})
    payload = json.loads(labels_to_json([lab]))
    assert payload[0]["evidence"]["amplitude"] == 3.5
    assert payload[0]["evidence"]["channels"] == ["Fp1"]


def test_json_falls_back_to_string_for_unknown_evidence_types():
    lab = label(evidence={"custom": object()})
    payload = json.loads(labels_to_json([lab]))
    assert payload[0]["evidence"]["custom"].startswith("<object object at")


def test_from_dict_defaults_evidence_to_empty():
    payload = label().to_dict()
    payload.pop("evidence")
    restored = ArtifactLabel.from_dict(payload)
    assert restored.evidence == {}


def test_labels_from_json_rejects_object():
    with pytest.raises(ValueError, match="array"):
        labels_from_json("{}")


def test_single_channel_string_is_not_split_into_characters():
    lab = label(channels="Fp1")
    assert lab.channels == ("Fp1",)


def test_merge_long_chain_collapses_to_one_label():
    labels = [label(start=float(i), end=float(i) + 0.5) for i in range(500)]
    merged = merge_labels(labels, max_gap=0.6)
    assert len(merged) == 1
    assert merged[0].start == 0.0
    assert merged[0].end == pytest.approx(499.5)
    assert merged[0].evidence["merged_windows"] == 500


def test_merge_joins_nearby_same_kind():
    first = label(start=1.0, end=1.2)
    second = label(start=1.3, end=1.5, confidence=0.9)
    merged = merge_labels([first, second], max_gap=0.15)
    assert len(merged) == 1
    assert merged[0].start == pytest.approx(1.0)
    assert merged[0].end == pytest.approx(1.5)
    assert merged[0].confidence == pytest.approx(0.9)
    assert merged[0].evidence["merged_windows"] == 2


def test_merge_keeps_distant_labels_separate():
    merged = merge_labels([label(start=1.0, end=1.2), label(start=3.0, end=3.2)])
    assert len(merged) == 2


def test_merge_respects_channels_and_family():
    a = label(channels=("Fp1",))
    b = label(channels=("Fp2",))
    c = label(family="muscle", kind="emg")
    assert len(merge_labels([a, b, c])) == 3


def test_merge_rejects_negative_gap():
    with pytest.raises(ValueError, match="max_gap"):
        merge_labels([label()], max_gap=-1)


def test_merge_sorts_by_start():
    merged = merge_labels([label(start=5.0, end=5.1), label(start=1.0, end=1.1)])
    assert [lab.start for lab in merged] == [1.0, 5.0]


# ---------------------------------------------------------------------------
# artifact_mask
# ---------------------------------------------------------------------------


def test_schema_version_is_1_0():
    assert SCHEMA_VERSION == "1.0"


def test_artifact_mask_shapes_and_dtype():
    rec = make_recording()
    per_channel = artifact_mask(rec, [label(channels=("ch0",))])
    assert per_channel.shape == (3, 500)
    assert per_channel.dtype == bool
    any_channel = artifact_mask(rec, [label(channels=("ch0",))], per_channel=False)
    assert any_channel.shape == (500,)
    assert any_channel.dtype == bool


def test_artifact_mask_maps_seconds_to_samples():
    rec = make_recording(sfreq=100.0)
    mask = artifact_mask(rec, [label(start=1.0, end=2.0, channels=("ch1",))])
    assert mask[1, 100:200].all()
    assert mask[1, :100].sum() == 0
    assert mask[1, 200:].sum() == 0
    assert mask[0].sum() == 0
    assert mask[2].sum() == 0


def test_artifact_mask_uses_floor_and_ceil():
    rec = make_recording(sfreq=100.0)
    start, end = 1.05, 2.01
    mask = artifact_mask(rec, [label(start=start, end=end, channels=("ch0",))])
    lo = math.floor(start * rec.sfreq)
    hi = math.ceil(end * rec.sfreq)
    assert mask[0, lo:hi].all()
    assert mask[0].sum() == hi - lo


def test_artifact_mask_clips_to_recording_bounds():
    rec = make_recording(sfreq=100.0, n_samples=200)  # 2 s recording
    mask = artifact_mask(rec, [label(start=1.5, end=3.0, channels=("ch0",))])
    assert mask[0, 150:200].all()
    assert mask[0, :150].sum() == 0


def test_artifact_mask_ignores_labels_entirely_beyond_recording():
    rec = make_recording(sfreq=100.0, n_samples=200)
    mask = artifact_mask(rec, [label(start=3.0, end=4.0, channels=("ch0",))])
    assert not mask.any()


def test_artifact_mask_marks_only_channels_present_in_recording():
    rec = make_recording()
    mask = artifact_mask(rec, [label(channels=("ch1", "missing"))])
    assert mask[1].any()
    assert mask[0].sum() == 0
    assert mask[2].sum() == 0


def test_artifact_mask_filters_by_family():
    rec = make_recording()
    labels = [
        label(family="eye", start=0.5, end=1.0, channels=("ch0",)),
        label(family="muscle", kind="emg", start=1.5, end=2.0, channels=("ch1",)),
    ]
    only_eye = artifact_mask(rec, labels, families="eye")
    assert only_eye[0].any()
    assert not only_eye[1].any()
    both = artifact_mask(rec, labels, families=["eye", "muscle"])
    assert both[0].any() and both[1].any()
    everything = artifact_mask(rec, labels, families=FAMILIES)
    assert np.array_equal(everything, artifact_mask(rec, labels))


def test_artifact_mask_rejects_unknown_family():
    rec = make_recording()
    with pytest.raises(ValueError, match="unknown family"):
        artifact_mask(rec, [], families="cardiac")
    with pytest.raises(ValueError, match="unknown family"):
        artifact_mask(rec, [], families=("eye", "cardiac"))


def test_artifact_mask_never_mutates_recording_data():
    rec = make_recording()
    original = rec.data.copy()
    artifact_mask(rec, [label(channels=("ch0",))])
    artifact_mask(rec, [label(channels=("ch0",))], per_channel=False)
    assert np.array_equal(rec.data, original)


def test_artifact_mask_per_channel_false_is_channel_or():
    rec = make_recording()
    labels = [
        label(channels=("ch0",)),
        label(family="muscle", kind="emg", start=2.0, end=2.5, channels=("ch2",)),
    ]
    per_channel = artifact_mask(rec, labels)
    any_channel = artifact_mask(rec, labels, per_channel=False)
    assert np.array_equal(any_channel, per_channel.any(axis=0))


def test_artifact_mask_empty_labels():
    rec = make_recording()
    assert not artifact_mask(rec, []).any()
    assert not artifact_mask(rec, [], per_channel=False).any()


# ---------------------------------------------------------------------------
# clean_intervals
# ---------------------------------------------------------------------------


def test_clean_intervals_subtracts_a_single_span():
    rec = make_recording(sfreq=100.0, n_samples=500)  # 5 s
    assert clean_intervals(rec, [label(start=1.0, end=2.0)]) == [(0.0, 1.0), (2.0, 5.0)]


def test_clean_intervals_merges_overlapping_labels():
    rec = make_recording(sfreq=100.0, n_samples=500)
    labels = [
        label(start=1.0, end=2.0),
        label(start=1.5, end=2.5),
        label(start=4.0, end=5.0),
    ]
    assert clean_intervals(rec, labels) == [(0.0, 1.0), (2.5, 4.0)]


def test_clean_intervals_full_coverage_is_empty():
    rec = make_recording(sfreq=100.0, n_samples=500)
    assert clean_intervals(rec, [label(start=0.0, end=5.0)]) == []


def test_clean_intervals_empty_labels_return_whole_recording():
    rec = make_recording(sfreq=100.0, n_samples=500)
    assert clean_intervals(rec, []) == [(0.0, 5.0)]


def test_clean_intervals_clamps_labels_to_recording():
    rec = make_recording(sfreq=100.0, n_samples=500)
    assert clean_intervals(rec, [label(start=0.5, end=100.0)]) == [(0.0, 0.5)]


def test_clean_intervals_filters_short_intervals():
    rec = make_recording(sfreq=100.0, n_samples=1000)  # 10 s
    labels = [label(start=0.0, end=1.0), label(start=2.0, end=3.0)]
    assert clean_intervals(rec, labels, min_duration_s=1.5) == [(3.0, 10.0)]
    assert clean_intervals(rec, labels, min_duration_s=1.0) == [(1.0, 2.0), (3.0, 10.0)]


def test_clean_intervals_respects_families():
    rec = make_recording(sfreq=100.0, n_samples=500)
    labels = [
        label(family="eye", start=1.0, end=2.0),
        label(family="muscle", kind="emg", start=3.0, end=4.0),
    ]
    assert clean_intervals(rec, labels, families="eye") == [(0.0, 1.0), (2.0, 5.0)]


def test_clean_intervals_rejects_negative_min_duration():
    rec = make_recording()
    with pytest.raises(ValueError, match="min_duration_s"):
        clean_intervals(rec, [], min_duration_s=-0.1)


def test_clean_intervals_rejects_unknown_family():
    rec = make_recording()
    with pytest.raises(ValueError, match="unknown family"):
        clean_intervals(rec, [], families="cardiac")


# ---------------------------------------------------------------------------
# versioned envelope
# ---------------------------------------------------------------------------


def test_envelope_contains_schema_and_recording_metadata():
    rec = make_recording(sfreq=100.0, n_samples=500)
    labs = [label()]
    envelope = labels_to_envelope(rec, labs)
    assert envelope["schema_version"] == SCHEMA_VERSION == "1.0"
    assert envelope["nix_version"] == nix.__version__
    assert envelope["recording"] == {
        "n_channels": 3,
        "n_samples": 500,
        "sfreq": 100.0,
        "duration": 5.0,
        "channel_names": ["ch0", "ch1", "ch2"],
        "unit": "uV",
    }
    assert envelope["labels"] == [lab.to_dict() for lab in labs]


def test_envelope_round_trips_through_labels_from_json():
    rec = make_recording()
    labs = [label(), label(family="fault", kind="flat", channels=("ch2",), confidence=1.0)]
    envelope_json = labels_to_envelope_json(rec, labs)
    payload = json.loads(envelope_json)
    assert payload == labels_to_envelope(rec, labs)
    restored = labels_from_json(envelope_json)
    assert [lab.to_dict() for lab in restored] == [lab.to_dict() for lab in labs]


def test_envelope_explicit_nix_version():
    envelope = labels_to_envelope(make_recording(), [], nix_version="9.9.9")
    assert envelope["nix_version"] == "9.9.9"


def test_envelope_defaults_nix_version_when_import_fails(monkeypatch):
    monkeypatch.setitem(sys.modules, "nix", None)
    envelope = labels_to_envelope(make_recording(), [])
    assert envelope["nix_version"] == "1.0.0"


def test_envelope_includes_config_when_given():
    class Config:
        def to_dict(self):
            return {"eye": {"sigma_threshold": 3.0}}

    rec = make_recording()
    assert labels_to_envelope(rec, [], config=Config()).get("config") == {
        "eye": {"sigma_threshold": 3.0}
    }
    assert labels_to_envelope(rec, [], config={"plain": 1})["config"] == {"plain": 1}
    assert "config" not in labels_to_envelope(rec, [])


# ---------------------------------------------------------------------------
# labels_from_json envelope support
# ---------------------------------------------------------------------------


def test_labels_from_json_accepts_envelope_dict():
    rec = make_recording()
    labs = [label()]
    envelope = labels_to_envelope(rec, labs)
    restored = labels_from_json(json.dumps(envelope))
    assert [lab.to_dict() for lab in restored] == [lab.to_dict() for lab in labs]


def test_labels_from_json_rejects_envelope_without_required_keys():
    with pytest.raises(ValueError, match="array"):
        labels_from_json(json.dumps({"labels": []}))
    with pytest.raises(ValueError, match="array"):
        labels_from_json(json.dumps({"schema_version": "1.0"}))


def test_labels_from_json_rejects_envelope_with_non_list_labels():
    with pytest.raises(ValueError, match="array"):
        labels_from_json(json.dumps({"schema_version": "1.0", "labels": "nope"}))


def test_labels_from_json_rejects_non_container():
    with pytest.raises(ValueError, match="array"):
        labels_from_json("42")

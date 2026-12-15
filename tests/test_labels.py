from __future__ import annotations

import json

import numpy as np
import pytest

from nix.labels import (
    ArtifactLabel,
    labels_from_json,
    labels_to_json,
    merge_labels,
)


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

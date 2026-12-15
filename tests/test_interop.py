from __future__ import annotations

import sys
import types

import pytest

from nix.interop import labels_to_bids_events, labels_to_mne_annotations, write_bids_events
from nix.labels import ArtifactLabel


def label(**overrides):
    payload = {
        "family": "eye",
        "kind": "blink",
        "start": 1.5,
        "end": 1.8,
        "channels": ("Fp1", "Fp2"),
        "confidence": 0.9,
        "detector": "eye_peak",
    }
    payload.update(overrides)
    return ArtifactLabel(**payload)


def test_bids_events_header_and_row():
    text = labels_to_bids_events([label()])
    lines = text.strip().splitlines()
    assert lines[0].split("\t") == [
        "onset",
        "duration",
        "trial_type",
        "family",
        "kind",
        "channels",
        "confidence",
        "detector",
    ]
    fields = lines[1].split("\t")
    assert fields[0] == "1.500000"
    assert fields[1] == "0.300000"
    assert fields[2] == "eye_blink"
    assert fields[5] == "Fp1,Fp2"
    assert fields[6] == "0.9000"


def test_write_bids_events_creates_parent_directories(tmp_path):
    out = tmp_path / "sub-01" / "events.tsv"
    path = write_bids_events(out, [label(), label(family="fault", kind="flat")])
    assert path == out
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_empty_label_list_still_has_a_header():
    assert labels_to_bids_events([]).strip().split("\t")[0] == "onset"


def test_mne_annotations_are_built_when_mne_is_available(monkeypatch):
    captured = {}
    fake = types.SimpleNamespace(Annotations=lambda **kwargs: captured.update(kwargs))
    monkeypatch.setitem(sys.modules, "mne", fake)
    labels_to_mne_annotations([label(), label(family="muscle", kind="emg")])
    assert captured["onset"] == [1.5, 1.5]
    assert captured["duration"] == pytest.approx([0.3, 0.3])
    assert captured["description"] == ["eye/blink", "muscle/emg"]


def test_missing_mne_raises_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", None)
    with pytest.raises(ImportError, match="pip install mne"):
        labels_to_mne_annotations([label()])

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from nix.interop import (
    labels_to_bids_events,
    labels_to_mne_annotations,
    recording_from_mne,
    write_bids_events,
)
from nix.labels import ArtifactLabel
from nix.recording import Recording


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


# ---------------------------------------------------------------------------
# recording_from_mne
# ---------------------------------------------------------------------------


class FakeRaw:
    """Minimal duck-typed MNE ``Raw``."""

    def __init__(self, data, sfreq=250.0, ch_names=("Fp1", "Fp2")):
        self._data = np.asarray(data, dtype=np.float64)
        self.info = {"sfreq": sfreq}
        self.ch_names = list(ch_names)
        self.pick_calls = []

    def get_data(self, picks=None):
        self.pick_calls.append(picks)
        if picks is None:
            return self._data.copy()
        if isinstance(picks, str):
            picks = [picks]
        indices = [self.ch_names.index(pick) for pick in picks]
        return self._data[indices, :].copy()


def make_raw(n_channels=2, n_samples=16, sfreq=250.0):
    volts = np.random.default_rng(0).normal(scale=1e-6, size=(n_channels, n_samples))
    return FakeRaw(volts, sfreq=sfreq, ch_names=("Fp1", "Fp2")), volts


def test_recording_from_mne_converts_volts_to_microvolts():
    raw = FakeRaw(np.array([[1e-6, -2e-6], [3e-6, 4e-6]]), sfreq=100.0)
    rec = recording_from_mne(raw)
    assert isinstance(rec, Recording)
    assert np.allclose(rec.data, np.array([[1.0, -2.0], [3.0, 4.0]]))
    assert rec.sfreq == 100.0
    assert isinstance(rec.sfreq, float)
    assert rec.channel_names == ("Fp1", "Fp2")
    assert rec.unit == "uV"


def test_recording_from_mne_calls_get_data_without_picks():
    raw, _ = make_raw()
    recording_from_mne(raw)
    assert raw.pick_calls == [None]


def test_recording_from_mne_with_string_pick():
    raw, volts = make_raw()
    rec = recording_from_mne(raw, picks="Fp2")
    assert raw.pick_calls == ["Fp2"]
    assert rec.channel_names == ("Fp2",)
    assert np.allclose(rec.data, volts[1, :] * 1e6)


def test_recording_from_mne_with_list_pick_keeps_order():
    raw, volts = make_raw()
    rec = recording_from_mne(raw, picks=["Fp2", "Fp1"])
    assert rec.channel_names == ("Fp2", "Fp1")
    assert np.allclose(rec.data, volts[[1, 0], :] * 1e6)


def test_recording_from_mne_with_tuple_pick():
    raw, _ = make_raw()
    rec = recording_from_mne(raw, picks=("Fp1",))
    assert rec.channel_names == ("Fp1",)


def test_recording_from_mne_rejects_non_raw():
    with pytest.raises(ValueError, match="get_data"):
        recording_from_mne(object())


def test_recording_from_mne_rejects_missing_info():
    class NoInfo:
        ch_names = ["Fp1"]

        def get_data(self, picks=None):
            return np.zeros((1, 8))

    with pytest.raises(ValueError, match="info"):
        recording_from_mne(NoInfo())


def test_recording_from_mne_rejects_missing_ch_names():
    class NoNames:
        info = {"sfreq": 100.0}

        def get_data(self, picks=None):
            return np.zeros((1, 8))

    with pytest.raises(ValueError, match="ch_names"):
        recording_from_mne(NoNames())


def test_recording_from_mne_needs_no_mne_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", None)
    raw, _ = make_raw()
    rec = recording_from_mne(raw)
    assert rec.data.shape == (2, 16)
    assert rec.sfreq == 250.0

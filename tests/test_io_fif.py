from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from nix.io import read_recording
from nix.io.fif import read_fif


def fake_mne(data):
    class FakeRaw:
        ch_names = ["Fp1", "Cz"]
        info = {"sfreq": 250.0}

        def get_data(self):
            return data

    return types.SimpleNamespace(
        io=types.SimpleNamespace(read_raw_fif=lambda *args, **kwargs: FakeRaw())
    )


def test_fif_reads_and_converts_volts_to_microvolts(tmp_path, monkeypatch):
    volts = np.array([[1e-6, 2e-6, 3e-6], [-1e-6, -2e-6, -3e-6]])
    monkeypatch.setitem(sys.modules, "mne", fake_mne(volts))
    rec = read_fif(tmp_path / "rec.fif")
    assert rec.sfreq == pytest.approx(250.0)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.unit == "uV"
    np.testing.assert_allclose(rec.data, volts * 1e6)


def test_fif_uses_read_recording_dispatch(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", fake_mne(np.zeros((2, 4))))
    path = tmp_path / "rec.fif"
    path.write_bytes(b"fake")
    rec = read_recording(path)
    assert rec.n_channels == 2


def test_fif_without_mne_has_install_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", None)
    with pytest.raises(ValueError, match="pip install mne"):
        read_fif(tmp_path / "rec.fif")


def test_fif_channel_name_override_count_is_checked(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", fake_mne(np.zeros((2, 4))))
    with pytest.raises(ValueError, match="channel names"):
        read_fif(tmp_path / "rec.fif", channel_names=["only"])

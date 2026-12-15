from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from nix.io import read_recording
from nix.io.base import detect_format


def write_set(path, data, *, srate=250.0, names=("Fp1", "Cz")):
    payload = {"data": data}
    if srate is not None:
        payload["srate"] = srate
    if names is not None:
        chanlocs = np.zeros((1, len(names)), dtype=[("labels", "U8")])
        for index, name in enumerate(names):
            chanlocs["labels"][0, index] = name
        payload["chanlocs"] = chanlocs
    savemat(path, payload)
    return path


def test_eeglab_set_reads_data_rate_and_names(tmp_path):
    data = np.arange(20, dtype=float).reshape(2, 10)
    path = write_set(tmp_path / "rec.set", data)
    rec = read_recording(path)
    assert rec.sfreq == pytest.approx(250.0)
    assert rec.channel_names == ("Fp1", "Cz")
    np.testing.assert_allclose(rec.data, data)


def test_eeglab_set_without_names_generates_them(tmp_path):
    path = write_set(tmp_path / "rec.set", np.zeros((2, 8)), names=None)
    rec = read_recording(path)
    assert rec.channel_names == ("ch0", "ch1")


def test_eeglab_set_requires_srate_or_sfreq(tmp_path):
    path = write_set(tmp_path / "rec.set", np.zeros((2, 8)), srate=None)
    with pytest.raises(ValueError, match="sampling rate unknown"):
        read_recording(path)
    rec = read_recording(path, sfreq=128.0)
    assert rec.sfreq == pytest.approx(128.0)


def test_eeglab_external_fdt_data_is_rejected(tmp_path):
    path = write_set(tmp_path / "rec.set", np.zeros((0, 0)))
    with pytest.raises(ValueError, match="external .fdt"):
        read_recording(path)


def test_set_extension_is_detected(tmp_path):
    assert detect_format(tmp_path / "rec.SET") == "set"

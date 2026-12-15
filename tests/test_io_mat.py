from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from nix.io.mat import read_mat


def test_reads_array_and_srate(tmp_path):
    path = tmp_path / "rec.mat"
    data = np.arange(20, dtype=float).reshape(2, 10)
    savemat(path, {"eeg": data, "srate": 250.0})
    rec = read_mat(path, variable="eeg")
    assert rec.sfreq == 250.0
    assert rec.data.shape == (2, 10)
    assert rec.channel_names == ("ch0", "ch1")


def test_single_variable_is_inferred(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.zeros((3, 8))})
    rec = read_mat(path, sfreq=100.0)
    assert rec.n_channels == 3


def test_multiple_arrays_require_variable(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.zeros((2, 8)), "other": np.zeros((2, 8))})
    with pytest.raises(ValueError, match="multiple numeric arrays"):
        read_mat(path, sfreq=100.0)


def test_unknown_variable_lists_choices(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.zeros((2, 8))})
    with pytest.raises(ValueError, match="not found"):
        read_mat(path, variable="nope", sfreq=100.0)


def test_missing_sfreq_raises(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.zeros((2, 8))})
    with pytest.raises(ValueError, match="sfreq"):
        read_mat(path)


def test_1d_array_is_single_channel(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.arange(5, dtype=float), "fs": 50.0})
    rec = read_mat(path)
    assert rec.data.shape == (1, 5)
    assert rec.sfreq == 50.0


def test_channel_names_override(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.zeros((2, 8)), "sfreq": 100.0})
    rec = read_mat(path, channel_names=["Fp1", "Cz"])
    assert rec.channel_names == ("Fp1", "Cz")
    with pytest.raises(ValueError, match="channel names"):
        read_mat(path, channel_names=["only"])


def test_non_mat_file_raises(tmp_path):
    path = tmp_path / "rec.mat"
    path.write_bytes(b"this is not a mat file")
    with pytest.raises(ValueError, match="MATLAB"):
        read_mat(path, sfreq=100.0)


def test_cell_arrays_are_ignored(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": np.zeros((2, 8)), "labels": np.array([["a", "b"]], dtype=object)})
    rec = read_mat(path, sfreq=100.0)
    assert rec.data.shape == (2, 8)

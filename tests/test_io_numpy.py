from __future__ import annotations

import numpy as np
import pytest

from nix.io.numpy_io import read_numpy


def test_npy_2d_requires_sfreq(tmp_path):
    path = tmp_path / "rec.npy"
    np.save(path, np.arange(12, dtype=float).reshape(3, 4))
    rec = read_numpy(path, sfreq=100.0)
    assert rec.data.shape == (3, 4)
    assert rec.channel_names == ("ch0", "ch1", "ch2")
    assert rec.sfreq == 100.0


def test_npy_1d_is_single_channel(tmp_path):
    path = tmp_path / "rec.npy"
    np.save(path, np.arange(5, dtype=float))
    rec = read_numpy(path, sfreq=10.0)
    assert rec.data.shape == (1, 5)


def test_npy_without_sfreq_raises(tmp_path):
    path = tmp_path / "rec.npy"
    np.save(path, np.zeros((2, 5)))
    with pytest.raises(ValueError, match="sfreq"):
        read_numpy(path)


def test_npz_reads_metadata(tmp_path):
    path = tmp_path / "rec.npz"
    np.savez(
        path,
        data=np.zeros((2, 5)),
        sfreq=250.0,
        channel_names=np.array(["Fp1", "Cz"]),
        unit="mV",
    )
    rec = read_numpy(path)
    assert rec.sfreq == 250.0
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.unit == "mV"


def test_npz_requires_data_key(tmp_path):
    path = tmp_path / "rec.npz"
    np.savez(path, samples=np.zeros((2, 5)), sfreq=250.0)
    with pytest.raises(ValueError, match="'data'"):
        read_numpy(path)


def test_npz_without_sfreq_raises(tmp_path):
    path = tmp_path / "rec.npz"
    np.savez(path, data=np.zeros((2, 5)))
    with pytest.raises(ValueError, match="sfreq"):
        read_numpy(path)


def test_npz_channel_names_override_stored_names(tmp_path):
    path = tmp_path / "rec.npz"
    np.savez(path, data=np.zeros((2, 5)), sfreq=250.0, channel_names=np.array(["a", "b"]))
    rec = read_numpy(path, channel_names=["X", "Y"])
    assert rec.channel_names == ("X", "Y")


def test_npz_name_count_mismatch_raises(tmp_path):
    path = tmp_path / "rec.npz"
    np.savez(path, data=np.zeros((2, 5)), sfreq=250.0, channel_names=np.array(["a"]))
    with pytest.raises(ValueError, match="channel names"):
        read_numpy(path)


def test_npy_3d_rejected(tmp_path):
    path = tmp_path / "rec.npy"
    np.save(path, np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="2-D"):
        read_numpy(path, sfreq=10.0)

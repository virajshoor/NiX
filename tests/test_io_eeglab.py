from __future__ import annotations

import numpy as np
import pytest
from scipy.io import savemat

from nix.io import read_recording
from nix.io.base import detect_format


def write_set(path, data, *, srate=250.0, names=("Fp1", "Cz"), extra=None):
    payload = {"data": data}
    if srate is not None:
        payload["srate"] = srate
    if names is not None:
        chanlocs = np.zeros((1, len(names)), dtype=[("labels", "U8")])
        for index, name in enumerate(names):
            chanlocs["labels"][0, index] = name
        payload["chanlocs"] = chanlocs
    if extra:
        payload.update(extra)
    savemat(path, payload)
    return path


def write_fdt(path, data):
    """Write float32 samples in EEGLAB order: for each sample, all channels."""
    data = np.asarray(data, dtype=np.float64)
    payload = np.empty((data.shape[1], data.shape[0]), dtype="<f4")
    payload[...] = data.T
    payload.tofile(path)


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


def test_eeglab_reads_external_fdt_named_in_data(tmp_path):
    data = np.arange(40, dtype=float).reshape(4, 10)
    write_fdt(tmp_path / "subject01.fdt", data)
    path = write_set(
        tmp_path / "rec.set",
        np.array(["subject01.fdt"]),
        names=("Fp1", "Fp2", "Cz", "Pz"),
        extra={"nbchan": 4, "pnts": 10},
    )
    rec = read_recording(path)
    assert rec.sfreq == pytest.approx(250.0)
    assert rec.channel_names == ("Fp1", "Fp2", "Cz", "Pz")
    np.testing.assert_allclose(rec.data, data)


def test_eeglab_reads_external_fdt_with_default_name(tmp_path):
    data = np.arange(20, dtype=float).reshape(2, 10)
    write_fdt(tmp_path / "rec.fdt", data)
    path = write_set(
        tmp_path / "rec.set",
        np.zeros((0, 0)),
        names=None,
        srate=100.0,
        extra={"nbchan": 2, "pnts": 10},
    )
    rec = read_recording(path)
    assert rec.sfreq == pytest.approx(100.0)
    assert rec.channel_names == ("ch0", "ch1")
    np.testing.assert_allclose(rec.data, data)


def test_eeglab_external_fdt_without_metadata_is_rejected(tmp_path):
    path = write_set(tmp_path / "rec.set", np.array(["subject01.fdt"]))
    with pytest.raises(ValueError, match="external .fdt"):
        read_recording(path)


def test_eeglab_missing_fdt_file_is_rejected(tmp_path):
    path = write_set(
        tmp_path / "rec.set",
        np.array(["missing.fdt"]),
        extra={"nbchan": 2, "pnts": 10},
    )
    with pytest.raises(ValueError, match="not found"):
        read_recording(path)


def test_eeglab_fdt_size_mismatch_is_rejected(tmp_path):
    (tmp_path / "rec.fdt").write_bytes(b"\x00" * 39)  # 2 x 10 x 4 = 80 expected
    path = write_set(
        tmp_path / "rec.set",
        np.zeros((0, 0)),
        extra={"nbchan": 2, "pnts": 10},
    )
    with pytest.raises(ValueError, match="bytes"):
        read_recording(path)


def test_eeglab_fdt_non_integer_dimensions_are_rejected(tmp_path):
    (tmp_path / "rec.fdt").write_bytes(b"\x00" * 80)
    path = write_set(
        tmp_path / "rec.set",
        np.zeros((0, 0)),
        extra={"nbchan": 2.5, "pnts": 10},
    )
    with pytest.raises(ValueError, match="dimensions"):
        read_recording(path)


def test_set_extension_is_detected(tmp_path):
    assert detect_format(tmp_path / "rec.SET") == "set"

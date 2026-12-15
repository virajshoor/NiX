from __future__ import annotations

import numpy as np
import pytest
from edf_writer import write_edf

from nix.io.edf import read_edf


def test_edf_round_trip(tmp_path):
    sfreq = 100.0
    t = np.arange(300) / sfreq
    data = np.vstack([50 * np.sin(2 * np.pi * 3 * t), 20 * np.cos(2 * np.pi * 5 * t)])
    path = write_edf(tmp_path / "rec.edf", data, sfreq, ["Fp1", "Cz"])

    rec = read_edf(path)
    assert rec.sfreq == pytest.approx(sfreq)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.n_samples == 300
    assert rec.unit == "uV"
    # Quantisation step is 1000 / 65535 uV, far below the test tolerance.
    np.testing.assert_allclose(rec.data, data, atol=0.05)


def test_edf_handles_multiple_records(tmp_path):
    sfreq = 50.0
    data = np.arange(1, 251, dtype=float).reshape(1, 250)
    path = write_edf(tmp_path / "rec.edf", data, sfreq, ["Cz"], record_duration=1.0)
    rec = read_edf(path)
    assert rec.n_samples == 250
    np.testing.assert_allclose(rec.data, data, atol=0.05)


def test_edf_drops_annotation_channel(tmp_path):
    data = np.zeros((2, 100))
    path = write_edf(tmp_path / "rec.edf", data, 100.0, ["Fp1", "Cz"], annotation=True)
    rec = read_edf(path)
    assert rec.channel_names == ("Fp1", "Cz")


def test_bdf_round_trip(tmp_path):
    sfreq = 100.0
    t = np.arange(200) / sfreq
    data = np.vstack([100 * np.sin(2 * np.pi * 4 * t)])
    path = write_edf(tmp_path / "rec.bdf", data, sfreq, ["Fp1"], bdf=True)
    rec = read_edf(path)
    assert rec.sfreq == pytest.approx(sfreq)
    assert rec.channel_names == ("Fp1",)
    np.testing.assert_allclose(rec.data, data, atol=0.1)


def test_edf_channel_rename(tmp_path):
    data = np.zeros((2, 100))
    path = write_edf(tmp_path / "rec.edf", data, 100.0, ["Fp1", "Cz"])
    rec = read_edf(path, channel_names=["A", "B"])
    assert rec.channel_names == ("A", "B")


def test_edf_channel_rename_mismatch(tmp_path):
    path = write_edf(tmp_path / "rec.edf", np.zeros((2, 100)), 100.0, ["Fp1", "Cz"])
    with pytest.raises(ValueError, match="channel names"):
        read_edf(path, channel_names=["A"])


def test_rejects_non_edf_file(tmp_path):
    path = tmp_path / "fake.edf"
    path.write_bytes(b"not an edf file" * 100)
    with pytest.raises(ValueError):
        read_edf(path)


def test_rejects_truncated_data(tmp_path):
    path = write_edf(tmp_path / "rec.edf", np.zeros((1, 100)), 100.0, ["Cz"])
    raw = path.read_bytes()
    path.write_bytes(raw[: len(raw) - 40])
    with pytest.raises(ValueError, match="data records"):
        read_edf(path)


def test_rejects_mixed_sampling_rates(tmp_path):
    path = write_edf(tmp_path / "rec.edf", np.zeros((2, 100)), 100.0, ["Fp1", "Cz"])
    raw = bytearray(path.read_bytes())
    # Signal header fields are column-major: the samples-per-record column
    # starts after 16+80+8*5+80 = 216 bytes per signal, then 256 base bytes.
    offset = 256 + 2 * 216 + 8
    raw[offset : offset + 8] = b"50      "
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="differing sampling rates"):
        read_edf(path)

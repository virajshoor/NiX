from __future__ import annotations

import numpy as np
import pytest

from nix.io import read_recording
from nix.io.base import detect_format
from nix.io.brainvision import read_brainvision


def write_vhdr(
    tmp_path,
    data,
    *,
    sfreq=250.0,
    binary_format="IEEE_FLOAT_32",
    orientation="MULTIPLEXED",
    resolutions=None,
    units=None,
    names=None,
    basename="test",
    data_format="BINARY",
    data_file=None,
):
    """Write a .vhdr header plus its .eeg binary payload; return the .vhdr path."""
    data = np.asarray(data, dtype=np.float64)
    n_channels, n_samples = data.shape
    if names is None:
        names = [f"ch{i}" for i in range(n_channels)]
    if resolutions is None:
        resolutions = [1.0] * n_channels
    if units is None:
        units = ["uV"] * n_channels
    if data_file is None:
        data_file = f"{basename}.eeg"
    lines = [
        "Brain Vision Data Exchange Header File Version 1.0",
        "; a comment",
        "",
        "[Common Infos]",
        "Codepage=UTF-8",
        f"DataFile={data_file}",
        f"DataFormat={data_format}",
        f"DataOrientation={orientation}",
        f"NumberOfChannels={n_channels}",
        f"SamplingInterval={1e6 / sfreq!r}",
        "",
        "[Binary Infos]",
        f"BinaryFormat={binary_format}",
        "",
        "[Channel Infos]",
    ]
    for index, name in enumerate(names):
        lines.append(f"Ch{index + 1}={name},,{resolutions[index]:g},{units[index]}")
    (tmp_path / f"{basename}.vhdr").write_text("\n".join(lines) + "\n", encoding="utf-8")

    digital = data / np.asarray(resolutions, dtype=np.float64)[:, np.newaxis]
    if binary_format == "INT_16":
        digital = np.round(digital)  # digital values are integers; astype truncates
    if binary_format == "IEEE_FLOAT_32":
        dtype = "<f4"
    elif binary_format == "INT_16":
        dtype = "<i2"
    else:
        # Unsupported formats are rejected from the header before the payload is read.
        dtype = "<f4"
    payload = digital.astype(dtype) if orientation == "VECTORIZED" else digital.T.astype(dtype)
    payload.tofile(tmp_path / data_file)
    return tmp_path / f"{basename}.vhdr"


def test_vhdr_multiplexed_float_round_trip(tmp_path):
    sfreq = 250.0
    t = np.arange(500) / sfreq
    data = np.vstack([50 * np.sin(2 * np.pi * 8 * t), 20 * np.cos(2 * np.pi * 12 * t)])
    path = write_vhdr(tmp_path, data, sfreq=sfreq, resolutions=[0.5, 2.0])
    rec = read_brainvision(path)
    assert rec.sfreq == pytest.approx(sfreq)
    assert rec.channel_names == ("ch0", "ch1")
    assert rec.n_samples == 500
    assert rec.unit == "uV"
    np.testing.assert_allclose(rec.data, data, atol=1e-4)


def test_vhdr_vectorized_int16_round_trip(tmp_path):
    sfreq = 500.0
    t = np.arange(300) / sfreq
    data = np.vstack([1000 * np.sin(2 * np.pi * 10 * t), 800 * np.cos(2 * np.pi * 4 * t)])
    path = write_vhdr(tmp_path, data, sfreq=sfreq, binary_format="INT_16", orientation="VECTORIZED")
    rec = read_brainvision(path)
    assert rec.sfreq == pytest.approx(sfreq)
    np.testing.assert_allclose(rec.data, data, atol=0.75)


def test_vhdr_sampling_interval_is_microseconds(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((1, 10)), sfreq=2000.0)
    assert read_brainvision(path).sfreq == pytest.approx(2000.0)


def test_vhdr_resolution_defaults_to_one(tmp_path):
    vhdr = tmp_path / "rec.vhdr"
    vhdr.write_text(
        "\n".join(
            [
                "Brain Vision Data Exchange Header File Version 1.0",
                "",
                "[Common Infos]",
                "DataFile=rec.eeg",
                "DataFormat=BINARY",
                "DataOrientation=MULTIPLEXED",
                "NumberOfChannels=2",
                "SamplingInterval=4000",
                "",
                "[Binary Infos]",
                "BinaryFormat=IEEE_FLOAT_32",
                "",
                "[Channel Infos]",
                "Ch1=Fp1,,,uV",
                "Ch2=Cz,ref,,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    data = np.arange(20, dtype=float).reshape(2, 10)
    data.T.astype("<f4").tofile(tmp_path / "rec.eeg")

    rec = read_brainvision(vhdr)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.unit == "uV"
    np.testing.assert_allclose(rec.data, data)


def test_vhdr_preserves_names_and_unit(tmp_path):
    data = np.zeros((2, 8))
    path = write_vhdr(tmp_path, data, names=("Fp1", "Cz"), units=("uV", "uV"))
    rec = read_brainvision(path)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.unit == "uV"


def test_vhdr_resolves_data_file_relative_to_header(tmp_path):
    subdir = tmp_path / "sub"
    subdir.mkdir()
    data = np.arange(8, dtype=float).reshape(2, 4)
    path = write_vhdr(subdir, data, basename="nested")
    rec = read_brainvision(path)
    np.testing.assert_allclose(rec.data, data)


def test_vhdr_channel_name_override(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((2, 8)))
    rec = read_brainvision(path, channel_names=["A", "B"])
    assert rec.channel_names == ("A", "B")
    with pytest.raises(ValueError, match="channel names"):
        read_brainvision(path, channel_names=["A"])


def test_vhdr_rejects_marker_data_format(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((1, 4)), data_format="MARKERS")
    with pytest.raises(ValueError, match="BINARY"):
        read_brainvision(path)


def test_vhdr_rejects_unknown_binary_format(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((1, 4)), binary_format="INT_24")
    with pytest.raises(ValueError, match="BinaryFormat"):
        read_brainvision(path)


def test_vhdr_rejects_unknown_orientation(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((1, 4)), orientation="INTERLEAVED")
    with pytest.raises(ValueError, match="DataOrientation"):
        read_brainvision(path)


def test_vhdr_rejects_missing_data_file(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((1, 4)))
    (tmp_path / "test.eeg").unlink()
    with pytest.raises(ValueError, match="not found"):
        read_brainvision(path)


def test_vhdr_rejects_missing_number_of_channels(tmp_path):
    vhdr = tmp_path / "rec.vhdr"
    vhdr.write_text(
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\nDataFormat=BINARY\n"
        "DataOrientation=MULTIPLEXED\nSamplingInterval=4000\n[Common Infos]\nDataFile=rec.eeg\n"
    )
    (tmp_path / "rec.eeg").write_bytes(np.zeros(4, dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="NumberOfChannels"):
        read_brainvision(vhdr)


def test_vhdr_rejects_missing_sampling_interval(tmp_path):
    vhdr = tmp_path / "rec.vhdr"
    vhdr.write_text(
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\nDataFormat=BINARY\n"
        "DataOrientation=MULTIPLEXED\nNumberOfChannels=1\n[Common Infos]\nDataFile=rec.eeg\n"
    )
    (tmp_path / "rec.eeg").write_bytes(np.zeros(4, dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="SamplingInterval"):
        read_brainvision(vhdr)


def test_vhdr_rejects_indivisible_data_size(tmp_path):
    vhdr = tmp_path / "rec.vhdr"
    vhdr.write_text(
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\nDataFormat=BINARY\n"
        "DataOrientation=MULTIPLEXED\nNumberOfChannels=3\nSamplingInterval=4000\n"
        "[Common Infos]\nDataFile=rec.eeg\n[Channel Infos]\nCh1=a,,,uV\nCh2=b,,,uV\nCh3=c,,,uV\n"
    )
    (tmp_path / "rec.eeg").write_bytes(np.zeros(10, dtype="<f4").tobytes())  # 10 % 3 != 0
    with pytest.raises(ValueError, match="divisible"):
        read_brainvision(vhdr)


def test_vhdr_rejects_empty_data_file(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((1, 4)))
    (tmp_path / "test.eeg").write_bytes(b"")
    with pytest.raises(ValueError, match="no samples"):
        read_brainvision(path)


def test_vhdr_rejects_invalid_resolution(tmp_path):
    vhdr = tmp_path / "rec.vhdr"
    vhdr.write_text(
        "[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\nDataFormat=BINARY\n"
        "DataOrientation=MULTIPLEXED\nNumberOfChannels=1\nSamplingInterval=4000\n"
        "[Common Infos]\nDataFile=rec.eeg\n[Channel Infos]\nCh1=Fp1,,abc,uV\n"
    )
    (tmp_path / "rec.eeg").write_bytes(np.zeros(4, dtype="<f4").tobytes())
    with pytest.raises(ValueError, match="Resolution"):
        read_brainvision(vhdr)


def test_vhdr_extension_is_detected_and_dispatched(tmp_path):
    assert detect_format(tmp_path / "rec.VHDR") == "vhdr"
    data = np.arange(8, dtype=float).reshape(2, 4)
    path = write_vhdr(tmp_path, data, basename="disp")
    rec = read_recording(path)
    np.testing.assert_allclose(rec.data, data)
    assert rec.channel_names == ("ch0", "ch1")


def test_vhdr_physical_scaling_multiplies_by_resolution(tmp_path):
    vhdr = tmp_path / "scale.vhdr"
    vhdr.write_text(
        "\n".join(
            [
                "Brain Vision Data Exchange Header File Version 1.0",
                "[Common Infos]",
                "DataFile=scale.eeg",
                "DataFormat=BINARY",
                "DataOrientation=MULTIPLEXED",
                "NumberOfChannels=1",
                "SamplingInterval=4000",
                "[Binary Infos]",
                "BinaryFormat=INT_16",
                "[Channel Infos]",
                "Ch1=Fp1,,0.5,uV",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    np.array([10, 20, -4], dtype="<i2").tofile(tmp_path / "scale.eeg")
    rec = read_brainvision(vhdr)
    np.testing.assert_allclose(rec.data, [[5.0, 10.0, -2.0]])


def test_vhdr_rejects_mixed_channel_units(tmp_path):
    path = write_vhdr(tmp_path, np.zeros((2, 8)), units=("uV", "mV"))
    with pytest.raises(ValueError, match="differing units"):
        read_brainvision(path)

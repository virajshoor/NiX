from __future__ import annotations

import numpy as np
import pytest
from edf_writer import write_edf

from nix.io.edf import read_edf

_DIG_MIN, _DIG_MAX = -32768, 32767


def _pad(value: object, width: int) -> bytes:
    encoded = str(value).encode("ascii")
    if len(encoded) > width:
        raise ValueError(f"header field {value!r} exceeds {width} bytes")
    return encoded.ljust(width, b" ")


def write_edf_channels(path, channels, *, n_records=2, record_duration=1.0, bdf=False):
    """Write an EDF/BDF whose channels are ``(label, samples_per_record, values)``.

    ``values`` is a 1-D array of ``n_records * samples_per_record`` physical
    samples. Annotation channels (labels ending in "Annotations") get a real
    per-record payload slot, unlike ``tests/edf_writer.py``.
    """
    n_signals = len(channels)
    header_bytes = 256 * (n_signals + 1)
    dig_min, dig_max = (-8388608, 8388607) if bdf else (_DIG_MIN, _DIG_MAX)
    header = bytearray()
    header += _pad("255" if bdf else "0", 8)
    header += _pad("X X X X", 80)
    header += _pad("NiX test recording", 80)
    header += _pad("01.01.24", 8)
    header += _pad("00.00.00", 8)
    header += _pad(header_bytes, 8)
    header += _pad("", 44)
    header += _pad(n_records, 8)
    header += _pad(f"{record_duration:g}", 8)
    header += _pad(n_signals, 4)

    labels = [channel[0] for channel in channels]
    annotations = [label.strip().lower().endswith("annotations") for label in labels]

    def add_field(column, width):
        for value in column:
            header.extend(_pad(value, width))

    add_field(labels, 16)
    add_field([""] * n_signals, 80)
    add_field(["" if ann else "uV" for ann in annotations], 8)
    add_field([-1 if ann else -500 for ann in annotations], 8)
    add_field([1 if ann else 500 for ann in annotations], 8)
    add_field([-1 if ann else dig_min for ann in annotations], 8)
    add_field([1 if ann else dig_max for ann in annotations], 8)
    add_field([""] * n_signals, 80)
    add_field([channel[1] for channel in channels], 8)
    add_field([""] * n_signals, 32)
    assert len(header) == header_bytes, (len(header), header_bytes)

    payload = bytearray()
    for record in range(n_records):
        for index, (_, spr, values) in enumerate(channels):
            ann = annotations[index]
            pmin, pmax = (-1.0, 1.0) if ann else (-500.0, 500.0)
            dmin, dmax = (-1, 1) if ann else (dig_min, dig_max)
            segment = np.asarray(values)[record * spr : (record + 1) * spr]
            digital = np.clip(
                np.round((segment - pmin) * (dmax - dmin) / (pmax - pmin) + dmin), dmin, dmax
            ).astype(np.int64)
            if bdf:
                unsigned = (digital & 0xFFFFFF).astype(np.uint32)
                interleaved = np.stack(
                    [(unsigned >> shift) & 0xFF for shift in (0, 8, 16)], axis=1
                ).astype(np.uint8)
                payload += interleaved.tobytes()
            else:
                payload += digital.astype("<i2").tobytes()
    path.write_bytes(bytes(header) + bytes(payload))
    return path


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


def test_edf_annotation_channel_between_signals_is_skipped(tmp_path):
    """Annotation channels with payload must not desynchronise later channels."""
    sfreq = 100.0
    n_records = 3
    spr = int(round(sfreq))
    t = np.arange(n_records * spr) / sfreq
    sin = 50 * np.sin(2 * np.pi * 3 * t)
    cos = 20 * np.cos(2 * np.pi * 5 * t)
    path = write_edf_channels(
        tmp_path / "rec.edf",
        [
            ("Fp1", spr, sin),
            ("EDF Annotations", 1, np.zeros(n_records)),
            ("Cz", spr, cos),
        ],
        n_records=n_records,
    )
    rec = read_edf(path)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.n_samples == n_records * spr
    np.testing.assert_allclose(rec.data, np.vstack([sin, cos]), atol=0.05)


def test_bdf_round_trip(tmp_path):
    sfreq = 100.0
    t = np.arange(200) / sfreq
    data = np.vstack([100 * np.sin(2 * np.pi * 4 * t)])
    path = write_edf(tmp_path / "rec.bdf", data, sfreq, ["Fp1"], bdf=True)
    rec = read_edf(path)
    assert rec.sfreq == pytest.approx(sfreq)
    assert rec.channel_names == ("Fp1",)
    np.testing.assert_allclose(rec.data, data, atol=0.1)


def test_biosemi_bdf_header_is_supported(tmp_path):
    """Real BioSemi BDF files start with 0xFF + "BIOSEMI", not ASCII "255"."""
    sfreq = 100.0
    t = np.arange(200) / sfreq
    data = np.vstack([100 * np.sin(2 * np.pi * 4 * t)])
    path = write_edf(tmp_path / "rec.bdf", data, sfreq, ["Fp1"], bdf=True)
    raw = bytearray(path.read_bytes())
    raw[0:8] = b"\xff" + b"BIOSEMI"
    path.write_bytes(bytes(raw))

    rec = read_edf(path)
    assert rec.sfreq == pytest.approx(sfreq)
    assert rec.channel_names == ("Fp1",)
    np.testing.assert_allclose(rec.data, data, atol=0.1)


def test_edf_header_with_more_than_255_signals(tmp_path):
    """Headers of files with >255 signals exceed 64 KiB and must not be truncated."""
    n_channels = 300
    names = [f"ch{i}" for i in range(n_channels)]
    path = write_edf(tmp_path / "many.edf", np.zeros((n_channels, 20)), 10.0, names)
    rec = read_edf(path)
    assert rec.n_channels == n_channels
    assert rec.channel_names == tuple(names)
    assert rec.n_samples == 20


def test_edf_pick_selects_subset_before_rate_check(tmp_path):
    n_records = 2
    spr_fast, spr_slow = 100, 50
    t_fast = np.arange(n_records * spr_fast) / 100.0
    t_slow = np.arange(n_records * spr_slow) / 50.0
    channels = [
        ("Fp1.", spr_fast, np.sin(t_fast)),
        ("EKG", spr_slow, np.cos(t_slow)),
        ("Cz", spr_fast, np.sin(t_fast + 1.0)),
    ]
    path = write_edf_channels(tmp_path / "rec.edf", channels, n_records=n_records)

    with pytest.raises(ValueError, match="differing sampling rates"):
        read_edf(path)

    rec = read_edf(path, pick=["Cz", "Fp1"])
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.sfreq == pytest.approx(100.0)
    assert rec.n_samples == n_records * spr_fast
    np.testing.assert_allclose(rec.data[0], channels[0][2], atol=0.05)
    np.testing.assert_allclose(rec.data[1], channels[2][2], atol=0.05)


def test_edf_pick_single_name(tmp_path):
    path = write_edf(tmp_path / "rec.edf", np.zeros((2, 100)), 100.0, ["Fp1", "Cz"])
    rec = read_edf(path, pick="Cz")
    assert rec.channel_names == ("Cz",)
    assert rec.n_channels == 1


def test_edf_pick_unknown_name_raises(tmp_path):
    path = write_edf(tmp_path / "rec.edf", np.zeros((2, 100)), 100.0, ["Fp1", "Cz"])
    with pytest.raises(ValueError, match="pick names not found"):
        read_edf(path, pick=["Nope"])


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

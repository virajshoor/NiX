"""Minimal EDF/BDF writer used only to build test fixtures.

It is deliberately small: fixed header field widths, whole-second records, and
no annotation channels unless requested.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_EDF_DIGITAL = (-32768, 32767)
_BDF_DIGITAL = (-8388608, 8388607)


def _field(value: str, width: int) -> bytes:
    encoded = value.encode("ascii")
    if len(encoded) > width:
        raise ValueError(f"header field {value!r} exceeds {width} bytes")
    return encoded.ljust(width, b" ")


def write_edf(
    path: Path,
    data: np.ndarray,
    sfreq: float,
    channel_names: list[str],
    *,
    bdf: bool = False,
    annotation: bool = False,
    record_duration: float = 1.0,
    phys_min: float = -500.0,
    phys_max: float = 500.0,
) -> Path:
    """Write ``data`` (channels, samples) as an EDF (or BDF) file."""
    data = np.asarray(data, dtype=np.float64)
    n_channels, n_samples = data.shape
    samples_per_record = int(round(sfreq * record_duration))
    if samples_per_record <= 0:
        raise ValueError("record_duration must give a positive whole sample count")
    n_records = int(np.ceil(n_samples / samples_per_record))
    padded = np.zeros((n_channels, n_records * samples_per_record))
    padded[:, :n_samples] = data

    labels = list(channel_names)
    n_signals = n_channels
    if annotation:
        labels = labels + ["EDF Annotations"]
        n_signals += 1
    header_bytes = 256 * (n_signals + 1)
    dig_min, dig_max = _BDF_DIGITAL if bdf else _EDF_DIGITAL

    header = bytearray()
    header += _field("255" if bdf else "0", 8)
    header += _field("X X X X", 80)
    header += _field("NiX test recording", 80)
    header += _field("01.01.24", 8)
    header += _field("00.00.00", 8)
    header += _field(str(header_bytes), 8)
    header += _field("", 44)
    header += _field(str(n_records), 8)
    header += _field(f"{record_duration:g}", 8)
    header += _field(str(n_signals), 4)

    def add_field(column: list[str], width: int) -> None:
        for value in column:
            header.extend(_field(value, width))

    # EDF stores header fields column-major: all labels, then all transducers, etc.
    add_field(labels, 16)
    add_field([""] * n_signals, 80)
    add_field(["uV" if not label.endswith("Annotations") else "" for label in labels], 8)
    add_field([f"{phys_min:g}"] * n_signals, 8)
    add_field([f"{phys_max:g}"] * n_signals, 8)
    add_field([str(dig_min)] * n_signals, 8)
    add_field([str(dig_max)] * n_signals, 8)
    add_field([""] * n_signals, 80)
    add_field(
        [str(samples_per_record if not label.endswith("Annotations") else 0) for label in labels],
        8,
    )
    add_field([""] * n_signals, 32)
    assert len(header) == header_bytes, (len(header), header_bytes)

    scale = (dig_max - dig_min) / (phys_max - phys_min)
    payload = bytearray()
    for record in range(n_records):
        for index in range(n_channels):
            segment = padded[index, record * samples_per_record : (record + 1) * samples_per_record]
            digital = np.clip(np.round((segment - phys_min) * scale + dig_min), dig_min, dig_max)
            digital = digital.astype(np.int64)
            if bdf:
                unsigned = (digital & 0xFFFFFF).astype(np.uint32)
                interleaved = np.stack(
                    [(unsigned >> shift) & 0xFF for shift in (0, 8, 16)], axis=1
                ).astype(np.uint8)
                payload += interleaved.tobytes()
            else:
                payload += digital.astype("<i2").tobytes()
        if annotation:
            continue

    path.write_bytes(bytes(header) + bytes(payload))
    return path

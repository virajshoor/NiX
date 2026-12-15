"""EDF and BDF reader.

Implements the fixed-header, 16-bit (EDF) and 24-bit (BDF) European Data
Format used by most clinical and research EEG exports. Annotation channels
(``EDF Annotations`` / ``BDF Annotations``) are dropped; only signal channels
are returned, scaled to their physical units.

Reference: Kemp et al., "European data format 'plus' (EDF+)", Clinical
Neurophysiology 114 (2003).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nix.recording import Recording

_ANNOTATION_LABELS = {"edf annotations", "bdf annotations"}


def _read_ascii(blob: bytes) -> str:
    return blob.decode("ascii", errors="replace").strip()


def _parse_header(blob: bytes) -> dict:
    if len(blob) < 256:
        raise ValueError("file is too short to contain an EDF/BDF header")
    version = _read_ascii(blob[0:8])
    if version not in ("0", "255", "1", "2"):
        raise ValueError(f"not an EDF/BDF file (version field {version!r})")
    try:
        header_bytes = int(_read_ascii(blob[184:192]))
        n_records = int(_read_ascii(blob[236:244]))
        record_duration = float(_read_ascii(blob[244:252]))
        n_signals = int(_read_ascii(blob[252:256]))
    except ValueError as exc:
        raise ValueError(f"malformed EDF/BDF header: {exc}") from None
    if n_signals <= 0:
        raise ValueError("EDF/BDF header declares no signals")
    if header_bytes != 256 * (n_signals + 1):
        raise ValueError(f"header size {header_bytes} does not match {n_signals} signals")
    if len(blob) < header_bytes:
        raise ValueError("file is shorter than its declared header")

    offset = 256
    field_sizes = [16, 80, 8, 8, 8, 8, 8, 80, 8, 32]
    # EDF stores header fields column-major: every signal's label, then every
    # signal's transducer field, and so on.
    fields: list[list[str]] = [[] for _ in range(n_signals)]
    for size in field_sizes:
        for index in range(n_signals):
            fields[index].append(_read_ascii(blob[offset : offset + size]))
            offset += size

    def column(index: int) -> list[str]:
        return [entry[index] for entry in fields]

    try:
        phys_min = [float(v) for v in column(3)]
        phys_max = [float(v) for v in column(4)]
        dig_min = [float(v) for v in column(5)]
        dig_max = [float(v) for v in column(6)]
        samples_per_record = [int(v) for v in column(8)]
    except ValueError as exc:
        raise ValueError(f"malformed EDF/BDF signal header: {exc}") from None

    return {
        "version": version,
        "labels": column(0),
        "phys_dim": column(2),
        "phys_min": phys_min,
        "phys_max": phys_max,
        "dig_min": dig_min,
        "dig_max": dig_max,
        "samples_per_record": samples_per_record,
        "header_bytes": header_bytes,
        "n_records": n_records,
        "record_duration": record_duration,
        "n_signals": n_signals,
    }


def _decode_int24(raw: np.ndarray) -> np.ndarray:
    """Decode little-endian signed 24-bit integers stored as (n, 3) uint8."""
    values = (
        raw[:, 0].astype(np.int32)
        | (raw[:, 1].astype(np.int32) << 8)
        | (raw[:, 2].astype(np.int32) << 16)
    )
    negative = values >= (1 << 23)
    values[negative] -= 1 << 24
    return values


def _read_digital(blob: bytes, header: dict, is_bdf: bool) -> np.ndarray:
    bytes_per_sample = 3 if is_bdf else 2
    samples_per_record = header["samples_per_record"]
    record_samples = int(sum(samples_per_record))
    record_bytes = record_samples * bytes_per_sample

    payload = blob[header["header_bytes"] :]
    n_records = header["n_records"]
    available = len(payload) // record_bytes if record_bytes else 0
    if n_records < 0:
        n_records = available
    elif n_records == 0:
        n_records = available
    if n_records > available:
        raise ValueError(f"file declares {n_records} data records but only {available} are present")
    if n_records == 0:
        raise ValueError("EDF/BDF file contains no data records")

    flat_bytes = np.frombuffer(payload[: n_records * record_bytes], dtype=np.uint8)
    records = flat_bytes.reshape(n_records, record_samples, bytes_per_sample)
    flat = records.reshape(-1, bytes_per_sample)
    if is_bdf:
        return _decode_int24(flat)
    return flat.view("<i2").astype(np.int32).ravel()


def read_edf(
    path: str | Path, *, channel_names: list[str] | tuple[str, ...] | None = None
) -> Recording:
    """Read an EDF or BDF file into a :class:`Recording`."""
    path = Path(path)
    is_bdf = path.suffix.lower() == ".bdf"
    # Read once: the header parser only inspects the first 256-byte blocks, but
    # the data payload is needed in full anyway.
    blob = path.read_bytes()
    header = _parse_header(blob[:65536])

    if is_bdf and header["version"] != "255":
        raise ValueError("BDF files must use header version 255")

    labels = header["labels"]
    keep = [i for i, label in enumerate(labels) if label.strip().lower() not in _ANNOTATION_LABELS]
    if not keep:
        raise ValueError("EDF/BDF file contains no signal channels")

    sfreqs = {header["samples_per_record"][i] / header["record_duration"] for i in keep}
    if len(sfreqs) != 1:
        raise ValueError("channels have differing sampling rates, which NiX does not support yet")
    sfreq = sfreqs.pop()

    digital = _read_digital(blob, header, is_bdf)
    n_records = digital.size // int(sum(header["samples_per_record"]))
    digital = digital.reshape(n_records, int(sum(header["samples_per_record"])))

    channels = []
    names = []
    offset = 0
    for index in keep:
        count = header["samples_per_record"][index]
        block = digital[:, offset : offset + count].ravel()
        offset += count
        dmin, dmax = header["dig_min"][index], header["dig_max"][index]
        pmin, pmax = header["phys_min"][index], header["phys_max"][index]
        if dmax == dmin:
            physical = np.zeros_like(block, dtype=np.float64)
        else:
            physical = (block - dmin) * (pmax - pmin) / (dmax - dmin) + pmin
        channels.append(physical)
        # BCI2000-style exports pad short labels with trailing dots ("Fp1.").
        names.append(labels[index].strip().rstrip(".") or f"ch{index}")

    data = np.vstack(channels)
    unit = header["phys_dim"][keep[0]].strip() or "uV"
    if channel_names is not None:
        requested = [channel_names] if isinstance(channel_names, str) else list(channel_names)
        if len(requested) != data.shape[0]:
            raise ValueError(f"got {len(requested)} channel names for {data.shape[0]} channels")
        names = [str(n) for n in requested]

    return Recording(data=data, sfreq=sfreq, channel_names=tuple(names), unit=unit)

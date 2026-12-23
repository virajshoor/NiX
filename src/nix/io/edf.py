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
    # Real BioSemi BDF files start with byte 0xFF followed by ASCII "BIOSEMI"
    # instead of ASCII "255"; both spellings identify a BDF header.
    if blob[0:1] == b"\xff" and blob[1:8].decode("ascii", errors="replace").strip() == "BIOSEMI":
        version = "255"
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
    if not np.isfinite(record_duration) or record_duration <= 0:
        raise ValueError(f"invalid EDF/BDF record duration {record_duration!r}")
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


def _read_digital(
    blob: bytes, header: dict, is_bdf: bool, keep: list[int]
) -> tuple[np.ndarray, int]:
    """Decode only the kept channels directly into a ``(len(keep), n_samples)`` float64 array."""
    bytes_per_sample = 3 if is_bdf else 2
    samples_per_record = header["samples_per_record"]
    record_samples = int(sum(samples_per_record))
    record_bytes = record_samples * bytes_per_sample

    payload = memoryview(blob)[header["header_bytes"] :]
    n_records = header["n_records"]
    available = len(payload) // record_bytes if record_bytes else 0
    if n_records <= 0:
        n_records = available
    if n_records > available:
        raise ValueError(f"file declares {n_records} data records but only {available} are present")
    if n_records == 0:
        raise ValueError("EDF/BDF file contains no data records")

    uniform_spr = samples_per_record[keep[0]]
    offsets = np.cumsum([0, *samples_per_record[:-1]])
    flat_bytes = np.frombuffer(payload[: n_records * record_bytes], dtype=np.uint8)
    records = flat_bytes.reshape(n_records, record_samples, bytes_per_sample)

    out = np.empty((len(keep), n_records * uniform_spr), dtype=np.float64)
    for out_i, index in enumerate(keep):
        start = int(offsets[index])
        count = samples_per_record[index]
        raw_ch = records[:, start : start + count, :]
        if is_bdf:
            digital_ch = _decode_int24(raw_ch.reshape(-1, 3))
        else:
            digital_ch = np.ascontiguousarray(raw_ch).view("<i2").ravel()
        dmin, dmax = header["dig_min"][index], header["dig_max"][index]
        pmin, pmax = header["phys_min"][index], header["phys_max"][index]
        if dmax == dmin:
            out[out_i].fill(0.0)
        else:
            scale = (pmax - pmin) / (dmax - dmin)
            np.subtract(digital_ch, dmin, out=out[out_i])
            out[out_i] *= scale
            out[out_i] += pmin
    return out, n_records


def _normalize_label(label: str) -> str:
    """Normalise a channel label for ``pick`` matching."""
    return label.strip().rstrip(".").lower()


def _apply_pick(
    keep: list[int], labels: list[str], pick: list[str] | tuple[str, ...] | str
) -> list[int]:
    """Restrict ``keep`` to channels whose name is listed in ``pick``."""
    requested = [pick] if isinstance(pick, str) else list(pick)
    wanted = {_normalize_label(str(name)) for name in requested}
    selected = [i for i in keep if _normalize_label(labels[i]) in wanted]
    found = {_normalize_label(labels[i]) for i in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"pick names not found in file: {missing}")
    return selected


def read_edf(
    path: str | Path,
    *,
    is_bdf: bool | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
    pick: str | list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Read an EDF or BDF file into a :class:`Recording`.

    ``pick`` selects a subset of channels by name (case-insensitive, trailing
    dots ignored) before the uniform sampling-rate check, so files that mix
    sampling rates can still be read one rate at a time.
    """
    path = Path(path)
    if is_bdf is None:
        is_bdf = path.suffix.lower() == ".bdf"
    # Read once: the header parser only inspects the first 256-byte blocks, but
    # the data payload is needed in full anyway. Pass the whole blob: headers
    # of files with more than 255 signals exceed the 64 KiB slices that older
    # readers assumed were sufficient.
    blob = path.read_bytes()
    header = _parse_header(blob)

    if is_bdf and header["version"] != "255":
        raise ValueError("BDF files must use header version 255")

    labels = header["labels"]
    keep = [i for i, label in enumerate(labels) if label.strip().lower() not in _ANNOTATION_LABELS]
    if not keep:
        raise ValueError("EDF/BDF file contains no signal channels")
    if pick is not None:
        keep = _apply_pick(keep, labels, pick)
        if not keep:
            raise ValueError("EDF/BDF file contains no signal channels")

    sfreqs = {header["samples_per_record"][i] / header["record_duration"] for i in keep}
    if len(sfreqs) != 1:
        raise ValueError("channels have differing sampling rates, which NiX does not support yet")
    sfreq = sfreqs.pop()

    data, _ = _read_digital(blob, header, is_bdf, keep)
    del blob

    # BCI2000-style exports pad short labels with trailing dots ("Fp1.").
    names = [labels[index].strip().rstrip(".") or f"ch{index}" for index in keep]
    unit = header["phys_dim"][keep[0]].strip() or "uV"
    if channel_names is not None:
        requested = [channel_names] if isinstance(channel_names, str) else list(channel_names)
        if len(requested) != data.shape[0]:
            raise ValueError(f"got {len(requested)} channel names for {data.shape[0]} channels")
        names = [str(n) for n in requested]

    return Recording(data=data, sfreq=sfreq, channel_names=tuple(names), unit=unit)

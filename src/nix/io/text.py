"""Delimited-text adapter (CSV / TSV).

The file is read as samples x channels: one row per time point, one column per
channel. An optional leading time column (named ``time``, ``t``, ``timestamp``,
``seconds``, or ``sec``) is used to derive the sampling rate and is not treated
as a signal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nix.recording import Recording

_TIME_COLUMN_NAMES = {"time", "t", "timestamp", "seconds", "sec", "time_s", "time (s)"}


def _split_lines(text: str) -> list[str]:
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        lines.append(line)
    if not lines:
        raise ValueError("file contains no data rows")
    return lines


def _is_number(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _parse_table(lines: list[str], delimiter: str | None) -> tuple[list[str] | None, np.ndarray]:
    if delimiter is None:
        sample = lines[0]
        delimiter = "\t" if sample.count("\t") > sample.count(",") else ","
    header: list[str] | None = None
    body = lines
    first_fields = [f.strip() for f in lines[0].split(delimiter)]
    if not all(_is_number(f) for f in first_fields if f):
        header = first_fields
        body = lines[1:]
    if not body:
        raise ValueError("file has a header but no data rows")
    try:
        arr = np.loadtxt(body, delimiter=delimiter, comments=None, dtype=np.float64, ndmin=2)
        if header is not None and arr.shape[1] != len(header):
            raise ValueError("column mismatch")
        return header, arr
    except ValueError:
        pass
    rows = []
    for lineno, line in enumerate(body, start=2):
        fields = [f.strip() for f in line.split(delimiter)]
        if header is not None and len(fields) != len(header):
            raise ValueError(
                f"row {lineno} has {len(fields)} fields but the header has {len(header)}"
            )
        try:
            rows.append([float(f) for f in fields])
        except ValueError as exc:
            raise ValueError(f"non-numeric value on row {lineno}: {exc}") from None
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise ValueError("rows have inconsistent column counts")
    return header, np.asarray(rows, dtype=np.float64)


def read_text(
    path: str | Path,
    *,
    delimiter: str | None = None,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Read a delimited-text recording. Values are assumed to be in microvolts."""
    path = Path(path)
    header, table = _parse_table(_split_lines(path.read_text(encoding="utf-8-sig")), delimiter)

    if channel_names is None:
        names: list[str] | None = None
    elif isinstance(channel_names, str):
        names = [channel_names]
    else:
        names = list(channel_names)
    times: np.ndarray | None = None
    if header is not None:
        normalized = [h.strip().lower() for h in header]
        if normalized and normalized[0] in _TIME_COLUMN_NAMES:
            times = table[:, 0]
            header = header[1:]
            table = table[:, 1:]
        if names is None:
            names = [h.strip() or f"ch{i}" for i, h in enumerate(header)]
    elif names is None:
        names = [f"ch{i}" for i in range(table.shape[1])]

    if names is not None and len(names) != table.shape[1]:
        raise ValueError(f"got {len(names)} channel names for {table.shape[1]} data columns")

    derived_sfreq = None
    if times is not None:
        deltas = np.diff(times)
        if times.size < 2 or np.any(deltas <= 0):
            raise ValueError("time column must be strictly increasing with at least two samples")
        median_dt = float(np.median(deltas))
        if np.max(np.abs(deltas - median_dt)) > 0.01 * median_dt:
            raise ValueError("time column is not uniformly sampled")
        derived_sfreq = 1.0 / median_dt

    if sfreq is None:
        sfreq = derived_sfreq
    if sfreq is None:
        raise ValueError("sampling rate unknown: pass sfreq= or include a leading time column")
    if derived_sfreq is not None and abs(derived_sfreq - sfreq) > 0.01 * sfreq:
        raise ValueError(f"sfreq={sfreq} conflicts with the time column ({derived_sfreq:.4g} Hz)")

    data = np.ascontiguousarray(table.T)
    return Recording(data=data, sfreq=float(sfreq), channel_names=tuple(names or []), unit="uV")

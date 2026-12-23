"""Shared helpers for input adapters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

FORMATS: tuple[str, ...] = (
    "csv",
    "tsv",
    "npy",
    "npz",
    "edf",
    "bdf",
    "mat",
    "set",
    "fif",
    "vhdr",
)

_EXTENSION_MAP: dict[str, str] = {
    ".csv": "csv",
    ".tsv": "tsv",
    ".txt": "csv",
    ".npy": "npy",
    ".npz": "npz",
    ".edf": "edf",
    ".bdf": "bdf",
    ".mat": "mat",
    ".set": "set",
    ".fif": "fif",
    ".vhdr": "vhdr",
}


def detect_format(path: Path, fmt: str | None = None) -> str:
    """Resolve the input format from an explicit name or the file extension."""
    if fmt is not None:
        fmt = fmt.lower().lstrip(".")
        if fmt not in FORMATS:
            raise ValueError(f"unsupported format {fmt!r}; expected one of {FORMATS}")
        return fmt
    suffix = path.suffix.lower()
    try:
        return _EXTENSION_MAP[suffix]
    except KeyError:
        raise ValueError(
            f"cannot infer a format from {path.name!r}; pass fmt= one of {FORMATS}"
        ) from None


def as_matrix(data: np.ndarray) -> np.ndarray:
    """Normalise array-shaped input to ``(channels, samples)``."""
    if data.ndim == 1:
        return data[np.newaxis, :]
    if data.ndim != 2:
        raise ValueError(f"expected 1-D or 2-D data, got shape {data.shape}")
    return data


def resolve_names(
    names: list[str] | tuple[str, ...] | np.ndarray | None, n_channels: int
) -> tuple[str, ...]:
    """Resolve optional channel names, generating ``ch0..chN`` when absent."""
    if names is None:
        return tuple(f"ch{i}" for i in range(n_channels))
    decoded: list[str] = []
    for item in np.asarray(names, dtype=object).ravel():
        if isinstance(item, (bytes, np.bytes_)):
            decoded.append(item.decode("utf-8", errors="replace"))
        else:
            decoded.append(str(item))
    resolved = tuple(decoded)
    if len(resolved) != n_channels:
        raise ValueError(f"got {len(resolved)} channel names for {n_channels} channels")
    return resolved

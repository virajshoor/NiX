"""NumPy adapters (``.npy`` and ``.npz``).

``.npy`` must hold a 2-D array shaped ``(channels, samples)`` or a 1-D array for
a single channel. ``.npz`` archives must contain ``data`` and may contain
``sfreq``, ``channel_names``, and ``unit``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nix.io.base import as_matrix, resolve_names
from nix.recording import Recording


def _extract_scalar_float(raw: np.ndarray) -> float:
    flat = np.asarray(raw).ravel()
    if flat.size != 1:
        raise ValueError(f"expected scalar sfreq, got shape {np.asarray(raw).shape}")
    return float(flat[0])


def _extract_scalar_str(raw: np.ndarray) -> str:
    flat = np.asarray(raw).ravel()
    if flat.size != 1:
        raise ValueError(f"expected scalar unit, got shape {np.asarray(raw).shape}")
    value = flat[0]
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="replace")
    return str(value)


def read_numpy(
    path: str | Path,
    *,
    fmt: str | None = None,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    path = Path(path)
    is_npy = (fmt == "npy") if fmt is not None else (path.suffix.lower() == ".npy")
    if is_npy:
        raw = as_matrix(np.load(path, allow_pickle=False))
        data = np.ascontiguousarray(raw, dtype=np.float64)
        stored_sfreq = None
        stored_names = None
        unit = "uV"
    else:
        with np.load(path, allow_pickle=False) as archive:
            if "data" not in archive:
                raise ValueError(f"{path.name} must contain a 'data' array")
            raw = as_matrix(archive["data"])
            data = np.ascontiguousarray(raw, dtype=np.float64)
            stored_sfreq = _extract_scalar_float(archive["sfreq"]) if "sfreq" in archive else None
            stored_names = archive["channel_names"] if "channel_names" in archive else None
            unit = _extract_scalar_str(archive["unit"]) if "unit" in archive else "uV"

    if sfreq is None:
        sfreq = stored_sfreq
    if sfreq is None:
        raise ValueError("sampling rate unknown: pass sfreq= or store 'sfreq' in the .npz")
    if channel_names is None:
        channel_names = stored_names
    return Recording(
        data=data,
        sfreq=float(sfreq),
        channel_names=resolve_names(channel_names, data.shape[0]),
        unit=unit,
    )

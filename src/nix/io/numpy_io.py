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


def read_numpy(
    path: str | Path,
    *,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        data = as_matrix(np.load(path, allow_pickle=False))
        stored_sfreq = None
        stored_names = None
        unit = "uV"
    else:
        with np.load(path, allow_pickle=False) as archive:
            if "data" not in archive:
                raise ValueError(f"{path.name} must contain a 'data' array")
            data = as_matrix(np.asarray(archive["data"], dtype=np.float64))
            stored_sfreq = float(archive["sfreq"]) if "sfreq" in archive else None
            stored_names = archive["channel_names"] if "channel_names" in archive else None
            unit = str(archive["unit"]) if "unit" in archive else "uV"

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

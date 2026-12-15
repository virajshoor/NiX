"""EEGLAB ``.set`` adapter.

EEGLAB stores MATLAB v5 files (read with ``scipy.io.loadmat``) containing a
``(channels, samples)`` ``data`` array, ``srate``, and optional ``chanlocs``.
MAT v7.3 (HDF5) files and files that keep samples in an external ``.fdt``
companion are not supported yet and produce a clear error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from nix.io.base import as_matrix, resolve_names
from nix.io.mat import _scalar
from nix.recording import Recording


def _channel_names(contents: dict, n_channels: int) -> tuple[str, ...] | None:
    chanlocs = contents.get("chanlocs")
    if chanlocs is None:
        return None
    try:
        entries = np.asarray(chanlocs).ravel()
        if entries.dtype.names is None or "labels" not in entries.dtype.names:
            return None
        names = []
        for entry in entries:
            label = np.asarray(entry["labels"]).ravel()
            names.append(str(label[0]) if label.size else "")
    except (TypeError, ValueError, IndexError):
        return None
    if len(names) != n_channels or not all(names):
        return None
    return tuple(names)


def read_eeglab(
    path: str | Path,
    *,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Read an EEGLAB ``.set`` file into a :class:`Recording`."""
    path = Path(path)
    try:
        contents = loadmat(path)
    except NotImplementedError:
        raise ValueError(
            "MATLAB v7.3 (HDF5) .set files are not supported; export as v7 or .npy"
        ) from None
    except Exception as exc:  # scipy raises several types for malformed files
        raise ValueError(f"cannot read {path.name} as an EEGLAB file: {exc}") from None

    data = contents.get("data")
    if data is None:
        raise ValueError(f"{path.name} has no 'data' array")
    array = np.asarray(data, dtype=np.float64)
    if array.size == 0:
        raise ValueError(
            f"{path.name} keeps samples in an external .fdt file, which is not supported yet"
        )
    matrix = as_matrix(array)

    if sfreq is None:
        sfreq = _scalar(contents.get("srate"))
    if sfreq is None:
        raise ValueError("sampling rate unknown: pass sfreq= or store 'srate' in the .set file")

    stored_names = _channel_names(contents, matrix.shape[0])
    if channel_names is None:
        channel_names = stored_names
    return Recording(
        data=matrix,
        sfreq=float(sfreq),
        channel_names=resolve_names(channel_names, matrix.shape[0]),
        unit="uV",
    )

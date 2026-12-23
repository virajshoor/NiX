"""MATLAB ``.mat`` adapter.

Arrays are read with ``scipy.io.loadmat`` (MAT v4/v5/v7). NiX follows the NumPy
convention: ``(channels, samples)``. MATLAB v7.3 (HDF5-based) files are not
supported yet and produce a clear error.

The sampling rate is taken from ``sfreq``/``srate`` when present in the file,
otherwise it must be supplied.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from nix.io.base import as_matrix, resolve_names
from nix.recording import Recording

_SFREQ_KEYS = ("sfreq", "srate", "fs", "sampling_rate")


def _scalar(value) -> float | None:
    array = np.asarray(value).ravel()
    if array.size == 1 and array.dtype.kind in "iuf":
        return float(array[0])
    return None


def read_mat(
    path: str | Path,
    *,
    variable: str | None = None,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    path = Path(path)
    var_names = [variable, *_SFREQ_KEYS] if variable is not None else None
    try:
        contents = loadmat(path, variable_names=var_names)
    except NotImplementedError:
        raise ValueError(
            "MATLAB v7.3 (HDF5) files are not supported; save as v7 or export to .npy"
        ) from None
    except Exception as exc:  # scipy raises several types for malformed files
        raise ValueError(f"cannot read {path.name} as a MATLAB file: {exc}") from None

    numeric = {
        key: value
        for key, value in contents.items()
        if not key.startswith("__")
        and isinstance(value, np.ndarray)
        and value.dtype.kind in "iuf"
        and value.ndim in (1, 2)
        and value.size > 1  # exclude scalar metadata such as srate
    }
    if variable is not None:
        if variable not in numeric:
            raise ValueError(f"variable {variable!r} not found; available: {sorted(numeric)}")
        data = numeric[variable]
    else:
        if not numeric:
            raise ValueError(f"{path.name} contains no numeric arrays")
        if len(numeric) > 1:
            raise ValueError(
                f"{path.name} contains multiple numeric arrays {sorted(numeric)}; pass variable="
            )
        data = next(iter(numeric.values()))

    if sfreq is None:
        for key in _SFREQ_KEYS:
            if key in contents:
                sfreq = _scalar(contents[key])
                if sfreq is not None:
                    break
    if sfreq is None:
        raise ValueError("sampling rate unknown: pass sfreq= or store 'sfreq'/'srate'")

    matrix = as_matrix(np.array(data, dtype=np.float64, order="C"))
    del contents, numeric, data
    return Recording(
        data=matrix,
        sfreq=float(sfreq),
        channel_names=resolve_names(channel_names, matrix.shape[0]),
        unit="uV",
    )

"""EEGLAB ``.set`` adapter.

EEGLAB stores MATLAB v5 files (read with ``scipy.io.loadmat``) containing a
``(channels, samples)`` ``data`` array, ``srate``, and optional ``chanlocs``.
When ``data`` holds a filename (or an empty array), the samples are loaded from
the companion ``.fdt`` file: raw little-endian float32 in column-major
(Fortran) order, shaped ``(nbchan, pnts)``.
MAT v7.3 (HDF5) files are not supported and produce a clear error.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from nix.io.base import as_matrix, resolve_names
from nix.io.mat import _scalar
from nix.recording import Recording

_FDT_ITEM_BYTES = np.dtype("<f4").itemsize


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


def _read_fdt(path: Path, fdt_path: Path, contents: dict) -> np.ndarray:
    """Load an external ``.fdt`` companion file shaped ``(nbchan, pnts)``."""
    nbchan = _scalar(contents.get("nbchan"))
    pnts = _scalar(contents.get("pnts"))
    if nbchan is None or pnts is None:
        raise ValueError(
            f"{path.name} keeps samples in an external .fdt file but 'nbchan'/'pnts' "
            "metadata is missing"
        )
    try:
        n_channels, n_samples = int(round(nbchan)), int(round(pnts))
    except (ValueError, OverflowError):
        raise ValueError(f"{path.name} has invalid .fdt dimensions ({nbchan}, {pnts})") from None
    if n_channels <= 0 or n_samples <= 0 or float(n_channels) != nbchan or float(n_samples) != pnts:
        raise ValueError(f"{path.name} declares invalid .fdt dimensions ({nbchan}, {pnts})")
    if not fdt_path.exists():
        raise ValueError(f"external .fdt file not found: {fdt_path}")
    expected = n_channels * n_samples * _FDT_ITEM_BYTES
    actual = fdt_path.stat().st_size
    if actual != expected:
        raise ValueError(
            f"external .fdt file {fdt_path} has {actual} bytes, expected {expected} "
            f"({n_channels} channels x {n_samples} samples x {_FDT_ITEM_BYTES} bytes)"
        )
    samples = np.fromfile(fdt_path, dtype="<f4")
    return np.array(
        samples.reshape((n_channels, n_samples), order="F"), dtype=np.float64, order="C"
    )


def read_eeglab(
    path: str | Path,
    *,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Read an EEGLAB ``.set`` file (and its optional ``.fdt`` data) into a :class:`Recording`."""
    path = Path(path)
    try:
        contents = loadmat(path, variable_names=["data", "srate", "chanlocs", "nbchan", "pnts"])
    except NotImplementedError:
        raise ValueError(
            "MATLAB v7.3 (HDF5) .set files are not supported; export as v7 or .npy"
        ) from None
    except Exception as exc:  # scipy raises several types for malformed files
        raise ValueError(f"cannot read {path.name} as an EEGLAB file: {exc}") from None

    data = contents.get("data")
    if data is None:
        raise ValueError(f"{path.name} has no 'data' array")
    array = np.asarray(data)
    if array.dtype.kind in "SU" and array.size > 0:
        # EEGLAB stores the companion filename as a MATLAB char array.
        filename = "".join(str(part) for part in array.ravel()).strip()
        fdt_path = Path(filename)
        if not fdt_path.is_absolute():
            fdt_path = path.parent / fdt_path
        matrix = _read_fdt(path, fdt_path, contents)
    elif array.size == 0:
        # An empty 'data' array points at the companion .fdt next to the .set.
        matrix = _read_fdt(path, path.with_suffix(".fdt"), contents)
    else:
        matrix = as_matrix(np.array(array, dtype=np.float64, order="C"))

    if sfreq is None:
        sfreq = _scalar(contents.get("srate"))
    if sfreq is None:
        raise ValueError("sampling rate unknown: pass sfreq= or store 'srate' in the .set file")

    stored_names = _channel_names(contents, matrix.shape[0])
    del contents
    if channel_names is None:
        channel_names = stored_names
    return Recording(
        data=matrix,
        sfreq=float(sfreq),
        channel_names=resolve_names(channel_names, matrix.shape[0]),
        unit="uV",
    )

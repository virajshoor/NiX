"""Input adapters.

Supported today: delimited text (CSV/TSV), NumPy ``.npy``/``.npz``, EDF/BDF,
EEGLAB ``.set`` (+ ``.fdt``), BrainVision ``.vhdr``, and MATLAB ``.mat``
(v4-v7). Each adapter returns a :class:`nix.recording.Recording` and never
mutates the source file.
"""

from __future__ import annotations

from pathlib import Path

from nix.io.base import FORMATS, detect_format
from nix.io.brainvision import read_brainvision
from nix.io.edf import read_edf
from nix.io.eeglab import read_eeglab
from nix.io.fif import read_fif
from nix.io.mat import read_mat
from nix.io.numpy_io import read_numpy
from nix.io.text import read_text
from nix.recording import Recording


def read_recording(
    path: str | Path,
    *,
    fmt: str | None = None,
    sfreq: float | None = None,
    channel_names: list[str] | tuple[str, ...] | None = None,
    delimiter: str | None = None,
    variable: str | None = None,
) -> Recording:
    """Read ``path`` into a :class:`Recording`.

    ``fmt`` defaults to inference from the file extension. ``sfreq`` is required
    for text and NumPy inputs unless the file carries a time column or sampling
    rate. ``variable`` selects an array inside a ``.mat`` file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"recording not found: {path}")
    fmt = detect_format(path, fmt)
    if fmt in ("csv", "tsv"):
        return read_text(
            path,
            delimiter=delimiter or ("," if fmt == "csv" else "\t"),
            sfreq=sfreq,
            channel_names=channel_names,
        )
    if fmt in ("npy", "npz"):
        return read_numpy(path, fmt=fmt, sfreq=sfreq, channel_names=channel_names)
    if fmt in ("edf", "bdf"):
        return read_edf(path, is_bdf=(fmt == "bdf"), channel_names=channel_names)
    if fmt == "mat":
        return read_mat(path, variable=variable, sfreq=sfreq, channel_names=channel_names)
    if fmt == "set":
        return read_eeglab(path, sfreq=sfreq, channel_names=channel_names)
    if fmt == "fif":
        return read_fif(path, channel_names=channel_names)
    if fmt == "vhdr":
        return read_brainvision(path, channel_names=channel_names)
    raise ValueError(f"unsupported format {fmt!r}; expected one of {FORMATS}")


__all__ = [
    "FORMATS",
    "detect_format",
    "read_brainvision",
    "read_edf",
    "read_eeglab",
    "read_fif",
    "read_mat",
    "read_numpy",
    "read_recording",
    "read_text",
]

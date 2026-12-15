"""MNE ``.fif`` adapter (optional).

MNE is not a required dependency. Importing this module is cheap; the import
happens only when a ``.fif`` file is actually read. Install with
``pip install mne``. MNE stores samples in volts, so data is converted to
microvolts to match NiX's default amplitude thresholds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nix.recording import Recording


def read_fif(
    path: str | Path,
    *,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Read a MNE ``.fif`` recording into a :class:`Recording`."""
    try:
        import mne
    except ImportError as exc:
        raise ValueError("reading .fif requires MNE; install it with 'pip install mne'") from exc
    path = Path(path)
    try:
        raw = mne.io.read_raw_fif(str(path), preload=True, verbose="ERROR")
    except Exception as exc:  # MNE raises several types for malformed files
        raise ValueError(f"cannot read {path.name} as a MNE file: {exc}") from None
    data = np.asarray(raw.get_data(), dtype=np.float64) * 1e6
    names = tuple(str(name) for name in raw.ch_names)
    if channel_names is not None:
        requested = [channel_names] if isinstance(channel_names, str) else list(channel_names)
        if len(requested) != data.shape[0]:
            raise ValueError(f"got {len(requested)} channel names for {data.shape[0]} channels")
        names = tuple(str(name) for name in requested)
    return Recording(
        data=data,
        sfreq=float(raw.info["sfreq"]),
        channel_names=names,
        unit="uV",
    )

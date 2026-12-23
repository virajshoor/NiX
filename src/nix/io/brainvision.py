"""BrainVision Core Data Format (``.vhdr``/``.eeg``) reader.

Pure-Python parser for BrainVision Recorder headers. Supports ``BINARY`` data
in ``MULTIPLEXED`` and ``VECTORIZED`` orientation, little-endian
``IEEE_FLOAT_32`` and ``INT_16`` samples, per-channel ``Resolution`` scaling,
and sampling intervals given in microseconds. Marker (``.vmrk``) files are not
parsed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nix.recording import Recording

_BINARY_DTYPES: dict[str, np.dtype] = {
    "IEEE_FLOAT_32": np.dtype("<f4"),
    "INT_16": np.dtype("<i2"),
}
_ORIENTATIONS = ("MULTIPLEXED", "VECTORIZED")


def _parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Parse an INI-style BrainVision header into ``{section: {key: value}}``."""
    sections: dict[str, dict[str, str]] = {}
    current = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current = stripped[1:-1].strip()
            sections.setdefault(current, {})
            continue
        key, sep, value = stripped.partition("=")
        if sep:
            sections.setdefault(current, {})[key.strip()] = value.strip()
    return sections


def read_brainvision(
    path: str | Path,
    *,
    channel_names: list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Read a BrainVision ``.vhdr`` header (and its ``.eeg`` data file).

    Returns a :class:`Recording` scaled into physical units.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")
    sections = _parse_ini(text)

    common = sections.get("Common Infos", {})
    binary = sections.get("Binary Infos", {})
    channel_infos = sections.get("Channel Infos", {})

    def _common_get(key: str, default: str = "") -> str:
        if key in common:
            return common[key]
        return binary.get(key, default)

    data_format = _common_get("DataFormat").upper()
    if data_format != "BINARY":
        raise ValueError(f"unsupported BrainVision DataFormat {data_format!r}; expected 'BINARY'")

    data_file_name = common.get("DataFile", "").strip()
    if not data_file_name:
        raise ValueError("BrainVision header has no DataFile entry in [Common Infos]")
    data_file = Path(data_file_name)
    if not data_file.is_absolute():
        data_file = path.parent / data_file

    orientation = _common_get("DataOrientation", "MULTIPLEXED").upper()
    if orientation not in _ORIENTATIONS:
        raise ValueError(
            f"unsupported BrainVision DataOrientation {orientation!r}; "
            f"expected one of {_ORIENTATIONS}"
        )

    binary_format = binary.get("BinaryFormat", "").upper()
    if binary_format not in _BINARY_DTYPES:
        raise ValueError(
            f"unsupported BrainVision BinaryFormat {binary_format!r}; "
            f"expected one of {sorted(_BINARY_DTYPES)}"
        )

    raw_n_channels = _common_get("NumberOfChannels")
    try:
        n_channels = int(raw_n_channels)
    except ValueError:
        raise ValueError("BrainVision header has no valid NumberOfChannels entry") from None
    if n_channels <= 0:
        raise ValueError(f"BrainVision header declares {n_channels} channels")

    raw_interval = _common_get("SamplingInterval")
    try:
        sampling_interval = float(raw_interval)
    except ValueError:
        raise ValueError("BrainVision header has no valid SamplingInterval entry") from None
    if not np.isfinite(sampling_interval) or sampling_interval <= 0:
        raise ValueError(f"invalid BrainVision SamplingInterval {sampling_interval!r}")
    sfreq = 1e6 / sampling_interval

    names: list[str] = []
    resolutions: list[float] = []
    units: list[str] = []
    for index in range(1, n_channels + 1):
        entry = channel_infos.get(f"Ch{index}", "")
        parts = [part.strip() for part in entry.split(",")]
        if not parts:
            parts = [""]
        names.append(parts[0] or f"ch{index - 1}")
        if len(parts) > 2 and parts[2]:
            try:
                resolution = float(parts[2])
            except ValueError:
                raise ValueError(f"invalid Resolution {parts[2]!r} for channel Ch{index}") from None
            if not np.isfinite(resolution) or resolution == 0:
                raise ValueError(f"invalid Resolution {parts[2]!r} for channel Ch{index}")
        else:
            resolution = 1.0
        resolutions.append(resolution)
        units.append(parts[3] if len(parts) > 3 and parts[3] else "uV")

    dtype = _BINARY_DTYPES[binary_format]
    if not data_file.exists():
        raise ValueError(f"BrainVision data file not found: {data_file}")
    file_size = data_file.stat().st_size
    if file_size % dtype.itemsize:
        raise ValueError(
            f"BrainVision data file {data_file} has {file_size} bytes, not a multiple of "
            f"{dtype.itemsize}"
        )
    n_values = file_size // dtype.itemsize
    if n_values % n_channels:
        raise ValueError(
            f"BrainVision data file {data_file} has {n_values} values, not divisible by "
            f"{n_channels} channels"
        )
    n_samples = n_values // n_channels
    if n_samples == 0:
        raise ValueError(f"BrainVision data file {data_file} contains no samples")

    raw = np.fromfile(data_file, dtype=dtype)
    matrix: np.ndarray
    if orientation == "VECTORIZED":
        matrix = np.array(raw.reshape((n_channels, n_samples)), dtype=np.float64, order="C")
    else:
        matrix = np.array(raw.reshape((n_samples, n_channels)).T, dtype=np.float64, order="C")
    del raw
    scale = np.asarray(resolutions, dtype=np.float64)
    matrix *= scale[:, np.newaxis]

    def _norm_unit(u: str) -> str:
        low = u.strip().lower()
        return "uv" if low in {"uv", "µv", "μv"} else low

    distinct_units = {_norm_unit(u) for u in units}
    if len(distinct_units) > 1:
        raise ValueError(
            f"BrainVision channels have differing units {sorted(set(units))}; "
            "mixed channel units are not supported"
        )

    if channel_names is not None:
        requested = [channel_names] if isinstance(channel_names, str) else list(channel_names)
        if len(requested) != matrix.shape[0]:
            raise ValueError(f"got {len(requested)} channel names for {matrix.shape[0]} channels")
        names = [str(n) for n in requested]

    return Recording(
        data=matrix,
        sfreq=sfreq,
        channel_names=tuple(names),
        unit=units[0],
    )

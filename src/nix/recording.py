"""In-memory representation of an EEG recording."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Recording:
    """A multichannel recording sampled at a constant rate.

    ``data`` is shaped ``(n_channels, n_samples)``. Amplitude units are carried
    as metadata only; NiX never rescales the signal.
    """

    data: np.ndarray
    sfreq: float
    channel_names: tuple[str, ...]
    unit: str = "uV"

    def __post_init__(self) -> None:
        raw = np.asarray(self.data)
        if np.iscomplexobj(raw) or raw.dtype == np.bool_:
            raise ValueError(f"data must be real numeric values, got dtype {raw.dtype}")
        data = np.asarray(raw, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError(f"data must be 2-D (channels, samples), got shape {data.shape}")
        if data.shape[0] == 0 or data.shape[1] == 0:
            raise ValueError("recording must have at least one channel and one sample")
        if not np.all(np.isfinite(data)):
            raise ValueError("recording contains non-finite samples")
        sfreq = float(self.sfreq)
        if not np.isfinite(sfreq) or sfreq <= 0:
            raise ValueError(f"sfreq must be a positive number, got {self.sfreq!r}")
        if isinstance(self.channel_names, str):
            names = (self.channel_names,)
        else:
            names = tuple(str(n) for n in self.channel_names)
        if len(names) != data.shape[0]:
            raise ValueError(f"got {len(names)} channel names for {data.shape[0]} channels")
        if len(set(names)) != len(names):
            raise ValueError(f"channel names must be unique, got {names!r}")
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "sfreq", sfreq)
        object.__setattr__(self, "channel_names", names)

    @property
    def n_channels(self) -> int:
        return self.data.shape[0]

    @property
    def n_samples(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        """Recording length in seconds."""
        return self.n_samples / self.sfreq

    @property
    def times(self) -> np.ndarray:
        """Sample times in seconds."""
        return np.arange(self.n_samples) / self.sfreq

    def channel_index(self, name: str) -> int:
        try:
            return self.channel_names.index(name)
        except ValueError:
            raise KeyError(f"unknown channel {name!r}; available: {self.channel_names}") from None

    def select(self, names: tuple[str, ...] | list[str] | str) -> Recording:
        """Return a new recording containing only ``names``, in that order."""
        if isinstance(names, str):
            names = (names,)
        idx = [self.channel_index(n) for n in names]
        return Recording(
            data=self.data[idx, :],
            sfreq=self.sfreq,
            channel_names=tuple(self.channel_names[i] for i in idx),
            unit=self.unit,
        )

    def slice(self, start_s: float, stop_s: float | None = None) -> Recording:
        """Return a time slice; label times are then relative to ``start_s``."""
        start_s = float(start_s)
        if not np.isfinite(start_s) or start_s < 0:
            raise ValueError(f"start_s must be a non-negative number, got {start_s!r}")
        stop_s = self.duration if stop_s is None else float(stop_s)
        if not np.isfinite(stop_s) or stop_s <= start_s:
            raise ValueError(f"stop_s must be greater than start_s, got {stop_s!r}")
        first = int(round(start_s * self.sfreq))
        last = min(self.n_samples, int(round(stop_s * self.sfreq)))
        if first >= last:
            raise ValueError(f"slice [{start_s}, {stop_s}] s contains no samples")
        return Recording(
            data=np.array(self.data[:, first:last], dtype=np.float64, order="C", copy=True),
            sfreq=self.sfreq,
            channel_names=self.channel_names,
            unit=self.unit,
        )

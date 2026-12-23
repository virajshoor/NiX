"""Exports for downstream tooling.

BIDS ``events.tsv`` is dependency-free. MNE annotations are created lazily so
that MNE remains an optional dependency; install it with ``pip install mne``.
``recording_from_mne`` never imports MNE at all and works with any duck-typed
``Raw``-like object.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from nix.labels import ArtifactLabel
from nix.recording import Recording

_EVENTS_COLUMNS = (
    "onset",
    "duration",
    "trial_type",
    "family",
    "kind",
    "channels",
    "confidence",
    "detector",
)


def labels_to_bids_events(labels: list[ArtifactLabel]) -> str:
    """Render labels as a BIDS-compatible ``events.tsv`` document.

    ``trial_type`` is ``family_kind``; the remaining columns carry NiX-specific
    detail and are permitted as extra BIDS columns.
    """
    lines = ["\t".join(_EVENTS_COLUMNS)]
    for label in labels:
        lines.append(
            "\t".join(
                (
                    f"{label.start:.6f}",
                    f"{label.duration:.6f}",
                    f"{label.family}_{label.kind}",
                    label.family,
                    label.kind,
                    ",".join(label.channels),
                    f"{label.confidence:.4f}",
                    label.detector,
                )
            )
        )
    return "\n".join(lines) + "\n"


def write_bids_events(path: str | Path, labels: list[ArtifactLabel]) -> Path:
    """Write labels as BIDS ``events.tsv`` and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(labels_to_bids_events(labels), encoding="utf-8")
    return path


def labels_to_mne_annotations(labels: list[ArtifactLabel]) -> Any:
    """Return ``mne.Annotations`` for the labels.

    Raises :class:`ImportError` with an install hint when MNE is missing.
    """
    try:
        import mne
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "MNE is not installed; install it with 'pip install mne' to export annotations"
        ) from exc
    return mne.Annotations(
        onset=[label.start for label in labels],
        duration=[label.duration for label in labels],
        description=[f"{label.family}/{label.kind}" for label in labels],
        orig_time=None,
    )


def recording_from_mne(
    raw: Any,
    *,
    picks: str | list[str] | tuple[str, ...] | None = None,
) -> Recording:
    """Build a :class:`Recording` from an MNE ``Raw`` object.

    MNE stores EEG in Volts while NiX expects microvolts, so the data are
    scaled by ``1e6``. MNE is never imported, so any duck-typed object
    exposing ``get_data()``, ``info["sfreq"]``, and ``ch_names`` works.
    ``picks`` selects a subset of channels; channel names are resolved from
    ``picks`` directly when it is given.
    """
    missing: list[str] = []
    if not callable(getattr(raw, "get_data", None)):
        missing.append("get_data()")
    info: Any = getattr(raw, "info", None)
    try:
        sfreq = float(info["sfreq"])
    except (KeyError, TypeError, ValueError):
        missing.append("info['sfreq']")
        sfreq = 0.0
    if not hasattr(raw, "ch_names"):
        missing.append("ch_names")
    if missing:
        raise ValueError(f"raw does not look like an MNE Raw object; missing {', '.join(missing)}")
    if picks is not None:
        raw_data = np.array(raw.get_data(picks=picks), dtype=np.float64, order="C")
        if raw_data.ndim != 2:
            raise ValueError(
                f"raw.get_data(picks=...) must return a 2-D array, got shape {raw_data.shape}"
            )
        n_selected = raw_data.shape[0]
        if isinstance(picks, str):
            if picks in raw.ch_names and n_selected == 1:
                channel_names: tuple[str, ...] = (picks,)
            elif callable(getattr(raw, "copy", None)) and callable(getattr(raw, "pick", None)):
                channel_names = tuple(raw.copy().pick(picks).ch_names)
            else:
                channel_names = (picks,)
        elif all(isinstance(p, (int, np.integer)) and not isinstance(p, bool) for p in picks):
            channel_names = tuple(raw.ch_names[int(p)] for p in picks)
        elif callable(getattr(raw, "copy", None)) and callable(getattr(raw, "pick", None)):
            if (
                all(isinstance(p, str) and p in raw.ch_names for p in picks)
                and len(picks) == n_selected
            ):
                channel_names = tuple(str(p) for p in picks)
            else:
                channel_names = tuple(raw.copy().pick(list(picks)).ch_names)
        else:
            channel_names = tuple(str(p) for p in picks)
    else:
        raw_data = np.array(raw.get_data(), dtype=np.float64, order="C")
        channel_names = tuple(raw.ch_names)
    raw_data *= 1e6
    return Recording(
        data=raw_data,
        sfreq=sfreq,
        channel_names=channel_names,
        unit="uV",
    )


__all__ = [
    "labels_to_bids_events",
    "labels_to_mne_annotations",
    "recording_from_mne",
    "write_bids_events",
]

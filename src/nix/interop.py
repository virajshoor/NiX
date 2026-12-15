"""Exports for downstream tooling.

BIDS ``events.tsv`` is dependency-free. MNE annotations are created lazily so
that MNE remains an optional dependency; install it with ``pip install mne``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nix.labels import ArtifactLabel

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


__all__ = ["labels_to_bids_events", "labels_to_mne_annotations", "write_bids_events"]

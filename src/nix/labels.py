"""The artifact-label schema.

A label says *what* was detected, *where* (time span), and *on which channels*,
together with a confidence and the evidence that produced it. Labels are
descriptive: consuming code decides whether to review, exclude, or ignore the
flagged span.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nix.recording import Recording

FAMILIES: tuple[str, ...] = ("eye", "muscle", "motion", "fault")

FAMILY_DESCRIPTIONS: dict[str, str] = {
    "eye": "Ocular activity such as blinks and saccades.",
    "muscle": "EMG contamination from jaw, face, or neck tension.",
    "motion": "Head or cable movement, electrode pops, and abrupt jumps.",
    "fault": "Recording faults: flat, clipped, drifting, or noisy channels.",
}

SCHEMA_VERSION: str = "1.0"
"""Version of the JSON envelope schema produced by :func:`labels_to_envelope`."""


@dataclass(frozen=True)
class ArtifactLabel:
    """One artifact observation on one or more channels.

    ``start`` and ``end`` are seconds from the beginning of the recording and
    satisfy ``0 <= start < end``. ``channels`` are names from the source
    recording. ``evidence`` holds the detector's numeric support for the label
    and is JSON-serialisable.
    """

    family: str
    kind: str
    start: float
    end: float
    channels: tuple[str, ...]
    confidence: float
    detector: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}; expected one of {FAMILIES}")
        if not self.kind:
            raise ValueError("kind must be a non-empty string")
        start, end = float(self.start), float(self.end)
        if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and end > start):
            raise ValueError(f"invalid span: start={start}, end={end}")
        if isinstance(self.channels, str):
            channels = (self.channels,)
        else:
            channels = tuple(str(c) for c in self.channels)
        if not channels:
            raise ValueError("a label must reference at least one channel")
        confidence = float(self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {confidence}")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "evidence", copy.deepcopy(dict(self.evidence)))

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "kind": self.kind,
            "start": round(self.start, 6),
            "end": round(self.end, 6),
            "channels": list(self.channels),
            "confidence": round(self.confidence, 4),
            "detector": self.detector,
            "evidence": _jsonable(self.evidence),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ArtifactLabel:
        return cls(
            family=payload["family"],
            kind=payload["kind"],
            start=payload["start"],
            end=payload["end"],
            channels=tuple(payload["channels"]),
            confidence=payload["confidence"],
            detector=payload["detector"],
            evidence=payload.get("evidence") or {},
        )


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and tuples into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _jsonable(value.item())
        return [_jsonable(v) for v in value]
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def merge_labels(labels: list[ArtifactLabel], *, max_gap: float = 0.15) -> list[ArtifactLabel]:
    """Merge same-kind labels on the same channels separated by ``max_gap`` seconds.

    Detectors emit per-window or per-channel observations; merging produces
    contiguous events that are easier to review. Confidence is the maximum of
    the merged labels and ``evidence["merged_windows"]`` records how many were
    combined.
    """
    if not math.isfinite(max_gap) or max_gap < 0:
        raise ValueError("max_gap must be a finite non-negative number")

    ordered = sorted(labels, key=lambda lab: (lab.family, lab.kind, lab.start, lab.channels))
    merged: list[ArtifactLabel] = []
    # Only the most recent label with a given key can accept a merge, so a
    # dictionary replaces the quadratic scan over the output list.
    latest: dict[tuple[str, str, tuple[str, ...]], int] = {}
    for label in ordered:
        key = (label.family, label.kind, label.channels)
        index = latest.get(key)
        if index is not None:
            target = merged[index]
            if label.start - target.end <= max_gap:
                merged_windows = int(target.evidence.get("merged_windows", 1)) + int(
                    label.evidence.get("merged_windows", 1)
                )
                evidence = copy.deepcopy(target.evidence)
                evidence.update(
                    {
                        k: copy.deepcopy(v)
                        for k, v in label.evidence.items()
                        if k not in evidence and k != "merged_windows"
                    }
                )
                evidence["merged_windows"] = merged_windows
                merged[index] = ArtifactLabel(
                    family=target.family,
                    kind=target.kind,
                    start=min(target.start, label.start),
                    end=max(target.end, label.end),
                    channels=target.channels,
                    confidence=max(target.confidence, label.confidence),
                    detector=target.detector,
                    evidence=evidence,
                )
                continue
        latest[key] = len(merged)
        merged.append(label)
    return sorted(merged, key=lambda lab: (lab.start, lab.family, lab.kind))


def _validate_families(
    families: tuple[str, ...] | list[str] | str | None,
) -> tuple[str, ...] | None:
    """Normalise a ``families`` filter and reject unknown family names."""
    if families is None:
        return None
    selected = (families,) if isinstance(families, str) else tuple(families)
    unknown = [family for family in selected if family not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown family {unknown[0]!r}; expected one of {FAMILIES}")
    return selected


def artifact_mask(
    rec: Recording,
    labels: list[ArtifactLabel],
    *,
    families: tuple[str, ...] | list[str] | str | None = None,
    per_channel: bool = True,
) -> np.ndarray:
    """Return a boolean mask marking the samples covered by ``labels``.

    Each label's ``[start, end)`` seconds map to sample indices
    ``[floor(start * sfreq), ceil(end * sfreq))``, clipped to
    ``[0, rec.n_samples]``. Only channels present in ``rec.channel_names`` are
    marked; labels referencing other channels are ignored. With
    ``per_channel=False`` the result is 1-D and marks every sample flagged on
    any channel. ``rec.data`` is never modified.
    """
    selected = _validate_families(families)
    shape: tuple[int, ...] = (rec.n_channels, rec.n_samples) if per_channel else (rec.n_samples,)
    mask = np.zeros(shape, dtype=bool)
    index_by_name = {name: i for i, name in enumerate(rec.channel_names)}
    duration = rec.duration
    for lab in labels:
        if selected is not None and lab.family not in selected:
            continue
        start_s = max(0.0, min(lab.start, duration))
        end_s = max(0.0, min(lab.end, duration))
        if end_s <= start_s:
            continue
        first = min(max(math.floor(start_s * rec.sfreq + 1e-9), 0), rec.n_samples)
        last = min(max(math.ceil(end_s * rec.sfreq - 1e-9), 0), rec.n_samples)
        if last <= first:
            last = min(first + 1, rec.n_samples)
        if last <= first:
            continue
        indices = [index_by_name[name] for name in lab.channels if name in index_by_name]
        if not indices:
            continue
        if per_channel:
            if len(indices) == 1:
                mask[indices[0], first:last] = True
            else:
                mask[indices, first:last] = True
        else:
            mask[first:last] = True
    return mask


def clean_intervals(
    rec: Recording,
    labels: list[ArtifactLabel],
    *,
    families: tuple[str, ...] | list[str] | str | None = None,
    min_duration_s: float = 0.0,
) -> list[tuple[float, float]]:
    """Return the label-free spans of ``rec`` as ``(start, end)`` seconds.

    The union of all matching label spans (clipped to the recording) is
    subtracted from ``[0.0, rec.duration]``. The result is sorted and
    non-overlapping, and intervals shorter than ``min_duration_s`` seconds are
    dropped.
    """
    if not math.isfinite(min_duration_s) or min_duration_s < 0:
        raise ValueError(
            f"min_duration_s must be a finite non-negative number, got {min_duration_s!r}"
        )
    selected = _validate_families(families)
    duration = rec.duration
    spans: list[tuple[float, float]] = []
    for lab in labels:
        if selected is not None and lab.family not in selected:
            continue
        start = max(0.0, min(lab.start, duration))
        end = max(0.0, min(lab.end, duration))
        if end > start:
            spans.append((start, end))
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    intervals: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in merged:
        gap = start - cursor
        if gap > 0 and gap >= min_duration_s:
            intervals.append((cursor, start))
        cursor = end
    if duration - cursor >= min_duration_s and cursor < duration:
        intervals.append((cursor, duration))
    return intervals


def labels_to_envelope(
    rec: Recording,
    labels: list[ArtifactLabel],
    *,
    config: Any | None = None,
    nix_version: str | None = None,
) -> dict[str, Any]:
    """Serialise labels with recording metadata as a versioned JSON envelope."""
    if nix_version is None:
        try:
            from nix import __version__ as nix_version
        except ImportError:  # pragma: no cover - the nix package always exists
            nix_version = "1.0.0"
    envelope: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "nix_version": nix_version,
        "recording": {
            "n_channels": rec.n_channels,
            "n_samples": rec.n_samples,
            "sfreq": rec.sfreq,
            "duration": round(rec.duration, 6),
            "channel_names": list(rec.channel_names),
            "unit": rec.unit,
        },
        "labels": [lab.to_dict() for lab in labels],
    }
    if config is not None:
        envelope["config"] = config.to_dict() if hasattr(config, "to_dict") else config
    return envelope


def labels_to_envelope_json(
    rec: Recording,
    labels: list[ArtifactLabel],
    *,
    config: Any | None = None,
    nix_version: str | None = None,
) -> str:
    """Return the versioned envelope as indented, JSON-serialisable text."""
    envelope = labels_to_envelope(rec, labels, config=config, nix_version=nix_version)
    return json.dumps(envelope, indent=2, sort_keys=True)


def labels_to_json(labels: list[ArtifactLabel], **kwargs: Any) -> str:
    """Serialise labels as a JSON array, newest schema version first."""
    return json.dumps([lab.to_dict() for lab in labels], indent=2, sort_keys=True, **kwargs)


def labels_from_json(text: str) -> list[ArtifactLabel]:
    """Parse labels from a bare JSON array or a versioned envelope object.

    Bare arrays ``[...]`` (the historical format) are fully supported; newer
    files use an envelope ``{"schema_version": ..., "labels": [...]}``.
    """
    payload = json.loads(text)
    if isinstance(payload, list):
        return [ArtifactLabel.from_dict(item) for item in payload]
    if isinstance(payload, dict) and "schema_version" in payload and "labels" in payload:
        version = str(payload["schema_version"])
        if not version.startswith("1."):
            raise ValueError(f"unsupported envelope schema_version {version!r}; expected '1.x'")
        nested = payload["labels"]
        if not isinstance(nested, list):
            raise ValueError("envelope 'labels' must be a JSON array of label objects")
        return [ArtifactLabel.from_dict(item) for item in nested]
    raise ValueError(
        "expected a JSON array of labels or an envelope object with "
        "'schema_version' and 'labels' keys"
    )

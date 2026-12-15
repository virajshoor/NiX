"""The artifact-label schema.

A label says *what* was detected, *where* (time span), and *on which channels*,
together with a confidence and the evidence that produced it. Labels are
descriptive: consuming code decides whether to review, exclude, or ignore the
flagged span.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FAMILIES: tuple[str, ...] = ("eye", "muscle", "motion", "fault")

FAMILY_DESCRIPTIONS: dict[str, str] = {
    "eye": "Ocular activity such as blinks and saccades.",
    "muscle": "EMG contamination from jaw, face, or neck tension.",
    "motion": "Head or cable movement, electrode pops, and abrupt jumps.",
    "fault": "Recording faults: flat, clipped, drifting, or noisy channels.",
}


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
        if not (start >= 0 and end > start):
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
        object.__setattr__(self, "evidence", dict(self.evidence))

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
            evidence=payload.get("evidence", {}),
        )


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and tuples into JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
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
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")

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
            if label.start - target.end <= max_gap and label.start >= target.start - max_gap:
                evidence = dict(target.evidence)
                evidence.update({k: v for k, v in label.evidence.items() if k not in evidence})
                evidence["merged_windows"] = int(evidence.get("merged_windows", 1)) + int(
                    label.evidence.get("merged_windows", 1)
                )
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


def labels_to_json(labels: list[ArtifactLabel], **kwargs: Any) -> str:
    """Serialise labels as a JSON array, newest schema version first."""
    return json.dumps([lab.to_dict() for lab in labels], indent=2, sort_keys=True, **kwargs)


def labels_from_json(text: str) -> list[ArtifactLabel]:
    payload = json.loads(text)
    if not isinstance(payload, list):
        raise ValueError("expected a JSON array of labels")
    return [ArtifactLabel.from_dict(item) for item in payload]

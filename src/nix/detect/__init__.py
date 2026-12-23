"""Artifact detection entry point.

Runs the rule-based detectors selected by :class:`DetectorConfig` and returns
merged, time-sorted labels. Detection never modifies the input recording.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

from nix.detect.config import DetectorConfig, EyeConfig, FaultConfig, MotionConfig, MuscleConfig
from nix.detect.eye import detect_eye
from nix.detect.faults import detect_faults
from nix.detect.motion import detect_motion
from nix.detect.muscle import detect_muscle
from nix.labels import FAMILIES, ArtifactLabel, merge_labels
from nix.recording import Recording

_Detector = Callable[[Recording, Any], list[ArtifactLabel]]
_DETECTORS: dict[str, _Detector] = {
    "eye": detect_eye,
    "muscle": detect_muscle,
    "motion": detect_motion,
    "fault": detect_faults,
}

_EXPLANATION_TOLERANCE_S = 0.05
_SUPPRESSED_FAULT_KINDS = frozenset({"flat", "clipping"})


def suppress_faulty_channels(labels: list[ArtifactLabel]) -> list[ArtifactLabel]:
    """Remove channels with flat or clipping faults from non-fault labels.

    Dead or saturated channels cannot carry valid ocular, muscle, or motion
    events; if no non-faulty channels remain on a label, the label is dropped.
    """
    faulty = {
        channel
        for lab in labels
        if lab.family == "fault" and lab.kind in _SUPPRESSED_FAULT_KINDS
        for channel in lab.channels
    }
    if not faulty:
        return list(labels)
    kept: list[ArtifactLabel] = []
    for lab in labels:
        if lab.family == "fault":
            kept.append(lab)
            continue
        remaining = tuple(channel for channel in lab.channels if channel not in faulty)
        if not remaining:
            continue
        if len(remaining) == len(lab.channels):
            kept.append(lab)
        else:
            kept.append(replace(lab, channels=remaining))
    return kept


def suppress_explained(labels: list[ArtifactLabel]) -> list[ArtifactLabel]:
    """Drop motion labels that a blink already explains.

    Blink onsets and offsets are steep enough to look like electrode pops. When
    a motion label overlaps an eye label on a shared channel, the eye label is
    the simpler explanation and the motion label is discarded.
    """
    eyes = [lab for lab in labels if lab.family == "eye"]
    eyes_by_channel: dict[str, list[tuple[float, float]]] = {}
    for eye in eyes:
        for channel in eye.channels:
            eyes_by_channel.setdefault(channel, []).append((eye.start, eye.end))
    kept = []
    for lab in labels:
        if lab.family == "motion" and any(
            lab.start <= end + _EXPLANATION_TOLERANCE_S
            and start <= lab.end + _EXPLANATION_TOLERANCE_S
            for channel in lab.channels
            for start, end in eyes_by_channel.get(channel, ())
        ):
            continue
        kept.append(lab)
    return kept


def detect_artifacts(
    rec: Recording,
    config: DetectorConfig | None = None,
    *,
    families: tuple[str, ...] | list[str] | str | None = None,
    merge: bool = True,
) -> list[ArtifactLabel]:
    """Detect artifacts in ``rec`` and return labels sorted by start time.

    ``families`` restricts detection to a subset of ``eye``, ``muscle``,
    ``motion``, and ``fault``.
    """
    config = config or DetectorConfig()
    if isinstance(families, str):
        families = (families,)
    selected = tuple(families) if families is not None else config.families
    unknown = [f for f in selected if f not in FAMILIES]
    if unknown:
        raise ValueError(f"unknown families {unknown}; expected a subset of {FAMILIES}")

    labels: list[ArtifactLabel] = []
    for family in selected:
        detector = _DETECTORS[family]
        labels.extend(detector(rec, getattr(config, family)))

    labels = suppress_faulty_channels(labels)
    labels = suppress_explained(labels)
    if merge:
        return merge_labels(labels, max_gap=config.merge_gap_s)
    return sorted(labels, key=lambda lab: (lab.start, lab.family, lab.kind))


__all__ = [
    "DetectorConfig",
    "EyeConfig",
    "FaultConfig",
    "MotionConfig",
    "MuscleConfig",
    "detect_artifacts",
    "suppress_explained",
    "suppress_faulty_channels",
]

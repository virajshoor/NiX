"""Motion and electrode-pop detection from abrupt sample-to-sample jumps.

A motion artifact (head movement, cable tug, electrode pop) shows up as a
derivative spike far outside a channel's own robust distribution. Coincident
spikes across channels are fused into a single event.
"""

from __future__ import annotations

import numpy as np

from nix.detect.config import MotionConfig
from nix.detect.utils import EPS, clip_confidence, robust_sigma
from nix.labels import ArtifactLabel
from nix.recording import Recording


def _group_indices(indices: np.ndarray, max_gap: int) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    splits = np.where(np.diff(indices) > max_gap)[0] + 1
    return np.split(indices, splits)


def detect_motion(rec: Recording, config: MotionConfig | None = None) -> list[ArtifactLabel]:
    config = config or MotionConfig()
    if rec.n_samples < 3:
        return []
    max_gap = max(1, int(round(config.max_gap_s * rec.sfreq)))

    candidates: list[dict] = []
    for channel_index, name in enumerate(rec.channel_names):
        diff = np.diff(rec.data[channel_index])
        sigma = max(float(robust_sigma(diff)), EPS)
        np.abs(diff, out=diff)
        diff /= sigma
        indices = np.flatnonzero(diff > config.z_threshold)
        for index_group in _group_indices(indices, max_gap):
            start = max(0.0, float(index_group[0]) / rec.sfreq)
            end = min(rec.duration, (float(index_group[-1]) + 1.0) / rec.sfreq)
            if end <= start:
                end = min(rec.duration, start + 1.0 / rec.sfreq)
            candidates.append(
                {
                    "channel": name,
                    "start": start,
                    "end": end,
                    "peak_z": float(np.max(diff[index_group])),
                }
            )
    if not candidates:
        return []

    candidates.sort(key=lambda e: (e["start"], e["end"]))
    groups: list[list[dict]] = [[candidates[0]]]
    current_end = candidates[0]["end"]
    for event in candidates[1:]:
        if event["start"] - current_end <= config.cluster_s:
            groups[-1].append(event)
            if event["end"] > current_end:
                current_end = event["end"]
        else:
            groups.append([event])
            current_end = event["end"]

    order = {name: i for i, name in enumerate(rec.channel_names)}
    labels = []
    for group in groups:
        channels = tuple(sorted({e["channel"] for e in group}, key=order.__getitem__))
        peak_z = max(e["peak_z"] for e in group)
        labels.append(
            ArtifactLabel(
                family="motion",
                kind="jump",
                start=min(e["start"] for e in group),
                end=max(e["end"] for e in group),
                channels=channels,
                confidence=clip_confidence(1.0 - np.exp(-peak_z / (4.0 * config.z_threshold))),
                detector="motion_derivative",
                evidence={
                    "peak_z": round(peak_z, 3),
                    "threshold": config.z_threshold,
                },
            )
        )
    return labels

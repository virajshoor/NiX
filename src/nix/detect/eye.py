"""Ocular-artifact detection (blinks and other large slow deflections).

Frontal channels are low-passed, and peaks exceeding a robust-sigma threshold
with a blink-like duration are reported. Detections on different frontal
channels that coincide in time are fused into one label.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from nix.detect.config import EyeConfig
from nix.detect.utils import clip_confidence, lowpass, robust_sigma
from nix.labels import ArtifactLabel
from nix.recording import Recording

_FRONTAL_PREFIXES = ("fp", "af", "f7", "f8", "f3", "f4", "fz", "f1", "f2", "fe")


def select_frontal_channels(rec: Recording) -> tuple[str, ...]:
    """Return frontal channels by name, or every channel if none match."""
    matches = tuple(
        name for name in rec.channel_names if name.strip().lower().startswith(_FRONTAL_PREFIXES)
    )
    return matches or rec.channel_names


def _channel_peaks(signal: np.ndarray, sfreq: float, config: EyeConfig, floor: float) -> list[dict]:
    sigma = float(robust_sigma(signal))
    threshold = max(config.sigma_threshold * sigma, floor)
    if threshold <= 0.0:
        return []
    min_width = max(1, int(round(config.min_duration_s * sfreq)))
    max_width = max(min_width + 1, int(round(config.max_duration_s * sfreq)))
    distance = max(1, int(round(config.min_duration_s * sfreq)))
    events = []
    for polarity in (1.0, -1.0):
        peaks, props = find_peaks(
            polarity * signal,
            height=threshold,
            distance=distance,
            width=(min_width, max_width),
        )
        if peaks.size == 0:
            continue
        widths = props["widths"]
        heights = props["peak_heights"]
        for peak, width, height in zip(peaks, widths, heights, strict=True):
            half = width / (2.0 * sfreq)
            center = peak / sfreq
            events.append(
                {
                    "center": center,
                    "start": max(0.0, center - half),
                    "end": center + half,
                    "amplitude": float(height),
                    "threshold": threshold,
                }
            )
    return events


def detect_eye(rec: Recording, config: EyeConfig | None = None) -> list[ArtifactLabel]:
    config = config or EyeConfig()
    if config.channels is None:
        channels = select_frontal_channels(rec)
    elif isinstance(config.channels, str):
        channels = (config.channels,)
    else:
        channels = tuple(config.channels)
    subset = rec.select(list(channels))

    cutoff = min(config.lowpass_hz, 0.45 * rec.sfreq)
    filtered = lowpass(subset.data, rec.sfreq, cutoff)
    is_microvolt = rec.unit.strip().lower() in {"uv", "µv", "μv"}
    floor = config.min_amplitude_uv if is_microvolt else 0.0

    candidates: list[dict] = []
    for index, name in enumerate(subset.channel_names):
        for event in _channel_peaks(filtered[index], rec.sfreq, config, floor):
            event["channel"] = name
            candidates.append(event)
    if not candidates:
        return []

    candidates.sort(key=lambda e: e["center"])
    groups: list[list[dict]] = [[candidates[0]]]
    for event in candidates[1:]:
        if event["center"] - groups[-1][-1]["center"] <= config.cluster_s:
            groups[-1].append(event)
        else:
            groups.append([event])

    order = {name: i for i, name in enumerate(rec.channel_names)}
    raw_labels = []
    for group in groups:
        group_channels = tuple(sorted({e["channel"] for e in group}, key=order.__getitem__))
        best = max(group, key=lambda e: e["amplitude"] / e["threshold"])
        confidence = clip_confidence(0.5 + 0.5 * (best["amplitude"] / best["threshold"] - 1.0))
        start = max(0.0, min(e["start"] for e in group))
        end = min(rec.duration, max(e["end"] for e in group))
        if end <= start:
            continue
        raw_labels.append(
            ArtifactLabel(
                family="eye",
                kind="blink",
                start=start,
                end=end,
                channels=group_channels,
                confidence=confidence,
                detector="eye_peak",
                evidence={
                    "peak_time_s": round(float(np.mean([e["center"] for e in group])), 4),
                    "amplitude": round(float(best["amplitude"]), 4),
                    "threshold": round(float(best["threshold"]), 4),
                },
            )
        )
    return _coalesce(raw_labels, max_gap=config.cluster_s)


def _coalesce(labels: list[ArtifactLabel], *, max_gap: float) -> list[ArtifactLabel]:
    """Fuse the same blink seen on different channel subsets into one label."""
    merged: list[ArtifactLabel] = []
    for label in sorted(labels, key=lambda lab: lab.start):
        if merged and label.start - merged[-1].end <= max_gap:
            previous = merged[-1]
            channels = tuple(dict.fromkeys(previous.channels + label.channels))
            merged[-1] = ArtifactLabel(
                family=previous.family,
                kind=previous.kind,
                start=previous.start,
                end=max(previous.end, label.end),
                channels=channels,
                confidence=max(previous.confidence, label.confidence),
                detector=previous.detector,
                evidence=previous.evidence,
            )
        else:
            merged.append(label)
    return merged

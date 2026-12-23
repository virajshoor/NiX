"""Ocular-artifact detection (blinks and other large slow deflections).

Frontal channels are low-passed, and peaks exceeding a robust-sigma threshold
with a blink-like duration are reported. Detections on different frontal
channels that coincide in time are fused into one label.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from nix.detect.config import EyeConfig
from nix.detect.utils import clip_confidence, lowpass, robust_sigma
from nix.labels import ArtifactLabel
from nix.recording import Recording

_FRONTAL_PREFIXES = ("fp", "af", "f7", "f8", "f3", "f4", "fz", "f1", "f2", "fe")
_EOG_HINTS = ("eog", "heog", "veog")


def select_frontal_channels(rec: Recording) -> tuple[str, ...]:
    """Return frontal channels by name, or every channel if none match."""
    matches = tuple(
        name for name in rec.channel_names if name.strip().lower().startswith(_FRONTAL_PREFIXES)
    )
    return matches or rec.channel_names


def select_eye_channels(rec: Recording) -> tuple[str, ...]:
    """Prefer dedicated EOG channels, then frontal channels, then everything."""
    eog = tuple(
        name
        for name in rec.channel_names
        if any(hint in name.strip().lower() for hint in _EOG_HINTS)
    )
    return eog or select_frontal_channels(rec)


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
        series = signal if polarity > 0 else -signal
        peaks, props = find_peaks(
            series,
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


def _saccade_events(
    signal: np.ndarray, sfreq: float, config: EyeConfig, floor: float
) -> list[dict]:
    """Detect sustained level shifts by comparing medians before and after.

    A rolling median baseline would follow a step and hide it, so instead each
    candidate compares a window ending at it with a window starting at it. A
    blink returns to baseline and cancels out; a saccade leaves an offset.
    """
    n_samples = signal.size
    window = max(3, int(round(0.4 * sfreq)))
    if window % 2 == 0:
        window += 1
    hop = max(1, int(round(0.05 * sfreq)))
    if n_samples < 2 * window + hop:
        return []

    # One rolling median gives every window; comparing the median centred one
    # half-window before and after each candidate yields the level shift.
    half = window // 2
    centered = median_filter(signal, size=window, mode="nearest")
    centers = np.arange(window, n_samples - window, hop)
    shifts = centered[centers + half] - centered[centers - half - 1]
    # Scale to the shift statistic, not to the raw signal: 1/f EEG has large
    # slow amplitude that would otherwise make the threshold unreachable.
    sigma = float(robust_sigma(shifts))
    threshold = max(config.saccade_sigma_threshold * sigma, floor)
    if threshold <= 0.0:
        return []
    flagged = np.abs(shifts) > threshold
    if not flagged.any():
        return []

    indices = np.flatnonzero(flagged)
    splits = np.where(np.diff(indices) > 1)[0] + 1
    events = []
    min_samples = max(1, int(round(config.saccade_min_duration_s * sfreq)))
    max_samples = max(min_samples + 1, int(round(config.saccade_max_duration_s * sfreq)))
    for group in np.split(indices, splits):
        start = int(centers[group[0]])
        stop = int(centers[group[-1]] + hop)
        if stop - start < min_samples or stop - start > max_samples:
            continue
        peak = float(np.max(np.abs(shifts[group])))
        events.append(
            {
                "start": start / sfreq,
                "end": stop / sfreq,
                "amplitude": peak,
                "threshold": threshold,
            }
        )
    return events


def detect_eye(rec: Recording, config: EyeConfig | None = None) -> list[ArtifactLabel]:
    config = config or EyeConfig()
    if config.channels is None:
        channels = select_eye_channels(rec)
    elif isinstance(config.channels, str):
        channels = (config.channels,)
    else:
        channels = tuple(config.channels)
    order = {name: i for i, name in enumerate(rec.channel_names)}
    for name in channels:
        if name not in order:
            raise KeyError(f"unknown channel {name!r}; available: {rec.channel_names}")

    cutoff = min(config.lowpass_hz, 0.45 * rec.sfreq)
    is_microvolt = rec.unit.strip().lower() in {"uv", "µv", "μv"}
    floor = config.min_amplitude_uv if is_microvolt else 0.0

    candidates: list[dict] = []
    saccades: list[ArtifactLabel] = []
    for name in channels:
        filtered = lowpass(rec.data[order[name]], rec.sfreq, cutoff)
        for event in _channel_peaks(filtered, rec.sfreq, config, floor):
            event["channel"] = name
            candidates.append(event)
        for event in _saccade_events(filtered, rec.sfreq, config, floor):
            confidence = clip_confidence(
                0.5 + 0.5 * (event["amplitude"] / event["threshold"] - 1.0)
            )
            saccades.append(
                ArtifactLabel(
                    family="eye",
                    kind="saccade",
                    start=max(0.0, event["start"]),
                    end=min(rec.duration, event["end"]),
                    channels=(name,),
                    confidence=confidence,
                    detector="eye_saccade",
                    evidence={
                        "amplitude": round(event["amplitude"], 4),
                        "threshold": round(event["threshold"], 4),
                    },
                )
            )

    raw_labels = []
    if candidates:
        candidates.sort(key=lambda e: e["center"])
        groups: list[list[dict]] = [[candidates[0]]]
        for event in candidates[1:]:
            if event["center"] - groups[-1][-1]["center"] <= config.cluster_s:
                groups[-1].append(event)
            else:
                groups.append([event])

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
                        "peak_time_s": round(sum(e["center"] for e in group) / len(group), 4),
                        "amplitude": round(float(best["amplitude"]), 4),
                        "threshold": round(float(best["threshold"]), 4),
                    },
                )
            )

    if saccades:
        saccades = _coalesce(saccades, max_gap=config.cluster_s)
        blinks = list(raw_labels)
        saccades = [
            label
            for label in saccades
            if not any(
                label.start <= blink.end + 0.05
                and blink.start <= label.end + 0.05
                and set(label.channels) & set(blink.channels)
                for blink in blinks
            )
        ]
        raw_labels.extend(saccades)
    return sorted(
        _coalesce(raw_labels, max_gap=config.cluster_s), key=lambda lab: (lab.start, lab.kind)
    )


def _coalesce(labels: list[ArtifactLabel], *, max_gap: float) -> list[ArtifactLabel]:
    """Fuse the same event seen on different channel subsets into one label."""
    merged: list[ArtifactLabel] = []
    for label in sorted(labels, key=lambda lab: lab.start):
        if merged and label.kind == merged[-1].kind and label.start - merged[-1].end <= max_gap:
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

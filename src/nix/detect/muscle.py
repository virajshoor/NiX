"""Muscle (EMG) detection from relative high-frequency power.

EMG contamination raises power above ~20 Hz. Each channel is scored per
half-second window by the ratio of 20-45 Hz power to 1-45 Hz power; sustained
windows above threshold become labels.
"""

from __future__ import annotations

import numpy as np

from nix.detect.config import MuscleConfig
from nix.detect.utils import EPS, clip_confidence, window_band_powers
from nix.labels import ArtifactLabel
from nix.recording import Recording


def _group_consecutive(indices: np.ndarray) -> list[np.ndarray]:
    if indices.size == 0:
        return []
    splits = np.where(np.diff(indices) > 1)[0] + 1
    return np.split(indices, splits)


def detect_muscle(rec: Recording, config: MuscleConfig | None = None) -> list[ArtifactLabel]:
    config = config or MuscleConfig()
    nyquist = rec.sfreq / 2.0
    if nyquist <= config.band_hz[0] + 5.0:
        return []
    high = min(config.band_hz[1], 0.9 * nyquist)
    low = min(config.band_hz[0], 0.8 * high)
    if high <= low + 1.0:
        return []
    ref_low = min(config.reference_band_hz[0], low)
    ref_high = min(config.reference_band_hz[1], 0.9 * nyquist)
    if ref_high <= ref_low + 1.0:
        return []

    times, ratios, powers = window_band_powers(
        rec.data,
        rec.sfreq,
        band=(low, high),
        reference=(ref_low, ref_high),
        window_s=config.window_s,
        hop_s=config.hop_s,
    )
    if times.size == 0:
        return []

    # A high band ratio alone is common in clean data. EMG also raises the
    # absolute power in the band, so require an outlier increase relative to
    # each channel's own baseline.
    log_power = np.log10(powers + EPS)
    baseline = np.median(log_power, axis=0)
    dev = np.abs(log_power - baseline)
    spread = np.maximum(1.4826 * np.median(dev, axis=0, overwrite_input=True), 1e-6)
    power_z = (log_power - baseline) / spread

    labels = []
    for channel_index, name in enumerate(rec.channel_names):
        channel_ratio = ratios[:, channel_index]
        channel_z = power_z[:, channel_index]
        flagged = np.flatnonzero(
            (channel_ratio > config.ratio_threshold) & (channel_z > config.power_z_threshold)
        )
        for group in _group_consecutive(flagged):
            if group.size < config.min_windows:
                continue
            start = float(times[group[0]])
            end = float(min(rec.duration, times[group[-1]] + config.window_s))
            if end <= start:
                continue
            peak_ratio = float(np.max(channel_ratio[group]))
            peak_z = float(np.max(channel_z[group]))
            confidence = clip_confidence(
                0.5
                + 0.25 * (peak_ratio / config.ratio_threshold - 1.0)
                + 0.25 * (peak_z / config.power_z_threshold - 1.0)
            )
            labels.append(
                ArtifactLabel(
                    family="muscle",
                    kind="emg",
                    start=start,
                    end=end,
                    channels=(name,),
                    confidence=confidence,
                    detector="muscle_bandpower",
                    evidence={
                        "band_hz": [round(low, 3), round(high, 3)],
                        "peak_ratio": round(peak_ratio, 4),
                        "peak_power_z": round(peak_z, 3),
                        "threshold": config.ratio_threshold,
                        "windows": int(group.size),
                    },
                )
            )
    return labels

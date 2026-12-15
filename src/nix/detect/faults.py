"""Channel-level recording-fault detection.

These labels describe a whole channel rather than an event: flat/disconnected
channels, amplifier saturation (clipping), slow drift, sustained high-frequency
noise, and grossly abnormal amplitude (poor contact).
"""

from __future__ import annotations

import numpy as np

from nix.detect.config import FaultConfig
from nix.detect.utils import EPS, band_power, clip_confidence, robust_sigma, welch_psd
from nix.labels import ArtifactLabel
from nix.recording import Recording


def _label(rec: Recording, kind: str, channel: str, confidence: float, evidence: dict):
    return ArtifactLabel(
        family="fault",
        kind=kind,
        start=0.0,
        end=rec.duration,
        channels=(channel,),
        confidence=confidence,
        detector="fault_channel",
        evidence=evidence,
    )


def detect_faults(rec: Recording, config: FaultConfig | None = None) -> list[ArtifactLabel]:
    config = config or FaultConfig()
    stds = np.std(rec.data, axis=1)
    median_std = float(np.median(stds)) if stds.size else 0.0
    labels: list[ArtifactLabel] = []

    nyquist = rec.sfreq / 2.0
    noise_high = min(config.noise_band_hz[1], 0.9 * nyquist)
    noise_low = min(config.noise_band_hz[0], 0.8 * noise_high)
    hf_ratios = np.zeros(rec.n_channels)
    if noise_high > noise_low + 1.0:
        for index in range(rec.n_channels):
            freqs, psd = welch_psd(rec.data[index][:, np.newaxis], rec.sfreq)
            total = float(band_power(freqs, psd, 1.0, noise_high)[0])
            high = float(band_power(freqs, psd, noise_low, noise_high)[0])
            hf_ratios[index] = high / max(total, EPS)
    median_hf_ratio = float(np.median(hf_ratios)) if hf_ratios.size else 0.0

    for index, name in enumerate(rec.channel_names):
        x = rec.data[index]
        ptp = float(np.ptp(x))
        std = float(stds[index])

        if ptp <= config.flat_ptp or (
            median_std > 0 and std < config.flat_relative_std * median_std
        ):
            labels.append(
                _label(
                    rec,
                    "flat",
                    name,
                    0.99,
                    {"peak_to_peak": round(ptp, 6), "std": round(std, 6)},
                )
            )
            continue

        max_frac = float(np.mean(x == x.max()))
        min_frac = float(np.mean(x == x.min()))
        clip_frac = max(max_frac, min_frac)
        if clip_frac >= config.clip_fraction:
            labels.append(
                _label(
                    rec,
                    "clipping",
                    name,
                    clip_confidence(clip_frac / (2.0 * config.clip_fraction)),
                    {"fraction_at_rail": round(clip_frac, 4)},
                )
            )

        times = np.arange(rec.n_samples) / rec.sfreq
        slope, intercept = np.polyfit(times, x, 1)
        trend_amplitude = abs(float(slope)) * rec.duration
        residual = x - (intercept + slope * times)
        residual_sigma = float(robust_sigma(residual))
        if residual_sigma > EPS and trend_amplitude > config.drift_sigmas * residual_sigma:
            labels.append(
                _label(
                    rec,
                    "drift",
                    name,
                    clip_confidence(trend_amplitude / (4.0 * config.drift_sigmas * residual_sigma)),
                    {
                        "trend_amplitude": round(trend_amplitude, 4),
                        "residual_sigma": round(residual_sigma, 4),
                    },
                )
            )

        if median_std > 0 and std > config.extreme_std_ratio * median_std:
            labels.append(
                _label(
                    rec,
                    "extreme_amplitude",
                    name,
                    clip_confidence(std / (2.0 * config.extreme_std_ratio * median_std)),
                    {"std": round(std, 4), "median_std": round(median_std, 4)},
                )
            )

        if noise_high > noise_low + 1.0:
            ratio = float(hf_ratios[index])
            # A channel is noisy relative to the rest of the montage, not just
            # in absolute terms: montages differ widely in baseline spectrum.
            relative = ratio > 2.0 * median_hf_ratio if rec.n_channels >= 3 else True
            if ratio > config.noise_ratio and relative:
                labels.append(
                    _label(
                        rec,
                        "high_frequency_noise",
                        name,
                        clip_confidence(ratio / (2.0 * config.noise_ratio)),
                        {
                            "hf_ratio": round(ratio, 4),
                            "median_hf_ratio": round(median_hf_ratio, 4),
                            "band_hz": [round(noise_low, 3), round(noise_high, 3)],
                        },
                    )
                )
    return labels

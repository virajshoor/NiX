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


def _linear_trend(data: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel least-squares slope and intercept, vectorised over channels."""
    centred = times - times.mean()
    denominator = float(centred @ centred)
    if denominator <= 0.0:
        zeros = np.zeros(data.shape[0])
        return zeros, zeros
    slopes = data @ centred / denominator
    intercepts = data.mean(axis=1) - slopes * times.mean()
    return slopes, intercepts


def detect_faults(rec: Recording, config: FaultConfig | None = None) -> list[ArtifactLabel]:
    config = config or FaultConfig()
    data = rec.data
    stds = np.std(data, axis=1)
    median_std = float(np.median(stds)) if stds.size else 0.0

    nyquist = rec.sfreq / 2.0
    noise_high = min(config.noise_band_hz[1], 0.9 * nyquist)
    noise_low = min(config.noise_band_hz[0], 0.8 * noise_high)
    hf_ratios = np.zeros(rec.n_channels)
    if noise_high > noise_low + 1.0:
        # One multi-channel Welch call instead of one per channel.
        freqs, psd = welch_psd(data.T, rec.sfreq)
        total = band_power(freqs, psd, 1.0, noise_high)
        high = band_power(freqs, psd, noise_low, noise_high)
        hf_ratios = high / np.maximum(total, EPS)
    median_hf_ratio = float(np.median(hf_ratios)) if hf_ratios.size else 0.0

    ptp = np.ptp(data, axis=1)
    max_frac = np.mean(data == data.max(axis=1, keepdims=True), axis=1)
    min_frac = np.mean(data == data.min(axis=1, keepdims=True), axis=1)
    clip_fracs = np.maximum(max_frac, min_frac)

    times = rec.times
    slopes, intercepts = _linear_trend(data, times)
    trend_amplitudes = np.abs(slopes) * rec.duration
    residual = data - (intercepts[:, np.newaxis] + slopes[:, np.newaxis] * times)
    residual_sigmas = np.asarray(robust_sigma(residual, axis=1), dtype=np.float64)
    residual_sigmas = np.atleast_1d(residual_sigmas)

    labels: list[ArtifactLabel] = []
    for index, name in enumerate(rec.channel_names):
        ptp_value = float(ptp[index])
        std = float(stds[index])
        residual_sigma = float(residual_sigmas[index])

        if ptp_value <= config.flat_ptp or (
            median_std > 0 and std < config.flat_relative_std * median_std
        ):
            labels.append(
                _label(
                    rec,
                    "flat",
                    name,
                    0.99,
                    {"peak_to_peak": round(ptp_value, 6), "std": round(std, 6)},
                )
            )
            continue

        clip_frac = float(clip_fracs[index])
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

        trend_amplitude = float(trend_amplitudes[index])
        # A perfectly linear channel has zero residual sigma; use EPS as the
        # scale so a pure ramp still counts as drift instead of dividing by zero.
        drift_scale = max(residual_sigma, EPS)
        if trend_amplitude > config.drift_sigmas * drift_scale:
            labels.append(
                _label(
                    rec,
                    "drift",
                    name,
                    clip_confidence(trend_amplitude / (4.0 * config.drift_sigmas * drift_scale)),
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

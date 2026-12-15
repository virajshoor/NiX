"""Channel-level recording-fault detection.

These labels describe a whole channel rather than an event: flat/disconnected
channels, amplifier saturation (clipping), slow drift, sustained high-frequency
noise, and grossly abnormal amplitude (poor contact).
"""

from __future__ import annotations

import numpy as np

from nix.detect.config import FaultConfig
from nix.detect.utils import (
    EPS,
    clip_confidence,
    robust_sigma,
    window_band_powers,
)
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
    hf_fractions = np.zeros(rec.n_channels)
    if noise_high > noise_low + 1.0:
        # Sustained noise must be present in most windows; a short EMG burst
        # averaged over the whole recording should not label the channel.
        _, window_ratios, _ = window_band_powers(
            data,
            rec.sfreq,
            band=(noise_low, noise_high),
            reference=(1.0, noise_high),
            window_s=config.noise_window_s,
            hop_s=config.noise_window_s / 2.0,
        )
        if window_ratios.size:
            hf_fractions = np.mean(window_ratios > config.noise_ratio, axis=0)
    median_hf_fraction = float(np.median(hf_fractions)) if hf_fractions.size else 0.0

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
    total_variances = np.var(data, axis=1)
    residual_variances = np.var(residual, axis=1)
    r_squared = np.where(
        total_variances > EPS,
        1.0 - residual_variances / np.maximum(total_variances, EPS),
        0.0,
    )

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
        drift_r2 = float(r_squared[index])
        # A step (electrode pop) also has a non-zero slope, but a linear trend
        # explains it poorly. Drift should be gradual, so require a good fit.
        if trend_amplitude > config.drift_sigmas * drift_scale and drift_r2 >= config.drift_min_r2:
            labels.append(
                _label(
                    rec,
                    "drift",
                    name,
                    clip_confidence(trend_amplitude / (4.0 * config.drift_sigmas * drift_scale)),
                    {
                        "trend_amplitude": round(trend_amplitude, 4),
                        "residual_sigma": round(residual_sigma, 4),
                        "r_squared": round(drift_r2, 4),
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
            fraction = float(hf_fractions[index])
            # A channel is noisy relative to the rest of the montage, not just
            # in absolute terms: montages differ widely in baseline spectrum.
            relative = fraction > 2.0 * median_hf_fraction if rec.n_channels >= 3 else True
            if fraction >= config.noise_min_fraction and relative:
                labels.append(
                    _label(
                        rec,
                        "high_frequency_noise",
                        name,
                        clip_confidence(fraction / (2.0 * config.noise_min_fraction)),
                        {
                            "hf_fraction": round(fraction, 4),
                            "median_hf_fraction": round(median_hf_fraction, 4),
                            "band_hz": [round(noise_low, 3), round(noise_high, 3)],
                        },
                    )
                )
    return labels

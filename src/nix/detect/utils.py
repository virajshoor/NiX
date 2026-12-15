"""Signal-processing helpers shared by the rule-based detectors."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, welch

EPS = 1e-12


def robust_sigma(x: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Median absolute deviation scaled to a Gaussian standard deviation."""
    x = np.asarray(x, dtype=np.float64)
    median = np.median(x, axis=axis, keepdims=True)
    mad = np.median(np.abs(x - median), axis=axis)
    return 1.4826 * np.asarray(mad, dtype=np.float64)


def _sos(sfreq: float, cutoff: float, btype: str, order: int) -> np.ndarray:
    nyquist = sfreq / 2.0
    if cutoff >= nyquist:
        raise ValueError(f"cutoff {cutoff} Hz is at or above Nyquist ({nyquist} Hz)")
    return butter(order, cutoff / nyquist, btype=btype, output="sos")


def lowpass(x: np.ndarray, sfreq: float, cutoff: float, order: int = 4) -> np.ndarray:
    """Zero-phase lowpass; falls back to causal filtering for very short inputs."""
    sos = _sos(sfreq, cutoff, "lowpass", order)
    try:
        return sosfiltfilt(sos, x, axis=-1)
    except ValueError:
        return sosfilt(sos, x, axis=-1)


def bandpass(x: np.ndarray, sfreq: float, low: float, high: float, order: int = 4) -> np.ndarray:
    sos = _sos(sfreq, high, "bandpass", order)
    if low <= 0:
        return lowpass(x, sfreq, high, order)
    sos = butter(order, [low / (sfreq / 2), high / (sfreq / 2)], btype="bandpass", output="sos")
    try:
        return sosfiltfilt(sos, x, axis=-1)
    except ValueError:
        return sosfilt(sos, x, axis=-1)


def welch_psd(
    x: np.ndarray, sfreq: float, nperseg: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Power spectral density of a 2-D ``(samples, channels)`` array."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("welch_psd expects (samples, channels)")
    n_samples = x.shape[0]
    if nperseg is None:
        nperseg = int(min(n_samples, max(8, round(sfreq))))
    nperseg = int(min(nperseg, n_samples))
    freqs, psd = welch(x, fs=sfreq, nperseg=nperseg, axis=0, detrend="constant")
    return freqs, psd


def band_power(freqs: np.ndarray, psd: np.ndarray, low: float, high: float) -> np.ndarray:
    """Integrate PSD over ``[low, high]`` for each channel."""
    mask = (freqs >= low) & (freqs <= high)
    if not np.any(mask):
        return np.zeros(psd.shape[1] if psd.ndim == 2 else 1)
    return np.trapezoid(psd[mask, ...], freqs[mask], axis=0)


def window_starts(n_samples: int, window: int, hop: int) -> np.ndarray:
    if window <= 0 or hop <= 0:
        raise ValueError("window and hop must be positive")
    if n_samples < window:
        return np.zeros(1, dtype=int)
    return np.arange(0, n_samples - window + 1, hop, dtype=int)


def window_band_powers(
    data: np.ndarray,
    sfreq: float,
    *,
    band: tuple[float, float],
    reference: tuple[float, float],
    window_s: float,
    hop_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-window band power and its ratio to a reference band.

    Returns ``(times, ratios, powers)`` where ``ratios`` and ``powers`` are
    shaped ``(n_windows, n_channels)`` and ``times`` holds window start times.
    """
    n_channels, n_samples = data.shape
    window = max(8, int(round(window_s * sfreq)))
    hop = max(1, int(round(hop_s * sfreq)))
    starts = window_starts(n_samples, window, hop)
    ratios = np.zeros((len(starts), n_channels))
    powers = np.zeros((len(starts), n_channels))
    times = np.zeros(len(starts))
    for i, start in enumerate(starts):
        segment = data[:, start : start + window].T
        freqs, psd = welch_psd(segment, sfreq)
        power = band_power(freqs, psd, *band)
        reference_power = band_power(freqs, psd, *reference)
        powers[i, :] = power
        ratios[i, :] = power / np.maximum(reference_power, EPS)
        times[i] = start / sfreq
    return times, ratios, powers


def merge_spans(spans: list[tuple[float, float]], max_gap: float) -> list[tuple[float, float]]:
    """Merge overlapping or near-adjacent ``(start, end)`` spans."""
    if not spans:
        return []
    ordered = sorted(spans)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start - last_end <= max_gap:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def clip_confidence(value: float) -> float:
    return float(np.clip(value, 0.05, 0.99))

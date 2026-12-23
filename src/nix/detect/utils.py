"""Signal-processing helpers shared by the rule-based detectors."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, get_window, sosfilt, sosfiltfilt, welch

EPS = 1e-12


def robust_sigma(
    x: np.ndarray, axis: int | None = None, *, overwrite_input: bool = False
) -> np.ndarray:
    """Median absolute deviation scaled to a Gaussian standard deviation."""
    arr = np.asarray(x, dtype=np.float64)
    median = np.median(arr, axis=axis, keepdims=True)
    if overwrite_input and arr.base is None and arr.flags.writeable:
        arr -= median
        np.abs(arr, out=arr)
        mad = np.median(arr, axis=axis, overwrite_input=True)
    else:
        diff = arr - median
        np.abs(diff, out=diff)
        mad = np.median(diff, axis=axis, overwrite_input=True)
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
    if low <= 0:
        return lowpass(x, sfreq, high, order)
    nyquist = sfreq / 2.0
    if high >= nyquist:
        raise ValueError(f"cutoff {high} Hz is at or above Nyquist ({nyquist} Hz)")
    sos = butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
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


def _trapezoid_weights(freqs: np.ndarray, low: float, high: float) -> np.ndarray:
    """Weights that reproduce ``np.trapezoid(psd[mask], freqs[mask])`` as a dot product."""
    mask = (freqs >= low) & (freqs <= high)
    weights = np.zeros_like(freqs)
    selected = freqs[mask]
    if selected.size < 2:
        return weights
    edges = np.diff(selected) / 2.0
    local = np.empty_like(selected)
    local[0] = edges[0]
    local[-1] = edges[-1]
    local[1:-1] = edges[:-1] + edges[1:]
    weights[mask] = local
    return weights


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

    The windows are transformed in batches with a single batched FFT rather than
    one ``scipy.signal.welch`` call per window; the result is numerically
    identical to Welch's method with one Hann-windowed segment per window.
    """
    n_channels, n_samples = data.shape
    window = max(8, int(round(window_s * sfreq)))
    hop = max(1, int(round(hop_s * sfreq)))
    window = min(window, n_samples)
    starts = window_starts(n_samples, window, hop)
    times = starts / sfreq
    powers = np.zeros((len(starts), n_channels))
    ratios = np.zeros((len(starts), n_channels))
    if starts.size == 0 or n_channels == 0:
        return times, ratios, powers

    win = get_window("hann", window, fftbins=True)
    scale = sfreq * float(np.sum(win**2))
    freqs = np.fft.rfftfreq(window, 1.0 / sfreq)
    one_sided = np.full(freqs.size, 2.0 / scale, dtype=np.float64)
    one_sided[0] = 1.0 / scale
    if window % 2 == 0:
        one_sided[-1] = 1.0 / scale
    band_weights = _trapezoid_weights(freqs, *band) * one_sided
    reference_weights = _trapezoid_weights(freqs, *reference) * one_sided
    active_bins = (band_weights != 0.0) | (reference_weights != 0.0)
    if not band_weights.any() or not reference_weights.any():
        return times, ratios, powers
    active_w = np.column_stack((band_weights[active_bins], reference_weights[active_bins]))

    views = sliding_window_view(data, window, axis=1)
    n_freqs = freqs.size
    # Account for segments + complex128 spectrum working set (~8 MiB target for L3 locality).
    chunk = max(1, (8 * 1024 * 1024) // max(1, 48 * n_freqs * n_channels))
    for begin in range(0, starts.size, chunk):
        block = starts[begin : begin + chunk]
        # Keep window samples on the last contiguous axis: (n_channels, block, window).
        segments = views[:, block, :].copy()
        segments -= segments.mean(axis=-1, keepdims=True)
        segments *= win
        spectrum = np.fft.rfft(segments, axis=-1)
        del segments
        spec_active = spectrum[..., active_bins]
        del spectrum
        mag2 = np.square(spec_active.real)
        mag2 += np.square(spec_active.imag)
        del spec_active
        integrals = mag2 @ active_w
        del mag2
        stop = begin + len(block)
        band_p = integrals[..., 0].T
        ref_p = integrals[..., 1].T
        powers[begin:stop] = band_p
        ratios[begin:stop] = band_p / np.maximum(ref_p, EPS)
    return times, ratios, powers


def clip_confidence(value: float) -> float:
    return float(np.clip(value, 0.05, 0.99))

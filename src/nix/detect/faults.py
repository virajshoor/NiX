"""Channel-level recording-fault detection.

These labels describe a whole channel rather than an event: flat/disconnected
channels, amplifier saturation (clipping), slow drift, sustained high-frequency
noise, narrowband line noise, grossly abnormal amplitude (poor contact), and
gel-bridged/duplicate channel pairs.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import get_window

from nix.detect.config import FaultConfig
from nix.detect.utils import (
    EPS,
    clip_confidence,
    robust_sigma,
    window_band_powers,
    window_starts,
)
from nix.labels import ArtifactLabel
from nix.recording import Recording

_LINE_NOISE_WINDOW_S = 2.0
_LINE_NOISE_HOP_S = 1.0
_LINE_NOISE_HALF_BAND_HZ = 1.0
_LINE_NOISE_FLANK_INNER_HZ = 2.0
_LINE_NOISE_FLANK_OUTER_HZ = 5.0
_BRIDGED_WINDOW_S = 2.0
_BRIDGED_MIN_WINDOW_CORR = 0.9


def _label(
    rec: Recording,
    kind: str,
    channels: str | tuple[str, ...],
    confidence: float,
    evidence: dict,
):
    return ArtifactLabel(
        family="fault",
        kind=kind,
        start=0.0,
        end=rec.duration,
        channels=(channels,) if isinstance(channels, str) else channels,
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


def _detect_line_noise(
    rec: Recording,
    config: FaultConfig,
    is_flat: np.ndarray,
) -> list[ArtifactLabel]:
    data = rec.data
    n_channels, n_samples = data.shape
    if n_channels == 0 or n_samples < 8 or not config.line_noise_freqs_hz:
        return []

    nyquist = rec.sfreq / 2.0
    valid_freqs: list[float] = []
    for raw_f0 in config.line_noise_freqs_hz:
        f0 = float(raw_f0)
        if (
            f0 < 0.95 * nyquist
            and f0 - _LINE_NOISE_FLANK_OUTER_HZ >= 0.0
            and f0 + _LINE_NOISE_FLANK_OUTER_HZ <= nyquist
        ):
            valid_freqs.append(f0)
    if not valid_freqs:
        return []

    window = min(n_samples, max(8, int(round(_LINE_NOISE_WINDOW_S * rec.sfreq))))
    hop = max(1, int(round(_LINE_NOISE_HOP_S * rec.sfreq)))
    starts = window_starts(n_samples, window, hop)
    if starts.size == 0:
        return []

    win = get_window("hann", window, fftbins=True)
    scale = rec.sfreq * float(np.sum(win**2))
    freqs = np.fft.rfftfreq(window, 1.0 / rec.sfreq)

    masks: list[tuple[float, np.ndarray, np.ndarray]] = []
    for f0 in valid_freqs:
        target = (freqs >= f0 - _LINE_NOISE_HALF_BAND_HZ) & (freqs <= f0 + _LINE_NOISE_HALF_BAND_HZ)
        flank = (
            (freqs >= f0 - _LINE_NOISE_FLANK_OUTER_HZ) & (freqs <= f0 - _LINE_NOISE_FLANK_INNER_HZ)
        ) | (
            (freqs >= f0 + _LINE_NOISE_FLANK_INNER_HZ) & (freqs <= f0 + _LINE_NOISE_FLANK_OUTER_HZ)
        )
        if np.any(target) and np.any(flank):
            masks.append((f0, target, flank))
    if not masks:
        return []

    active = np.flatnonzero(~is_flat)
    if active.size == 0:
        return []
    n_active = int(active.size)
    one_sided = np.full(freqs.size, 2.0 / scale, dtype=np.float64)
    one_sided[0] = 1.0 / scale
    if window % 2 == 0:
        one_sided[-1] = 1.0 / scale
    mean_weights = one_sided / float(freqs.size)
    mask_weights: list[tuple[float, np.ndarray, np.ndarray]] = []
    for f0, target, flank in masks:
        t_w = np.where(target, one_sided / float(np.count_nonzero(target)), 0.0)
        f_w = np.where(flank, one_sided / float(np.count_nonzero(flank)), 0.0)
        mask_weights.append((f0, t_w, f_w))

    ratios_by_freq = {f0: np.zeros((n_active, starts.size)) for f0, _, _ in mask_weights}
    active_data = data[active]
    views = sliding_window_view(active_data, window, axis=1)
    chunk = max(1, (8 * 1024 * 1024) // max(1, 48 * freqs.size * n_active))
    for begin in range(0, starts.size, chunk):
        block = starts[begin : begin + chunk]
        segments = views[:, block, :].copy()
        segments -= segments.mean(axis=-1, keepdims=True)
        segments *= win
        spectrum = np.fft.rfft(segments, axis=-1)
        del segments
        mag2 = np.square(spectrum.real)
        mag2 += np.square(spectrum.imag)
        del spectrum
        # Scale-relative floor prevents floating-point roundoff and Hann sidelobes
        # from producing spurious ratios in silent frequency bands.
        flank_floor = np.maximum((mag2 @ mean_weights) * 1e-9, 1e-30)
        stop = begin + len(block)
        for f0, t_w, f_w in mask_weights:
            target_power = mag2 @ t_w
            flank_power = mag2 @ f_w
            ratios_by_freq[f0][:, begin:stop] = target_power / np.maximum(flank_power, flank_floor)
        del mag2

    labels: list[ArtifactLabel] = []
    for pos, ch_idx in enumerate(active.tolist()):
        name = rec.channel_names[ch_idx]
        best: tuple[float, float, float] | None = None
        for f0, _, _ in mask_weights:
            ch_ratios = ratios_by_freq[f0][pos]
            fraction = float(np.mean(ch_ratios >= config.line_noise_ratio))
            if fraction < config.line_noise_min_fraction:
                continue
            median_ratio = float(np.median(ch_ratios))
            candidate = (median_ratio, fraction, f0)
            if best is None or candidate > best:
                best = candidate
        if best is not None:
            median_ratio, fraction, f0 = best
            labels.append(
                _label(
                    rec,
                    "line_noise",
                    name,
                    clip_confidence(fraction / max(2.0 * config.line_noise_min_fraction, EPS)),
                    {
                        "freq_hz": float(f0),
                        "median_ratio": round(median_ratio, 4),
                        "fraction": round(fraction, 4),
                    },
                )
            )
    return labels


def _median_window_correlation(a: np.ndarray, b: np.ndarray, sfreq: float) -> float:
    """Median Pearson correlation across non-overlapping windows."""
    window = max(8, int(round(_BRIDGED_WINDOW_S * sfreq)))
    n_samples = a.size
    if n_samples < 2 * window:
        return 1.0
    n_windows = n_samples // window
    sa = a[: n_windows * window].reshape(n_windows, window)
    sb = b[: n_windows * window].reshape(n_windows, window)
    ca = sa - sa.mean(axis=1, keepdims=True)
    cb = sb - sb.mean(axis=1, keepdims=True)
    na = np.linalg.norm(ca, axis=1)
    nb = np.linalg.norm(cb, axis=1)
    valid = (na > EPS) & (nb > EPS)
    if not np.any(valid):
        return 1.0
    corrs = np.sum(ca[valid] * cb[valid], axis=1) / (na[valid] * nb[valid])
    return float(np.median(corrs))


def _detect_bridged(
    rec: Recording,
    config: FaultConfig,
    is_flat: np.ndarray,
) -> list[ArtifactLabel]:
    active = np.flatnonzero(~is_flat)
    if active.size < 2:
        return []
    normed = rec.data[active].copy()
    normed -= normed.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(normed, axis=1)
    keep = norms > EPS
    if int(np.sum(keep)) < 2:
        return []
    active = active[keep]
    if not np.all(keep):
        normed = normed[keep]
        norms = norms[keep]
    normed /= norms[:, np.newaxis]
    corr_matrix = normed @ normed.T
    del normed
    tri_r, tri_c = np.triu_indices(active.size, k=1)
    pair_corrs = corr_matrix[tri_r, tri_c]
    hits = np.flatnonzero(pair_corrs >= config.bridged_correlation)
    labels: list[ArtifactLabel] = []
    for hit in hits.tolist():
        r = int(tri_r[hit])
        c = int(tri_c[hit])
        corr = float(pair_corrs[hit])
        idx_i = int(active[r])
        idx_j = int(active[c])
        # Simultaneous large spikes can drive whole-recording Pearson correlation
        # near 1.0 between otherwise unrelated channels; verify sustained coupling.
        if _median_window_correlation(rec.data[idx_i], rec.data[idx_j], rec.sfreq) < (
            _BRIDGED_MIN_WINDOW_CORR
        ):
            continue
        labels.append(
            _label(
                rec,
                "bridged",
                (rec.channel_names[idx_i], rec.channel_names[idx_j]),
                clip_confidence(corr),
                {"correlation": round(corr, 6)},
            )
        )
    return labels


def detect_faults(rec: Recording, config: FaultConfig | None = None) -> list[ArtifactLabel]:
    config = config or FaultConfig()
    data = rec.data
    total_variances = np.var(data, axis=1)
    stds = np.sqrt(total_variances)
    median_std = float(np.median(stds)) if stds.size else 0.0

    dmin = data.min(axis=1, keepdims=True)
    dmax = data.max(axis=1, keepdims=True)
    ptp = (dmax - dmin).ravel()
    n_samples = data.shape[1]
    max_frac = np.count_nonzero(data == dmax, axis=1) / n_samples
    min_frac = np.count_nonzero(data == dmin, axis=1) / n_samples
    clip_fracs = np.maximum(max_frac, min_frac)

    is_microvolt = rec.unit.strip().lower() in {"uv", "µv", "μv"}
    flat_floor = config.flat_ptp if is_microvolt else 0.0
    is_flat = (ptp <= flat_floor) | (
        (median_std > 0.0) & (stds < config.flat_relative_std * median_std)
    )

    nyquist = rec.sfreq / 2.0
    hf_enabled = nyquist > config.noise_band_hz[0] + 5.0
    noise_high = min(config.noise_band_hz[1], 0.9 * nyquist)
    noise_low = min(config.noise_band_hz[0], 0.8 * noise_high)
    hf_fractions = np.zeros(rec.n_channels)
    if hf_enabled and noise_high > noise_low + 1.0:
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

    times = rec.times
    slopes, intercepts = _linear_trend(data, times)
    trend_amplitudes = np.abs(slopes) * rec.duration
    residual = data - intercepts[:, np.newaxis]
    residual -= slopes[:, np.newaxis] * times
    residual_variances = np.var(residual, axis=1)
    residual_sigmas = np.asarray(
        robust_sigma(residual, axis=1, overwrite_input=True), dtype=np.float64
    )
    residual_sigmas = np.atleast_1d(residual_sigmas)
    del residual
    r_squared = np.where(
        total_variances > 1e-30,
        1.0 - residual_variances / np.maximum(total_variances, 1e-30),
        0.0,
    )

    labels: list[ArtifactLabel] = []
    for index, name in enumerate(rec.channel_names):
        ptp_value = float(ptp[index])
        std = float(stds[index])
        residual_sigma = float(residual_sigmas[index])

        if is_flat[index]:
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

        if hf_enabled and noise_high > noise_low + 1.0:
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

    labels.extend(_detect_line_noise(rec, config, is_flat))
    labels.extend(_detect_bridged(rec, config, is_flat))
    return labels

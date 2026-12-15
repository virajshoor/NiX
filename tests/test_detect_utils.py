from __future__ import annotations

import numpy as np
import pytest

from nix.detect.utils import (
    band_power,
    bandpass,
    welch_psd,
    window_band_powers,
    window_starts,
)


def reference_window_band_powers(data, sfreq, *, band, reference, window_s, hop_s):
    """The original per-window scipy implementation, kept as an oracle."""
    n_channels, n_samples = data.shape
    window = max(8, int(round(window_s * sfreq)))
    hop = max(1, int(round(hop_s * sfreq)))
    starts = window_starts(n_samples, window, hop)
    times = starts / sfreq
    ratios = np.zeros((len(starts), n_channels))
    powers = np.zeros((len(starts), n_channels))
    for i, start in enumerate(starts):
        segment = data[:, start : start + window].T
        freqs, psd = welch_psd(segment, sfreq)
        powers[i] = band_power(freqs, psd, *band)
        ratios[i] = powers[i] / np.maximum(band_power(freqs, psd, *reference), 1e-12)
    return times, ratios, powers


@pytest.mark.parametrize("window_s", [0.5, 0.4, 0.25])
def test_window_band_powers_matches_scipy_welch(window_s):
    rng = np.random.default_rng(3)
    data = rng.standard_normal((5, 2000))
    kwargs = {
        "band": (20.0, 45.0),
        "reference": (1.0, 45.0),
        "window_s": window_s,
        "hop_s": window_s / 2,
    }
    times, ratios, powers = window_band_powers(data, 250.0, **kwargs)
    ref_times, ref_ratios, ref_powers = reference_window_band_powers(data, 250.0, **kwargs)
    np.testing.assert_allclose(times, ref_times)
    np.testing.assert_allclose(powers, ref_powers, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(ratios, ref_ratios, rtol=1e-10, atol=1e-12)


def test_window_band_powers_handles_short_recording():
    rng = np.random.default_rng(4)
    data = rng.standard_normal((3, 40))
    kwargs = {"band": (20.0, 45.0), "reference": (1.0, 45.0), "window_s": 1.0, "hop_s": 0.5}
    times, ratios, powers = window_band_powers(data, 100.0, **kwargs)
    ref = reference_window_band_powers(data, 100.0, **kwargs)
    assert times.shape == (1,)
    np.testing.assert_allclose(powers, ref[2], rtol=1e-10)
    np.testing.assert_allclose(ratios, ref[1], rtol=1e-10)


def test_bandpass_passes_in_band_tone():
    sfreq = 250.0
    t = np.arange(int(4 * sfreq)) / sfreq
    x = np.sin(2 * np.pi * 10.0 * t) + np.sin(2 * np.pi * 60.0 * t)
    filtered = bandpass(x, sfreq, 8.0, 12.0)
    spectrum = np.abs(np.fft.rfft(filtered))
    freqs = np.fft.rfftfreq(filtered.size, 1.0 / sfreq)
    assert (
        spectrum[np.argmin(np.abs(freqs - 10.0))] > 10 * spectrum[np.argmin(np.abs(freqs - 60.0))]
    )


def test_bandpass_above_nyquist_raises():
    with pytest.raises(ValueError, match="Nyquist"):
        bandpass(np.zeros(100), 100.0, 10.0, 60.0)


def test_bandpass_low_cutoff_falls_back_to_lowpass():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    filtered = bandpass(x, 250.0, 0.0, 20.0)
    assert filtered.shape == x.shape
    assert np.isfinite(filtered).all()

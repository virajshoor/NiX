from __future__ import annotations

import numpy as np
import pytest

from nix.detect.utils import (
    _trapezoid_weights,
    band_power,
    bandpass,
    clip_confidence,
    lowpass,
    welch_psd,
    window_band_powers,
    window_starts,
)


def test_lowpass_rejects_cutoff_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        lowpass(np.zeros(100), 100.0, 60.0)


def test_lowpass_falls_back_for_very_short_input():
    result = lowpass(np.array([1.0]), 100.0, 10.0)
    assert result.shape == (1,)
    assert np.isfinite(result).all()


def test_bandpass_falls_back_for_very_short_input():
    result = bandpass(np.array([1.0]), 100.0, 5.0, 20.0)
    assert result.shape == (1,)
    assert np.isfinite(result).all()


def test_welch_psd_rejects_non_2d_input():
    with pytest.raises(ValueError, match=r"\(samples, channels\)"):
        welch_psd(np.zeros(100), 100.0)


def test_welch_psd_accepts_explicit_nperseg():
    freqs, psd = welch_psd(np.zeros((100, 2)), 100.0, nperseg=16)
    assert psd.shape == (freqs.size, 2)
    assert freqs.size == 9


def test_band_power_outside_the_spectrum_is_zero():
    freqs = np.array([0.0, 1.0, 2.0])
    psd = np.ones((3, 2))
    np.testing.assert_allclose(band_power(freqs, psd, 10.0, 20.0), [0.0, 0.0])


def test_band_power_1d_psd_outside_spectrum_is_zero():
    np.testing.assert_allclose(band_power(np.array([0.0, 1.0]), np.ones(2), 5.0, 6.0), [0.0])


def test_window_starts_rejects_non_positive_window_or_hop():
    with pytest.raises(ValueError, match="positive"):
        window_starts(100, 0, 10)
    with pytest.raises(ValueError, match="positive"):
        window_starts(100, 10, 0)


def test_window_band_powers_with_no_channels_returns_empty_ratios():
    times, ratios, powers = window_band_powers(
        np.zeros((0, 50)),
        100.0,
        band=(20.0, 40.0),
        reference=(1.0, 40.0),
        window_s=0.5,
        hop_s=0.25,
    )
    assert times.shape == (1,)
    assert ratios.shape == (1, 0)
    assert powers.shape == (1, 0)


def test_window_band_powers_with_empty_band_returns_zeros():
    times, ratios, powers = window_band_powers(
        np.ones((2, 100)),
        100.0,
        band=(1000.0, 2000.0),
        reference=(1.0, 40.0),
        window_s=0.5,
        hop_s=0.25,
    )
    assert times.size == ratios.shape[0] == powers.shape[0]
    np.testing.assert_allclose(ratios, 0.0)
    np.testing.assert_allclose(powers, 0.0)


def test_trapezoid_weights_need_two_bins():
    freqs = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(_trapezoid_weights(freqs, 1.5, 1.6), np.zeros(3))


def test_clip_confidence_bounds():
    assert clip_confidence(-10.0) == 0.05
    assert clip_confidence(10.0) == 0.99
    assert clip_confidence(0.5) == 0.5

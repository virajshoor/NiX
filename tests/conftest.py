"""Shared synthetic-signal fixtures.

Every test builds a deterministic recording with a known ground truth, so a
detector failure points at the detector rather than at the fixture.
"""

from __future__ import annotations

import numpy as np
import pytest

from nix.recording import Recording

SFREQ = 250.0


def background(
    n_channels: int = 4,
    duration: float = 10.0,
    sfreq: float = SFREQ,
    amplitude: float = 10.0,
    seed: int = 0,
) -> np.ndarray:
    """Band-limited pink-ish background: 1/f noise plus a 10 Hz alpha rhythm."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration * sfreq)
    white = rng.normal(size=(n_channels, n_samples))
    # Shape the spectrum to 1/f^1.5 above 0.5 Hz, like resting EEG.
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    spectrum = np.fft.rfft(white, axis=1)
    gain = np.zeros_like(freqs)
    band = freqs >= 0.5
    gain[band] = 1.0 / freqs[band] ** 1.5
    pink = np.fft.irfft(spectrum * gain, n=n_samples, axis=1)
    pink /= pink.std(axis=1, keepdims=True)
    t = np.arange(n_samples) / sfreq
    alpha = np.sin(2 * np.pi * 10.0 * t)
    return amplitude * (pink + 0.5 * alpha)


def make_recording(
    data: np.ndarray,
    names: list[str] | None = None,
    sfreq: float = SFREQ,
    unit: str = "uV",
) -> Recording:
    if names is None:
        names = ["Fp1", "Fp2", "Cz", "Pz"][: data.shape[0]]
        if len(names) < data.shape[0]:
            names = [f"ch{i}" for i in range(data.shape[0])]
    return Recording(data=data, sfreq=sfreq, channel_names=tuple(names), unit=unit)


@pytest.fixture
def clean_recording() -> Recording:
    return make_recording(background())


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)

from __future__ import annotations

import numpy as np
import pytest

from nix.recording import Recording


def test_basic_properties():
    rec = Recording(data=np.zeros((2, 100)), sfreq=50.0, channel_names=("a", "b"), unit="uV")
    assert rec.n_channels == 2
    assert rec.n_samples == 100
    assert rec.duration == pytest.approx(2.0)
    assert rec.times[1] == pytest.approx(0.02)


def test_rejects_bad_shape():
    with pytest.raises(ValueError, match="2-D"):
        Recording(data=np.zeros(10), sfreq=10, channel_names=("a",))


def test_rejects_empty():
    with pytest.raises(ValueError, match="at least one channel"):
        Recording(data=np.zeros((0, 10)), sfreq=10, channel_names=())


def test_rejects_non_finite():
    data = np.zeros((1, 10))
    data[0, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        Recording(data=data, sfreq=10, channel_names=("a",))


def test_rejects_bad_sfreq():
    with pytest.raises(ValueError, match="sfreq"):
        Recording(data=np.zeros((1, 10)), sfreq=0, channel_names=("a",))


def test_rejects_name_count_mismatch():
    with pytest.raises(ValueError, match="channel names"):
        Recording(data=np.zeros((2, 10)), sfreq=10, channel_names=("a",))


def test_single_channel_name_string_is_not_split():
    rec = Recording(data=np.zeros((1, 10)), sfreq=10, channel_names="Fp1")
    assert rec.channel_names == ("Fp1",)


def test_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        Recording(data=np.zeros((2, 10)), sfreq=10, channel_names=("a", "a"))


def test_select_preserves_order_and_data():
    data = np.arange(20, dtype=float).reshape(2, 10)
    rec = Recording(data=data, sfreq=10, channel_names=("a", "b"))
    subset = rec.select(["b", "a"])
    assert subset.channel_names == ("b", "a")
    np.testing.assert_allclose(subset.data, data[::-1])


def test_select_accepts_a_single_channel_name():
    data = np.arange(20, dtype=float).reshape(2, 10)
    rec = Recording(data=data, sfreq=10, channel_names=("a", "b"))
    subset = rec.select("b")
    assert subset.channel_names == ("b",)
    np.testing.assert_allclose(subset.data, data[1:2])


def test_select_unknown_channel():
    rec = Recording(data=np.zeros((1, 10)), sfreq=10, channel_names=("a",))
    with pytest.raises(KeyError, match="unknown channel"):
        rec.select(["zzz"])


def test_slice_extracts_samples_and_keeps_metadata():
    data = np.arange(20, dtype=float).reshape(2, 10)
    rec = Recording(data=data, sfreq=10, channel_names=("a", "b"), unit="mV")
    sliced = rec.slice(0.2, 0.6)
    assert sliced.n_samples == 4
    assert sliced.sfreq == 10
    assert sliced.channel_names == ("a", "b")
    assert sliced.unit == "mV"
    np.testing.assert_allclose(sliced.data, data[:, 2:6])


def test_slice_defaults_to_end_and_clamps_stop():
    data = np.zeros((1, 10))
    rec = Recording(data=data, sfreq=10, channel_names=("a",))
    assert rec.slice(0.5).n_samples == 5
    assert rec.slice(0.5, 99.0).n_samples == 5


def test_slice_rejects_invalid_bounds():
    rec = Recording(data=np.zeros((1, 10)), sfreq=10, channel_names=("a",))
    with pytest.raises(ValueError, match="non-negative"):
        rec.slice(-1.0)
    with pytest.raises(ValueError, match="greater than"):
        rec.slice(0.5, 0.5)
    with pytest.raises(ValueError, match="no samples"):
        rec.slice(1.01, 1.02)


def test_data_is_copied_to_float64():
    rec = Recording(data=np.ones((1, 4), dtype=np.int16), sfreq=10, channel_names=("a",))
    assert rec.data.dtype == np.float64

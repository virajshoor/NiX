from __future__ import annotations

import sys
import types

import numpy as np
import pytest
from edf_writer import write_edf
from scipy.io import savemat

from nix.io import read_recording
from nix.io.edf import read_edf
from nix.io.eeglab import read_eeglab
from nix.io.fif import read_fif
from nix.io.mat import read_mat
from nix.io.text import read_text


def edf_bytes(tmp_path, **kwargs):
    path = write_edf(tmp_path / "rec.edf", np.zeros((1, 100)), 100.0, ["Cz"], **kwargs)
    return path, bytearray(path.read_bytes())


def mutate(tmp_path, raw, changes, name="mutated.edf"):
    for start, stop, value in changes:
        raw[start:stop] = value
    path = tmp_path / name
    path.write_bytes(bytes(raw))
    return path


# --- EDF/BDF error paths -------------------------------------------------


def test_edf_too_short(tmp_path):
    path = tmp_path / "short.edf"
    path.write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="too short"):
        read_edf(path)


def test_edf_bad_version(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(0, 8, b"9       ")])
    with pytest.raises(ValueError, match="not an EDF"):
        read_edf(path)


def test_edf_malformed_numeric_header(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(184, 192, b"abc     ")])
    with pytest.raises(ValueError, match="malformed EDF/BDF header"):
        read_edf(path)


def test_edf_declares_no_signals(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(252, 256, b"0   ")])
    with pytest.raises(ValueError, match="no signals"):
        read_edf(path)


def test_edf_header_size_mismatch(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(184, 192, b"999     ")])
    with pytest.raises(ValueError, match="header size"):
        read_edf(path)


def test_edf_shorter_than_declared_header(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(184, 192, b"25856   "), (252, 256, b"100 ")])
    with pytest.raises(ValueError, match="shorter than its declared header"):
        read_edf(path)


def test_edf_malformed_signal_header(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(360, 368, b"abc     ")])
    with pytest.raises(ValueError, match="malformed EDF/BDF signal header"):
        read_edf(path)


def test_edf_negative_record_count_uses_available_records(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(236, 244, b"-1      ")])
    rec = read_edf(path)
    assert rec.n_samples == 100


def test_edf_zero_record_count_without_payload(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(236, 244, b"0       ")])
    path.write_bytes(bytes(raw[:512]))
    with pytest.raises(ValueError, match="no data records"):
        read_edf(path)


def test_bdf_requires_version_255(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = tmp_path / "rec.bdf"
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="version 255"):
        read_edf(path)


def test_edf_with_only_annotation_channels(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(256, 272, b"EDF Annotations ")])
    with pytest.raises(ValueError, match="no signal channels"):
        read_edf(path)


def test_edf_zero_digital_range_yields_zeros(tmp_path):
    _, raw = edf_bytes(tmp_path)
    path = mutate(tmp_path, raw, [(376, 384, b"0       "), (384, 392, b"0       ")])
    rec = read_edf(path)
    np.testing.assert_allclose(rec.data, 0.0)


def test_edf_channel_name_string_is_not_split(tmp_path):
    path = write_edf(tmp_path / "rec.edf", np.zeros((1, 100)), 100.0, ["Cz"])
    rec = read_edf(path, channel_names="Only")
    assert rec.channel_names == ("Only",)


# --- EEGLAB --------------------------------------------------------------


def write_set(tmp_path, payload, name="rec.set"):
    path = tmp_path / name
    savemat(path, payload)
    return path


def test_eeglab_chanlocs_without_labels_are_ignored(tmp_path):
    path = write_set(
        tmp_path, {"data": np.zeros((2, 10)), "srate": 100.0, "chanlocs": np.zeros((1, 2))}
    )
    assert read_eeglab(path).channel_names == ("ch0", "ch1")


def test_eeglab_chanlocs_count_mismatch_is_ignored(tmp_path):
    chanlocs = np.zeros((1, 1), dtype=[("labels", "U8")])
    chanlocs["labels"][0, 0] = "Fp1"
    path = write_set(tmp_path, {"data": np.zeros((2, 10)), "srate": 100.0, "chanlocs": chanlocs})
    assert read_eeglab(path).channel_names == ("ch0", "ch1")


def test_eeglab_empty_labels_are_ignored(tmp_path):
    chanlocs = np.zeros((1, 2), dtype=[("labels", "U8")])
    path = write_set(tmp_path, {"data": np.zeros((2, 10)), "srate": 100.0, "chanlocs": chanlocs})
    assert read_eeglab(path).channel_names == ("ch0", "ch1")


def test_eeglab_missing_data_array(tmp_path):
    path = write_set(tmp_path, {"srate": 100.0})
    with pytest.raises(ValueError, match="no 'data' array"):
        read_eeglab(path)


def test_eeglab_v73_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "nix.io.eeglab.loadmat", lambda *a, **k: (_ for _ in ()).throw(NotImplementedError)
    )
    with pytest.raises(ValueError, match="v7.3"):
        read_eeglab(tmp_path / "rec.set")


def test_eeglab_unreadable_file_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "nix.io.eeglab.loadmat", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bad"))
    )
    with pytest.raises(ValueError, match="cannot read"):
        read_eeglab(tmp_path / "rec.set")


def test_eeglab_channel_name_override(tmp_path):
    path = write_set(tmp_path, {"data": np.zeros((2, 10)), "srate": 100.0})
    assert read_eeglab(path, channel_names=["A", "B"]).channel_names == ("A", "B")


# --- MNE FIF -------------------------------------------------------------


def fake_mne(data, names=("Fp1", "Cz"), error=None):
    class FakeRaw:
        ch_names = list(names)
        info = {"sfreq": 250.0}

        def get_data(self):
            return data

    def read(*args, **kwargs):
        if error is not None:
            raise error
        return FakeRaw()

    return types.SimpleNamespace(io=types.SimpleNamespace(read_raw_fif=read))


def test_fif_read_error_becomes_value_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", fake_mne(np.zeros((2, 4)), error=RuntimeError("bad")))
    with pytest.raises(ValueError, match="cannot read"):
        read_fif(tmp_path / "rec.fif")


def test_fif_channel_name_list_override(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", fake_mne(np.zeros((2, 4))))
    assert read_fif(tmp_path / "rec.fif", channel_names=["A", "B"]).channel_names == ("A", "B")


def test_fif_single_channel_name_string_override(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "mne", fake_mne(np.zeros((1, 4)), names=("Fp1",)))
    assert read_fif(tmp_path / "rec.fif", channel_names="A").channel_names == ("A",)


# --- MATLAB --------------------------------------------------------------


def test_mat_v73_error(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "nix.io.mat.loadmat", lambda *a, **k: (_ for _ in ()).throw(NotImplementedError)
    )
    with pytest.raises(ValueError, match="v7.3"):
        read_mat(tmp_path / "rec.mat")


def test_mat_without_numeric_arrays(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"srate": 250.0})
    with pytest.raises(ValueError, match="no numeric arrays"):
        read_mat(path)


def test_mat_with_unusable_sfreq_key(tmp_path):
    path = tmp_path / "rec.mat"
    savemat(path, {"data": np.zeros((2, 10)), "sfreq": "not a number"})
    with pytest.raises(ValueError, match="sampling rate unknown"):
        read_mat(path)


# --- Delimited text ------------------------------------------------------


def write_text(tmp_path, body, name="rec.csv"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def test_text_with_only_comments(tmp_path):
    path = write_text(tmp_path, "# nothing\n// here\n")
    with pytest.raises(ValueError, match="no data rows"):
        read_text(path, sfreq=10.0)


def test_text_header_without_rows(tmp_path):
    path = write_text(tmp_path, "a,b\n")
    with pytest.raises(ValueError, match="header but no data"):
        read_text(path, sfreq=10.0)


def test_text_inconsistent_widths_without_header(tmp_path):
    path = write_text(tmp_path, "1,2\n3\n")
    with pytest.raises(ValueError, match="inconsistent column counts"):
        read_text(path, sfreq=10.0)


def test_text_time_column_with_one_row(tmp_path):
    path = write_text(tmp_path, "time,a\n0.0,1\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        read_text(path)


def test_text_time_column_must_increase(tmp_path):
    path = write_text(tmp_path, "time,a\n0.0,1\n-0.1,2\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        read_text(path)


# --- dispatch ------------------------------------------------------------


def test_read_recording_rejects_unknown_detected_format(tmp_path, monkeypatch):
    path = write_text(tmp_path, "a\n1\n")
    monkeypatch.setattr("nix.io.detect_format", lambda *a, **k: "bogus")
    with pytest.raises(ValueError, match="unsupported format"):
        read_recording(path, sfreq=10.0)

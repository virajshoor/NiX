from __future__ import annotations

import numpy as np
import pytest

from nix.io import read_recording
from nix.io.base import detect_format
from nix.io.text import read_text


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_with_header_and_sfreq(tmp_path):
    path = write(tmp_path, "rec.csv", "Fp1,Cz\n1,4\n2,5\n3,6\n")
    rec = read_text(path, sfreq=100.0)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.sfreq == 100.0
    np.testing.assert_allclose(rec.data, [[1, 2, 3], [4, 5, 6]])


def test_tsv_extension_infers_delimiter(tmp_path):
    path = write(tmp_path, "rec.tsv", "a\tb\n1\t2\n3\t4\n")
    rec = read_recording(path, sfreq=10.0)
    np.testing.assert_allclose(rec.data, [[1, 3], [2, 4]])


def test_tsv_commas_inside_tab_file_are_not_delimiters(tmp_path):
    path = write(tmp_path, "rec.tsv", "a\tb\n1.5\t2,5\n")
    with pytest.raises(ValueError, match="non-numeric"):
        read_recording(path, sfreq=10.0)


def test_time_column_derives_sfreq(tmp_path):
    path = write(
        tmp_path,
        "rec.csv",
        "time,Fp1,Cz\n0.0,1,4\n0.01,2,5\n0.02,3,6\n",
    )
    rec = read_recording(path)
    assert rec.sfreq == pytest.approx(100.0)
    assert rec.channel_names == ("Fp1", "Cz")
    assert rec.n_samples == 3


def test_time_column_conflict_raises(tmp_path):
    path = write(tmp_path, "rec.csv", "time,a\n0.0,1\n0.01,2\n")
    with pytest.raises(ValueError, match="conflicts"):
        read_recording(path, sfreq=50.0)


def test_non_uniform_time_column_raises(tmp_path):
    path = write(tmp_path, "rec.csv", "time,a\n0.0,1\n0.01,2\n0.05,3\n")
    with pytest.raises(ValueError, match="uniformly sampled"):
        read_recording(path)


def test_no_header_gets_generated_names(tmp_path):
    path = write(tmp_path, "rec.csv", "1,2\n3,4\n")
    rec = read_recording(path, sfreq=10.0)
    assert rec.channel_names == ("ch0", "ch1")


def test_missing_sfreq_raises(tmp_path):
    path = write(tmp_path, "rec.csv", "a\n1\n2\n")
    with pytest.raises(ValueError, match="sfreq"):
        read_recording(path)


def test_comments_and_blank_lines_are_skipped(tmp_path):
    path = write(tmp_path, "rec.csv", "# comment\n\na,b\n1,2\n\n3,4\n")
    rec = read_recording(path, sfreq=10.0)
    assert rec.n_samples == 2


def test_ragged_rows_raise(tmp_path):
    path = write(tmp_path, "rec.csv", "a,b\n1,2\n3\n")
    with pytest.raises(ValueError, match="fields"):
        read_recording(path, sfreq=10.0)


def test_channel_names_override_count_mismatch(tmp_path):
    path = write(tmp_path, "rec.csv", "a,b\n1,2\n")
    with pytest.raises(ValueError, match="channel names"):
        read_recording(path, sfreq=10.0, channel_names=["only"])


def test_empty_header_name_gets_a_generated_name(tmp_path):
    path = write(tmp_path, "rec.csv", "a,\n1,2\n3,4\n")
    rec = read_recording(path, sfreq=10.0)
    assert rec.channel_names == ("a", "ch1")


def test_single_channel_name_override_is_not_split(tmp_path):
    path = write(tmp_path, "rec.csv", "1\n2\n")
    rec = read_recording(path, sfreq=10.0, channel_names="Fp1")
    assert rec.channel_names == ("Fp1",)


def test_unknown_extension_raises(tmp_path):
    path = write(tmp_path, "rec.xyz", "a\n1\n")
    with pytest.raises(ValueError, match="cannot infer"):
        read_recording(path, sfreq=10.0)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_recording(tmp_path / "nope.csv", sfreq=10.0)


def test_detect_format_explicit_and_inferred(tmp_path):
    assert detect_format(tmp_path / "a.CSV") == "csv"
    assert detect_format(tmp_path / "a.edf", "bdf") == "bdf"
    with pytest.raises(ValueError, match="unsupported format"):
        detect_format(tmp_path / "a.csv", "hdf5")

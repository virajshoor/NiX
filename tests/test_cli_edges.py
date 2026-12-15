from __future__ import annotations

import sys

import pytest
from conftest import SFREQ, background

from nix.cli import main, run


def write_csv(tmp_path, data, names, sfreq=SFREQ, name="rec.csv"):
    path = tmp_path / name
    header = ",".join(names)
    rows = [
        ",".join(f"{data[channel, sample]:.6g}" for channel in range(data.shape[0]))
        for sample in range(data.shape[1])
    ]
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def clean_csv(tmp_path, name="rec.csv"):
    return write_csv(tmp_path, background(n_channels=2), ["Fp1", "Cz"], name=name)


def test_non_numeric_confidence_is_rejected(tmp_path):
    path = clean_csv(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        main(["scan", str(path), "--sfreq", str(SFREQ), "--min-confidence", "high"])
    assert excinfo.value.code == 2


def test_empty_channel_list_is_an_input_error(tmp_path, capsys):
    path = clean_csv(tmp_path)
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--channels", ","])
    assert code == 2
    assert "non-empty" in capsys.readouterr().err


def test_empty_family_list_is_an_input_error(tmp_path, capsys):
    path = clean_csv(tmp_path)
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--families", ","])
    assert code == 2
    assert "non-empty" in capsys.readouterr().err


def test_bids_events_write_failure_is_an_input_error(tmp_path, capsys):
    path = clean_csv(tmp_path)
    events = tmp_path / "events.tsv"
    events.mkdir()
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--bids-events", str(events), "--quiet"])
    assert code == 2
    assert "cannot write" in capsys.readouterr().err


def test_batch_output_must_be_a_directory(tmp_path, capsys):
    clean_csv(tmp_path)
    output = tmp_path / "labels.json"
    output.write_text("[]", encoding="utf-8")
    code = main(["scan", str(tmp_path), "--sfreq", str(SFREQ), "-o", str(output), "--quiet"])
    assert code == 2
    assert "must be a directory" in capsys.readouterr().err


def test_batch_reports_per_file_errors(tmp_path, capsys):
    clean_csv(tmp_path, name="good.csv")
    (tmp_path / "bad.csv").write_text("a,b\n1,oops\n", encoding="utf-8")
    code = main(["scan", str(tmp_path), "--sfreq", str(SFREQ), "--quiet"])
    assert code == 2
    assert "bad.csv" in capsys.readouterr().err


def test_eval_missing_file_is_an_input_error(tmp_path, capsys):
    code = main(["eval", str(tmp_path / "nope.edf"), "--sfreq", "250"])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_report_missing_file_is_an_input_error(tmp_path, capsys):
    code = main(
        ["report", str(tmp_path / "nope.edf"), "--sfreq", "250", "-o", str(tmp_path / "r.html")]
    )
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_report_prints_confirmation(tmp_path, capsys):
    path = clean_csv(tmp_path)
    out = tmp_path / "report.html"
    code = main(["report", str(path), "--sfreq", str(SFREQ), "-o", str(out)])
    assert code == 0
    assert "wrote" in capsys.readouterr().out


def test_console_entry_point_raises_system_exit(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["nix", "--version"])
    with pytest.raises(SystemExit) as excinfo:
        run()
    assert excinfo.value.code == 0


def test_batch_without_output_directories_prints_short_summaries(tmp_path, capsys):
    clean_csv(tmp_path)
    code = main(["scan", str(tmp_path), "--sfreq", str(SFREQ)])
    assert code == 0
    assert "rec.csv:" in capsys.readouterr().out

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import SFREQ, background

from nix.cli import main
from nix.labels import labels_from_json


def write_csv(tmp_path, data, names, sfreq=SFREQ, name="rec.csv", time_column=False):
    path = tmp_path / name
    columns = [f"{v:.6g}" for v in np.arange(data.shape[1]) / sfreq] if time_column else []
    header = (["time"] if time_column else []) + list(names)
    lines = [",".join(header)]
    for sample in range(data.shape[1]):
        row = ([columns[sample]] if time_column else []) + [
            f"{data[ch, sample]:.6g}" for ch in range(data.shape[0])
        ]
        lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def blink_recording(duration=8.0, amplitude=120.0):
    data = background(n_channels=2, duration=duration)
    t = np.arange(data.shape[1]) / SFREQ
    blink = amplitude * np.exp(-((t - 3.0) ** 2) / (2 * 0.06**2))
    data[0] += blink
    return data


def test_scan_writes_json_and_summary(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "labels.json"
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "-o", str(out)])

    assert code == 0
    labels = labels_from_json(out.read_text())
    assert labels
    assert all(lab.family == "eye" for lab in labels)
    captured = capsys.readouterr()
    assert "recording: 2 channels" in captured.out
    assert "eye" in captured.out
    assert str(out) in captured.out


def test_json_output_is_valid_json_array(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "labels.json"
    main(["scan", str(path), "--sfreq", str(SFREQ), "-o", str(out)])
    payload = json.loads(out.read_text())
    assert isinstance(payload, list)
    assert {"family", "kind", "start", "end", "channels", "confidence"} <= payload[0].keys()


def test_quiet_suppresses_summary(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    main(["scan", str(path), "--sfreq", str(SFREQ), "--quiet"])
    assert capsys.readouterr().out == ""


def test_fail_on_artifact(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    assert main(["scan", str(path), "--sfreq", str(SFREQ), "--fail-on-artifact"]) == 1


def test_fail_on_artifact_passes_when_clean(tmp_path):
    data = background(n_channels=2)
    path = write_csv(tmp_path, data, ["Fp1", "Cz"])
    assert main(["scan", str(path), "--sfreq", str(SFREQ), "--fail-on-artifact"]) == 0


def test_missing_sfreq_is_an_input_error(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    code = main(["scan", str(path)])
    assert code == 2
    assert "sfreq" in capsys.readouterr().err


def test_time_column_provides_sfreq(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"], time_column=True)
    assert main(["scan", str(path), "--quiet"]) == 0


def test_unknown_family_is_an_input_error(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--families", "cardiac"])
    assert code == 2
    assert "unknown families" in capsys.readouterr().err


def test_family_filter_limits_output(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "labels.json"
    main(["scan", str(path), "--sfreq", str(SFREQ), "--families", "fault", "-o", str(out)])
    assert labels_from_json(out.read_text()) == []


def test_channel_selection(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    main(["scan", str(path), "--sfreq", str(SFREQ), "--channels", "Cz", "--quiet"])
    assert capsys.readouterr().err == ""


def test_unknown_channel_is_an_input_error(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--channels", "Nope"])
    assert code == 2
    assert "unknown channel" in capsys.readouterr().err


def test_no_merge_flag_runs(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    assert main(["scan", str(path), "--sfreq", str(SFREQ), "--no-merge", "--quiet"]) == 0


def test_output_directories_are_created(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "nested" / "deeper" / "labels.json"
    main(["scan", str(path), "--sfreq", str(SFREQ), "-o", str(out), "--quiet"])
    assert out.exists()


def test_output_write_failure_is_an_input_error(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "a_directory"
    out.mkdir()
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "-o", str(out)])
    assert code == 2
    assert "cannot write" in capsys.readouterr().err


def test_format_override(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"], name="rec.dat")
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--format", "csv", "--quiet"])
    assert code == 0


def test_missing_file_is_an_input_error(tmp_path, capsys):
    code = main(["scan", str(tmp_path / "nope.csv"), "--sfreq", "250"])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_npz_input_uses_stored_sfreq(tmp_path):
    path = tmp_path / "rec.npz"
    np.savez(path, data=blink_recording(), sfreq=SFREQ, channel_names=np.array(["Fp1", "Cz"]))
    assert main(["scan", str(path), "--quiet"]) == 0


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "nix" in capsys.readouterr().out


def test_missing_command_exits_nonzero():
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code != 0


def test_mat_input_with_variable(tmp_path):
    from scipy.io import savemat

    path = tmp_path / "rec.mat"
    savemat(path, {"eeg": blink_recording(), "srate": SFREQ})
    out = tmp_path / "labels.json"
    code = main(["scan", str(path), "--variable", "eeg", "-o", str(out), "--quiet"])
    assert code == 0
    assert labels_from_json(out.read_text())


def test_mat_without_variable_errors(tmp_path, capsys):
    from scipy.io import savemat

    path = tmp_path / "rec.mat"
    savemat(path, {"a": blink_recording(), "b": blink_recording()})
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--quiet"])
    assert code == 2
    assert "variable" in capsys.readouterr().err


def test_min_confidence_filters_labels(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "labels.json"
    main(["scan", str(path), "--sfreq", str(SFREQ), "--min-confidence", "0.999", "-o", str(out)])
    assert labels_from_json(out.read_text()) == []
    main(["scan", str(path), "--sfreq", str(SFREQ), "--min-confidence", "0", "-o", str(out)])
    assert labels_from_json(out.read_text())


def test_start_stop_slices_the_recording(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    main(["scan", str(path), "--sfreq", str(SFREQ), "--start", "0", "--stop", "2"])
    captured = capsys.readouterr().out
    assert "2.00 s" in captured


def test_config_file_is_loaded(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    config = tmp_path / "config.json"
    config.write_text('{"eye": {"sigma_threshold": 1000.0}, "families": ["eye"]}', encoding="utf-8")
    out = tmp_path / "labels.json"
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--config", str(config), "-o", str(out)])
    assert code == 0
    assert labels_from_json(out.read_text()) == []


def test_unknown_config_key_is_an_input_error(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    config = tmp_path / "config.json"
    config.write_text('{"nonsense": 1}', encoding="utf-8")
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--config", str(config)])
    assert code == 2
    assert "unknown config keys" in capsys.readouterr().err


def test_bids_events_export(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    events = tmp_path / "events.tsv"
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "--bids-events", str(events), "--quiet"])
    assert code == 0
    lines = events.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("onset\tduration\ttrial_type")
    assert "eye_blink" in lines[1]


def test_batch_directory_scan(tmp_path, capsys):
    first = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"], name="first.csv")
    second = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"], name="second.csv")
    out_dir = tmp_path / "labels"
    events_dir = tmp_path / "events"
    code = main(
        [
            "scan",
            str(tmp_path),
            "--sfreq",
            str(SFREQ),
            "-o",
            str(out_dir),
            "--bids-events",
            str(events_dir),
        ]
    )
    assert code == 0
    assert {p.name for p in out_dir.iterdir()} == {"first.json", "second.json"}
    assert {p.name for p in events_dir.iterdir()} == {"first.tsv", "second.tsv"}
    assert "first.csv:" in capsys.readouterr().out
    assert first.exists() and second.exists()


def test_batch_directory_fail_on_artifact(tmp_path):
    write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"], name="first.csv")
    code = main(["scan", str(tmp_path), "--sfreq", str(SFREQ), "--fail-on-artifact", "--quiet"])
    assert code == 1


def test_batch_directory_without_supported_files(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    code = main(["scan", str(tmp_path), "--quiet"])
    assert code == 2
    assert "no supported recordings" in capsys.readouterr().err


def test_report_command_writes_html(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "report.html"
    code = main(["report", str(path), "--sfreq", str(SFREQ), "-o", str(out), "--quiet"])
    assert code == 0
    text = out.read_text(encoding="utf-8")
    assert "NiX report" in text and "<svg" in text


def test_eval_command_prints_table(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(duration=12.0), ["Fp1", "Cz"])
    code = main(["eval", str(path), "--sfreq", str(SFREQ), "--seed", "1"])
    assert code == 0
    out = capsys.readouterr().out
    assert "confidence calibration" in out
    assert "eye" in out


def test_eval_command_json_output(tmp_path, capsys):
    path = write_csv(tmp_path, blink_recording(duration=12.0), ["Fp1", "Cz"])
    code = main(["eval", str(path), "--sfreq", str(SFREQ), "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["seed"] == 0
    assert isinstance(payload["families"], list)


def test_invalid_confidence_is_rejected(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    with pytest.raises(SystemExit) as excinfo:
        main(["scan", str(path), "--sfreq", str(SFREQ), "--min-confidence", "1.5"])
    assert excinfo.value.code == 2


def test_scan_envelope_writes_versioned_metadata(tmp_path):
    path = write_csv(tmp_path, blink_recording(), ["Fp1", "Cz"])
    out = tmp_path / "envelope.json"
    code = main(["scan", str(path), "--sfreq", str(SFREQ), "-o", str(out), "--envelope", "--quiet"])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["recording"]["n_channels"] == 2
    assert isinstance(payload["labels"], list) and payload["labels"]
    assert labels_from_json(out.read_text(encoding="utf-8"))


def test_scan_directory_summary_json(tmp_path):
    folder = tmp_path / "recs"
    folder.mkdir()
    write_csv(folder, blink_recording(), ["Fp1", "Cz"], name="a.csv")
    write_csv(folder, background(n_channels=2), ["Fp1", "Cz"], name="b.csv")
    summary = tmp_path / "summary.json"
    code = main(
        [
            "scan",
            str(folder),
            "--sfreq",
            str(SFREQ),
            "--summary-json",
            str(summary),
            "--quiet",
        ]
    )
    assert code == 0
    rows = json.loads(summary.read_text(encoding="utf-8"))
    assert [row["name"] for row in rows] == ["a.csv", "b.csv"]
    assert rows[0]["total_labels"] >= 1


def test_report_directory_writes_batch_index(tmp_path, capsys):
    folder = tmp_path / "recs"
    folder.mkdir()
    write_csv(folder, blink_recording(), ["Fp1", "Cz"], name="a.csv")
    write_csv(folder, background(n_channels=2), ["Fp1", "Cz"], name="b.csv")
    out_dir = tmp_path / "reports"
    code = main(["report", str(folder), "--sfreq", str(SFREQ), "-o", str(out_dir)])
    assert code == 0
    assert (out_dir / "a.html").exists()
    assert (out_dir / "b.html").exists()
    index = (out_dir / "index.html").read_text(encoding="utf-8")
    assert "a.csv" in index and "b.csv" in index and 'href="a.html"' in index
    assert "index.html" in capsys.readouterr().out


def test_report_directory_errors(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["report", str(empty), "-o", str(tmp_path / "out")]) == 2
    assert "no supported recordings" in capsys.readouterr().err

    folder = tmp_path / "recs"
    folder.mkdir()
    write_csv(folder, blink_recording(), ["Fp1", "Cz"], name="a.csv")
    existing_file = tmp_path / "not_a_dir.html"
    existing_file.write_text("x", encoding="utf-8")
    assert main(["report", str(folder), "--sfreq", str(SFREQ), "-o", str(existing_file)]) == 2
    assert "must be a directory" in capsys.readouterr().err


def test_report_directory_avoids_index_overwrite_and_stem_collision(tmp_path):
    folder = tmp_path / "recs"
    folder.mkdir()
    write_csv(folder, blink_recording(), ["Fp1", "Cz"], name="index.csv")
    write_csv(folder, background(n_channels=2), ["Fp1", "Cz"], name="dup.csv")
    np.savez(folder / "dup.npz", data=background(n_channels=2), sfreq=SFREQ)
    out_dir = tmp_path / "reports"
    code = main(["report", str(folder), "--sfreq", str(SFREQ), "-o", str(out_dir), "--quiet"])
    assert code == 0
    assert (out_dir / "index.html").exists()
    assert (out_dir / "index_csv.html").exists()
    assert (out_dir / "dup_csv.html").exists()
    assert (out_dir / "dup_npz.html").exists()
    index = (out_dir / "index.html").read_text(encoding="utf-8")
    assert 'href="index_csv.html"' in index
    assert 'href="dup_csv.html"' in index
    assert 'href="dup_npz.html"' in index

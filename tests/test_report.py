from __future__ import annotations

import numpy as np
from conftest import background, make_recording

from nix.labels import ArtifactLabel
from nix.report import render_batch_report, render_report


def label(family="eye", kind="blink", start=1.0, end=1.3, channels=("Fp1",), confidence=0.8):
    return ArtifactLabel(
        family=family,
        kind=kind,
        start=start,
        end=end,
        channels=channels,
        confidence=confidence,
        detector="test",
    )


def test_report_is_self_contained_html(tmp_path):
    rec = make_recording(background())
    labels = [
        label(),
        label(family="muscle", kind="emg", start=2.0, end=2.5, channels=("Cz",)),
        label(family="motion", kind="jump", start=4.0, end=4.2),
        label(family="fault", kind="flat", start=0.0, end=10.0),
    ]
    out = tmp_path / "nested" / "report.html"
    path = render_report(rec, labels, out)
    assert path == out
    text = out.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>")
    assert "<svg" in text and "Artifact timeline" in text
    assert "eye" in text and "muscle" in text and "motion" in text and "fault" in text
    assert "<strong>4</strong> label(s)" in text
    assert "http://" not in text.replace("http://www.w3.org/2000/svg", "")


def test_report_escapes_channel_names(tmp_path):
    rec = make_recording(background(n_channels=1), names=["<script>alert(1)</script>"])
    lab = label(channels=("<script>alert(1)</script>",))
    out = tmp_path / "report.html"
    render_report(rec, [lab], out)
    text = out.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text


def test_report_with_no_labels(tmp_path):
    rec = make_recording(background())
    out = tmp_path / "report.html"
    render_report(rec, [], out)
    text = out.read_text(encoding="utf-8")
    assert "No artifacts detected." in text
    assert "No labels." in text
    assert "Flagged Channel Previews" not in text
    assert "Per-Channel Summary" not in text


def test_report_title_is_escaped(tmp_path):
    rec = make_recording(background())
    out = tmp_path / "report.html"
    render_report(rec, [label()], out, title="<b>NiX</b>")
    text = out.read_text(encoding="utf-8")
    assert "<title>&lt;b&gt;NiX&lt;/b&gt;</title>" in text


def test_report_includes_sparklines_and_channel_summary(tmp_path):
    rec = make_recording(background())
    labels = [
        label(family="eye", start=1.0, end=1.4, channels=("Fp1",)),
        label(family="motion", kind="jump", start=3.0, end=3.3, channels=("Fp1",)),
        label(family="muscle", kind="emg", start=5.0, end=5.5, channels=("Cz",)),
    ]
    out = tmp_path / "report.html"
    render_report(rec, labels, out)
    text = out.read_text(encoding="utf-8")
    assert "Per-Channel Summary" in text
    assert "Flagged Channel Previews" in text
    assert text.count('class="sparkline"') == 2
    assert 'aria-label="Waveform preview for Fp1"' in text
    assert 'aria-label="Waveform preview for Cz"' in text
    # Fp1 has more labels than Cz, so it appears first.
    assert text.index("Waveform preview for Fp1") < text.index("Waveform preview for Cz")
    # Shaded artifact spans use family colors.
    assert "#7c3aed" in text  # eye
    assert "#d97706" in text  # motion
    assert "#0891b2" in text  # muscle


def test_report_respects_max_sparklines_cap(tmp_path):
    names = [f"ch{i}" for i in range(6)]
    rec = make_recording(background(n_channels=6), names=names)
    labels = [
        label(channels=("ch3",), start=0.5, end=0.8),
        label(channels=("ch3",), start=1.5, end=1.8),
        label(channels=("ch3",), start=2.5, end=2.8),
        label(channels=("ch1",), start=0.5, end=0.8),
        label(channels=("ch1",), start=1.5, end=1.8),
        label(channels=("ch0",), start=0.5, end=0.8),
        label(channels=("ch2",), start=0.5, end=0.8),
        label(channels=("ch4",), start=0.5, end=0.8),
        label(channels=("ch5",), start=0.5, end=0.8),
    ]
    out = tmp_path / "capped.html"
    render_report(rec, labels, out, max_sparklines=2)
    text = out.read_text(encoding="utf-8")
    assert text.count('class="sparkline"') == 2
    assert 'aria-label="Waveform preview for ch3"' in text
    assert 'aria-label="Waveform preview for ch1"' in text
    assert 'aria-label="Waveform preview for ch5"' not in text
    assert "Showing top 2 of 6 flagged channels" in text


def test_report_sparklines_handle_zero_cap_and_flat_signal(tmp_path):
    data = np.zeros((2, 500), dtype=np.float64)
    rec = make_recording(data, names=["Flat1", "Flat2"])
    labels = [label(family="fault", kind="flat", start=0.0, end=2.0, channels=("Flat1",))]

    out_flat = tmp_path / "flat.html"
    render_report(rec, labels, out_flat)
    flat_text = out_flat.read_text(encoding="utf-8")
    assert 'class="sparkline"' in flat_text
    assert 'stroke="#cbd5e1"' in flat_text

    out_zero = tmp_path / "zero.html"
    render_report(rec, labels, out_zero, max_sparklines=0)
    zero_text = out_zero.read_text(encoding="utf-8")
    assert "Per-Channel Summary" in zero_text
    assert "Flagged Channel Previews" not in zero_text


def test_report_ignores_unknown_channel_for_sparkline(tmp_path):
    rec = make_recording(background(n_channels=1), names=["Fp1"])
    labels = [label(channels=("UnknownCh",))]
    out = tmp_path / "unknown.html"
    render_report(rec, labels, out)
    text = out.read_text(encoding="utf-8")
    assert "Per-Channel Summary" in text
    assert "UnknownCh" in text
    assert "Flagged Channel Previews" not in text


def test_report_sparkline_escapes_channel_aria_and_title(tmp_path):
    name = 'A"B<C>&D'
    rec = make_recording(background(n_channels=1), names=[name])
    labels = [label(channels=(name,), kind='blink"><script>')]
    out = tmp_path / "escape.html"
    render_report(rec, labels, out)
    text = out.read_text(encoding="utf-8")
    assert "<script>" not in text
    assert "A&quot;B&lt;C&gt;&amp;D" in text
    assert "blink&quot;&gt;&lt;script&gt;" in text


def test_batch_report_renders_sorted_table_and_links(tmp_path):
    entries = [
        {
            "name": "z_rec.edf",
            "n_channels": 64,
            "sfreq": 160.0,
            "duration": 125.0,
            "counts": {"eye": 10, "muscle": 2, "motion": 1, "fault": 0},
            "total_labels": 13,
            "report_href": "reports/z_rec.html",
        },
        {
            "name": "a_rec.csv",
            "n_channels": 14,
            "sfreq": 128.0,
            "duration": 60.0,
            "counts": {"eye": 3, "muscle": 0, "motion": 4, "fault": 1},
            "total_labels": 8,
        },
    ]
    out = tmp_path / "batch" / "index.html"
    path = render_batch_report(entries, out, title="Batch <b>Summary</b>")
    assert path == out
    text = out.read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>")
    assert "<title>Batch &lt;b&gt;Summary&lt;/b&gt;</title>" in text
    # Sorted by filename.
    assert text.index("a_rec.csv") < text.index("z_rec.edf")
    # Clickable link only when report_href is provided.
    assert '<a href="reports/z_rec.html">z_rec.edf</a>' in text
    assert "<a href=" in text and text.count("<a href=") == 1
    # Aggregate totals.
    assert "2 recording(s) · 185.00 s total" in text
    assert "<strong>21</strong> label(s)" in text
    assert "eye: 13" in text
    assert "muscle: 2" in text
    assert "motion: 5" in text
    assert "fault: 1" in text
    assert "http://" not in text


def test_batch_report_empty_and_escaping(tmp_path):
    out_empty = tmp_path / "empty.html"
    render_batch_report([], out_empty)
    empty_text = out_empty.read_text(encoding="utf-8")
    assert "0 recording(s)" in empty_text
    assert "No recordings." in empty_text

    out_xss = tmp_path / "xss.html"
    render_batch_report(
        [
            {
                "name": "<script>alert(1)</script>",
                "n_channels": 4,
                "sfreq": 250.0,
                "duration": 10.0,
                "counts": {"eye": 1},
                "total_labels": 1,
                "report_href": 'a" onclick="alert(1).html',
            }
        ],
        out_xss,
    )
    xss_text = out_xss.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in xss_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in xss_text
    assert 'onclick="alert(1)' not in xss_text
    assert 'href="a%22%20onclick%3D%22alert%281%29.html"' in xss_text

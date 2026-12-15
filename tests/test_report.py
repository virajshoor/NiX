from __future__ import annotations

from conftest import background, make_recording

from nix.labels import ArtifactLabel
from nix.report import render_report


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


def test_report_title_is_escaped(tmp_path):
    rec = make_recording(background())
    out = tmp_path / "report.html"
    render_report(rec, [label()], out, title="<b>NiX</b>")
    text = out.read_text(encoding="utf-8")
    assert "<title>&lt;b&gt;NiX&lt;/b&gt;</title>" in text

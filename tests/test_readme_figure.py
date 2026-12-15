from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_readme_figure.py"


def load_renderer():
    spec = importlib.util.spec_from_file_location("render_readme_figure", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_renders_png_from_real_recording(tmp_path):
    module = load_renderer()
    output = module.render(tmp_path / "figure.png")
    assert output.exists()
    assert output.stat().st_size > 10_000
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_figure_uses_committed_sample_data():
    module = load_renderer()
    assert module.RECORDING.exists()
    assert module.CHANNEL in module.read_recording(module.RECORDING).channel_names

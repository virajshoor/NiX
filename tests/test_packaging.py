from __future__ import annotations

from pathlib import Path

import pytest

from nix import __version__

ROOT = Path(__file__).resolve().parents[1]


def test_license_file_is_mit():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "Permission is hereby granted" in text
    assert "Copyright (c) 2026" in text
    assert "WITHOUT WARRANTY" in text


def test_pyproject_metadata_matches_package():
    tomllib = pytest.importorskip("tomllib", reason="tomllib requires Python 3.11+")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert project["version"] == __version__ == "1.0.0"


def test_readme_links_to_the_license():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "[`LICENSE`](./LICENSE)" in readme
    assert "MIT License" in readme

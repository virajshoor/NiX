#!/usr/bin/env python3
"""Download and prepare the public EEG samples used by NiX's examples and tests.

Sources
-------
- PhysioNet EEG Motor Movement/Imagery Dataset (Schalk et al., 2009),
  ODC-BY 1.0: https://physionet.org/content/eegmmidb/1.0.0/
- UCI Machine Learning Repository, EEG Eye State (Roesler & Suendermann, 2013),
  CC BY 4.0: https://archive.ics.uci.edu/dataset/264/eeg+eye+state

Usage::

    python scripts/fetch_sample_data.py [--force]

Files land in ``examples/data/`` and are committed to the repository so that
tests and examples run offline. The raw archives are kept out of the tree.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

PHYSIONET_BASE = "https://physionet.org/files/eegmmidb/1.0.0/S001"
PHYSIONET_FILES = ("S001R01.edf", "S001R03.edf")
UCI_ZIP = "https://archive.ics.uci.edu/static/public/264/eeg+eye+state.zip"
UCI_CSV = "eeg_eye_state_60s.csv"
UCI_SFREQ = 128.0
UCI_SECONDS = 60

DATA_DIR = Path(__file__).resolve().parent.parent / "examples" / "data"


def _download(url: str) -> bytes:
    print(f"downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310
        return response.read()


def fetch_physionet(force: bool) -> None:
    for name in PHYSIONET_FILES:
        target = DATA_DIR / name
        if target.exists() and not force:
            print(f"keeping {target}", file=sys.stderr)
            continue
        target.write_bytes(_download(f"{PHYSIONET_BASE}/{name}"))
        print(f"wrote {target}", file=sys.stderr)


def _parse_arff(text: str) -> tuple[list[str], list[list[float]]]:
    attributes: list[str] = []
    rows: list[list[float]] = []
    in_data = False
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        lowered = stripped.lower()
        if lowered.startswith("@attribute"):
            attributes.append(stripped.split()[1])
        elif lowered.startswith("@data"):
            in_data = True
        elif in_data:
            rows.append([float(value) for value in stripped.split(",")])
    if not attributes or not rows:
        raise ValueError("ARFF file has no attributes or data")
    return attributes, rows


def fetch_uci(force: bool) -> None:
    target = DATA_DIR / UCI_CSV
    if target.exists() and not force:
        print(f"keeping {target}", file=sys.stderr)
        return
    payload = _download(UCI_ZIP)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        arff_name = next(n for n in archive.namelist() if n.lower().endswith(".arff"))
        text = archive.read(arff_name).decode("utf-8")
    attributes, rows = _parse_arff(text)
    if attributes[-1].lower() == "eyedetection":
        attributes = attributes[:-1]
        rows = [row[:-1] for row in rows]
    if len(attributes) != 14:
        raise ValueError(f"expected 14 EEG channels, got {len(attributes)}")

    n_samples = min(len(rows), int(UCI_SFREQ * UCI_SECONDS))
    lines = ["time," + ",".join(attributes)]
    for index in range(n_samples):
        values = ",".join(f"{value:.2f}" for value in rows[index])
        lines.append(f"{index / UCI_SFREQ:.9f},{values}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target} ({n_samples} samples)", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetch_physionet(args.force)
    fetch_uci(args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

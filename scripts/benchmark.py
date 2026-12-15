"""Measure read and detection time on the committed samples and a long synthetic run.

Run with::

    uv run python scripts/benchmark.py

The synthetic recording is generated in memory and excluded from the timings.
This measures runtime only; NiX has no accuracy benchmark (see README).
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from nix.detect import detect_artifacts
from nix.io import read_recording
from nix.recording import Recording

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
SAMPLES = ("S001R01.edf", "S001R03.edf", "eeg_eye_state_60s.csv")


def time_call(fn: Callable[[], object], repeat: int) -> float:
    """Best-of-``repeat`` wall time in seconds (best-of is less noisy than mean)."""
    timings = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def synthetic(channels: int = 64, duration_s: float = 600.0, sfreq: float = 160.0) -> Recording:
    rng = np.random.default_rng(0)
    data = rng.standard_normal((channels, int(duration_s * sfreq)))
    return Recording(
        data=data,
        sfreq=sfreq,
        channel_names=tuple(f"ch{i}" for i in range(channels)),
    )


def report(name: str, rec: Recording, read_s: float | None, repeat: int) -> None:
    detect_s = time_call(lambda: detect_artifacts(rec), repeat)
    read = f"{read_s * 1000:8.1f}" if read_s is not None else "       -"
    print(
        f"{name:<28} {rec.n_channels:>3} ch {rec.duration:>7.1f} s "
        f"read {read} ms  detect {detect_s * 1000:8.1f} ms"
    )


def main() -> None:
    print(f"{'recording':<28} {'channels':>7} {'duration':>10}  read            detect")
    for filename in SAMPLES:
        path = DATA / filename
        if not path.exists():
            print(f"{filename:<28} missing; run scripts/fetch_sample_data.py")
            continue
        read_s = time_call(lambda p=path: read_recording(p), 3)
        rec = read_recording(path)
        report(filename, rec, read_s, 5)
    report("synthetic 64 ch x 600 s", synthetic(), None, 2)


if __name__ == "__main__":
    main()

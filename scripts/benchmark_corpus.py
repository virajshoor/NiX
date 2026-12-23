"""Benchmark NiX detectors against annotated EEG recordings or sample data.

Supports two modes:

1. Corpus mode: point at a directory of recording + ``events.tsv`` (or ``.tsv``)
   pairs, or a single recording with ``--events``. Annotation strings are mapped
   to NiX artifact families using a default substring mapping (configurable via
   ``--mapping`` JSON mapping substrings to family names). Per-family precision,
   recall, F1, and median onset latency are reported using a configurable
   matching tolerance (default: ``0.1`` s, matching ``nix.evaluate``).

2. Sample mode (``--sample``): run an offline self-check on the committed
   ``examples/data/`` recordings, printing baseline label summaries alongside
   ``nix.evaluate`` semi-synthetic metrics in a single Markdown or JSON table.

Examples::

    uv run python scripts/benchmark_corpus.py --sample
    uv run python scripts/benchmark_corpus.py --sample --format json
    uv run python scripts/benchmark_corpus.py path/to/bids_dir --tolerance 0.1
    uv run python scripts/benchmark_corpus.py rec.edf --events rec_events.tsv --mapping map.json
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nix.detect import detect_artifacts
from nix.evaluate import MATCH_TOLERANCE_S, evaluate
from nix.io import FORMATS, read_recording
from nix.labels import FAMILIES, ArtifactLabel

DATA_DIR = Path(__file__).resolve().parents[1] / "examples" / "data"
SAMPLES: tuple[str, ...] = ("S001R01.edf", "S001R03.edf", "eeg_eye_state_60s.csv")

DEFAULT_MAPPING: dict[str, str] = {
    "blink": "eye",
    "eog": "eye",
    "eye": "eye",
    "ocular": "eye",
    "saccade": "eye",
    "emg": "muscle",
    "muscle": "muscle",
    "chew": "muscle",
    "jaw": "muscle",
    "clench": "muscle",
    "motion": "motion",
    "movement": "motion",
    "pop": "motion",
    "jump": "motion",
    "electrode": "motion",
    "flat": "fault",
    "clip": "fault",
    "drift": "fault",
    "noise": "fault",
    "noisy": "fault",
    "fault": "fault",
}


@dataclass(frozen=True)
class AnnotationEvent:
    """One ground-truth artifact event parsed from an annotation TSV."""

    family: str
    label: str
    start: float
    end: float
    channels: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkRow:
    """Per-family benchmark result."""

    family: str
    annotated: int
    detected: int
    matched: int
    precision: float
    recall: float
    f1: float
    median_latency_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "annotated": self.annotated,
            "detected": self.detected,
            "matched": self.matched,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "median_latency_s": (
                None if self.median_latency_s is None else round(self.median_latency_s, 4)
            ),
        }


def load_mapping(path: Path | None) -> dict[str, str]:
    """Load and validate an optional JSON annotation-substring mapping."""
    mapping = dict(DEFAULT_MAPPING)
    if path is None:
        return mapping
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"mapping JSON must be an object, got {type(payload).__name__}")
    for key, value in payload.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("mapping JSON keys and values must be strings")
        family = value.strip().lower()
        if family not in FAMILIES:
            raise ValueError(f"unknown family {value!r} for {key!r}; expected one of {FAMILIES}")
        mapping[key.strip().lower()] = family
    return mapping


def map_annotation(text: str, mapping: dict[str, str]) -> str | None:
    """Map an annotation description to a NiX family using substring matching."""
    lowered = text.strip().lower()
    if not lowered or lowered == "n/a":
        return None
    if lowered in mapping:
        return mapping[lowered]
    for token, family in mapping.items():
        if token and token in lowered:
            return family
    return None


def _parse_float(value: str | None, default: float = 0.0) -> float | None:
    if value is None:
        return default
    stripped = value.strip()
    if not stripped or stripped.lower() == "n/a":
        return default
    try:
        parsed = float(stripped)
    except ValueError:
        return None
    return parsed if np.isfinite(parsed) else None


def _parse_channels(raw: str | None) -> tuple[str, ...]:
    if raw is None:
        return ()
    stripped = raw.strip()
    if not stripped or stripped.lower() in {"n/a", "all", "*"}:
        return ()
    return tuple(part.strip() for part in stripped.replace(";", ",").split(",") if part.strip())


def load_events_tsv(path: Path, mapping: dict[str, str]) -> list[AnnotationEvent]:
    """Parse a BIDS ``events.tsv`` (or compatible TSV) into annotation events."""
    events: list[AnnotationEvent] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            return events
        lower_fields = {name.strip().lower(): name for name in reader.fieldnames}
        onset_col = lower_fields.get("onset") or lower_fields.get("start")
        duration_col = lower_fields.get("duration")
        end_col = lower_fields.get("end")
        label_cols = [
            lower_fields[k]
            for k in ("trial_type", "label", "description", "value", "kind", "annotation")
            if k in lower_fields
        ]
        channel_col = lower_fields.get("channel") or lower_fields.get("channels")
        if onset_col is None or not label_cols:
            raise ValueError(
                f"{path}: expected onset/start column and one of "
                "trial_type/label/description/value/kind/annotation"
            )
        for row in reader:
            onset = _parse_float(row.get(onset_col), default=-1.0)
            if onset is None or onset < 0:
                continue
            if duration_col is not None:
                duration = _parse_float(row.get(duration_col), default=0.0)
                end = onset + max(0.0, duration or 0.0)
            elif end_col is not None:
                parsed_end = _parse_float(row.get(end_col), default=onset)
                end = max(onset, parsed_end if parsed_end is not None else onset)
            else:
                end = onset

            family: str | None = None
            raw_label = ""
            for col in label_cols:
                candidate = (row.get(col) or "").strip()
                mapped = map_annotation(candidate, mapping)
                if mapped is not None:
                    family = mapped
                    raw_label = candidate
                    break
            if family is None:
                continue
            channels = _parse_channels(row.get(channel_col)) if channel_col else ()
            events.append(
                AnnotationEvent(
                    family=family,
                    label=raw_label,
                    start=onset,
                    end=end,
                    channels=channels,
                )
            )
    return events


def match_events(
    truth: list[AnnotationEvent],
    detected: list[ArtifactLabel],
    tolerance: float,
) -> list[tuple[AnnotationEvent, ArtifactLabel]]:
    """Greedy one-to-one matching on family, optional channels, and time overlap."""
    used: set[int] = set()
    pairs: list[tuple[AnnotationEvent, ArtifactLabel]] = []
    for target in sorted(truth, key=lambda event: event.start):
        target_channels = set(target.channels)
        candidates = [
            (index, label)
            for index, label in enumerate(detected)
            if index not in used
            and label.family == target.family
            and (not target_channels or bool(set(label.channels) & target_channels))
            and label.start <= target.end + tolerance
            and target.start <= label.end + tolerance
        ]
        if not candidates:
            continue
        index, label = min(candidates, key=lambda item: abs(item[1].start - target.start))
        used.add(index)
        pairs.append((target, label))
    return pairs


def compute_family_metrics(
    truth: list[AnnotationEvent],
    detected: list[ArtifactLabel],
    tolerance: float,
) -> list[BenchmarkRow]:
    """Compute per-family precision, recall, F1, and median onset latency."""
    pairs = match_events(truth, detected, tolerance)
    rows: list[BenchmarkRow] = []
    for family in FAMILIES:
        fam_truth = [event for event in truth if event.family == family]
        fam_detected = [label for label in detected if label.family == family]
        fam_pairs = [(target, found) for target, found in pairs if target.family == family]
        annotated = len(fam_truth)
        n_detected = len(fam_detected)
        matched = len(fam_pairs)
        precision = matched / n_detected if n_detected else 1.0
        recall = matched / annotated if annotated else 1.0
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        latencies = [abs(found.start - target.start) for target, found in fam_pairs]
        rows.append(
            BenchmarkRow(
                family=family,
                annotated=annotated,
                detected=n_detected,
                matched=matched,
                precision=precision,
                recall=recall,
                f1=f1,
                median_latency_s=float(np.median(latencies)) if latencies else None,
            )
        )
    return rows


def find_corpus_pairs(directory: Path) -> list[tuple[Path, Path]]:
    """Discover ``(recording, events_tsv)`` pairs inside ``directory``."""
    supported = {f".{fmt}" for fmt in FORMATS}
    pairs: list[tuple[Path, Path]] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in supported or suffix == ".tsv":
            continue
        stem = path.stem
        candidates: list[Path] = []
        if stem.endswith("_eeg"):
            candidates.append(path.with_name(f"{stem[:-4]}_events.tsv"))
        candidates.append(path.with_name(f"{stem}_events.tsv"))
        candidates.append(path.with_name(f"{stem}.tsv"))
        for tsv in candidates:
            if tsv.is_file():
                pairs.append((path, tsv))
                break
    return pairs


def _format_latency(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds * 1000:.0f} ms"


def _format_corpus_markdown(
    rows: list[BenchmarkRow],
    n_recordings: int,
    tolerance: float,
) -> str:
    lines = [
        f"Annotated corpus benchmark ({n_recordings} recording(s), tolerance={tolerance:g} s)",
        "",
        "| Family | Annotated | Detected | Matched | Precision | Recall | F1 | Median Latency |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.family} | {row.annotated} | {row.detected} | {row.matched} | "
            f"{row.precision:.2f} | {row.recall:.2f} | {row.f1:.2f} | "
            f"{_format_latency(row.median_latency_s)} |"
        )
    return "\n".join(lines)


def run_corpus(
    target: Path,
    *,
    events_path: Path | None,
    mapping: dict[str, str],
    tolerance: float,
    sfreq: float | None,
    output_format: str,
) -> int:
    if target.is_file():
        if events_path is None:
            raise ValueError("--events is required when benchmarking a single recording file")
        pairs = [(target, events_path)]
    elif target.is_dir():
        pairs = find_corpus_pairs(target)
        if not pairs:
            raise ValueError(f"no recording + events.tsv pairs found in {target}")
    else:
        raise FileNotFoundError(f"path not found: {target}")

    annotated_counts = {family: 0 for family in FAMILIES}
    detected_counts = {family: 0 for family in FAMILIES}
    matched_counts = {family: 0 for family in FAMILIES}
    latencies_by_family: dict[str, list[float]] = {family: [] for family in FAMILIES}
    # Keep events/detections scoped per recording during matching so timestamps
    # from different files never cross-match.
    for rec_path, tsv_path in pairs:
        rec = read_recording(rec_path, sfreq=sfreq)
        truth = load_events_tsv(tsv_path, mapping)
        detected = detect_artifacts(rec)
        del rec
        for event in truth:
            annotated_counts[event.family] += 1
        for label in detected:
            detected_counts[label.family] += 1
        for event, label in match_events(truth, detected, tolerance):
            matched_counts[event.family] += 1
            latencies_by_family[event.family].append(abs(label.start - event.start))

    rows: list[BenchmarkRow] = []
    for family in FAMILIES:
        annotated = annotated_counts[family]
        n_detected = detected_counts[family]
        matched = matched_counts[family]
        precision = matched / n_detected if n_detected else 1.0
        recall = matched / annotated if annotated else 1.0
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        latencies = latencies_by_family[family]
        rows.append(
            BenchmarkRow(
                family=family,
                annotated=annotated,
                detected=n_detected,
                matched=matched,
                precision=precision,
                recall=recall,
                f1=f1,
                median_latency_s=float(np.median(latencies)) if latencies else None,
            )
        )

    if output_format == "json":
        payload = {
            "mode": "corpus",
            "recordings": len(pairs),
            "tolerance_s": tolerance,
            "families": [row.to_dict() for row in rows],
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_corpus_markdown(rows, len(pairs), tolerance))
    return 0


def run_sample(output_format: str, *, seed: int) -> int:
    """Run offline self-check on committed ``examples/data/`` recordings."""
    records: list[dict[str, Any]] = []
    for filename in SAMPLES:
        path = DATA_DIR / filename
        if not path.is_file():
            continue
        rec = read_recording(path)
        report = evaluate(rec, seed=seed)
        for metrics in report.families:
            records.append(
                {
                    "recording": filename,
                    "channels": rec.n_channels,
                    "duration_s": round(rec.duration, 2),
                    "family": metrics.family,
                    "baseline": report.baseline_counts.get(metrics.family, 0),
                    "injected": metrics.injected,
                    "detected": metrics.detected,
                    "matched": metrics.matched,
                    "precision": round(metrics.precision, 4),
                    "recall": round(metrics.recall, 4),
                    "f1": round(metrics.f1, 4),
                    "median_latency_s": (
                        None
                        if metrics.median_latency_s is None
                        else round(metrics.median_latency_s, 4)
                    ),
                    "brier": None if report.brier is None else round(report.brier, 4),
                    "ece": None if report.ece is None else round(report.ece, 4),
                }
            )
    if not records:
        raise FileNotFoundError(
            f"no sample recordings found in {DATA_DIR}; run scripts/fetch_sample_data.py"
        )
    if output_format == "json":
        payload = {
            "mode": "sample",
            "seed": seed,
            "tolerance_s": MATCH_TOLERANCE_S,
            "rows": records,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        lines = [
            f"Sample self-check (seed={seed}, tolerance={MATCH_TOLERANCE_S:g} s)",
            "",
            "| Recording | Family | Baseline | Injected | Detected | Matched | "
            "Precision | Recall | F1 | Median Latency | Brier | ECE |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in records:
            brier = "-" if row["brier"] is None else f"{row['brier']:.3f}"
            ece = "-" if row["ece"] is None else f"{row['ece']:.3f}"
            lines.append(
                f"| {row['recording']} | {row['family']} | {row['baseline']} | "
                f"{row['injected']} | {row['detected']} | {row['matched']} | "
                f"{row['precision']:.2f} | {row['recall']:.2f} | {row['f1']:.2f} | "
                f"{_format_latency(row['median_latency_s'])} | {brier} | {ece} |"
            )
        print("\n".join(lines))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark NiX detectors against annotated recordings or sample data."
    )
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        help="Directory of recording + events.tsv pairs, or a single recording file.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Run offline self-check on committed examples/data/ recordings.",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=None,
        help="Annotation TSV path when target is a single recording file.",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Optional JSON file mapping annotation substrings to NiX families.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=MATCH_TOLERANCE_S,
        help=f"Matching tolerance in seconds (default: {MATCH_TOLERANCE_S}).",
    )
    parser.add_argument(
        "--sfreq",
        type=float,
        default=None,
        help="Sampling rate override for text/NumPy recordings.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for --sample semi-synthetic evaluation (default: 0).",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        dest="output_format",
        help="Output table format (default: markdown).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.tolerance < 0:
        parser.error("--tolerance must be non-negative")
    if args.sample:
        return run_sample(args.output_format, seed=args.seed)
    if args.target is None:
        parser.error("provide a recording/directory path or pass --sample")
    mapping = load_mapping(args.mapping)
    return run_corpus(
        args.target,
        events_path=args.events,
        mapping=mapping,
        tolerance=args.tolerance,
        sfreq=args.sfreq,
        output_format=args.output_format,
    )


if __name__ == "__main__":
    raise SystemExit(main())

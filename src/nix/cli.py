"""Command-line interface: ``nix scan``, ``nix eval``, and ``nix report``."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from nix import __version__
from nix.detect import DetectorConfig, detect_artifacts
from nix.detect.config import load_config
from nix.evaluate import evaluate
from nix.interop import write_bids_events
from nix.io import FORMATS, read_recording
from nix.labels import FAMILIES, ArtifactLabel, labels_to_json
from nix.recording import Recording
from nix.report import render_report

_SUFFIXES = {f".{fmt}" for fmt in FORMATS}


def _confidence(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid confidence {value!r}") from None
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("confidence must be between 0 and 1")
    return number


def _add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="recording file, or a directory to batch scan")
    parser.add_argument(
        "--format",
        choices=FORMATS,
        help="input format (default: infer from the file extension)",
    )
    parser.add_argument(
        "--sfreq",
        type=float,
        help="sampling rate in Hz (required for .npy/.csv without a time column)",
    )
    parser.add_argument("--variable", help="variable name to read from a .mat file")
    parser.add_argument("--channels", help="comma-separated channel names to scan (default: all)")
    parser.add_argument("--start", type=float, help="start time in seconds")
    parser.add_argument("--stop", type=float, help="stop time in seconds")


def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="JSON detector config (see DetectorConfig)")
    parser.add_argument(
        "--families",
        help=f"comma-separated subset of {','.join(FAMILIES)} (default: all)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nix",
        description="NiX: detect EEG artifacts and report them as inspectable labels.",
    )
    parser.add_argument("--version", action="version", version=f"nix {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="scan a recording and report artifact labels")
    _add_input_arguments(scan)
    _add_config_arguments(scan)
    scan.add_argument("-o", "--output", type=Path, help="write labels as JSON to this path")
    scan.add_argument("--bids-events", type=Path, help="write labels as BIDS events.tsv")
    scan.add_argument(
        "--min-confidence",
        type=_confidence,
        help="drop labels below this confidence (0-1)",
    )
    scan.add_argument("--no-merge", action="store_true", help="keep per-window labels unmerged")
    scan.add_argument(
        "--fail-on-artifact",
        action="store_true",
        help="exit with status 1 if any artifact label is produced",
    )
    scan.add_argument("--quiet", action="store_true", help="suppress the text summary")

    evaluate_parser = subparsers.add_parser(
        "eval", help="measure detection on semi-synthetic injections"
    )
    _add_input_arguments(evaluate_parser)
    _add_config_arguments(evaluate_parser)
    evaluate_parser.add_argument("--seed", type=int, default=0, help="injection seed")
    evaluate_parser.add_argument("--blinks", type=int, default=3, help="blink injections")
    evaluate_parser.add_argument("--muscle", type=int, default=2, help="EMG burst injections")
    evaluate_parser.add_argument("--motion", type=int, default=2, help="step injections")
    evaluate_parser.add_argument("--faults", type=int, default=1, help="channel-fault injections")
    evaluate_parser.add_argument("--json", action="store_true", help="print the report as JSON")

    report = subparsers.add_parser("report", help="write a self-contained HTML quality report")
    _add_input_arguments(report)
    _add_config_arguments(report)
    report.add_argument("-o", "--output", type=Path, required=True, help="HTML output path")
    report.add_argument("--min-confidence", type=_confidence, help="drop labels below this")
    report.add_argument("--title", help="report title")
    report.add_argument("--quiet", action="store_true", help="suppress the confirmation line")
    return parser


def _parse_list(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        raise ValueError("expected a non-empty comma-separated list")
    return items


def _build_config(args: argparse.Namespace) -> DetectorConfig:
    config = load_config(args.config) if args.config is not None else DetectorConfig()
    families = _parse_list(getattr(args, "families", None))
    if families is not None:
        payload = config.to_dict()
        payload["families"] = list(families)
        config = DetectorConfig.from_dict(payload)
    return config


def _read(args: argparse.Namespace, path: Path) -> Recording:
    rec = read_recording(
        path,
        fmt=args.format,
        sfreq=args.sfreq,
        variable=args.variable,
    )
    channels = _parse_list(args.channels)
    if channels is not None:
        rec = rec.select(list(channels))
    if args.start is not None or args.stop is not None:
        rec = rec.slice(args.start or 0.0, args.stop)
    return rec


def _filter(labels: list[ArtifactLabel], minimum: float | None) -> list[ArtifactLabel]:
    if minimum is None:
        return labels
    return [label for label in labels if label.confidence >= minimum]


def _print_summary(rec: Recording, labels: list[ArtifactLabel], out) -> None:
    print(
        f"recording: {rec.n_channels} channels, {rec.n_samples} samples, "
        f"{rec.sfreq:g} Hz, {rec.duration:.2f} s",
        file=out,
    )
    if not labels:
        print("no artifacts detected", file=out)
        return
    counts = Counter(label.family for label in labels)
    summary = ", ".join(f"{family}: {counts[family]}" for family in FAMILIES if counts[family])
    print(f"detected {len(labels)} label(s) ({summary})", file=out)
    for label in labels:
        channels = ",".join(label.channels)
        print(
            f"  [{label.start:8.3f}-{label.end:8.3f}] {label.family}/{label.kind} "
            f"conf={label.confidence:.2f} channels={channels}",
            file=out,
        )


def _scan_one(
    path: Path,
    args: argparse.Namespace,
    config: DetectorConfig,
    *,
    output: Path | None,
    events: Path | None,
    batch: bool = False,
) -> list[ArtifactLabel]:
    rec = _read(args, path)
    labels = _filter(detect_artifacts(rec, config, merge=not args.no_merge), args.min_confidence)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            output.write_text(labels_to_json(labels) + "\n", encoding="utf-8")
        except OSError as exc:
            raise OSError(f"cannot write {output}: {exc}") from exc
    if events is not None:
        try:
            write_bids_events(events, labels)
        except OSError as exc:
            raise OSError(f"cannot write {events}: {exc}") from exc
    if not args.quiet:
        if batch:
            counts = Counter(label.family for label in labels)
            summary = ", ".join(
                f"{family}: {counts[family]}" for family in FAMILIES if counts[family]
            )
            print(f"{path.name}: {len(labels)} label(s) ({summary or 'none'})")
        else:
            _print_summary(rec, labels, sys.stdout)
        if output is not None:
            print(f"wrote {len(labels)} label(s) to {output}")
        if events is not None:
            print(f"wrote {len(labels)} event(s) to {events}")
    return labels


def _scan_directory(directory: Path, args: argparse.Namespace, config: DetectorConfig) -> int:
    files = sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in _SUFFIXES
    )
    if not files:
        print(f"nix: error: no supported recordings in {directory}", file=sys.stderr)
        return 2
    output_dir = args.output
    events_dir = args.bids_events
    for target in (output_dir, events_dir):
        if target is not None and target.exists() and not target.is_dir():
            print(f"nix: error: {target} must be a directory for batch scans", file=sys.stderr)
            return 2
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    if events_dir is not None:
        events_dir.mkdir(parents=True, exist_ok=True)

    errors = 0
    any_labels = False
    for path in files:
        output = None if output_dir is None else output_dir / f"{path.stem}.json"
        events = None if events_dir is None else events_dir / f"{path.stem}.tsv"
        try:
            labels = _scan_one(path, args, config, output=output, events=events, batch=True)
        except (ValueError, KeyError, OSError) as exc:
            print(f"nix: error: {path.name}: {exc}", file=sys.stderr)
            errors += 1
            continue
        any_labels = any_labels or bool(labels)
    if errors:
        return 2
    if args.fail_on_artifact and any_labels:
        return 1
    return 0


def _scan(args: argparse.Namespace, config: DetectorConfig) -> int:
    if args.input.is_dir():
        return _scan_directory(args.input, args, config)
    try:
        labels = _scan_one(args.input, args, config, output=args.output, events=args.bids_events)
    except (ValueError, KeyError, OSError) as exc:
        print(f"nix: error: {exc}", file=sys.stderr)
        return 2
    if args.fail_on_artifact and labels:
        return 1
    return 0


def _eval(args: argparse.Namespace, config: DetectorConfig) -> int:
    try:
        rec = _read(args, args.input)
        report = evaluate(
            rec,
            config,
            n_blinks=args.blinks,
            n_muscle=args.muscle,
            n_motion=args.motion,
            n_faults=args.faults,
            seed=args.seed,
        )
    except (ValueError, KeyError, OSError) as exc:
        print(f"nix: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(report.to_json())
    else:
        print(f"seed {report.seed} · baseline labels: {report.baseline_counts}")
        print(report.format_table())
    return 0


def _report(args: argparse.Namespace, config: DetectorConfig) -> int:
    try:
        rec = _read(args, args.input)
        labels = _filter(detect_artifacts(rec, config), args.min_confidence)
        title = args.title or f"NiX report — {args.input.name}"
        path = render_report(rec, labels, args.output, title=title)
    except (ValueError, KeyError, OSError) as exc:
        print(f"nix: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(f"wrote {len(labels)} label(s) to {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        config = _build_config(args)
    except (ValueError, KeyError, OSError) as exc:
        print(f"nix: error: {exc}", file=sys.stderr)
        return 2
    if args.command == "scan":
        return _scan(args, config)
    if args.command == "eval":
        return _eval(args, config)
    return _report(args, config)


def run() -> None:
    """Console-script entry point."""
    raise SystemExit(main())


if __name__ == "__main__":  # pragma: no cover
    run()

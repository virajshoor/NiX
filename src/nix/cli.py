"""Command-line interface: ``nix scan RECORDING``."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from nix import __version__
from nix.detect import DetectorConfig, detect_artifacts
from nix.io import FORMATS, read_recording
from nix.labels import FAMILIES, ArtifactLabel, labels_to_json
from nix.recording import Recording


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nix",
        description="NiX: detect EEG artifacts and report them as inspectable labels.",
    )
    parser.add_argument("--version", action="version", version=f"nix {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan = subparsers.add_parser("scan", help="scan a recording and report artifact labels")
    scan.add_argument("input", type=Path, help="recording file to scan")
    scan.add_argument("-o", "--output", type=Path, help="write labels as JSON to this path")
    scan.add_argument(
        "--format",
        choices=FORMATS,
        help="input format (default: infer from the file extension)",
    )
    scan.add_argument(
        "--sfreq",
        type=float,
        help="sampling rate in Hz (required for .npy/.csv without a time column)",
    )
    scan.add_argument("--variable", help="variable name to read from a .mat file")
    scan.add_argument("--channels", help="comma-separated channel names to scan (default: all)")
    scan.add_argument(
        "--families",
        help=f"comma-separated subset of {','.join(FAMILIES)} (default: all)",
    )
    scan.add_argument("--no-merge", action="store_true", help="keep per-window labels unmerged")
    scan.add_argument(
        "--fail-on-artifact",
        action="store_true",
        help="exit with status 1 if any artifact label is produced",
    )
    scan.add_argument("--quiet", action="store_true", help="suppress the text summary")
    return parser


def _parse_list(value: str | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    items = tuple(item.strip() for item in value.split(",") if item.strip())
    if not items:
        raise ValueError("expected a non-empty comma-separated list")
    return items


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


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        families = _parse_list(args.families)
        channels = _parse_list(args.channels)
        rec = read_recording(
            args.input,
            fmt=args.format,
            sfreq=args.sfreq,
            variable=args.variable,
        )
        if channels is not None:
            rec = rec.select(list(channels))
        config = DetectorConfig()
        if families is not None:
            config = DetectorConfig(families=families)
        labels = detect_artifacts(rec, config, merge=not args.no_merge)
    except (ValueError, KeyError, OSError) as exc:
        print(f"nix: error: {exc}", file=sys.stderr)
        return 2

    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(labels_to_json(labels) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"nix: error: cannot write {args.output}: {exc}", file=sys.stderr)
            return 2
    if not args.quiet:
        _print_summary(rec, labels, sys.stdout)
        if args.output is not None:
            print(f"wrote {len(labels)} label(s) to {args.output}", file=sys.stdout)

    if args.fail_on_artifact and labels:
        return 1
    return 0


def run() -> None:
    """Console-script entry point."""
    raise SystemExit(main())


if __name__ == "__main__":  # pragma: no cover
    run()

"""Semi-synthetic validation harness.

NiX has no annotated artifact corpus, so this module measures what can be
measured honestly: take a real (or synthetic) recording, inject artifacts with
known times, channels, and kinds, and check whether the detectors recover them.
Detections on the unmodified recording are reported separately as a baseline
false-positive proxy.

The injections are deliberately strong and stereotyped. Recall here is an
upper bound for these shapes, not an accuracy claim for clinical EEG.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from nix.detect import DetectorConfig, detect_artifacts
from nix.detect.eye import select_frontal_channels
from nix.detect.utils import robust_sigma
from nix.labels import FAMILIES, ArtifactLabel
from nix.recording import Recording

MATCH_TOLERANCE_S = 0.1
_FAULT_KINDS = ("flat", "clipping", "drift")


@dataclass(frozen=True)
class FamilyMetrics:
    family: str
    injected: int
    detected: int
    matched: int
    precision: float
    recall: float
    f1: float
    median_latency_s: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "injected": self.injected,
            "detected": self.detected,
            "matched": self.matched,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "median_latency_s": (
                None if self.median_latency_s is None else round(self.median_latency_s, 4)
            ),
        }


@dataclass(frozen=True)
class EvalReport:
    seed: int
    baseline_counts: dict[str, int]
    families: tuple[FamilyMetrics, ...]
    brier: float | None
    ece: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "baseline_counts": dict(self.baseline_counts),
            "families": [metrics.to_dict() for metrics in self.families],
            "brier": None if self.brier is None else round(self.brier, 4),
            "ece": None if self.ece is None else round(self.ece, 4),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def format_table(self) -> str:
        header = (
            f"{'family':<8} {'injected':>8} {'detected':>8} {'matched':>7} "
            f"{'precision':>9} {'recall':>7} {'f1':>6} {'latency':>9} {'baseline':>8}"
        )
        lines = [header, "-" * len(header)]
        for metrics in self.families:
            latency = (
                "-"
                if metrics.median_latency_s is None
                else f"{metrics.median_latency_s * 1000:.0f} ms"
            )
            lines.append(
                f"{metrics.family:<8} {metrics.injected:>8} {metrics.detected:>8} "
                f"{metrics.matched:>7} {metrics.precision:>9.2f} {metrics.recall:>7.2f} "
                f"{metrics.f1:>6.2f} {latency:>9} {self.baseline_counts.get(metrics.family, 0):>8}"
            )
        calibration = "-" if self.brier is None else f"brier={self.brier:.3f}"
        if self.ece is not None:
            calibration += f" ece={self.ece:.3f}"
        lines.append(f"confidence calibration: {calibration}")
        return "\n".join(lines)


def _pick_channel(
    rng: np.random.Generator, candidates: list[int], used: set[int], fallback: list[int]
) -> int:
    available = [index for index in candidates if index not in used]
    pool = available or [index for index in fallback if index not in used] or fallback
    channel = int(rng.choice(pool))
    used.add(channel)
    return channel


def _event_times(
    rng: np.random.Generator, count: int, duration: float, *, margin: float, gap: float
) -> list[float]:
    if count <= 0 or duration <= 2 * margin:
        return []
    candidates = np.sort(rng.uniform(margin, duration - margin, size=count * 4))
    chosen: list[float] = []
    for time in candidates:
        if all(abs(time - other) >= gap for other in chosen):
            chosen.append(float(time))
        if len(chosen) == count:
            break
    return chosen


def inject_artifacts(
    rec: Recording,
    *,
    n_blinks: int = 3,
    n_muscle: int = 2,
    n_motion: int = 2,
    n_faults: int = 1,
    seed: int = 0,
) -> tuple[Recording, list[ArtifactLabel]]:
    """Return a copy of ``rec`` with known artifacts injected and their labels."""
    rng = np.random.default_rng(seed)
    data = rec.data.copy()
    duration = rec.duration
    names = rec.channel_names
    all_indices = list(range(rec.n_channels))
    frontal = [names.index(name) for name in select_frontal_channels(rec)]
    used: set[int] = set()
    truth: list[ArtifactLabel] = []
    t = np.arange(rec.n_samples) / rec.sfreq

    blink_times = _event_times(rng, n_blinks, duration, margin=0.6, gap=1.0)
    blink_channels = [index for index in frontal if index not in used][:4] or all_indices[:1]
    used.update(blink_channels)
    # Scale blinks to the recording's own amplitude so the same harness works on
    # synthetic backgrounds and on large-amplitude real EEG.
    blink_scale = max(float(robust_sigma(data[blink_channels[0]])), 10.0)
    for time in blink_times:
        amplitude = float(rng.uniform(6.0, 10.0) * blink_scale)
        width = float(rng.uniform(0.04, 0.08))
        pulse = amplitude * np.exp(-((t - time) ** 2) / (2.0 * width**2))
        for channel in blink_channels:
            data[channel] += pulse
        truth.append(
            ArtifactLabel(
                family="eye",
                kind="blink",
                start=max(0.0, time - 3.0 * width),
                end=min(duration, time + 3.0 * width),
                channels=tuple(names[index] for index in blink_channels),
                confidence=1.0,
                detector="injection",
            )
        )

    non_frontal = [index for index in all_indices if index not in frontal]
    for time in _event_times(rng, n_muscle, duration, margin=0.5, gap=1.0):
        channel = _pick_channel(rng, non_frontal, used, all_indices)
        burst = float(rng.uniform(0.6, 1.2))
        end = min(duration, time + burst)
        frequency = min(40.0, 0.35 * rec.sfreq)
        if frequency <= 20.0 or rec.sfreq / 2.0 <= frequency + 5.0:
            continue
        mask = (t >= time) & (t < end)
        amplitude = float(rng.uniform(30.0, 60.0))
        data[channel, mask] += amplitude * np.sin(2.0 * np.pi * frequency * t[mask])
        truth.append(
            ArtifactLabel(
                family="muscle",
                kind="emg",
                start=time,
                end=end,
                channels=(names[channel],),
                confidence=1.0,
                detector="injection",
            )
        )

    for time in _event_times(rng, n_motion, duration, margin=0.5, gap=1.0):
        channel = _pick_channel(rng, non_frontal, used, all_indices)
        amplitude = float(rng.uniform(150.0, 400.0)) * float(rng.choice((-1.0, 1.0)))
        data[channel, t >= time] += amplitude
        truth.append(
            ArtifactLabel(
                family="motion",
                kind="jump",
                start=time,
                end=min(duration, time + 0.25),
                channels=(names[channel],),
                confidence=1.0,
                detector="injection",
            )
        )

    for index in range(max(0, min(n_faults, len(_FAULT_KINDS)))):
        kind = _FAULT_KINDS[index % len(_FAULT_KINDS)]
        channel = _pick_channel(rng, non_frontal, used, all_indices)
        if kind == "flat":
            data[channel] = 0.0
        elif kind == "clipping":
            data[channel] = np.clip(100.0 * np.sin(2.0 * np.pi * 2.0 * t), -40.0, 40.0)
        else:
            data[channel] += 150.0 * t / max(duration, 1e-9)
        truth.append(
            ArtifactLabel(
                family="fault",
                kind=kind,
                start=0.0,
                end=duration,
                channels=(names[channel],),
                confidence=1.0,
                detector="injection",
            )
        )

    injected = Recording(data=data, sfreq=rec.sfreq, channel_names=rec.channel_names, unit=rec.unit)
    return injected, truth


def _match(
    truth: list[ArtifactLabel], detected: list[ArtifactLabel], tolerance: float
) -> tuple[list[tuple[ArtifactLabel, ArtifactLabel]], list[ArtifactLabel]]:
    """Greedy one-to-one matching on family, channel overlap, and time overlap."""
    used: set[int] = set()
    pairs: list[tuple[ArtifactLabel, ArtifactLabel]] = []
    for target in sorted(truth, key=lambda lab: lab.start):
        candidates = [
            (index, label)
            for index, label in enumerate(detected)
            if index not in used
            and label.family == target.family
            and set(label.channels) & set(target.channels)
            and label.start <= target.end + tolerance
            and target.start <= label.end + tolerance
        ]
        if not candidates:
            continue
        index, label = min(candidates, key=lambda item: abs(item[1].start - target.start))
        used.add(index)
        pairs.append((target, label))
    unmatched = [label for index, label in enumerate(detected) if index not in used]
    return pairs, unmatched


def _family_metrics(
    family: str,
    truth: list[ArtifactLabel],
    detected: list[ArtifactLabel],
    pairs: list[tuple[ArtifactLabel, ArtifactLabel]],
) -> FamilyMetrics:
    family_truth = [lab for lab in truth if lab.family == family]
    family_detected = [lab for lab in detected if lab.family == family]
    matched = [(target, found) for target, found in pairs if target.family == family]
    injected = len(family_truth)
    n_detected = len(family_detected)
    n_matched = len(matched)
    precision = n_matched / n_detected if n_detected else 1.0
    recall = n_matched / injected if injected else 1.0
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    latencies = [abs(found.start - target.start) for target, found in matched]
    return FamilyMetrics(
        family=family,
        injected=injected,
        detected=n_detected,
        matched=n_matched,
        precision=precision,
        recall=recall,
        f1=f1,
        median_latency_s=float(np.median(latencies)) if latencies else None,
    )


def _relevant(
    detected: list[ArtifactLabel], truth: list[ArtifactLabel], tolerance: float
) -> list[ArtifactLabel]:
    """Detections attributable to an injected event.

    Event labels count when they overlap a same-family injection. Fault labels
    span the whole recording, so they count when they land on an injected
    channel; pre-existing faults elsewhere are not false positives.
    """
    relevant = []
    for label in detected:
        for target in truth:
            if label.family != target.family:
                continue
            if label.family == "fault":
                if set(label.channels) & set(target.channels):
                    relevant.append(label)
                    break
            elif label.start <= target.end + tolerance and target.start <= label.end + tolerance:
                relevant.append(label)
                break
    return relevant


def _calibration(
    pairs: list[tuple[ArtifactLabel, ArtifactLabel]], detected: list[ArtifactLabel]
) -> tuple[float | None, float | None]:
    if not detected:
        return None, None
    correct_ids = {id(found) for _, found in pairs}
    confidences = np.array([label.confidence for label in detected])
    correct = np.array([id(label) in correct_ids for label in detected], dtype=float)
    brier = float(np.mean((confidences - correct) ** 2))
    bins = np.clip((confidences * 10).astype(int), 0, 9)
    ece = 0.0
    for index in range(10):
        mask = bins == index
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(confidences[mask].mean() - correct[mask].mean()))
    return brier, ece


def evaluate(
    rec: Recording,
    config: DetectorConfig | None = None,
    *,
    n_blinks: int = 3,
    n_muscle: int = 2,
    n_motion: int = 2,
    n_faults: int = 1,
    seed: int = 0,
) -> EvalReport:
    """Inject known artifacts, detect them, and report per-family metrics."""
    config = config or DetectorConfig()
    baseline = detect_artifacts(rec, config)
    baseline_counts = {family: 0 for family in FAMILIES}
    for label in baseline:
        baseline_counts[label.family] += 1
    del baseline

    injected, truth = inject_artifacts(
        rec,
        n_blinks=n_blinks,
        n_muscle=n_muscle,
        n_motion=n_motion,
        n_faults=n_faults,
        seed=seed,
    )
    detected = detect_artifacts(injected, config)
    relevant = _relevant(detected, truth, MATCH_TOLERANCE_S)
    pairs, _ = _match(truth, relevant, MATCH_TOLERANCE_S)
    metrics = tuple(
        _family_metrics(family, truth, relevant, pairs)
        for family in FAMILIES
        if family in config.families
    )
    brier, ece = _calibration(pairs, relevant)
    return EvalReport(
        seed=seed,
        baseline_counts=baseline_counts,
        families=metrics,
        brier=brier,
        ece=ece,
    )


__all__ = ["EvalReport", "FamilyMetrics", "evaluate", "inject_artifacts"]

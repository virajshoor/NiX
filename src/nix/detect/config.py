"""Detector configuration.

All thresholds are explicit and overridable so that detections can be audited
and re-tuned per dataset. Defaults are conservative heuristics, not calibrated
operating points.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, get_type_hints

from nix.labels import FAMILIES


@dataclass(frozen=True)
class EyeConfig:
    """Blink/saccade detector thresholds.

    ``channels`` overrides frontal-channel selection when set. Amplitudes are
    interpreted in the recording's unit; the absolute floor only applies to
    microvolt recordings.
    """

    channels: tuple[str, ...] | None = None
    lowpass_hz: float = 10.0
    sigma_threshold: float = 5.0
    min_amplitude_uv: float = 20.0
    min_duration_s: float = 0.08
    max_duration_s: float = 0.8
    cluster_s: float = 0.2
    saccade_sigma_threshold: float = 6.0
    saccade_min_duration_s: float = 0.12
    saccade_max_duration_s: float = 5.0


@dataclass(frozen=True)
class MuscleConfig:
    band_hz: tuple[float, float] = (20.0, 45.0)
    reference_band_hz: tuple[float, float] = (1.0, 45.0)
    window_s: float = 0.5
    hop_s: float = 0.25
    ratio_threshold: float = 0.40
    power_z_threshold: float = 2.0
    min_windows: int = 2


@dataclass(frozen=True)
class MotionConfig:
    z_threshold: float = 10.0
    max_gap_s: float = 0.1
    cluster_s: float = 0.15


@dataclass(frozen=True)
class FaultConfig:
    flat_relative_std: float = 0.01
    flat_ptp: float = 1e-6
    clip_fraction: float = 0.02
    drift_sigmas: float = 3.0
    drift_min_r2: float = 0.8
    noise_ratio: float = 0.5
    noise_band_hz: tuple[float, float] = (20.0, 45.0)
    noise_window_s: float = 1.0
    noise_min_fraction: float = 0.6
    extreme_std_ratio: float = 20.0
    line_noise_freqs_hz: tuple[float, ...] = (50.0, 60.0)
    line_noise_ratio: float = 5.0
    line_noise_min_fraction: float = 0.5
    bridged_correlation: float = 0.995

    def __post_init__(self) -> None:
        if not 0.0 < self.line_noise_min_fraction <= 1.0:
            raise ValueError(
                f"line_noise_min_fraction must be in (0, 1], got {self.line_noise_min_fraction!r}"
            )
        if not 0.0 < self.bridged_correlation <= 1.0:
            raise ValueError(
                f"bridged_correlation must be in (0, 1], got {self.bridged_correlation!r}"
            )


@dataclass(frozen=True)
class DetectorConfig:
    eye: EyeConfig = field(default_factory=EyeConfig)
    muscle: MuscleConfig = field(default_factory=MuscleConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    fault: FaultConfig = field(default_factory=FaultConfig)
    families: tuple[str, ...] = FAMILIES
    merge_gap_s: float = 0.15

    def __post_init__(self) -> None:
        if isinstance(self.families, str):
            object.__setattr__(self, "families", (self.families,))
        elif not isinstance(self.families, tuple):
            object.__setattr__(self, "families", tuple(self.families))
        unknown = [f for f in self.families if f not in FAMILIES]
        if unknown:
            raise ValueError(f"unknown families {unknown}; expected a subset of {FAMILIES}")
        if not math.isfinite(self.merge_gap_s) or self.merge_gap_s < 0:
            raise ValueError("merge_gap_s must be a finite non-negative number")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation; round-trips through :meth:`from_dict`."""
        return {
            "families": list(self.families),
            "merge_gap_s": self.merge_gap_s,
            "eye": asdict(self.eye),
            "muscle": asdict(self.muscle),
            "motion": asdict(self.motion),
            "fault": asdict(self.fault),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DetectorConfig:
        """Build a config from a JSON object, rejecting unknown keys."""
        if not isinstance(payload, dict):
            raise ValueError("config must be a JSON object")
        allowed = {"families", "merge_gap_s", "eye", "muscle", "motion", "fault"}
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise ValueError(f"unknown config keys {unknown}; expected {sorted(allowed)}")
        values = dict(payload)
        nested: dict[str, Any] = {}
        for key, config_cls in (
            ("eye", EyeConfig),
            ("muscle", MuscleConfig),
            ("motion", MotionConfig),
            ("fault", FaultConfig),
        ):
            if key in values:
                section = values.pop(key)
                if not isinstance(section, dict):
                    raise ValueError(f"config section {key!r} must be an object")
                nested[key] = _construct(config_cls, section)
        if "families" in values and not isinstance(values["families"], str):
            raw_families = values["families"]
            if not isinstance(raw_families, (list, tuple)):
                got = type(raw_families).__name__
                raise ValueError(f"config 'families' must be a list of family names, got {got}")
            values["families"] = tuple(raw_families)
        return cls(**values, **nested)


def _construct(config_cls: type, values: dict[str, Any]) -> Any:
    allowed = {f.name for f in fields(config_cls)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(
            f"unknown {config_cls.__name__} keys {unknown}; expected {sorted(allowed)}"
        )
    hints = get_type_hints(config_cls)
    coerced = {}
    for name, value in values.items():
        if isinstance(value, list) and "tuple" in str(hints.get(name, "")):
            value = tuple(value)
        coerced[name] = value
    return config_cls(**coerced)


def load_config(path: str | Path) -> DetectorConfig:
    """Read a :class:`DetectorConfig` from a JSON file."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from None
    return DetectorConfig.from_dict(payload)


def save_config(config: DetectorConfig, path: str | Path) -> Path:
    """Write a :class:`DetectorConfig` as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path

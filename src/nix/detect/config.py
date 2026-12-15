"""Detector configuration.

All thresholds are explicit and overridable so that detections can be audited
and re-tuned per dataset. Defaults are conservative heuristics, not calibrated
operating points.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    noise_ratio: float = 0.5
    noise_band_hz: tuple[float, float] = (20.0, 45.0)
    extreme_std_ratio: float = 20.0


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
        unknown = [f for f in self.families if f not in FAMILIES]
        if unknown:
            raise ValueError(f"unknown families {unknown}; expected a subset of {FAMILIES}")
        if self.merge_gap_s < 0:
            raise ValueError("merge_gap_s must be non-negative")

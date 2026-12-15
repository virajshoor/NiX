# Changelog

All notable changes to NiX are recorded here. The project is an early
prototype; interfaces may change between minor versions.

## 0.2.0 — 2026-12-15

### Added

- **MIT license**, so the project and forks can be used, modified, and
  redistributed freely, including commercially, with attribution.
- **Expanded test suite**: 300+ tests covering CLI, IO, detector, evaluation,
  report, and interop error paths, raising coverage from 93% to 99%. CI now
  enforces a 95% floor.
- **Validation harness** (`nix eval`): injects known blinks, EMG bursts, steps,
  and channel faults into a recording, then reports per-family precision,
  recall, F1, detection latency, confidence Brier score, and ECE. Baseline
  label counts are reported separately as a false-positive proxy.
- **HTML quality reports** (`nix report`): a self-contained, dependency-free
  page with an SVG timeline, summary counts, and the full label table.
- **Interop exports**: BIDS `events.tsv` (`--bids-events`) and lazy
  `mne.Annotations` conversion.
- **New readers**: EEGLAB `.set` and optional MNE `.fif` (requires `mne`).
- **CLI**: batch directory scanning, `--config` JSON thresholds,
  `--min-confidence`, `--start`/`--stop` time slices, and the `eval`/`report`
  subcommands.
- **Config serialization**: `DetectorConfig.to_dict`/`from_dict`,
  `load_config`, and `save_config`.
- **Eye detection**: EOG channels are preferred over frontal channels, and
  sustained level shifts are reported as `saccade` labels.
- **Property-based tests** for label merging and JSON round-trips.

### Changed

- **Fault detection**: high-frequency noise now requires sustained elevation
  across most windows instead of a whole-recording average, so a short EMG
  burst no longer labels the channel as noisy. Drift requires a good linear
  fit (`drift_min_r2`), so a step is no longer reported as drift.
- **Validation**: `mypy` and coverage gates (95%) in CI, plus a wheel
  build/install smoke test.
- Version bumped to 0.2.0.

### Fixed

- `bandpass()` previously raised for every call (it built a bandpass filter
  from a scalar cutoff).
- Single strings are no longer split into characters where a channel or family
  list is expected.
- A perfectly linear channel is reported as drift instead of being skipped.
- Empty CSV/TSV header cells get generated channel names.
- CLI returns exit code 2 instead of a traceback for unwritable outputs.
- EDF/BDF files are read once instead of twice.

## 0.1.0 — 2026-12-14

- Initial prototype: EDF/BDF, CSV/TSV, NumPy, and MATLAB readers; rule-based
  eye, muscle, motion, and fault detectors; artifact-label schema; CLI; tests;
  CI.

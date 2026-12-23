# Changelog

All notable changes to NiX are recorded here.

## 1.0.0 — 2026-12-23

### Added

- **BrainVision reader** (`read_brainvision`, `.vhdr`/`.eeg`): pure-Python support
  for `BINARY` recordings in `MULTIPLEXED` and `VECTORIZED` orientation,
  `IEEE_FLOAT_32` and `INT_16` formats, per-channel resolution scaling, and
  mixed-unit rejection.
- **EEGLAB external `.fdt` support** in `read_eeglab`.
- **New fault detectors**: `fault/line_noise` (sustained 50/60 Hz narrowband
  powerline interference) and `fault/bridged` (gel-bridged/duplicate channel
  pairs verified with median windowed correlation).
- **Fault-aware gating** (`suppress_faulty_channels`): strips `flat`/`clipping`
  channels from downstream `eye`/`muscle`/`motion` labels inside
  `detect_artifacts`.
- **Downstream non-destructive helpers**: `artifact_mask()` and
  `clean_intervals()` in `nix.labels`.
- **Versioned JSON envelope**: `SCHEMA_VERSION = "1.0"`, `labels_to_envelope()`,
  `labels_to_envelope_json()`, CLI `--envelope` flag, and backward-compatible
  envelope parsing in `labels_from_json()`.
- **In-memory MNE adapter**: `recording_from_mne(raw, picks=...)` in
  `nix.interop`.
- **Enhanced HTML reporting**: per-channel summary badges, inline SVG waveform
  sparklines for flagged channels, and `render_batch_report()` /
  `nix report <dir> -o <dir>` for multi-recording QC indexes.
- **Batch CLI summary**: `--summary-json` on directory `nix scan` runs, plus
  collision-safe output stems (preventing `index.html` overwrites and stem
  collisions across extensions).
- **Annotated-corpus benchmark runner**: `scripts/benchmark_corpus.py` for
  evaluating against BIDS `events.tsv` annotations, with an offline `--sample`
  mode.
- **CI release automation**: PyPI Trusted Publishing job triggered on `v*` tags
  and `-W error` enforcement in pytest.

### Changed

- **Performance & memory optimizations**: contiguous last-axis batched FFTs with
  folded weights and realistic working-set chunking in `window_band_powers` and
  `_detect_line_noise`, per-channel filtering/differencing in `detect_eye` and
  `detect_motion`, in-place centering/normalization in `_detect_bridged`,
  zero-copy `memoryview` decoding directly into preallocated output in
  `read_edf`, vectorized `np.loadtxt` fast path in `read_text`, vectorized
  sparkline downsampling in `report.py`, C-contiguous float64 outputs across
  all readers, and `Recording.slice()` copying to avoid pinning parent buffers.

### Fixed

- **EDF/BDF reader**: real BioSemi `0xFF BIOSEMI` BDF headers, annotation
  channel payload offset alignment when annotations appear mid-file, headers
  exceeding 255 signals (>64 KiB), optional `pick=` channel selection before
  uniform-rate checks, `record_duration` validation, and `fmt=` propagation
  from `read_recording`.
- **NumPy `.npz` reader**: `fmt=` propagation, 1-D single-element `sfreq`
  arrays, and `bytes` `unit` / channel names.
- **`merge_labels`**: fixed `merged_windows` double-counting when merging into
  an already-merged label, plus deep-copied `ArtifactLabel.evidence`.
- **`detect_muscle`**: `reference_band_hz[1]` is no longer silently truncated
  down to `band_hz[1]`.
- **`detect_faults` & `FaultConfig`**: validated positive/finite thresholds,
  prevented self-pair matches in `_detect_bridged`, gated `flat_ptp` on
  microvolt units, and skipped HF noise on low-sampling-rate recordings.
- **`Recording`**: explicitly rejects complex and boolean arrays.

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

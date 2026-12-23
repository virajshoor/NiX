<div align="center">
  <h1>NiX</h1>
  <p><strong>Neurally intelligent eXaminer</strong></p>
  <p><em>Make EEG artifacts visible.</em></p>

  <p>
    <img src="https://img.shields.io/badge/status-v1.0.0-7C3AED?style=flat-square" alt="Status: v1.0.0">
    <img src="https://img.shields.io/badge/version-1.0.0-0F766E?style=flat-square" alt="Version 1.0.0">
    <img src="https://img.shields.io/badge/license-MIT-16A34A?style=flat-square" alt="License: MIT">
    <img src="https://img.shields.io/badge/modality-EEG-0891B2?style=flat-square" alt="Modality: EEG">
    <img src="https://img.shields.io/badge/primary%20output-artifact%20labels-334155?style=flat-square" alt="Primary output: artifact labels">
  </p>

  <p>
    <a href="#quick-start">Quick start</a> ·
    <a href="#before-and-after-real-data">Before / after</a> ·
    <a href="#what-nix-does">What NiX does</a> ·
    <a href="#input-formats">Input formats</a> ·
    <a href="#label-schema">Label schema</a> ·
    <a href="#detection-approach">Detection</a> ·
    <a href="#performance">Performance</a> ·
    <a href="#validation">Validation</a>
  </p>
</div>

<p align="center">
  <img src="./assets/nix-preview.gif" alt="Animated NiX concept visualization: synthetic raw EEG traces are scanned and eye, muscle, motion, and recording-fault artifacts are labeled." width="100%">
</p>

<p align="center">
  <sub>Concept visualization using synthetic signals. The labels illustrate NiX's intended output; they are not model predictions or benchmark results.</sub>
</p>

## Before and after (real data)

<p align="center">
  <img src="./assets/nix-before-after.png" alt="Top panel: raw Fp1 EEG from a real PhysioNet recording with three blinks. Bottom panel: the same samples with NiX eye/blink labels shaded in violet and annotated with confidence." width="100%">
</p>

The top panel is **raw `Fp1` from a real recording** (PhysioNet EEG Motor
Movement/Imagery, subject 1, eyes open; 64 channels at 160 Hz). The bottom
panel shows the **same samples** with NiX's `eye/blink` labels shaded and
annotated with their confidence.

NiX does not clean, filter, or repair the signal, so “after” means *after
labeling*, not after artifact removal. The waveform is identical in both
panels; only the labels are added. This is the handoff the project is designed
around: a downstream pipeline can review, exclude, or correct the flagged spans
without NiX deciding for it.

Regenerate the figure from the committed sample:

```bash
uv sync --extra docs
uv run python scripts/render_readme_figure.py
```

> [!IMPORTANT]
> NiX is a **rule-based EEG artifact detector**. It reads EDF/BDF, BrainVision, CSV/TSV, NumPy, MATLAB, EEGLAB (including `.fdt`), and (optionally) MNE recordings and emits inspectable artifact labels. The detectors are documented heuristics; they are **not** a clinical diagnostic device, and the semi-synthetic harness in `nix eval` is not a substitute for clinical validation. Do not treat labels as clinical ground truth.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/virajshoor/NiX.git
cd NiX
uv sync --extra dev          # or: python -m pip install -e ".[dev]"
uv run nix scan examples/data/S001R01.edf -o labels.json
```

`nix scan` prints a summary and, with `-o`, writes the labels as JSON:

```text
recording: 64 channels, 9760 samples, 160 Hz, 61.00 s
detected 13 label(s) (eye: 11, motion: 2)
  [   9.535-   9.815] eye/blink conf=0.99 channels=Fp1,Fpz,Fp2,Af7,Af3,...
  [  14.147-  14.275] eye/blink conf=0.77 channels=Fp1,Fpz,Fp2,Af7,Af3,Af8
  ...
wrote 13 label(s) to labels.json
```

Scan a CSV or NumPy recording by stating its sampling rate (or including a
leading `time` column):

```bash
uv run nix scan examples/data/eeg_eye_state_60s.csv
uv run nix scan my_recording.npz --sfreq 250
uv run nix scan my_recording.mat --variable eeg --sfreq 250
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `-o, --output PATH` | write labels as a JSON array (a directory in batch mode) |
| `--envelope` | wrap JSON output in a versioned metadata envelope (`schema_version: "1.0"`) |
| `--summary-json PATH` | write an aggregate batch summary JSON file (directory scans) |
| `--bids-events PATH` | write labels as BIDS `events.tsv` |
| `--format FMT` | override format inference (`csv`, `tsv`, `npy`, `npz`, `edf`, `bdf`, `mat`, `set`, `vhdr`, `fif`) |
| `--sfreq HZ` | sampling rate when the file does not carry one |
| `--variable NAME` | array name inside a `.mat` file |
| `--channels A,B` | scan a subset of channels |
| `--families eye,muscle,...` | restrict detection families |
| `--config PATH` | load thresholds from a JSON config |
| `--min-confidence X` | drop labels below confidence `X` |
| `--start S`, `--stop S` | scan only a time window |
| `--no-merge` | keep per-window labels unmerged |
| `--fail-on-artifact` | exit 1 if any label is produced (CI-friendly) |
| `--quiet` | suppress the text summary |

Passing a directory scans every supported recording in it and writes one JSON
(or `events.tsv`) file per input when an output directory is given:

```bash
uv run nix scan recordings/ -o labels/ --bids-events events/
```

### Measure detection

`nix eval` injects known artifacts into a recording and reports per-family
precision, recall, F1, latency, and confidence calibration. Detections on the
unmodified recording are reported separately as a baseline:

```bash
uv run nix eval examples/data/S001R01.edf --seed 0
uv run nix eval examples/data/S001R01.edf --json
```

### Review and export

```bash
uv run nix report examples/data/S001R01.edf -o report.html
uv run nix report examples/data/ -o reports/
uv run nix scan examples/data/S001R01.edf --bids-events events.tsv
```

The report is a self-contained HTML page with an SVG timeline, per-channel
summary, inline SVG waveform sparklines for flagged channels, and the full
label table; passing a directory writes per-recording reports plus an
`index.html` batch QC overview. It needs no plotting stack.

### Python API

```python
from nix import (
    artifact_mask,
    clean_intervals,
    detect_artifacts,
    evaluate,
    labels_to_bids_events,
    labels_to_envelope_json,
    read_recording,
    recording_from_mne,
    render_report,
)

rec = read_recording("examples/data/S001R01.edf")
labels = detect_artifacts(rec)
mask = artifact_mask(rec, labels)  # boolean (n_channels, n_samples)
clean = clean_intervals(rec, labels)  # artifact-free (start, end) spans
envelope = labels_to_envelope_json(rec, labels)
print(labels_to_bids_events(labels))
render_report(rec, labels, "report.html")
print(evaluate(rec, seed=0).format_table())
```

## What NiX does

NiX is a general-purpose **EEG preprocessing project** focused on detecting recording anomalies and artifacts and representing them as **interpretable artifact labels**. Its goal is to make data-quality issues explicit before EEG recordings flow into downstream BCI analysis.

The project is designed for:

- **BCI developers** building preprocessing and analysis pipelines.
- **Neuroscience labs** reviewing recording quality across sessions and channels.
- **BCI researchers** who need artifact-aware inputs for downstream experiments.

NiX is concerned with general-purpose preprocessing. It is **not** a validated diagnostic system, clinical device, or automatic signal-cleaning solution.

### Why artifact labels?

NiX separates the question **“Where is the artifact?”** from **“What should be done about it?”** Artifact labels provide a handoff between detection and later processing without silently changing the underlying recording.

The current implementation supports:

- **Inspectability** — every label carries its time span, channels, confidence, and the numeric evidence that produced it.
- **Flexible downstream policies** — a later pipeline decides whether to review, exclude, annotate, or correct affected data.
- **Explicit evaluation** — detection and classification can be evaluated independently from any correction method.

```mermaid
flowchart LR
    A[EEG recording] --> B[Input adapter<br/>EDF/BDF, CSV/TSV, NPY/NPZ, MAT, SET, FIF]
    B --> C[Rule-based detection<br/>eye, muscle, motion, faults]
    C --> D[Artifact labels<br/>JSON]
    C -. planned .-> E[Artifact classification]
    E -.-> D
    D --> F[Review or downstream<br/>preprocessing pipeline]
    D -. future .-> G[Cleaning or repaired export]
    G -.-> F
```

NiX does not modify the recording: `detect_artifacts` returns labels only.

## Input formats

| Format | Status | Notes |
| --- | --- | --- |
| EDF | **Verified** | Real 64-channel PhysioNet recordings; annotation channels are dropped; `pick=` selects channels before uniform-rate checks; >255 signals supported |
| BDF | **Verified** | 24-bit signals; supports real BioSemi `0xFF BIOSEMI` headers and standard BDF fixtures |
| BrainVision `.vhdr` | **Verified** | Pure-Python `.vhdr`/`.eeg` reader (`BINARY`, `MULTIPLEXED`/`VECTORIZED`, `IEEE_FLOAT_32`/`INT_16`, per-channel resolution scaling) |
| CSV / TSV | **Verified** | Header row optional; a leading `time`/`t`/`timestamp`/`seconds` column derives the sampling rate |
| NumPy `.npy` | **Verified** | 2-D `(channels, samples)` or 1-D single channel |
| NumPy `.npz` | **Verified** | Requires `data`; optional `sfreq`, `channel_names`, `unit` |
| MATLAB `.mat` | **Verified** | MAT v4/v5/v7; pass `variable=` when several arrays exist. v7.3 (HDF5) is not supported |
| EEGLAB `.set` | **Verified** | MAT v5 files with embedded `data` or external `.fdt` companion files; channel names come from `chanlocs`. v7.3 files are rejected with a clear error |
| MNE `.fif` / `Raw` | **Optional** | `.fif` requires `pip install mne`; `recording_from_mne(raw)` adapts in-memory MNE `Raw` objects (volts converted to microvolts) |

Data is expected as `(channels, samples)`. Amplitude units are metadata only;
NiX never rescales or filters the stored signal.

## Artifact scope

NiX's taxonomy covers four artifact families, all implemented as detectors:

| Artifact family | Kinds emitted | Approach |
| --- | --- | --- |
| **Eye artifacts** | `blink`, `saccade` | Dedicated EOG channels when present, otherwise frontal channels; blinks are peaks after a 10 Hz lowpass, saccades are sustained level shifts |
| **Muscle artifacts** | `emg` | Per-window 20–45 Hz to 1–45 Hz power ratio plus an outlier increase in absolute band power |
| **Motion artifacts** | `jump` | Derivative spikes relative to each channel's robust distribution; coincident channels are fused |
| **Recording faults** | `flat`, `clipping`, `drift`, `high_frequency_noise`, `line_noise`, `extreme_amplitude`, `bridged` | Channel-level statistics relative to the montage; sustained HF noise, 50/60 Hz narrowband powerline interference, linear-fit drift, and gel-bridged/duplicate pairs |

These categories define the detection scope. Their inclusion is **not a claim of validated detection accuracy**.

## Label schema

Each label is one observation on one or more channels:

```json
{
  "family": "eye",
  "kind": "blink",
  "start": 9.535,
  "end": 9.815,
  "channels": ["Fp1", "Fpz", "Fp2", "Af7"],
  "confidence": 0.99,
  "detector": "eye_peak",
  "evidence": {
    "amplitude": 312.5,
    "threshold": 41.2,
    "peak_time_s": 9.68
  }
}
```

| Field | Meaning |
| --- | --- |
| `family` | `eye`, `muscle`, `motion`, or `fault` |
| `kind` | Specific artifact type within the family |
| `start`, `end` | Seconds from the start of the recording; `start < end` |
| `channels` | Channel names from the source recording |
| `confidence` | Detector-specific score in `[0, 1]`; **not** a calibrated probability |
| `detector` | Which rule produced the label |
| `evidence` | Numeric support for the label (amplitudes, ratios, thresholds, window counts) |

Fault labels span the whole recording because they describe a channel, not an event.

## Detection approach

NiX currently uses **signal-processing rules**, not a trained model. Every
threshold lives in `nix.detect.config` (`EyeConfig`, `MuscleConfig`,
`MotionConfig`, `FaultConfig`) and can be overridden per run:

```python
from nix import DetectorConfig, detect_artifacts
from nix.detect.config import EyeConfig

config = DetectorConfig(eye=EyeConfig(sigma_threshold=6.0, min_amplitude_uv=30.0))
labels = detect_artifacts(rec, config)
```

The same thresholds can live in a JSON file and be loaded with `--config`:

```json
{
  "families": ["eye", "muscle", "motion", "fault"],
  "eye": {"sigma_threshold": 6.0, "min_amplitude_uv": 30.0},
  "fault": {"noise_min_fraction": 0.7}
}
```

`DetectorConfig.from_dict` rejects unknown keys so a typo cannot silently do
nothing. `DetectorConfig.to_dict`, `load_config`, and `save_config` round-trip
the full configuration.

Three cross-family rules keep the output readable:

- **Fault-aware gating** (`suppress_faulty_channels`): non-fault labels (`eye`,
  `muscle`, `motion`) on channels already flagged as `flat` or `clipping` are
  stripped or dropped so dead/saturated channels don't emit spurious events.
- A **motion** label that overlaps an **eye** label on a shared channel is
  discarded: blink onsets look like electrode pops, and the blink is the
  simpler explanation.
- The same blink seen on several frontal channels is coalesced into one label.

These rules are heuristics. They are intentionally visible and tunable rather
than hidden inside a cleaning step.

## Performance

Detection is linear in samples and vectorized across channels and windows.
Measured with `scripts/benchmark.py` on an Apple Silicon laptop (Python 3.15,
NumPy/SciPy wheels from `uv sync`):

| Workload | Read | Detect |
| --- | ---: | ---: |
| `S001R01.edf` — 64 ch, 61 s | 1.1 ms | 59 ms |
| `S001R03.edf` — 64 ch, 125 s | 2.1 ms | 108 ms |
| `eeg_eye_state_60s.csv` — 14 ch, 60 s | 6.2 ms | 18 ms |
| synthetic — 64 ch, 600 s | — | 0.82 s |

These are runtime numbers only. Accuracy is measured separately by
[`nix eval`](#measure-detection); see [Validation](#validation).

## Outputs and current boundaries

| Outputs and current boundaries | |
| --- | --- |
| Artifact detection | Implemented for four families (including 50/60 Hz line noise, bridged channels, and fault-aware gating) |
| Artifact labels | JSON array or versioned metadata envelope (`schema_version: "1.0"`), plus `artifact_mask` & `clean_intervals` helpers |
| Artifact classification | Rule-based `kind` per label; no trained classifier |
| Cleaned or repaired recordings | Not an output; NiX never modifies the signal |
| Plots and quality reports | Self-contained HTML reports with inline SVG sparklines & batch QC index (`nix report`) |
| Interoperability | BIDS `events.tsv`, MNE `Raw`/`Annotations` (optional `mne`), EDF/BDF, BrainVision, EEGLAB (`.set`/`.fdt`), MATLAB, NumPy, CSV/TSV |
| Installable package | GitHub-only (`uv sync`, `pip install -e .`, or `pip install git+https://github.com/virajshoor/NiX.git`) |
| Benchmarked accuracy | Semi-synthetic harness (`nix eval`) + corpus runner (`scripts/benchmark_corpus.py`); no clinical claims |
| Runtime benchmarks | `scripts/benchmark.py`; see [Performance](#performance) |

### Interoperability

- **BIDS**: `nix scan --bids-events events.tsv` writes `onset`, `duration`,
  `trial_type`, and NiX-specific columns.
- **MNE**: `labels_to_mne_annotations(labels)` returns `mne.Annotations` when
  MNE is installed; it is not a required dependency.
- **Readers**: EEGLAB `.set` is supported directly; MNE `.fif` needs `mne`.

## Validation

There is still **no annotated artifact corpus**, so no clinical accuracy claim
is made. What the repository does provide is a reproducible semi-synthetic
harness and a test suite.

### Semi-synthetic evaluation

`nix eval` injects stereotyped artifacts at known times and channels, runs the
same detectors used in production, and matches detections back to the
injections. Detections on the unmodified recording are reported separately as
a baseline. Example, seed 0:

```text
$ uv run nix eval examples/data/S001R01.edf --seed 0
seed 0 · baseline labels: {'eye': 11, 'muscle': 0, 'motion': 2, 'fault': 0}
family   injected detected matched precision  recall     f1   latency baseline
eye             3        3       3      1.00    1.00   1.00     65 ms       11
muscle          2        2       2      1.00    1.00   1.00    203 ms        0
motion          2        2       2      1.00    1.00   1.00      4 ms        2
fault           1        1       1      1.00    1.00   1.00      0 ms        0
confidence calibration: brier=0.119 ece=0.182
```

On the UCI CSV the same command reports 3/3 blinks, 2/2 EMG bursts, 2/2 steps,
and 1/1 fault, with baseline counts of 35 eye labels and 2 pre-existing
amplitude faults. The injected events are strong and stereotyped, and each run
contains only a handful of them; treat these numbers as a smoke test for the
detectors, not as sensitivity or specificity for clinical EEG. Use `--seed` to
change the injections, `--json` for machine-readable output, and
`--blinks/--muscle/--motion/--faults` to change the mix.

### Tests

What the repository verifies, in `tests/`:

1. **Synthetic ground truth** — recordings with injected blinks, EMG bursts,
   steps, saccades, flat channels, clipping, drift, and noise; each detector
   must find the injection and reject clean controls.
2. **Format round-trips** — EDF/BDF written by the test fixture and read back,
   CSV/TSV/npz/MAT/EEGLAB metadata handling, FIF conversion with a fake MNE,
   and error paths.
3. **Real public data** — committed samples from PhysioNet and UCI are scanned
   to catch regressions such as montage-wide false positives. These tests check
   that detection runs and stays within sane bounds; they do **not** measure
   accuracy against annotations.
4. **Schema invariants** — labels are time-sorted, in-bounds, reference real
   channels, and round-trip through JSON.
5. **Numeric oracles** — the batched Welch window spectrum is checked against a
   per-window SciPy implementation, and detectors must not mutate input data.
6. **Property-based tests** — Hypothesis checks that merging is idempotent,
   covers every input span, and that JSON round-trips are lossless.

Future evaluation should add an annotated corpus with documented provenance and
permissions, annotation procedures, train/validation/test separation, external
baselines, metrics appropriate to event detection and channel-level faults, and
failure cases across recordings and electrode configurations.

### Sample data

| File | Source | License | Use |
| --- | --- | --- | --- |
| `examples/data/S001R01.edf` | [PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/), subject 1, run 1 (eyes open) | ODC-BY 1.0 | Real 64-channel EDF, quiet baseline |
| `examples/data/S001R03.edf` | Same dataset, run 3 (motor task) | ODC-BY 1.0 | Real EDF with more eye and motion activity |
| `examples/data/eeg_eye_state_60s.csv` | [UCI EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state), first 60 s | CC BY 4.0 | Real 14-channel CSV at 128 Hz |

Regenerate them with `python scripts/fetch_sample_data.py --force`. The raw
archives are not committed.

## Roadmap

- [x] Define the EEG focus and initial artifact taxonomy.
- [x] Select and document the detection approach (rule-based baseline).
- [x] Publish a minimal, inspectable prototype with a reproducible example.
- [x] Define the artifact-label schema (classification remains partial).
- [x] Verify format readers and publish a compatibility matrix.
- [x] Add a semi-synthetic validation harness and confidence calibration metrics.
- [x] Add visual review tools and quality reports.
- [ ] Validate against an annotated artifact corpus and publish benchmarks.
- [ ] Add trained classification for artifact kinds and confidence calibration.
- [ ] Explore downstream cleaning and repaired-export integrations.

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=nix --cov-report=term-missing
uv run python scripts/benchmark.py
uv run nix eval examples/data/S001R01.edf --seed 0
```

Documentation figures use the optional `docs` extra:

```bash
uv sync --extra dev --extra docs
uv run python scripts/render_readme_figure.py
```

## License

NiX is released under the **MIT License** — see [`LICENSE`](./LICENSE).

MIT is deliberately permissive: you can use, copy, modify, merge, publish,
distribute, sublicense, and sell the software, including commercially and in
closed-source forks. The only condition is that the copyright notice and
permission notice are included in copies or substantial portions of the
software. There is no warranty.

## Project status

| Project fact | Status |
| --- | --- |
| Name | **NiX — Neurally intelligent eXaminer** |
| Development stage | v1.0.0 (stable rule-based release) |
| Signal modality | EEG |
| Primary audience | BCI developers, neuroscience labs, and BCI researchers |
| Intended use | General-purpose preprocessing and artifact awareness |
| Primary output | Artifact labels (JSON) |
| License | MIT |
| Detection method | Rule-based signal processing (documented thresholds) |
| Validation | Semi-synthetic harness (`nix eval`); no annotated benchmark |

---

<div align="center">
  <sub><strong>NiX</strong> · Artifact awareness for EEG preprocessing.<br>Early prototype; no clinical or performance claims are made.</sub>
</div>

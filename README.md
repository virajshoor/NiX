<div align="center">
  <h1>NiX</h1>
  <p><strong>Neurally intelligent eXaminer</strong></p>
  <p><em>Make EEG artifacts visible.</em></p>

  <p>
    <img src="https://img.shields.io/badge/status-early%20prototype-7C3AED?style=flat-square" alt="Status: early prototype">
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
> NiX is an **early, rule-based prototype**. It reads real EDF/BDF, CSV/TSV, NumPy, and MATLAB recordings and emits inspectable artifact labels. The detectors are documented heuristics; they have **not** been validated against annotated artifacts and there are **no benchmark results**. Do not treat labels as clinical or scientific ground truth.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/<your-org>/NiX.git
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
| `-o, --output PATH` | write labels as a JSON array |
| `--format FMT` | override format inference (`csv`, `tsv`, `npy`, `npz`, `edf`, `bdf`, `mat`) |
| `--sfreq HZ` | sampling rate when the file does not carry one |
| `--variable NAME` | array name inside a `.mat` file |
| `--channels A,B` | scan a subset of channels |
| `--families eye,muscle,...` | restrict detection families |
| `--no-merge` | keep per-window labels unmerged |
| `--fail-on-artifact` | exit 1 if any label is produced (CI-friendly) |
| `--quiet` | suppress the text summary |

### Python API

```python
from nix import read_recording, detect_artifacts, labels_to_json

rec = read_recording("examples/data/S001R01.edf")
labels = detect_artifacts(rec)
print(labels_to_json(labels))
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
    A[EEG recording] --> B[Input adapter<br/>EDF/BDF, CSV/TSV, NPY/NPZ, MAT]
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
| EDF | **Verified** | Real 64-channel PhysioNet recordings; annotation channels are dropped |
| BDF | **Verified** | 24-bit signals; tested with generated BDF fixtures |
| CSV / TSV | **Verified** | Header row optional; a leading `time`/`t`/`timestamp`/`seconds` column derives the sampling rate |
| NumPy `.npy` | **Verified** | 2-D `(channels, samples)` or 1-D single channel |
| NumPy `.npz` | **Verified** | Requires `data`; optional `sfreq`, `channel_names`, `unit` |
| MATLAB `.mat` | **Verified** | MAT v4/v5/v7; pass `variable=` when several arrays exist. v7.3 (HDF5) is not supported |
| Other neuroscience formats | Planned | e.g. FIF/EEGLAB structs; no reader yet |

Data is expected as `(channels, samples)`. Amplitude units are metadata only;
NiX never rescales or filters the stored signal.

## Artifact scope

NiX's taxonomy covers four artifact families, all implemented as detectors:

| Artifact family | Kinds emitted | Approach |
| --- | --- | --- |
| **Eye artifacts** | `blink` | Frontal-channel peaks after a 10 Hz lowpass, gated on robust-sigma amplitude and blink-like duration |
| **Muscle artifacts** | `emg` | Per-window 20–45 Hz to 1–45 Hz power ratio plus an outlier increase in absolute band power |
| **Motion artifacts** | `jump` | Derivative spikes relative to each channel's robust distribution; coincident channels are fused |
| **Recording faults** | `flat`, `clipping`, `drift`, `high_frequency_noise`, `extreme_amplitude` | Channel-level statistics relative to the montage |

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

Two cross-family rules keep the output readable:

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
| `S001R01.edf` — 64 ch, 61 s | 1.6 ms | 42 ms |
| `S001R03.edf` — 64 ch, 125 s | 3.1 ms | 84 ms |
| `eeg_eye_state_60s.csv` — 14 ch, 60 s | 17 ms | 13 ms |
| synthetic — 64 ch, 600 s | — | 0.64 s |

These are runtime numbers only. Accuracy remains unmeasured; see
[Validation](#validation).

## Outputs and current boundaries

| Capability | Current position |
| --- | --- |
| Artifact detection | Implemented for four families with rule-based detectors |
| Artifact labels | JSON output and Python objects |
| Artifact classification | Partial: each label carries a `kind`; no trained classifier |
| Cleaned or repaired recordings | Not an output; NiX never modifies the signal |
| Plots and quality reports | Not implemented |
| Installable package | `pip install -e .` / `uv sync`; no PyPI release |
| Benchmarked accuracy | No accuracy benchmarks; see [Validation](#validation) |
| Runtime benchmarks | `scripts/benchmark.py`; see [Performance](#performance) |

## Validation

There are **no benchmark results to report**. No annotated artifact corpus has
been used, so no accuracy, sensitivity, or specificity numbers are claimed.

What the repository does verify, in `tests/`:

1. **Synthetic ground truth** — recordings with injected blinks, EMG bursts,
   steps, flat channels, clipping, drift, and noise; each detector must find
   the injection and reject clean controls.
2. **Format round-trips** — EDF/BDF written by the test fixture and read back,
   CSV/TSV/npz/MAT metadata handling, and error paths.
3. **Real public data** — committed samples from PhysioNet and UCI are scanned
   to catch regressions such as montage-wide false positives. These tests check
   that detection runs and stays within sane bounds; they do **not** measure
   accuracy against annotations.
4. **Schema invariants** — labels are time-sorted, in-bounds, reference real
   channels, and round-trip through JSON.
5. **Numeric oracles** — the batched Welch window spectrum is checked against a
   per-window SciPy implementation, and detectors must not mutate input data.

Future evaluation should document dataset provenance and permissions,
annotation procedures, train/validation/test separation, baselines, metrics
appropriate to event detection and channel-level faults, and failure cases
across recordings and electrode configurations.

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
- [ ] Validate against an annotated artifact corpus and publish benchmarks.
- [ ] Add trained classification for artifact kinds and confidence calibration.
- [ ] Add visual review tools and quality reports.
- [ ] Explore downstream cleaning and repaired-export integrations.

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python scripts/benchmark.py
```

Documentation figures use the optional `docs` extra:

```bash
uv sync --extra dev --extra docs
uv run python scripts/render_readme_figure.py
```

## Project status

| Project fact | Status |
| --- | --- |
| Name | **NiX — Neurally intelligent eXaminer** |
| Development stage | Early prototype |
| Signal modality | EEG |
| Primary audience | BCI developers, neuroscience labs, and BCI researchers |
| Intended use | General-purpose preprocessing and artifact awareness |
| Primary output | Artifact labels (JSON) |
| Detection method | Rule-based signal processing (documented thresholds) |
| Validation | No annotated benchmark yet |

---

<div align="center">
  <sub><strong>NiX</strong> · Artifact awareness for EEG preprocessing.<br>Early prototype; no clinical or performance claims are made.</sub>
</div>

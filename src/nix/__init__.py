"""NiX — Neurally intelligent eXaminer.

NiX reads EEG recordings and reports *where* artifacts occur as inspectable
labels. It does not modify, clean, or repair the underlying signal.
"""

from nix.detect import DetectorConfig, detect_artifacts, suppress_faulty_channels
from nix.evaluate import evaluate
from nix.interop import labels_to_bids_events, labels_to_mne_annotations, recording_from_mne
from nix.io import read_recording
from nix.labels import (
    SCHEMA_VERSION,
    ArtifactLabel,
    artifact_mask,
    clean_intervals,
    labels_from_json,
    labels_to_envelope,
    labels_to_envelope_json,
    labels_to_json,
    merge_labels,
)
from nix.recording import Recording
from nix.report import render_batch_report, render_report

__all__ = [
    "SCHEMA_VERSION",
    "ArtifactLabel",
    "DetectorConfig",
    "Recording",
    "artifact_mask",
    "clean_intervals",
    "detect_artifacts",
    "evaluate",
    "labels_from_json",
    "labels_to_bids_events",
    "labels_to_envelope",
    "labels_to_envelope_json",
    "labels_to_json",
    "labels_to_mne_annotations",
    "merge_labels",
    "read_recording",
    "recording_from_mne",
    "render_batch_report",
    "render_report",
    "suppress_faulty_channels",
]

__version__ = "1.0.0"

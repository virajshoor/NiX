"""NiX — Neurally intelligent eXaminer.

NiX reads EEG recordings and reports *where* artifacts occur as inspectable
labels. It does not modify, clean, or repair the underlying signal.
"""

from nix.detect import DetectorConfig, detect_artifacts
from nix.evaluate import evaluate
from nix.interop import labels_to_bids_events, labels_to_mne_annotations
from nix.io import read_recording
from nix.labels import ArtifactLabel, labels_from_json, labels_to_json, merge_labels
from nix.recording import Recording
from nix.report import render_report

__all__ = [
    "ArtifactLabel",
    "DetectorConfig",
    "Recording",
    "detect_artifacts",
    "evaluate",
    "labels_from_json",
    "labels_to_bids_events",
    "labels_to_json",
    "labels_to_mne_annotations",
    "merge_labels",
    "read_recording",
    "render_report",
]

__version__ = "0.2.0"

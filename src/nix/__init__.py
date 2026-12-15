"""NiX — Neurally intelligent eXaminer.

NiX reads EEG recordings and reports *where* artifacts occur as inspectable
labels. It does not modify, clean, or repair the underlying signal.
"""

from nix.detect import DetectorConfig, detect_artifacts
from nix.io import read_recording
from nix.labels import ArtifactLabel, labels_from_json, labels_to_json, merge_labels
from nix.recording import Recording

__all__ = [
    "ArtifactLabel",
    "DetectorConfig",
    "Recording",
    "detect_artifacts",
    "labels_from_json",
    "labels_to_json",
    "merge_labels",
    "read_recording",
]

__version__ = "0.1.0"

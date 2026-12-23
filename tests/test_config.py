from __future__ import annotations

import json

import pytest

from nix.detect.config import DetectorConfig, EyeConfig, FaultConfig, load_config, save_config


def test_config_round_trips_through_dict():
    config = DetectorConfig(
        eye=EyeConfig(sigma_threshold=6.5, channels=("Fp1", "Fp2")),
        fault=FaultConfig(
            noise_band_hz=(25.0, 40.0),
            line_noise_freqs_hz=(50.0,),
            line_noise_ratio=6.0,
            line_noise_min_fraction=0.7,
            bridged_correlation=0.998,
        ),
        families=("eye", "fault"),
        merge_gap_s=0.25,
    )
    restored = DetectorConfig.from_dict(config.to_dict())
    assert restored == config


def test_config_from_dict_accepts_json_lists_as_tuples():
    config = DetectorConfig.from_dict(
        {
            "families": ["eye"],
            "eye": {"channels": ["Fp1"]},
            "fault": {"noise_band_hz": [20, 40], "line_noise_freqs_hz": [50, 60]},
        }
    )
    assert config.families == ("eye",)
    assert config.eye.channels == ("Fp1",)
    assert config.fault.noise_band_hz == (20.0, 40.0)
    assert config.fault.line_noise_freqs_hz == (50.0, 60.0)


def test_fault_config_new_fields_defaults_and_backward_compat():
    defaults = FaultConfig()
    assert defaults.line_noise_freqs_hz == (50.0, 60.0)
    assert defaults.line_noise_ratio == 5.0
    assert defaults.line_noise_min_fraction == 0.5
    assert defaults.bridged_correlation == 0.995

    legacy = DetectorConfig.from_dict({"fault": {"noise_band_hz": [20, 40]}})
    assert legacy.fault.line_noise_freqs_hz == (50.0, 60.0)
    assert legacy.fault.line_noise_ratio == 5.0
    assert legacy.fault.line_noise_min_fraction == 0.5
    assert legacy.fault.bridged_correlation == 0.995


def test_config_from_dict_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        DetectorConfig.from_dict({"nonsense": 1})
    with pytest.raises(ValueError, match="unknown EyeConfig keys"):
        DetectorConfig.from_dict({"eye": {"nonsense": 1}})


def test_config_from_dict_rejects_bad_shapes():
    with pytest.raises(ValueError, match="JSON object"):
        DetectorConfig.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an object"):
        DetectorConfig.from_dict({"eye": 1})


def test_config_files_round_trip(tmp_path):
    config = DetectorConfig(families=("motion",))
    path = save_config(config, tmp_path / "nested" / "config.json")
    assert path.exists()
    assert load_config(path) == config
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["families"] == ["motion"]


def test_negative_merge_gap_is_rejected():
    with pytest.raises(ValueError, match="merge_gap_s"):
        DetectorConfig(merge_gap_s=-0.1)


def test_config_from_dict_without_optional_sections():
    config = DetectorConfig.from_dict({})
    assert config == DetectorConfig()


def test_config_from_dict_accepts_a_single_family_string():
    config = DetectorConfig.from_dict({"families": "eye"})
    assert config.families == ("eye",)


def test_load_config_rejects_invalid_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_config(path)

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "project.yaml"


def load_project_config(path: str | Path | None = None) -> dict:
    """Load the project YAML configuration as a plain dictionary."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Project config must be a mapping: {config_path}")
    return config


def validate_project_config(config: dict) -> None:
    """Fail fast when required canonical fields or target parameters are missing."""
    required_sections = {"project", "schema", "source", "target", "critic_review_reliability", "rt_policy", "data_snapshot", "modeling", "reproducibility"}
    missing_sections = required_sections - set(config)
    if missing_sections:
        raise ValueError(f"Missing config sections: {sorted(missing_sections)}")

    schema = config["schema"]
    target = config["target"]
    required_schema_keys = {
        "film_id_column",
        "title_column",
        "critic_score_column",
        "audience_score_column",
        "theatrical_release_date_column",
        "runtime_minutes_column",
    }
    missing_schema_keys = required_schema_keys - set(schema)
    if missing_schema_keys:
        raise ValueError(f"Missing canonical schema keys: {sorted(missing_schema_keys)}")

    if "raw_movies_filename" not in config["source"]:
        raise ValueError("Missing source.raw_movies_filename")
    if "raw_reviews_filename" not in config["source"]:
        raise ValueError("Missing source.raw_reviews_filename")
    for hash_key in ("raw_movies_sha256", "raw_reviews_sha256"):
        value = config["source"].get(hash_key)
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError(f"source.{hash_key} must be a pinned 64-character SHA-256")

    reproducibility = config["reproducibility"]
    required_repro_keys = {
        "hash_algorithm", "source_hash_assertion_required", "canonical_parquet_required",
        "parquet_engine", "pyarrow_version", "environment_lock_file", "python_version",
        "output_hash_manifest", "resolved_environment_freeze_file",
    }
    missing_repro_keys = required_repro_keys - set(reproducibility)
    if missing_repro_keys:
        raise ValueError(f"Missing reproducibility keys: {sorted(missing_repro_keys)}")
    if reproducibility["hash_algorithm"] != "sha256":
        raise ValueError("Phase 0 reproducibility currently requires SHA-256")
    if reproducibility["parquet_engine"] != "pyarrow":
        raise ValueError("Canonical Phase 0 Parquet requires pyarrow")
    reliability = config["critic_review_reliability"]
    if not reliability.get("sensitivity_min_review_counts"):
        raise ValueError("Missing critic_review_reliability.sensitivity_min_review_counts")
    if not reliability.get("support_band_edges"):
        raise ValueError("Missing critic_review_reliability.support_band_edges")
    required_rt_policy_keys = {"critic_criteria_refresh_date", "verified_audience_launch_date", "indicator_semantics", "critic_criteria_breakpoint_basis", "verified_audience_breakpoint_basis", "feb_2019_audience_update_modeled_as_score_regime"}
    missing_rt_policy_keys = required_rt_policy_keys - set(config["rt_policy"])
    if missing_rt_policy_keys:
        raise ValueError(f"Missing rt_policy keys: {sorted(missing_rt_policy_keys)}")

    thresholds = list(target["sensitivity_gap_thresholds_points"])
    primary = target["primary_gap_threshold_points"]
    if primary not in thresholds:
        raise ValueError("Primary gap threshold must be included in sensitivity thresholds")


def get_project_config(path: str | Path | None = None) -> dict:
    """Load and validate a defensive copy of the project configuration."""
    config = load_project_config(path)
    validate_project_config(config)
    return deepcopy(config)

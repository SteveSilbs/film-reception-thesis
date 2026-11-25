from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CANONICAL_SOURCE_COLUMNS


def audit_duplicate_ids(
    df: pd.DataFrame,
    *,
    film_id_col: str,
    source_columns=CANONICAL_SOURCE_COLUMNS,
) -> tuple[pd.DataFrame, list, list]:
    """Classify duplicated film IDs as exact-source copies or conflicting records."""
    duplicate_rows = df.loc[df[film_id_col].duplicated(keep=False)].copy()
    exact_ids: list = []
    conflicting_ids: list = []
    for film_id, group in duplicate_rows.groupby(film_id_col, dropna=False):
        distinct = group[list(source_columns)].drop_duplicates()
        (exact_ids if len(distinct) == 1 else conflicting_ids).append(film_id)

    audit = pd.DataFrame(
        {
            "metric": [
                "Rows participating in duplicated IDs",
                "Duplicated ID values",
                "IDs whose rows are exact copies",
                "IDs with conflicting records",
                "Redundant exact-copy rows removable without interpretation",
            ],
            "value": [
                len(duplicate_rows),
                duplicate_rows[film_id_col].nunique(dropna=True),
                len(exact_ids),
                len(conflicting_ids),
                int(df.duplicated(subset=list(source_columns), keep="first").sum()),
            ],
        }
    )
    return audit, exact_ids, conflicting_ids


def add_phase0_eligibility_flags(
    df: pd.DataFrame,
    config: dict,
    *,
    source_columns=CANONICAL_SOURCE_COLUMNS,
    conflicting_duplicate_ids: list | None = None,
) -> pd.DataFrame:
    """Add all row-level Phase 0 population and exclusion flags in one tested function."""
    out = df.copy()
    schema = config["schema"]
    snapshot = config["data_snapshot"]

    film_id_col = schema["film_id_column"]
    audience_col = schema["audience_score_column"]
    critic_col = schema["critic_score_column"]
    release_col = schema["theatrical_release_date_column"]
    start_date = pd.Timestamp(snapshot["study_release_start_date"])
    snapshot_date = pd.Timestamp(snapshot["source_snapshot_date"])
    conflicting_duplicate_ids = conflicting_duplicate_ids or []

    out["source_row_number"] = np.arange(1, len(out) + 1, dtype=int)
    out["is_duplicate_id"] = out[film_id_col].duplicated(keep=False)
    out["is_conflicting_duplicate_id"] = out[film_id_col].isin(conflicting_duplicate_ids)
    out["is_redundant_exact_duplicate"] = out.duplicated(
        subset=list(source_columns), keep="first"
    )
    out["dedup_kept"] = ~out["is_redundant_exact_duplicate"]

    out["has_parseable_theatrical_date"] = out[release_col].notna()
    out["release_on_or_after_start_date"] = out[release_col].ge(start_date)
    out["release_on_or_before_snapshot_date"] = out[release_col].le(snapshot_date)
    out["release_after_snapshot_date"] = out[release_col].notna() & out[release_col].gt(snapshot_date)

    out["audience_score_present"] = out[audience_col].notna()
    out["tomatometer_score_present"] = out[critic_col].notna()
    out["audience_score_valid_0_100"] = out[audience_col].between(0, 100, inclusive="both")
    out["tomatometer_score_valid_0_100"] = out[critic_col].between(0, 100, inclusive="both")
    out["audience_score_out_of_range"] = out["audience_score_present"] & ~out["audience_score_valid_0_100"]
    out["tomatometer_score_out_of_range"] = out["tomatometer_score_present"] & ~out["tomatometer_score_valid_0_100"]
    out["has_both_valid_scores"] = out["audience_score_valid_0_100"] & out["tomatometer_score_valid_0_100"]

    out["eligible_after_dedup"] = out["dedup_kept"]
    out["eligible_after_theatrical_date"] = out["eligible_after_dedup"] & out["has_parseable_theatrical_date"]
    out["eligible_after_start_date"] = out["eligible_after_theatrical_date"] & out["release_on_or_after_start_date"]
    out["eligible_after_snapshot_boundary"] = out["eligible_after_start_date"] & out["release_on_or_before_snapshot_date"]
    out["eligible_after_date_window"] = out["eligible_after_snapshot_boundary"]
    out["eligible_after_scores"] = out["eligible_after_date_window"] & out["has_both_valid_scores"]
    out["phase0_included"] = out["eligible_after_scores"]

    out["phase0_manual_review_required"] = out["is_conflicting_duplicate_id"]
    out["phase0_manual_review_reason"] = np.where(
        out["phase0_manual_review_required"], "conflicting_duplicate_id", ""
    )

    conditions = [
        out["is_redundant_exact_duplicate"],
        out["dedup_kept"] & ~out["has_parseable_theatrical_date"],
        out["eligible_after_theatrical_date"] & ~out["release_on_or_after_start_date"],
        out["eligible_after_start_date"] & ~out["release_on_or_before_snapshot_date"],
        out["eligible_after_date_window"] & ~out["audience_score_valid_0_100"] & ~out["tomatometer_score_valid_0_100"],
        out["eligible_after_date_window"] & ~out["audience_score_valid_0_100"] & out["tomatometer_score_valid_0_100"],
        out["eligible_after_date_window"] & out["audience_score_valid_0_100"] & ~out["tomatometer_score_valid_0_100"],
    ]
    labels = [
        "redundant_exact_duplicate",
        "missing_or_unparseable_theatrical_date",
        "theatrical_release_before_1970",
        "theatrical_release_after_snapshot_date",
        "missing_or_invalid_both_scores",
        "missing_or_invalid_audience_score",
        "missing_or_invalid_tomatometer_score",
    ]
    out["phase0_exclusion_reason"] = np.select(conditions, labels, default="included")
    out["score_availability_status"] = np.where(
        ~out["eligible_after_date_window"],
        "outside_date_eligible_population",
        np.select(
            [
                out["audience_score_valid_0_100"] & out["tomatometer_score_valid_0_100"],
                out["audience_score_valid_0_100"] & ~out["tomatometer_score_valid_0_100"],
                ~out["audience_score_valid_0_100"] & out["tomatometer_score_valid_0_100"],
            ],
            ["both_scores_available", "audience_only", "tomatometer_only"],
            default="neither_score_available",
        ),
    )

    if not out["phase0_exclusion_reason"].eq("included").equals(out["phase0_included"]):
        raise AssertionError("Phase 0 exclusion reasons do not reconcile with inclusion flags.")
    return out


def build_population_first_ledger(df: pd.DataFrame) -> pd.DataFrame:
    """Build the Phase 0 attrition ledger directly from tested row-level flags."""
    steps = [
        ("0", "Raw source rows", pd.Series(True, index=df.index)),
        ("1", "Remove redundant exact-copy source rows", df["eligible_after_dedup"]),
        ("2", "Plus parseable theatrical release date", df["eligible_after_theatrical_date"]),
        ("3", "Plus theatrical release date on/after study start", df["eligible_after_start_date"]),
        ("4", "Plus theatrical release date on/before source snapshot", df["eligible_after_snapshot_boundary"]),
        ("5", "Plus both valid Rotten Tomatoes target scores", df["eligible_after_scores"]),
    ]
    rows = []
    for step, description, mask in steps:
        rows.append({"step": step, "description": description, "remaining_n": int(mask.sum())})
    ledger = pd.DataFrame(rows)
    ledger["excluded_from_previous"] = (
        ledger["remaining_n"].shift(1) - ledger["remaining_n"]
    ).fillna(0).astype(int)
    ledger["retained_pct_of_raw"] = 100 * ledger["remaining_n"] / len(df)
    return ledger


def build_exclusion_reason_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df["phase0_exclusion_reason"]
        .value_counts(dropna=False)
        .rename_axis("phase0_exclusion_reason")
        .reset_index(name="rows")
    )


def candidate_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Return the included Phase 0 cohort and assert unique retained film IDs upstream."""
    return df.loc[df["phase0_included"]].copy()

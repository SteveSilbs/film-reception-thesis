from __future__ import annotations

import re
import unicodedata
import hashlib
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

PHASE0B_REQUIRED_COLUMNS = {
    "film_id",
    "title",
    "critic_score",
    "audience_score",
    "release_date_theaters",
    "release_year",
    "runtime_minutes",
    "director_raw",
    "original_language_raw",
    "phase0_manual_review_required",
}


def normalize_match_title(value: object) -> str:
    """Deterministic title normalization for external-ID candidate generation."""
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_leading_article(normalized_title: str) -> str:
    """Create a secondary matching key without a leading English article."""
    return re.sub(r"^(?:the|a|an)\s+", "", normalized_title).strip()


def assert_phase0b_input_contract(
    df: pd.DataFrame,
    *,
    expected_rows: int = 16_492,
    start_date: str = "1970-01-01",
    end_date: str = "2023-04-12",
) -> None:
    """Fail fast if the canonical Phase 0 cohort has drifted before Phase 0B."""
    missing = PHASE0B_REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Phase 0B input is missing required columns: {sorted(missing)}")
    if len(df) != expected_rows:
        raise ValueError(f"Phase 0B expected {expected_rows} Phase 0 rows; observed {len(df)}")
    if df["film_id"].isna().any() or not df["film_id"].is_unique:
        raise ValueError("Phase 0B requires non-null, unique film_id values")
    if df[["critic_score", "audience_score"]].isna().any().any():
        raise ValueError("Phase 0 target scores must remain complete entering Phase 0B")

    dates = pd.to_datetime(df["release_date_theaters"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Phase 0B requires parseable Phase 0 theatrical release dates")
    lo = pd.Timestamp(start_date)
    hi = pd.Timestamp(end_date)
    if dates.min() < lo or dates.max() > hi:
        raise ValueError(
            f"Phase 0B release dates fall outside the locked Phase 0 window: "
            f"observed {dates.min().date()} to {dates.max().date()}"
        )


def add_phase0b_screening_columns(df: pd.DataFrame, *, feature_minutes: int = 40) -> pd.DataFrame:
    """
    Add non-destructive Phase 0B screening fields.

    Runtime is a screening diagnostic only. Final feature-film eligibility remains
    pending external title-type/runtime evidence, and U.S. theatrical eligibility
    remains pending country-specific release evidence.
    """
    out = df.copy()
    runtime = pd.to_numeric(out["runtime_minutes"], errors="coerce")
    out["phase0b_runtime_screening_status"] = "runtime_missing"
    out.loc[runtime > feature_minutes, "phase0b_runtime_screening_status"] = "passes_gt40"
    out.loc[runtime <= feature_minutes, "phase0b_runtime_screening_status"] = "fails_le40"

    normalized = out["title"].map(normalize_match_title)
    out["phase0b_match_title_normalized"] = normalized
    out["phase0b_match_title_article_stripped"] = normalized.map(strip_leading_article)

    # Do not infer U.S. status from Rotten Tomatoes' unqualified theatrical-date field.
    out["phase0b_external_id_status"] = "pending_external_match"
    out["phase0b_us_theatrical_status"] = "pending_country_specific_evidence"
    out["phase0b_feature_status"] = "pending_external_title_type_and_runtime"
    out["phase0b_scope_status"] = "pending_external_evidence"
    out["phase0b_scope_exclusion_reason"] = pd.NA
    return out


def build_phase0b_match_seed(screened: pd.DataFrame) -> pd.DataFrame:
    """Return only pre-release identity fields needed for external record linkage."""
    cols = [
        "film_id",
        "title",
        "release_year",
        "release_date_theaters",
        "runtime_minutes",
        "director_raw",
        "original_language_raw",
        "phase0b_match_title_normalized",
        "phase0b_match_title_article_stripped",
        "phase0b_runtime_screening_status",
        "phase0_manual_review_required",
    ]
    missing = [c for c in cols if c not in screened.columns]
    if missing:
        raise ValueError(f"Cannot build Phase 0B match seed; missing columns: {missing}")
    return screened[cols].copy()


def phase0b_preflight_summary(screened: pd.DataFrame, *, feature_minutes: int = 40) -> dict:
    dates = pd.to_datetime(screened["release_date_theaters"], errors="coerce")
    runtime = pd.to_numeric(screened["runtime_minutes"], errors="coerce")
    status_counts = screened["phase0b_runtime_screening_status"].value_counts(dropna=False)
    return {
        "phase": "0B_preflight",
        "input_rows": int(len(screened)),
        "unique_film_ids": int(screened["film_id"].nunique(dropna=True)),
        "release_date_min": dates.min().date().isoformat(),
        "release_date_max": dates.max().date().isoformat(),
        "feature_length_operational_screen": f"runtime > {feature_minutes} minutes",
        "feature_length_screen_role": "diagnostic_only_pending_external_title_type_and_runtime_evidence",
        "runtime_missing_rows": int(runtime.isna().sum()),
        "runtime_gt40_rows": int((runtime > feature_minutes).sum()),
        "runtime_le40_rows": int((runtime <= feature_minutes).sum()),
        "runtime_status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "phase0_manual_review_rows": int(
            screened["phase0_manual_review_required"].fillna(False).astype(bool).sum()
        ),
        "us_theatrical_decisions_made": 0,
        "feature_film_decisions_made": 0,
        "external_id_matches_made": 0,
        "scope_exclusions_made": 0,
        "target_columns_used_for_record_linkage": False,
    }


def score_imdb_basics_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Score target-blind IMDb basics candidates using identity evidence only."""
    out = candidates.copy()
    year_diff = (pd.to_numeric(out["release_year"], errors="coerce") - pd.to_numeric(out["imdb_start_year"], errors="coerce")).abs()
    runtime_diff = (pd.to_numeric(out["runtime_minutes"], errors="coerce") - pd.to_numeric(out["imdb_runtime_minutes"], errors="coerce")).abs()

    score = pd.Series(0.0, index=out.index)
    match_key = out["phase0b_match_title_normalized"] if "phase0b_match_title_normalized" in out.columns else out["_match_key"]
    score += out["imdb_primary_title_normalized"].eq(match_key).astype(float) * 50
    score += out["imdb_original_title_normalized"].eq(match_key).astype(float) * 45
    score += year_diff.eq(0).astype(float) * 30
    score += year_diff.eq(1).astype(float) * 15
    score += runtime_diff.le(2).fillna(False).astype(float) * 20
    score += runtime_diff.between(3, 5, inclusive="both").fillna(False).astype(float) * 15
    score += runtime_diff.between(6, 10, inclusive="both").fillna(False).astype(float) * 8
    score -= runtime_diff.gt(20).fillna(False).astype(float) * 20

    out["phase0b_imdb_year_diff"] = year_diff
    out["phase0b_imdb_runtime_diff"] = runtime_diff
    out["phase0b_imdb_candidate_score"] = score
    return out


def imdb_basics_candidates_for_chunk(
    seed: pd.DataFrame,
    basics_chunk: pd.DataFrame,
    *,
    year_tolerance: int = 1,
) -> pd.DataFrame:
    """Generate title/year candidates from one IMDb title.basics chunk."""
    required = {"tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"}
    missing = required - set(basics_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.basics chunk is missing columns: {sorted(missing)}")

    movie = basics_chunk.loc[basics_chunk["titleType"].eq("movie"), list(required)].copy()
    if movie.empty:
        return pd.DataFrame()
    movie["imdb_start_year"] = pd.to_numeric(movie["startYear"], errors="coerce")
    movie["imdb_runtime_minutes"] = pd.to_numeric(movie["runtimeMinutes"], errors="coerce")
    movie["imdb_primary_title_normalized"] = movie["primaryTitle"].map(normalize_match_title)
    movie["imdb_original_title_normalized"] = movie["originalTitle"].map(normalize_match_title)
    movie = movie.rename(columns={"tconst": "imdb_id", "primaryTitle": "imdb_primary_title", "originalTitle": "imdb_original_title"})

    keys = pd.concat(
        [
            movie.assign(_match_key=movie["imdb_primary_title_normalized"]),
            movie.assign(_match_key=movie["imdb_original_title_normalized"]),
        ],
        ignore_index=True,
    )
    keys = keys.loc[keys["_match_key"].ne("")].drop_duplicates(["imdb_id", "_match_key"])

    left = seed.rename(columns={"phase0b_match_title_normalized": "_match_key"})
    merged = left.merge(keys, on="_match_key", how="inner")
    if merged.empty:
        return merged
    year_diff = (pd.to_numeric(merged["release_year"], errors="coerce") - merged["imdb_start_year"]).abs()
    merged = merged.loc[year_diff.le(year_tolerance)].copy()
    if merged.empty:
        return merged
    merged = score_imdb_basics_candidates(merged)
    keep = [
        "film_id", "title", "release_year", "runtime_minutes", "release_date_theaters",
        "director_raw", "original_language_raw", "imdb_id", "imdb_primary_title",
        "imdb_original_title", "imdb_start_year", "imdb_runtime_minutes",
        "phase0b_imdb_year_diff", "phase0b_imdb_runtime_diff", "phase0b_imdb_candidate_score",
    ]
    return merged[keep].drop_duplicates(["film_id", "imdb_id"])

# ---------------------------------------------------------------------------
# Phase 0B v0.2 — target-blind IMDb candidate ranking and match resolution
# ---------------------------------------------------------------------------

PROHIBITED_RECORD_LINKAGE_COLUMNS = {
    "critic_score",
    "audience_score",
    "score_gap",
    "is_polarized",
}
PROHIBITED_RECORD_LINKAGE_PREFIXES = (
    "gap_direction",
    "gap_class",
    "reception_polarity",
    "polarity_class",
    "target_",
)


def assert_target_blind_record_linkage(*frames: pd.DataFrame) -> None:
    """Fail if outcome/target fields are supplied to the identity resolver.

    Candidate ranking is intentionally restricted to identity evidence.  This guard
    makes target leakage a runtime error rather than a documentation convention.
    """
    offenders: set[str] = set()
    for frame in frames:
        for column in frame.columns:
            name = str(column)
            if name in PROHIBITED_RECORD_LINKAGE_COLUMNS or name.startswith(
                PROHIBITED_RECORD_LINKAGE_PREFIXES
            ):
                offenders.add(name)
    if offenders:
        raise ValueError(
            "Phase 0B record linkage prohibits target/outcome columns; "
            f"remove: {sorted(offenders)}"
        )


def annotate_imdb_candidate_evidence(
    candidates: pd.DataFrame,
    *,
    severe_runtime_conflict_minutes: int = 20,
) -> pd.DataFrame:
    """Add deterministic, target-blind identity evidence and a 0B-v0.2 score.

    The score is deliberately interpretable rather than probabilistic:
      * exact normalized title: 45 points (+5 when both IMDb title fields agree)
      * exact year: 25; one-year offset: 12
      * runtime within 2/5/10 minutes: 20/15/8
      * runtime discrepancy > severe_runtime_conflict_minutes: -20

    Missing runtime is neutral.  The score is used for ranking and confidence rules;
    it is not a calibrated probability of a correct match.
    """
    assert_target_blind_record_linkage(candidates)
    required = {
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
    }
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"IMDb match candidates are missing columns: {sorted(missing)}")

    out = candidates.copy()
    rt_title = out["title"].map(normalize_match_title)
    imdb_primary = out["imdb_primary_title"].map(normalize_match_title)
    imdb_original = out["imdb_original_title"].map(normalize_match_title)

    primary_exact = imdb_primary.eq(rt_title) & rt_title.ne("")
    original_exact = imdb_original.eq(rt_title) & rt_title.ne("")
    any_exact = primary_exact | original_exact
    both_exact = primary_exact & original_exact

    year_diff = (
        pd.to_numeric(out["release_year"], errors="coerce")
        - pd.to_numeric(out["imdb_start_year"], errors="coerce")
    ).abs()
    runtime_diff = (
        pd.to_numeric(out["runtime_minutes"], errors="coerce")
        - pd.to_numeric(out["imdb_runtime_minutes"], errors="coerce")
    ).abs()

    score = pd.Series(0.0, index=out.index, dtype="float64")
    score += any_exact.astype(float) * 45.0
    score += both_exact.astype(float) * 5.0
    score += year_diff.eq(0).astype(float) * 25.0
    score += year_diff.eq(1).astype(float) * 12.0
    score += runtime_diff.le(2).fillna(False).astype(float) * 20.0
    score += runtime_diff.between(3, 5, inclusive="both").fillna(False).astype(float) * 15.0
    score += runtime_diff.between(6, 10, inclusive="both").fillna(False).astype(float) * 8.0
    score -= runtime_diff.gt(severe_runtime_conflict_minutes).fillna(False).astype(float) * 20.0

    out["phase0b_title_primary_exact"] = primary_exact
    out["phase0b_title_original_exact"] = original_exact
    out["phase0b_title_any_exact"] = any_exact
    out["phase0b_title_both_exact"] = both_exact
    out["phase0b_imdb_year_diff_v02"] = year_diff
    out["phase0b_imdb_runtime_diff_v02"] = runtime_diff
    out["phase0b_runtime_evidence_missing"] = runtime_diff.isna()
    out["phase0b_severe_runtime_conflict"] = runtime_diff.gt(
        severe_runtime_conflict_minutes
    ).fillna(False)
    out["phase0b_imdb_identity_score_v02"] = score
    return out


def rank_imdb_candidates(
    candidates: pd.DataFrame,
    *,
    severe_runtime_conflict_minutes: int = 20,
) -> pd.DataFrame:
    """Rank IMDb candidates deterministically within each Rotten Tomatoes film."""
    if candidates.empty:
        out = candidates.copy()
        out["phase0b_candidate_rank"] = pd.Series(dtype="int64")
        out["phase0b_candidate_count"] = pd.Series(dtype="int64")
        return out

    out = annotate_imdb_candidate_evidence(
        candidates,
        severe_runtime_conflict_minutes=severe_runtime_conflict_minutes,
    )
    out = out.sort_values(
        [
            "film_id",
            "phase0b_imdb_identity_score_v02",
            "phase0b_imdb_year_diff_v02",
            "phase0b_imdb_runtime_diff_v02",
            "imdb_id",
        ],
        ascending=[True, False, True, True, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    out["phase0b_candidate_rank"] = out.groupby("film_id", sort=False).cumcount() + 1
    out["phase0b_candidate_count"] = out.groupby("film_id", sort=False)["film_id"].transform("size")
    return out


def _manual_review_reason(row: pd.Series, *, multi_margin_threshold: float) -> str:
    reasons: list[str] = []
    if bool(row.get("phase0_manual_review_required", False)):
        reasons.append("phase0_identity_conflict_flag")
    count = int(row.get("phase0b_candidate_count", 0) or 0)
    margin = row.get("phase0b_top_score_margin")
    if count > 1:
        if pd.isna(margin) or float(margin) < multi_margin_threshold:
            reasons.append("multiple_candidates_small_score_margin")
        else:
            reasons.append("multiple_candidates_not_auto_accepted")
    if not bool(row.get("phase0b_title_any_exact", False)):
        reasons.append("no_exact_normalized_title_evidence")
    year_diff = row.get("phase0b_imdb_year_diff_v02")
    if pd.notna(year_diff) and float(year_diff) > 1:
        reasons.append("year_difference_gt_1")
    if bool(row.get("phase0b_severe_runtime_conflict", False)):
        reasons.append("severe_runtime_conflict")
    runtime_diff = row.get("phase0b_imdb_runtime_diff_v02")
    if pd.isna(runtime_diff):
        reasons.append("runtime_evidence_missing")
    if not reasons:
        reasons.append("identity_evidence_below_auto_accept_rule")
    return ";".join(reasons)


def resolve_imdb_matches(
    seed: pd.DataFrame,
    candidates: pd.DataFrame,
    *,
    singleton_min_score: float = 70.0,
    singleton_exact_year_max_runtime_diff: float = 10.0,
    singleton_offset_year_max_runtime_diff: float = 5.0,
    multi_min_score: float = 85.0,
    multi_min_margin: float = 15.0,
    multi_max_runtime_diff: float = 5.0,
    manual_medium_min_score: float = 60.0,
    severe_runtime_conflict_minutes: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve ranked IMDb basics candidates into conservative confidence tiers.

    Returns `(resolution, ranked_candidates)`.

    `proposed_imdb_id` is always the deterministic top-ranked candidate when one
    exists. `accepted_imdb_id` is populated only for rows satisfying the explicit
    high-confidence auto-accept rules.  Manual-review and unmatched rows therefore
    cannot accidentally masquerade as accepted links downstream.
    """
    assert_target_blind_record_linkage(seed, candidates)
    required_seed = {
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "phase0_manual_review_required",
    }
    missing_seed = required_seed - set(seed.columns)
    if missing_seed:
        raise ValueError(f"Phase 0B match seed is missing columns: {sorted(missing_seed)}")
    if seed["film_id"].isna().any() or not seed["film_id"].is_unique:
        raise ValueError("Phase 0B match seed requires unique, non-null film_id values")

    ranked = rank_imdb_candidates(
        candidates,
        severe_runtime_conflict_minutes=severe_runtime_conflict_minutes,
    )

    top_columns = [
        "film_id",
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
        "phase0b_candidate_count",
        "phase0b_title_primary_exact",
        "phase0b_title_original_exact",
        "phase0b_title_any_exact",
        "phase0b_title_both_exact",
        "phase0b_imdb_year_diff_v02",
        "phase0b_imdb_runtime_diff_v02",
        "phase0b_runtime_evidence_missing",
        "phase0b_severe_runtime_conflict",
        "phase0b_imdb_identity_score_v02",
    ]
    if ranked.empty:
        top = pd.DataFrame(columns=top_columns)
        second = pd.DataFrame(columns=["film_id", "phase0b_second_candidate_score"])
    else:
        top = ranked.loc[ranked["phase0b_candidate_rank"].eq(1), top_columns].copy()
        second = ranked.loc[
            ranked["phase0b_candidate_rank"].eq(2),
            ["film_id", "phase0b_imdb_identity_score_v02"],
        ].rename(columns={"phase0b_imdb_identity_score_v02": "phase0b_second_candidate_score"})

    resolution = seed.copy().merge(top, on="film_id", how="left", validate="one_to_one")
    resolution = resolution.merge(second, on="film_id", how="left", validate="one_to_one")
    resolution["phase0b_candidate_count"] = (
        pd.to_numeric(resolution["phase0b_candidate_count"], errors="coerce").fillna(0).astype(int)
    )
    resolution = resolution.rename(
        columns={
            "imdb_id": "proposed_imdb_id",
            "imdb_primary_title": "proposed_imdb_primary_title",
            "imdb_original_title": "proposed_imdb_original_title",
            "imdb_start_year": "proposed_imdb_start_year",
            "imdb_runtime_minutes": "proposed_imdb_runtime_minutes",
            "phase0b_imdb_identity_score_v02": "phase0b_top_candidate_score",
        }
    )
    resolution["phase0b_top_score_margin"] = (
        resolution["phase0b_top_candidate_score"] - resolution["phase0b_second_candidate_score"]
    )

    has_candidate = resolution["phase0b_candidate_count"].gt(0)
    title_exact = resolution["phase0b_title_any_exact"].astype("boolean").fillna(False).astype(bool)
    year_diff = pd.to_numeric(resolution["phase0b_imdb_year_diff_v02"], errors="coerce")
    runtime_diff = pd.to_numeric(resolution["phase0b_imdb_runtime_diff_v02"], errors="coerce")
    score = pd.to_numeric(resolution["phase0b_top_candidate_score"], errors="coerce")
    margin = pd.to_numeric(resolution["phase0b_top_score_margin"], errors="coerce")
    preexisting_manual = resolution["phase0_manual_review_required"].astype("boolean").fillna(False).astype(bool)
    severe_runtime = resolution["phase0b_severe_runtime_conflict"].astype("boolean").fillna(False).astype(bool)

    singleton = resolution["phase0b_candidate_count"].eq(1)
    singleton_runtime_year_exact_ok = year_diff.eq(0) & (
        runtime_diff.le(singleton_exact_year_max_runtime_diff) | runtime_diff.isna()
    )
    singleton_runtime_year_offset_ok = year_diff.eq(1) & runtime_diff.le(
        singleton_offset_year_max_runtime_diff
    )
    singleton_auto = (
        has_candidate
        & singleton
        & title_exact
        & score.ge(singleton_min_score)
        & ~severe_runtime
        & (singleton_runtime_year_exact_ok | singleton_runtime_year_offset_ok)
    )

    multi = resolution["phase0b_candidate_count"].gt(1)
    multi_auto = (
        has_candidate
        & multi
        & title_exact
        & year_diff.eq(0)
        & runtime_diff.le(multi_max_runtime_diff)
        & score.ge(multi_min_score)
        & margin.ge(multi_min_margin)
        & ~severe_runtime
    )

    auto = (singleton_auto | multi_auto) & ~preexisting_manual

    resolution["phase0b_match_resolution_status"] = "unmatched_second_pass"
    resolution["phase0b_match_confidence_tier"] = "unresolved"
    resolution["phase0b_resolution_action"] = "second_pass_candidate_search"
    resolution["phase0b_manual_review_required"] = False
    resolution["phase0b_manual_review_reason"] = pd.NA
    resolution["accepted_imdb_id"] = pd.NA

    resolution.loc[auto, "phase0b_match_resolution_status"] = "high_confidence_auto_match"
    resolution.loc[auto, "phase0b_match_confidence_tier"] = "high"
    resolution.loc[auto, "phase0b_resolution_action"] = "accept_imdb_id"
    resolution.loc[auto, "accepted_imdb_id"] = resolution.loc[auto, "proposed_imdb_id"]

    needs_review = has_candidate & ~auto
    ambiguous = needs_review & multi & (margin.isna() | margin.lt(multi_min_margin))
    medium = needs_review & score.ge(manual_medium_min_score) & ~ambiguous
    low = needs_review & ~medium & ~ambiguous

    resolution.loc[ambiguous, "phase0b_match_resolution_status"] = "ambiguous_manual_review"
    resolution.loc[ambiguous & score.ge(manual_medium_min_score), "phase0b_match_confidence_tier"] = "medium"
    resolution.loc[ambiguous & score.lt(manual_medium_min_score), "phase0b_match_confidence_tier"] = "low"
    resolution.loc[medium, "phase0b_match_resolution_status"] = "manual_review"
    resolution.loc[medium, "phase0b_match_confidence_tier"] = "medium"
    resolution.loc[low, "phase0b_match_resolution_status"] = "manual_review"
    resolution.loc[low, "phase0b_match_confidence_tier"] = "low"
    resolution.loc[needs_review, "phase0b_resolution_action"] = "manual_review"
    resolution.loc[needs_review, "phase0b_manual_review_required"] = True

    if needs_review.any():
        resolution.loc[needs_review, "phase0b_manual_review_reason"] = resolution.loc[
            needs_review
        ].apply(
            _manual_review_reason,
            axis=1,
            multi_margin_threshold=multi_min_margin,
        )

    # Explicit invariants: only auto-match rows receive an accepted external ID.
    if resolution.loc[~auto, "accepted_imdb_id"].notna().any():
        raise AssertionError("Non-auto-match rows must not receive accepted_imdb_id")
    if resolution.loc[auto, "accepted_imdb_id"].isna().any():
        raise AssertionError("Every auto-match row must receive accepted_imdb_id")
    if len(resolution) != len(seed) or not resolution["film_id"].is_unique:
        raise AssertionError("IMDb match resolution must preserve one row per Phase 0B seed film")

    return resolution, ranked


def phase0b_imdb_resolution_summary(
    resolution: pd.DataFrame,
    ranked_candidates: pd.DataFrame,
    *,
    scoring_version: str = "imdb_basics_identity_v0.2",
) -> dict:
    """Build a compact audit summary for the v0.2 match-resolution stage."""
    assert_target_blind_record_linkage(resolution, ranked_candidates)
    status = resolution["phase0b_match_resolution_status"].value_counts(dropna=False)
    confidence = resolution["phase0b_match_confidence_tier"].value_counts(dropna=False)
    return {
        "phase": "0B_match_resolution_v0.2",
        "scoring_version": scoring_version,
        "seed_rows": int(len(resolution)),
        "ranked_candidate_rows": int(len(ranked_candidates)),
        "films_with_candidates": int(resolution["phase0b_candidate_count"].gt(0).sum()),
        "high_confidence_auto_matches": int(
            resolution["phase0b_match_resolution_status"].eq("high_confidence_auto_match").sum()
        ),
        "manual_review_rows": int(resolution["phase0b_manual_review_required"].sum()),
        "ambiguous_manual_review_rows": int(
            resolution["phase0b_match_resolution_status"].eq("ambiguous_manual_review").sum()
        ),
        "unmatched_second_pass_rows": int(
            resolution["phase0b_match_resolution_status"].eq("unmatched_second_pass").sum()
        ),
        "accepted_imdb_ids": int(resolution["accepted_imdb_id"].notna().sum()),
        "proposed_imdb_ids": int(resolution["proposed_imdb_id"].notna().sum()),
        "target_scores_used": False,
        "auto_acceptance_is_rule_based_not_probabilistic": True,
        "status_counts": {str(k): int(v) for k, v in status.items()},
        "confidence_tier_counts": {str(k): int(v) for k, v in confidence.items()},
    }

# ---------------------------------------------------------------------------
# Phase 0B v0.3 — IMDb AKA-assisted second-pass identity resolution
# ---------------------------------------------------------------------------


def normalize_match_title_series(values: pd.Series) -> pd.Series:
    """Vectorized companion to :func:`normalize_match_title` for large IMDb files.

    The public IMDb AKA table contains many millions of rows, so v0.3 avoids a
    Python function call per title where possible.  The transformation mirrors
    the scalar normalizer's matching grammar: NFKD decomposition, diacritic
    removal, case-folding, ampersand expansion, ASCII alphanumeric tokenization,
    and whitespace collapse.
    """
    out = values.astype("string").fillna("").str.normalize("NFKD")
    out = out.str.replace(r"[\u0300-\u036f]", "", regex=True)
    out = out.str.casefold().str.replace("&", " and ", regex=False)
    out = out.str.replace(r"[^a-z0-9]+", " ", regex=True)
    return out.str.replace(r"\s+", " ", regex=True).str.strip()


def build_phase0b_v03_unresolved_seed(v02_resolution: pd.DataFrame) -> pd.DataFrame:
    """Return only films unresolved after v0.2, without outcome variables.

    v0.2 accepted IDs are intentionally excluded from second-pass candidate
    generation.  They are frozen later by an explicit invariant in the v0.3
    resolver.
    """
    assert_target_blind_record_linkage(v02_resolution)
    required = {
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "release_date_theaters",
        "director_raw",
        "original_language_raw",
        "phase0_manual_review_required",
        "accepted_imdb_id",
        "phase0b_match_resolution_status",
    }
    missing = required - set(v02_resolution.columns)
    if missing:
        raise ValueError(f"v0.3 requires v0.2 resolution columns: {sorted(missing)}")
    if v02_resolution["film_id"].isna().any() or not v02_resolution["film_id"].is_unique:
        raise ValueError("v0.2 resolution must contain unique, non-null film_id values")

    unresolved = v02_resolution.loc[v02_resolution["accepted_imdb_id"].isna()].copy()
    unresolved["phase0b_match_title_normalized"] = unresolved["title"].map(normalize_match_title)
    unresolved["phase0b_match_title_article_stripped"] = unresolved[
        "phase0b_match_title_normalized"
    ].map(strip_leading_article)
    keep = [
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "release_date_theaters",
        "director_raw",
        "original_language_raw",
        "phase0_manual_review_required",
        "phase0b_match_title_normalized",
        "phase0b_match_title_article_stripped",
        "phase0b_match_resolution_status",
        "proposed_imdb_id",
    ]
    return unresolved[keep].copy()


def imdb_aka_evidence_for_chunk(
    unresolved_seed: pd.DataFrame,
    aka_chunk: pd.DataFrame,
) -> pd.DataFrame:
    """Find exact or article-stripped IMDb AKA title evidence for unresolved films.

    `title.akas` contains no release year or runtime, so this function only emits
    title-evidence links.  Candidate eligibility is established later by joining
    back to `title.basics` and applying the v0.3 movie/year/runtime rules.

    A U.S.-region AKA is identity evidence only; it is **not** treated as proof of
    a U.S. theatrical release.
    """
    assert_target_blind_record_linkage(unresolved_seed)
    required_aka = {
        "titleId",
        "ordering",
        "title",
        "region",
        "language",
        "types",
        "attributes",
        "isOriginalTitle",
    }
    missing = required_aka - set(aka_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.akas chunk is missing columns: {sorted(missing)}")
    if unresolved_seed.empty or aka_chunk.empty:
        return pd.DataFrame()

    seed = unresolved_seed[[
        "film_id",
        "phase0b_match_title_normalized",
        "phase0b_match_title_article_stripped",
    ]].copy()
    seed = seed.loc[seed["phase0b_match_title_normalized"].ne("")]
    if seed.empty:
        return pd.DataFrame()

    aka = aka_chunk.copy()
    aka["_aka_full_key"] = normalize_match_title_series(aka["title"])
    aka["_aka_article_key"] = aka["_aka_full_key"].map(strip_leading_article)

    full_keys = set(seed["phase0b_match_title_normalized"].dropna().astype(str))
    article_seed = seed.loc[
        seed["phase0b_match_title_article_stripped"].ne("")
        & seed["phase0b_match_title_article_stripped"].ne(seed["phase0b_match_title_normalized"]),
        ["film_id", "phase0b_match_title_normalized", "phase0b_match_title_article_stripped"],
    ].copy()
    article_keys = set(article_seed["phase0b_match_title_article_stripped"].dropna().astype(str))

    pieces: list[pd.DataFrame] = []
    exact = aka.loc[aka["_aka_full_key"].isin(full_keys)].copy()
    if not exact.empty:
        exact = exact.merge(
            seed[["film_id", "phase0b_match_title_normalized"]],
            left_on="_aka_full_key",
            right_on="phase0b_match_title_normalized",
            how="inner",
        )
        exact["phase0b_v03_aka_match_mode"] = "exact_normalized"
        pieces.append(exact)

    if article_keys:
        article = aka.loc[aka["_aka_article_key"].isin(article_keys)].copy()
        if not article.empty:
            article = article.merge(
                article_seed,
                left_on="_aka_article_key",
                right_on="phase0b_match_title_article_stripped",
                how="inner",
            )
            # Do not duplicate rows already supported by a full normalized match.
            article = article.loc[
                article["_aka_full_key"].ne(article["phase0b_match_title_normalized"])
            ].copy()
            article["phase0b_v03_aka_match_mode"] = "article_stripped"
            pieces.append(article)

    if not pieces:
        return pd.DataFrame()

    out = pd.concat(pieces, ignore_index=True)
    out = out.rename(
        columns={
            "titleId": "imdb_id",
            "title": "phase0b_v03_matched_aka_title",
            "region": "phase0b_v03_aka_region",
            "language": "phase0b_v03_aka_language",
            "types": "phase0b_v03_aka_types",
            "attributes": "phase0b_v03_aka_attributes",
            "isOriginalTitle": "phase0b_v03_aka_is_original_title",
        }
    )
    out["phase0b_v03_aka_exact_full"] = out["phase0b_v03_aka_match_mode"].eq(
        "exact_normalized"
    )
    out["phase0b_v03_aka_article_stripped"] = out["phase0b_v03_aka_match_mode"].eq(
        "article_stripped"
    )
    out["phase0b_v03_aka_us_region"] = (
        out["phase0b_v03_aka_region"].astype("string").str.upper().eq("US")
    ).fillna(False)
    types = out["phase0b_v03_aka_types"].astype("string").fillna("")
    out["phase0b_v03_aka_imdb_display"] = types.str.contains(
        r"(?:^|\x02|,|\s)imdbDisplay(?:$|\x02|,|\s)", regex=True, case=False
    )
    out["phase0b_v03_aka_is_original_title"] = (
        pd.to_numeric(out["phase0b_v03_aka_is_original_title"], errors="coerce")
        .eq(1)
        .fillna(False)
    )
    keep = [
        "film_id",
        "imdb_id",
        "phase0b_v03_matched_aka_title",
        "phase0b_v03_aka_region",
        "phase0b_v03_aka_language",
        "phase0b_v03_aka_types",
        "phase0b_v03_aka_attributes",
        "phase0b_v03_aka_exact_full",
        "phase0b_v03_aka_article_stripped",
        "phase0b_v03_aka_us_region",
        "phase0b_v03_aka_imdb_display",
        "phase0b_v03_aka_is_original_title",
    ]
    return out[keep].drop_duplicates()


def _stable_join_unique(values: pd.Series, *, limit: int = 8) -> str | pd._libs.missing.NAType:
    cleaned = sorted({str(v).strip() for v in values.dropna() if str(v).strip()})
    if not cleaned:
        return pd.NA
    if len(cleaned) > limit:
        cleaned = cleaned[:limit] + [f"...(+{len(cleaned) - limit})"]
    return "|".join(cleaned)


def aggregate_imdb_aka_evidence(aka_rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse potentially many AKA rows to one evidence row per film/IMDb pair."""
    if aka_rows.empty:
        return pd.DataFrame(
            columns=[
                "film_id",
                "imdb_id",
                "phase0b_v03_aka_match_count",
                "phase0b_v03_aka_exact_full",
                "phase0b_v03_aka_article_stripped",
                "phase0b_v03_aka_us_region",
                "phase0b_v03_aka_imdb_display",
                "phase0b_v03_aka_is_original_title",
                "phase0b_v03_matched_aka_titles",
                "phase0b_v03_aka_regions",
                "phase0b_v03_aka_languages",
            ]
        )
    required = {
        "film_id",
        "imdb_id",
        "phase0b_v03_matched_aka_title",
        "phase0b_v03_aka_region",
        "phase0b_v03_aka_language",
        "phase0b_v03_aka_exact_full",
        "phase0b_v03_aka_article_stripped",
        "phase0b_v03_aka_us_region",
        "phase0b_v03_aka_imdb_display",
        "phase0b_v03_aka_is_original_title",
    }
    missing = required - set(aka_rows.columns)
    if missing:
        raise ValueError(f"AKA evidence is missing columns: {sorted(missing)}")

    grouped = aka_rows.groupby(["film_id", "imdb_id"], sort=True, dropna=False)
    out = grouped.agg(
        phase0b_v03_aka_match_count=("imdb_id", "size"),
        phase0b_v03_aka_exact_full=("phase0b_v03_aka_exact_full", "max"),
        phase0b_v03_aka_article_stripped=("phase0b_v03_aka_article_stripped", "max"),
        phase0b_v03_aka_us_region=("phase0b_v03_aka_us_region", "max"),
        phase0b_v03_aka_imdb_display=("phase0b_v03_aka_imdb_display", "max"),
        phase0b_v03_aka_is_original_title=("phase0b_v03_aka_is_original_title", "max"),
        phase0b_v03_matched_aka_titles=("phase0b_v03_matched_aka_title", _stable_join_unique),
        phase0b_v03_aka_regions=("phase0b_v03_aka_region", _stable_join_unique),
        phase0b_v03_aka_languages=("phase0b_v03_aka_language", _stable_join_unique),
    ).reset_index()
    return out


def imdb_relaxed_basics_candidates_for_chunk(
    unresolved_seed: pd.DataFrame,
    basics_chunk: pd.DataFrame,
    *,
    year_tolerance: int = 2,
) -> pd.DataFrame:
    """Generate cautious v0.3 direct-title candidates with a ±2 year search window.

    Exact normalized primary/original-title matches and article-stripped matches are
    emitted.  Article-stripped-only evidence can improve recall but is never enough
    by itself for v0.3 auto-acceptance.
    """
    assert_target_blind_record_linkage(unresolved_seed)
    required = {"tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"}
    missing = required - set(basics_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.basics chunk is missing columns: {sorted(missing)}")
    if unresolved_seed.empty or basics_chunk.empty:
        return pd.DataFrame()

    movie = basics_chunk.loc[basics_chunk["titleType"].eq("movie"), list(required)].copy()
    if movie.empty:
        return pd.DataFrame()
    movie["imdb_start_year"] = pd.to_numeric(movie["startYear"], errors="coerce")
    movie["imdb_runtime_minutes"] = pd.to_numeric(movie["runtimeMinutes"], errors="coerce")
    movie["imdb_primary_title"] = movie["primaryTitle"]
    movie["imdb_original_title"] = movie["originalTitle"]
    movie["_primary_full"] = normalize_match_title_series(movie["primaryTitle"])
    movie["_original_full"] = normalize_match_title_series(movie["originalTitle"])
    movie["_primary_article"] = movie["_primary_full"].map(strip_leading_article)
    movie["_original_article"] = movie["_original_full"].map(strip_leading_article)
    movie = movie.rename(columns={"tconst": "imdb_id"})

    seed = unresolved_seed[[
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "release_date_theaters",
        "director_raw",
        "original_language_raw",
        "phase0b_match_title_normalized",
        "phase0b_match_title_article_stripped",
    ]].copy()

    pieces: list[pd.DataFrame] = []
    specs = [
        ("_primary_full", "phase0b_match_title_normalized", "phase0b_v03_primary_full_exact"),
        ("_original_full", "phase0b_match_title_normalized", "phase0b_v03_original_full_exact"),
        ("_primary_article", "phase0b_match_title_article_stripped", "phase0b_v03_primary_article_match"),
        ("_original_article", "phase0b_match_title_article_stripped", "phase0b_v03_original_article_match"),
    ]
    movie_keep = [
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
        "_primary_full",
        "_original_full",
        "_primary_article",
        "_original_article",
    ]
    for movie_key, seed_key, flag in specs:
        left = seed.loc[seed[seed_key].astype("string").fillna("").ne("")].copy()
        right = movie.loc[movie[movie_key].ne(""), movie_keep].copy()
        if left.empty or right.empty:
            continue
        joined = left.merge(right, left_on=seed_key, right_on=movie_key, how="inner")
        if joined.empty:
            continue
        year_diff = (
            pd.to_numeric(joined["release_year"], errors="coerce")
            - pd.to_numeric(joined["imdb_start_year"], errors="coerce")
        ).abs()
        joined = joined.loc[year_diff.le(year_tolerance)].copy()
        if joined.empty:
            continue
        joined[flag] = True
        pieces.append(joined)

    if not pieces:
        return pd.DataFrame()
    combined = pd.concat(pieces, ignore_index=True)
    bool_cols = [
        "phase0b_v03_primary_full_exact",
        "phase0b_v03_original_full_exact",
        "phase0b_v03_primary_article_match",
        "phase0b_v03_original_article_match",
    ]
    for col in bool_cols:
        if col not in combined:
            combined[col] = False
        combined[col] = combined[col].astype("boolean").fillna(False).astype(bool)

    meta_cols = [
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "release_date_theaters",
        "director_raw",
        "original_language_raw",
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
    ]
    first = combined.sort_values(["film_id", "imdb_id"], kind="mergesort").drop_duplicates(
        ["film_id", "imdb_id"]
    )[meta_cols]
    flags = combined.groupby(["film_id", "imdb_id"], sort=True)[bool_cols].max().reset_index()
    return first.merge(flags, on=["film_id", "imdb_id"], how="left", validate="one_to_one")


def imdb_basics_metadata_for_aka_candidates(
    unresolved_seed: pd.DataFrame,
    aka_evidence: pd.DataFrame,
    basics_chunk: pd.DataFrame,
    *,
    year_tolerance: int = 2,
) -> pd.DataFrame:
    """Attach movie/year/runtime basics metadata to AKA-derived candidate IDs."""
    assert_target_blind_record_linkage(unresolved_seed, aka_evidence)
    if aka_evidence.empty or basics_chunk.empty:
        return pd.DataFrame()
    required = {"tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"}
    missing = required - set(basics_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.basics chunk is missing columns: {sorted(missing)}")
    ids = set(aka_evidence["imdb_id"].dropna().astype(str))
    movie = basics_chunk.loc[
        basics_chunk["titleType"].eq("movie") & basics_chunk["tconst"].astype(str).isin(ids),
        list(required),
    ].copy()
    if movie.empty:
        return pd.DataFrame()
    movie = movie.rename(
        columns={
            "tconst": "imdb_id",
            "primaryTitle": "imdb_primary_title",
            "originalTitle": "imdb_original_title",
            "startYear": "imdb_start_year",
            "runtimeMinutes": "imdb_runtime_minutes",
        }
    )
    movie["imdb_start_year"] = pd.to_numeric(movie["imdb_start_year"], errors="coerce")
    movie["imdb_runtime_minutes"] = pd.to_numeric(movie["imdb_runtime_minutes"], errors="coerce")
    joined = aka_evidence.merge(movie, on="imdb_id", how="inner", validate="many_to_one")
    joined = joined.merge(
        unresolved_seed[[
            "film_id",
            "title",
            "release_year",
            "runtime_minutes",
            "release_date_theaters",
            "director_raw",
            "original_language_raw",
        ]],
        on="film_id",
        how="left",
        validate="many_to_one",
    )
    year_diff = (
        pd.to_numeric(joined["release_year"], errors="coerce")
        - pd.to_numeric(joined["imdb_start_year"], errors="coerce")
    ).abs()
    return joined.loc[year_diff.le(year_tolerance)].copy()


def combine_phase0b_v03_candidates(
    unresolved_seed: pd.DataFrame,
    v02_candidates: pd.DataFrame,
    relaxed_basics_candidates: pd.DataFrame,
    aka_candidates: pd.DataFrame,
) -> pd.DataFrame:
    """Union v0.2 and new v0.3 candidate evidence into one row per film/IMDb ID."""
    assert_target_blind_record_linkage(
        unresolved_seed, v02_candidates, relaxed_basics_candidates, aka_candidates
    )
    unresolved_ids = set(unresolved_seed["film_id"].astype(str))

    frames: list[pd.DataFrame] = []
    if not v02_candidates.empty:
        old = v02_candidates.loc[v02_candidates["film_id"].astype(str).isin(unresolved_ids)].copy()
        if not old.empty:
            old["phase0b_v03_source_v02_basics"] = True
            frames.append(old)
    if not relaxed_basics_candidates.empty:
        new = relaxed_basics_candidates.copy()
        new["phase0b_v03_source_relaxed_basics"] = True
        frames.append(new)
    if not aka_candidates.empty:
        aka = aka_candidates.copy()
        aka["phase0b_v03_source_aka"] = True
        frames.append(aka)
    if not frames:
        return pd.DataFrame(columns=["film_id", "imdb_id"])

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.loc[combined["film_id"].astype(str).isin(unresolved_ids)].copy()
    required_meta = [
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
    ]
    missing = [c for c in required_meta if c not in combined.columns]
    if missing:
        raise ValueError(f"v0.3 combined candidates are missing metadata columns: {missing}")

    bool_cols = [
        "phase0b_v03_source_v02_basics",
        "phase0b_v03_source_relaxed_basics",
        "phase0b_v03_source_aka",
        "phase0b_v03_primary_full_exact",
        "phase0b_v03_original_full_exact",
        "phase0b_v03_primary_article_match",
        "phase0b_v03_original_article_match",
        "phase0b_v03_aka_exact_full",
        "phase0b_v03_aka_article_stripped",
        "phase0b_v03_aka_us_region",
        "phase0b_v03_aka_imdb_display",
        "phase0b_v03_aka_is_original_title",
    ]
    for col in bool_cols:
        if col not in combined:
            combined[col] = False
        combined[col] = combined[col].astype("boolean").fillna(False).astype(bool)

    first_cols = [
        "film_id",
        "imdb_id",
        "title",
        "release_year",
        "runtime_minutes",
        "release_date_theaters",
        "director_raw",
        "original_language_raw",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
    ]
    for col in first_cols:
        if col not in combined:
            combined[col] = pd.NA
    base = combined.sort_values(["film_id", "imdb_id"], kind="mergesort").drop_duplicates(
        ["film_id", "imdb_id"]
    )[first_cols]
    flags = combined.groupby(["film_id", "imdb_id"], sort=True)[bool_cols].max().reset_index()

    result = base.merge(flags, on=["film_id", "imdb_id"], how="left", validate="one_to_one")
    text_cols = [
        "phase0b_v03_matched_aka_titles",
        "phase0b_v03_aka_regions",
        "phase0b_v03_aka_languages",
    ]
    for col in text_cols:
        if col in combined.columns:
            text = (
                combined.groupby(["film_id", "imdb_id"], sort=True)[col]
                .agg(_stable_join_unique)
                .reset_index()
            )
            result = result.merge(text, on=["film_id", "imdb_id"], how="left", validate="one_to_one")
    if "phase0b_v03_aka_match_count" in combined.columns:
        counts = (
            combined.groupby(["film_id", "imdb_id"], sort=True)["phase0b_v03_aka_match_count"]
            .max()
            .reset_index()
        )
        result = result.merge(counts, on=["film_id", "imdb_id"], how="left", validate="one_to_one")
    if "phase0b_v03_aka_match_count" not in result.columns:
        result["phase0b_v03_aka_match_count"] = 0
    else:
        result["phase0b_v03_aka_match_count"] = pd.to_numeric(
            result["phase0b_v03_aka_match_count"], errors="coerce"
        ).fillna(0).astype(int)
    return result


def annotate_phase0b_v03_candidate_evidence(
    candidates: pd.DataFrame,
    *,
    severe_runtime_conflict_minutes: int = 20,
) -> pd.DataFrame:
    """Compute interpretable AKA-assisted v0.3 identity evidence and score."""
    assert_target_blind_record_linkage(candidates)
    if candidates.empty:
        return candidates.copy()
    required = {
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
    }
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"v0.3 candidates are missing columns: {sorted(missing)}")
    out = candidates.copy()
    rt = out["title"].map(normalize_match_title)
    primary = out["imdb_primary_title"].map(normalize_match_title)
    original = out["imdb_original_title"].map(normalize_match_title)
    primary_exact = primary.eq(rt) & rt.ne("")
    original_exact = original.eq(rt) & rt.ne("")
    direct_exact = primary_exact | original_exact
    both_direct = primary_exact & original_exact

    for col in [
        "phase0b_v03_aka_exact_full",
        "phase0b_v03_aka_article_stripped",
        "phase0b_v03_aka_us_region",
        "phase0b_v03_aka_imdb_display",
        "phase0b_v03_primary_article_match",
        "phase0b_v03_original_article_match",
    ]:
        if col not in out:
            out[col] = False
        out[col] = out[col].astype("boolean").fillna(False).astype(bool)

    article_only = (
        out["phase0b_v03_aka_article_stripped"]
        | out["phase0b_v03_primary_article_match"]
        | out["phase0b_v03_original_article_match"]
    ) & ~direct_exact & ~out["phase0b_v03_aka_exact_full"]

    year_diff = (
        pd.to_numeric(out["release_year"], errors="coerce")
        - pd.to_numeric(out["imdb_start_year"], errors="coerce")
    ).abs()
    runtime_diff = (
        pd.to_numeric(out["runtime_minutes"], errors="coerce")
        - pd.to_numeric(out["imdb_runtime_minutes"], errors="coerce")
    ).abs()
    score = pd.Series(0.0, index=out.index, dtype="float64")
    score += direct_exact.astype(float) * 40.0
    score += both_direct.astype(float) * 5.0
    score += out["phase0b_v03_aka_exact_full"].astype(float) * 35.0
    score += out["phase0b_v03_aka_us_region"].astype(float) * 10.0
    score += out["phase0b_v03_aka_imdb_display"].astype(float) * 5.0
    score += article_only.astype(float) * 10.0
    score += year_diff.eq(0).astype(float) * 25.0
    score += year_diff.eq(1).astype(float) * 12.0
    score += year_diff.eq(2).astype(float) * 4.0
    score += runtime_diff.le(2).fillna(False).astype(float) * 20.0
    score += runtime_diff.between(3, 5, inclusive="both").fillna(False).astype(float) * 15.0
    score += runtime_diff.between(6, 10, inclusive="both").fillna(False).astype(float) * 8.0
    score -= runtime_diff.gt(severe_runtime_conflict_minutes).fillna(False).astype(float) * 20.0

    out["phase0b_v03_title_primary_exact"] = primary_exact
    out["phase0b_v03_title_original_exact"] = original_exact
    out["phase0b_v03_title_direct_exact"] = direct_exact
    out["phase0b_v03_title_both_direct_exact"] = both_direct
    out["phase0b_v03_article_only_evidence"] = article_only
    out["phase0b_v03_year_diff"] = year_diff
    out["phase0b_v03_runtime_diff"] = runtime_diff
    out["phase0b_v03_runtime_evidence_missing"] = runtime_diff.isna()
    out["phase0b_v03_severe_runtime_conflict"] = runtime_diff.gt(
        severe_runtime_conflict_minutes
    ).fillna(False)
    out["phase0b_v03_identity_score"] = score
    return out


def rank_phase0b_v03_candidates(
    candidates: pd.DataFrame,
    *,
    severe_runtime_conflict_minutes: int = 20,
) -> pd.DataFrame:
    if candidates.empty:
        out = candidates.copy()
        out["phase0b_v03_candidate_rank"] = pd.Series(dtype="int64")
        out["phase0b_v03_candidate_count"] = pd.Series(dtype="int64")
        return out
    out = annotate_phase0b_v03_candidate_evidence(
        candidates,
        severe_runtime_conflict_minutes=severe_runtime_conflict_minutes,
    )
    out = out.sort_values(
        [
            "film_id",
            "phase0b_v03_identity_score",
            "phase0b_v03_aka_exact_full",
            "phase0b_v03_aka_us_region",
            "phase0b_v03_year_diff",
            "phase0b_v03_runtime_diff",
            "imdb_id",
        ],
        ascending=[True, False, False, False, True, True, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    out["phase0b_v03_candidate_rank"] = out.groupby("film_id", sort=False).cumcount() + 1
    out["phase0b_v03_candidate_count"] = out.groupby("film_id", sort=False)["film_id"].transform("size")
    return out


def _v03_manual_reason(row: pd.Series, *, multi_margin_threshold: float) -> str:
    reasons: list[str] = []
    if bool(row.get("phase0_manual_review_required", False)):
        reasons.append("phase0_identity_conflict_flag")
    count = int(row.get("phase0b_v03_candidate_count", 0) or 0)
    margin = row.get("phase0b_v03_top_score_margin")
    if count > 1 and (pd.isna(margin) or float(margin) < multi_margin_threshold):
        reasons.append("multiple_candidates_small_v03_margin")
    if bool(row.get("phase0b_v03_article_only_evidence", False)):
        reasons.append("article_stripped_evidence_only")
    if not bool(row.get("phase0b_v03_aka_exact_full", False)):
        reasons.append("no_exact_aka_evidence")
    year_diff = row.get("phase0b_v03_year_diff")
    if pd.notna(year_diff) and float(year_diff) >= 2:
        reasons.append("year_difference_2_requires_review")
    if bool(row.get("phase0b_v03_severe_runtime_conflict", False)):
        reasons.append("severe_runtime_conflict")
    if pd.isna(row.get("phase0b_v03_runtime_diff")):
        reasons.append("runtime_evidence_missing")
    if not reasons:
        reasons.append("identity_evidence_below_v03_auto_accept_rule")
    return ";".join(reasons)


def resolve_phase0b_v03_second_pass(
    v02_resolution: pd.DataFrame,
    combined_candidates: pd.DataFrame,
    *,
    singleton_min_score: float = 80.0,
    singleton_exact_year_max_runtime_diff: float = 10.0,
    singleton_offset_year_max_runtime_diff: float = 5.0,
    multi_min_score: float = 100.0,
    multi_min_margin: float = 20.0,
    multi_max_runtime_diff: float = 5.0,
    manual_medium_min_score: float = 65.0,
    severe_runtime_conflict_minutes: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve only the v0.2-unresolved pool using v0.3 AKA-assisted evidence.

    Previously accepted v0.2 IDs are frozen.  Any attempted mutation raises an
    assertion error.  Year-difference=2 and article-stripped-only evidence are
    candidate-generation aids only and never qualify for auto-acceptance.
    """
    assert_target_blind_record_linkage(v02_resolution, combined_candidates)
    required = {
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "phase0_manual_review_required",
        "accepted_imdb_id",
        "phase0b_match_resolution_status",
    }
    missing = required - set(v02_resolution.columns)
    if missing:
        raise ValueError(f"v0.3 requires v0.2 resolution columns: {sorted(missing)}")
    if v02_resolution["film_id"].isna().any() or not v02_resolution["film_id"].is_unique:
        raise ValueError("v0.2 resolution must contain unique, non-null film_id values")

    frozen_before = v02_resolution.set_index("film_id")["accepted_imdb_id"].copy()
    unresolved_ids = set(v02_resolution.loc[v02_resolution["accepted_imdb_id"].isna(), "film_id"])
    candidates = combined_candidates.loc[combined_candidates["film_id"].isin(unresolved_ids)].copy()
    ranked = rank_phase0b_v03_candidates(
        candidates,
        severe_runtime_conflict_minutes=severe_runtime_conflict_minutes,
    )

    top_cols = [
        "film_id",
        "imdb_id",
        "imdb_primary_title",
        "imdb_original_title",
        "imdb_start_year",
        "imdb_runtime_minutes",
        "phase0b_v03_candidate_count",
        "phase0b_v03_title_direct_exact",
        "phase0b_v03_article_only_evidence",
        "phase0b_v03_aka_exact_full",
        "phase0b_v03_aka_us_region",
        "phase0b_v03_aka_imdb_display",
        "phase0b_v03_year_diff",
        "phase0b_v03_runtime_diff",
        "phase0b_v03_runtime_evidence_missing",
        "phase0b_v03_severe_runtime_conflict",
        "phase0b_v03_identity_score",
        "phase0b_v03_matched_aka_titles",
        "phase0b_v03_aka_regions",
    ]
    for col in top_cols:
        if col not in ranked:
            ranked[col] = pd.NA
    if ranked.empty:
        top = pd.DataFrame(columns=top_cols)
        second = pd.DataFrame(columns=["film_id", "phase0b_v03_second_candidate_score"])
    else:
        top = ranked.loc[ranked["phase0b_v03_candidate_rank"].eq(1), top_cols].copy()
        second = ranked.loc[
            ranked["phase0b_v03_candidate_rank"].eq(2),
            ["film_id", "phase0b_v03_identity_score"],
        ].rename(columns={"phase0b_v03_identity_score": "phase0b_v03_second_candidate_score"})

    final = v02_resolution.copy()
    top = top.rename(
        columns={
            "imdb_id": "phase0b_v03_proposed_imdb_id",
            "imdb_primary_title": "phase0b_v03_proposed_imdb_primary_title",
            "imdb_original_title": "phase0b_v03_proposed_imdb_original_title",
            "imdb_start_year": "phase0b_v03_proposed_imdb_start_year",
            "imdb_runtime_minutes": "phase0b_v03_proposed_imdb_runtime_minutes",
            "phase0b_v03_identity_score": "phase0b_v03_top_candidate_score",
        }
    )
    final = final.merge(top, on="film_id", how="left", validate="one_to_one")
    final = final.merge(second, on="film_id", how="left", validate="one_to_one")
    final["phase0b_v03_candidate_count"] = pd.to_numeric(
        final["phase0b_v03_candidate_count"], errors="coerce"
    ).fillna(0).astype(int)
    final["phase0b_v03_top_score_margin"] = (
        pd.to_numeric(final["phase0b_v03_top_candidate_score"], errors="coerce")
        - pd.to_numeric(final["phase0b_v03_second_candidate_score"], errors="coerce")
    )

    frozen = frozen_before.notna().reindex(final["film_id"]).to_numpy()
    unresolved = ~frozen
    count = final["phase0b_v03_candidate_count"]
    has_candidate = count.gt(0) & unresolved
    singleton = count.eq(1) & unresolved
    multi = count.gt(1) & unresolved
    score = pd.to_numeric(final["phase0b_v03_top_candidate_score"], errors="coerce")
    margin = pd.to_numeric(final["phase0b_v03_top_score_margin"], errors="coerce")
    year_diff = pd.to_numeric(final["phase0b_v03_year_diff"], errors="coerce")
    runtime_diff = pd.to_numeric(final["phase0b_v03_runtime_diff"], errors="coerce")
    aka_exact = final["phase0b_v03_aka_exact_full"].astype("boolean").fillna(False).astype(bool)
    aka_us = final["phase0b_v03_aka_us_region"].astype("boolean").fillna(False).astype(bool)
    direct_exact = final["phase0b_v03_title_direct_exact"].astype("boolean").fillna(False).astype(bool)
    severe = final["phase0b_v03_severe_runtime_conflict"].astype("boolean").fillna(False).astype(bool)
    preexisting_manual = final["phase0_manual_review_required"].astype("boolean").fillna(False).astype(bool)

    singleton_year0_ok = year_diff.eq(0) & (
        runtime_diff.le(singleton_exact_year_max_runtime_diff) | runtime_diff.isna()
    )
    singleton_year1_ok = year_diff.eq(1) & runtime_diff.le(
        singleton_offset_year_max_runtime_diff
    )
    singleton_auto = (
        singleton
        & aka_exact
        & score.ge(singleton_min_score)
        & ~severe
        & (singleton_year0_ok | singleton_year1_ok)
    )
    multi_auto = (
        multi
        & aka_exact
        & year_diff.eq(0)
        & runtime_diff.le(multi_max_runtime_diff)
        & score.ge(multi_min_score)
        & margin.ge(multi_min_margin)
        & (aka_us | direct_exact)
        & ~severe
    )
    new_auto = (singleton_auto | multi_auto) & ~preexisting_manual

    final["phase0b_v03_resolution_status"] = "unmatched_after_second_pass"
    final["phase0b_v03_confidence_tier"] = "unresolved"
    final["phase0b_v03_resolution_action"] = "manual_or_future_identity_research"
    final["phase0b_v03_manual_review_required"] = False
    final["phase0b_v03_manual_review_reason"] = pd.NA
    final["phase0b_v03_newly_accepted"] = False
    final["phase0b_v03_acceptance_version"] = pd.NA

    final.loc[frozen, "phase0b_v03_resolution_status"] = "frozen_v02_high_confidence_match"
    final.loc[frozen, "phase0b_v03_confidence_tier"] = "high"
    final.loc[frozen, "phase0b_v03_resolution_action"] = "retain_v02_accepted_imdb_id"
    final.loc[frozen, "phase0b_v03_acceptance_version"] = "v0.2"

    final.loc[new_auto, "phase0b_v03_resolution_status"] = "high_confidence_second_pass_auto_match"
    final.loc[new_auto, "phase0b_v03_confidence_tier"] = "high"
    final.loc[new_auto, "phase0b_v03_resolution_action"] = "accept_imdb_id"
    final.loc[new_auto, "phase0b_v03_newly_accepted"] = True
    final.loc[new_auto, "phase0b_v03_acceptance_version"] = "v0.3"
    final.loc[new_auto, "accepted_imdb_id"] = final.loc[new_auto, "phase0b_v03_proposed_imdb_id"]

    still_unresolved_with_candidate = has_candidate & ~new_auto
    ambiguous = still_unresolved_with_candidate & multi & (
        margin.isna() | margin.lt(multi_min_margin)
    )
    final.loc[still_unresolved_with_candidate, "phase0b_v03_resolution_status"] = "manual_review_after_second_pass"
    final.loc[ambiguous, "phase0b_v03_resolution_status"] = "ambiguous_manual_review_after_second_pass"
    final.loc[still_unresolved_with_candidate, "phase0b_v03_confidence_tier"] = "low"
    final.loc[
        still_unresolved_with_candidate & score.ge(manual_medium_min_score),
        "phase0b_v03_confidence_tier",
    ] = "medium"
    final.loc[still_unresolved_with_candidate, "phase0b_v03_resolution_action"] = "manual_review"
    final.loc[still_unresolved_with_candidate, "phase0b_v03_manual_review_required"] = True
    if still_unresolved_with_candidate.any():
        final.loc[still_unresolved_with_candidate, "phase0b_v03_manual_review_reason"] = final.loc[
            still_unresolved_with_candidate
        ].apply(_v03_manual_reason, axis=1, multi_margin_threshold=multi_min_margin)

    # Frozen-ID invariant: v0.2 accepted links must be byte-for-byte unchanged.
    frozen_after = final.set_index("film_id")["accepted_imdb_id"]
    original_accepted = frozen_before.dropna().astype(str)
    observed_accepted = frozen_after.reindex(original_accepted.index).astype(str)
    if not original_accepted.equals(observed_accepted):
        changed = original_accepted.index[original_accepted.ne(observed_accepted)].tolist()[:10]
        raise AssertionError(f"v0.3 attempted to mutate frozen v0.2 accepted IMDb IDs: {changed}")
    if final.loc[~(frozen | new_auto), "accepted_imdb_id"].notna().any():
        raise AssertionError("Only frozen v0.2 or new v0.3 auto-matches may have accepted_imdb_id")
    if final.loc[new_auto, "accepted_imdb_id"].isna().any():
        raise AssertionError("Every v0.3 auto-match must receive accepted_imdb_id")
    if len(final) != len(v02_resolution) or not final["film_id"].is_unique:
        raise AssertionError("v0.3 resolution must preserve one row per Phase 0B film")
    return final, ranked


def phase0b_v03_resolution_summary(
    final_resolution: pd.DataFrame,
    ranked_candidates: pd.DataFrame,
) -> dict:
    """Audit summary for the AKA-assisted v0.3 second pass."""
    assert_target_blind_record_linkage(final_resolution, ranked_candidates)
    status = final_resolution["phase0b_v03_resolution_status"].value_counts(dropna=False)
    v02_frozen = int(
        final_resolution["phase0b_v03_resolution_status"].eq("frozen_v02_high_confidence_match").sum()
    )
    new = int(final_resolution["phase0b_v03_newly_accepted"].sum())
    manual = int(final_resolution["phase0b_v03_manual_review_required"].sum())
    unmatched = int(
        final_resolution["phase0b_v03_resolution_status"].eq("unmatched_after_second_pass").sum()
    )
    initial_unresolved = len(final_resolution) - v02_frozen
    return {
        "phase": "0B_imdb_second_pass_v0.3",
        "seed_rows": int(len(final_resolution)),
        "frozen_v02_accepted_matches": v02_frozen,
        "second_pass_new_auto_matches": new,
        "total_accepted_imdb_ids_after_v03": int(final_resolution["accepted_imdb_id"].notna().sum()),
        "manual_review_rows_after_second_pass": manual,
        "unmatched_rows_after_second_pass": unmatched,
        "initial_v02_unresolved_rows": int(initial_unresolved),
        "remaining_unresolved_rows": int(manual + unmatched),
        "unresolved_reduction_rows": int(initial_unresolved - manual - unmatched),
        "ranked_second_pass_candidate_rows": int(len(ranked_candidates)),
        "films_with_second_pass_candidates": int(
            final_resolution["phase0b_v03_candidate_count"].gt(0).sum()
        ),
        "frozen_v02_ids_changed": 0,
        "target_scores_used": False,
        "us_aka_is_identity_evidence_not_us_theatrical_evidence": True,
        "year_difference_2_never_auto_accepted": True,
        "article_stripped_only_never_auto_accepted": True,
        "status_counts": {str(k): int(v) for k, v in status.items()},
    }

# ---------------------------------------------------------------------------
# Phase 0B v0.4 — crew-assisted disambiguation and residual recovery
# ---------------------------------------------------------------------------


def normalize_person_name(value: object) -> str:
    """Normalize a person name for exact cross-source identity evidence."""
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\b(?:jr|sr|ii|iii|iv)\b", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def split_rt_people(value: object) -> list[str]:
    """Split Rotten Tomatoes crew strings into normalized person-name tokens.

    This parser is deliberately conservative.  It supports the separators observed
    in the RT source (comma, semicolon, slash, pipe, ampersand, and 'and').  Empty
    or one-character fragments are discarded.  The resulting names are identity
    evidence only and never become thesis predictors.
    """
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    parts = re.split(r"\s*(?:;|\||/|&|\band\b|,)\s*", text, flags=re.IGNORECASE)
    out: list[str] = []
    for part in parts:
        normalized = normalize_person_name(part)
        if len(normalized) >= 2 and normalized not in out:
            out.append(normalized)
    return out


def build_phase0b_v04_unresolved_seed(
    v03_resolution: pd.DataFrame,
    phase0_identity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return only v0.3 unresolved rows and attach RT writer identity evidence.

    The canonical Phase 0 table may be supplied solely to restore `writer_raw`,
    which was not carried through the earliest Phase 0B seed.  Outcome/target
    columns are explicitly rejected from the identity frame.
    """
    assert_target_blind_record_linkage(v03_resolution)
    required = {
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "director_raw",
        "phase0_manual_review_required",
        "accepted_imdb_id",
        "phase0b_v03_resolution_status",
    }
    missing = required - set(v03_resolution.columns)
    if missing:
        raise ValueError(f"v0.4 requires v0.3 resolution columns: {sorted(missing)}")
    if v03_resolution["film_id"].isna().any() or not v03_resolution["film_id"].is_unique:
        raise ValueError("v0.3 resolution must contain unique, non-null film_id values")

    unresolved = v03_resolution.loc[v03_resolution["accepted_imdb_id"].isna()].copy()
    unresolved["phase0b_match_title_normalized"] = unresolved["title"].map(normalize_match_title)
    unresolved["phase0b_match_title_article_stripped"] = unresolved[
        "phase0b_match_title_normalized"
    ].map(strip_leading_article)

    if phase0_identity is not None:
        forbidden = [
            c for c in phase0_identity.columns
            if c in PROHIBITED_RECORD_LINKAGE_COLUMNS
            or str(c).startswith(PROHIBITED_RECORD_LINKAGE_PREFIXES)
        ]
        if forbidden:
            raise ValueError(
                "Phase 0B v0.4 identity enrichment must not receive target/outcome columns; "
                f"remove: {sorted(map(str, forbidden))}"
            )
        identity_cols = [c for c in ["film_id", "writer_raw"] if c in phase0_identity.columns]
        if "film_id" not in identity_cols:
            raise ValueError("phase0_identity must contain film_id")
        identity = phase0_identity[identity_cols].copy()
        if not identity["film_id"].is_unique:
            raise ValueError("phase0_identity must contain unique film_id values")
        unresolved = unresolved.merge(identity, on="film_id", how="left", validate="one_to_one")
    elif "writer_raw" not in unresolved.columns:
        unresolved["writer_raw"] = pd.NA

    keep = [
        "film_id",
        "title",
        "release_year",
        "runtime_minutes",
        "director_raw",
        "writer_raw",
        "phase0_manual_review_required",
        "phase0b_match_title_normalized",
        "phase0b_match_title_article_stripped",
        "phase0b_v03_resolution_status",
        "phase0b_v03_manual_review_required",
        "phase0b_v03_candidate_count",
        "phase0b_v03_proposed_imdb_id",
    ]
    for col in keep:
        if col not in unresolved.columns:
            unresolved[col] = pd.NA
    return unresolved[keep].copy()


def build_rt_person_lookup(unresolved_seed: pd.DataFrame) -> pd.DataFrame:
    """Explode RT director/writer strings into exact normalized identity keys."""
    assert_target_blind_record_linkage(unresolved_seed)
    rows: list[dict] = []
    for row in unresolved_seed[["film_id", "director_raw", "writer_raw"]].itertuples(index=False):
        for role, raw in (("director", row.director_raw), ("writer", row.writer_raw)):
            for normalized in split_rt_people(raw):
                rows.append(
                    {
                        "film_id": row.film_id,
                        "phase0b_v04_rt_person_role": role,
                        "phase0b_v04_rt_person_normalized": normalized,
                    }
                )
    if not rows:
        return pd.DataFrame(
            columns=[
                "film_id",
                "phase0b_v04_rt_person_role",
                "phase0b_v04_rt_person_normalized",
            ]
        )
    return (
        pd.DataFrame(rows)
        .drop_duplicates()
        .sort_values(
            ["film_id", "phase0b_v04_rt_person_role", "phase0b_v04_rt_person_normalized"],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


def imdb_name_matches_for_chunk(rt_people: pd.DataFrame, names_chunk: pd.DataFrame) -> pd.DataFrame:
    """Map exact normalized RT crew names to IMDb `nconst` identifiers."""
    assert_target_blind_record_linkage(rt_people)
    required = {"nconst", "primaryName"}
    missing = required - set(names_chunk.columns)
    if missing:
        raise ValueError(f"IMDb name.basics chunk is missing columns: {sorted(missing)}")
    if rt_people.empty:
        return pd.DataFrame()
    names = names_chunk[["nconst", "primaryName"]].copy()
    names["phase0b_v04_rt_person_normalized"] = names["primaryName"].map(normalize_person_name)
    wanted = set(rt_people["phase0b_v04_rt_person_normalized"].dropna().astype(str))
    names = names.loc[names["phase0b_v04_rt_person_normalized"].isin(wanted)]
    if names.empty:
        return pd.DataFrame()
    joined = rt_people.merge(
        names,
        on="phase0b_v04_rt_person_normalized",
        how="inner",
        validate="many_to_many",
    ).rename(
        columns={
            "nconst": "imdb_person_id",
            "primaryName": "imdb_person_name",
        }
    )
    ambiguity = (
        joined.groupby(
            ["film_id", "phase0b_v04_rt_person_role", "phase0b_v04_rt_person_normalized"],
            dropna=False,
        )["imdb_person_id"]
        .nunique()
        .rename("phase0b_v04_name_candidate_count")
        .reset_index()
    )
    joined = joined.merge(
        ambiguity,
        on=["film_id", "phase0b_v04_rt_person_role", "phase0b_v04_rt_person_normalized"],
        how="left",
        validate="many_to_one",
    )
    joined["phase0b_v04_name_mapping_unambiguous"] = joined[
        "phase0b_v04_name_candidate_count"
    ].eq(1)
    return joined.drop_duplicates().reset_index(drop=True)


def _split_imdb_ids(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text == "\\N":
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def imdb_crew_rows_for_chunk(
    candidate_imdb_ids: set[str],
    crew_chunk: pd.DataFrame,
) -> pd.DataFrame:
    """Extract `title.crew` rows for already-known candidate IMDb IDs."""
    required = {"tconst", "directors", "writers"}
    missing = required - set(crew_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.crew chunk is missing columns: {sorted(missing)}")
    if not candidate_imdb_ids:
        return pd.DataFrame(columns=["imdb_id", "imdb_directors", "imdb_writers"])
    rows = crew_chunk.loc[crew_chunk["tconst"].astype(str).isin(candidate_imdb_ids), list(required)].copy()
    if rows.empty:
        return pd.DataFrame(columns=["imdb_id", "imdb_directors", "imdb_writers"])
    return rows.rename(
        columns={"tconst": "imdb_id", "directors": "imdb_directors", "writers": "imdb_writers"}
    ).drop_duplicates("imdb_id")


def residual_director_title_links_for_chunk(
    residual_seed: pd.DataFrame,
    rt_name_matches: pd.DataFrame,
    crew_chunk: pd.DataFrame,
) -> pd.DataFrame:
    """Recover title IDs for previously unmatched films through exact director identity.

    This is candidate retrieval only.  An exact director-name mapping never by
    itself auto-accepts a film identity.
    """
    assert_target_blind_record_linkage(residual_seed, rt_name_matches)
    required = {"tconst", "directors", "writers"}
    missing = required - set(crew_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.crew chunk is missing columns: {sorted(missing)}")
    if residual_seed.empty or rt_name_matches.empty:
        return pd.DataFrame()

    residual_ids = set(residual_seed["film_id"].astype(str))
    director_map = rt_name_matches.loc[
        rt_name_matches["film_id"].astype(str).isin(residual_ids)
        & rt_name_matches["phase0b_v04_rt_person_role"].eq("director"),
        [
            "film_id",
            "imdb_person_id",
            "phase0b_v04_name_mapping_unambiguous",
            "phase0b_v04_rt_person_normalized",
        ],
    ].drop_duplicates()
    if director_map.empty:
        return pd.DataFrame()
    person_ids = sorted(set(director_map["imdb_person_id"].dropna().astype(str)))
    if not person_ids:
        return pd.DataFrame()

    escaped = [re.escape(x) for x in person_ids]
    pattern = r"(?:^|,)(?:" + "|".join(escaped) + r")(?:,|$)"
    mask = crew_chunk["directors"].astype("string").fillna("").str.contains(pattern, regex=True)
    titles = crew_chunk.loc[mask, ["tconst", "directors", "writers"]].copy()
    if titles.empty:
        return pd.DataFrame()

    exploded_rows: list[dict] = []
    for row in titles.itertuples(index=False):
        for nconst in _split_imdb_ids(row.directors):
            exploded_rows.append(
                {
                    "imdb_id": str(row.tconst),
                    "imdb_person_id": nconst,
                    "imdb_directors": row.directors,
                    "imdb_writers": row.writers,
                }
            )
    if not exploded_rows:
        return pd.DataFrame()
    exploded = pd.DataFrame(exploded_rows)
    joined = director_map.merge(exploded, on="imdb_person_id", how="inner", validate="many_to_many")
    joined["phase0b_v04_candidate_origin"] = "residual_exact_director_recovery"
    return joined.drop_duplicates(["film_id", "imdb_id"]).reset_index(drop=True)


def imdb_basics_for_v04_candidates(
    candidate_links: pd.DataFrame,
    basics_chunk: pd.DataFrame,
    *,
    residual_year_tolerance: int = 3,
) -> pd.DataFrame:
    """Attach movie/year/runtime/title metadata to v0.4 candidate links."""
    assert_target_blind_record_linkage(candidate_links)
    required = {"tconst", "titleType", "primaryTitle", "originalTitle", "startYear", "runtimeMinutes"}
    missing = required - set(basics_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.basics chunk is missing columns: {sorted(missing)}")
    if candidate_links.empty:
        return pd.DataFrame()
    wanted = set(candidate_links["imdb_id"].dropna().astype(str))
    basics = basics_chunk.loc[
        basics_chunk["tconst"].astype(str).isin(wanted)
        & basics_chunk["titleType"].eq("movie"),
        list(required),
    ].copy()
    if basics.empty:
        return pd.DataFrame()
    basics = basics.rename(
        columns={
            "tconst": "imdb_id",
            "primaryTitle": "imdb_primary_title",
            "originalTitle": "imdb_original_title",
            "startYear": "imdb_start_year",
            "runtimeMinutes": "imdb_runtime_minutes",
        }
    )
    basics["imdb_start_year"] = pd.to_numeric(basics["imdb_start_year"], errors="coerce")
    basics["imdb_runtime_minutes"] = pd.to_numeric(basics["imdb_runtime_minutes"], errors="coerce")
    joined = candidate_links.merge(basics, on="imdb_id", how="inner", validate="many_to_one")
    year_diff = (
        pd.to_numeric(joined["release_year"], errors="coerce")
        - pd.to_numeric(joined["imdb_start_year"], errors="coerce")
    ).abs()
    return joined.loc[year_diff.le(residual_year_tolerance)].copy()


def _sequence_similarity(left: object, right: object) -> float:
    a = normalize_match_title(left)
    b = normalize_match_title(right)
    if not a or not b:
        return 0.0
    return float(SequenceMatcher(None, a, b, autojunk=False).ratio())


def _token_jaccard(left: object, right: object) -> float:
    a = set(normalize_match_title(left).split())
    b = set(normalize_match_title(right).split())
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def annotate_phase0b_v04_crew_evidence(
    candidates: pd.DataFrame,
    rt_name_matches: pd.DataFrame,
    *,
    severe_runtime_conflict_minutes: int = 20,
) -> pd.DataFrame:
    """Add exact crew intersection evidence and target-blind v0.4 identity scores."""
    assert_target_blind_record_linkage(candidates, rt_name_matches)
    out = candidates.copy()
    if out.empty:
        return out

    name_map = rt_name_matches[[
        "film_id",
        "phase0b_v04_rt_person_role",
        "imdb_person_id",
        "phase0b_v04_name_mapping_unambiguous",
    ]].drop_duplicates()
    by_film_role: dict[tuple[str, str], set[str]] = {}
    unambig_by_film_role: dict[tuple[str, str], set[str]] = {}
    for row in name_map.itertuples(index=False):
        key = (str(row.film_id), str(row.phase0b_v04_rt_person_role))
        by_film_role.setdefault(key, set()).add(str(row.imdb_person_id))
        if bool(row.phase0b_v04_name_mapping_unambiguous):
            unambig_by_film_role.setdefault(key, set()).add(str(row.imdb_person_id))

    director_match: list[bool] = []
    writer_match: list[bool] = []
    director_unambig: list[bool] = []
    writer_unambig: list[bool] = []
    matched_directors: list[str] = []
    matched_writers: list[str] = []
    for row in out.itertuples(index=False):
        film = str(row.film_id)
        imdb_directors = set(_split_imdb_ids(getattr(row, "imdb_directors", None)))
        imdb_writers = set(_split_imdb_ids(getattr(row, "imdb_writers", None)))
        rt_d = by_film_role.get((film, "director"), set())
        rt_w = by_film_role.get((film, "writer"), set())
        d_inter = sorted(imdb_directors & rt_d)
        w_inter = sorted(imdb_writers & rt_w)
        d_unambig = sorted(imdb_directors & unambig_by_film_role.get((film, "director"), set()))
        w_unambig = sorted(imdb_writers & unambig_by_film_role.get((film, "writer"), set()))
        director_match.append(bool(d_inter))
        writer_match.append(bool(w_inter))
        director_unambig.append(bool(d_unambig))
        writer_unambig.append(bool(w_unambig))
        matched_directors.append("|".join(d_inter))
        matched_writers.append("|".join(w_inter))

    out["phase0b_v04_director_match"] = director_match
    out["phase0b_v04_writer_match"] = writer_match
    out["phase0b_v04_unambiguous_director_match"] = director_unambig
    out["phase0b_v04_unambiguous_writer_match"] = writer_unambig
    out["phase0b_v04_matched_director_nconsts"] = matched_directors
    out["phase0b_v04_matched_writer_nconsts"] = matched_writers

    out["phase0b_v04_year_diff"] = (
        pd.to_numeric(out["release_year"], errors="coerce")
        - pd.to_numeric(out["imdb_start_year"], errors="coerce")
    ).abs()
    out["phase0b_v04_runtime_diff"] = (
        pd.to_numeric(out["runtime_minutes"], errors="coerce")
        - pd.to_numeric(out["imdb_runtime_minutes"], errors="coerce")
    ).abs()
    out["phase0b_v04_runtime_evidence_missing"] = (
        pd.to_numeric(out["runtime_minutes"], errors="coerce").isna()
        | pd.to_numeric(out["imdb_runtime_minutes"], errors="coerce").isna()
    )
    out["phase0b_v04_severe_runtime_conflict"] = out["phase0b_v04_runtime_diff"].gt(
        severe_runtime_conflict_minutes
    ).fillna(False)

    seq_primary = [
        _sequence_similarity(a, b)
        for a, b in zip(out["title"], out["imdb_primary_title"], strict=False)
    ]
    seq_original = [
        _sequence_similarity(a, b)
        for a, b in zip(out["title"], out["imdb_original_title"], strict=False)
    ]
    jac_primary = [
        _token_jaccard(a, b)
        for a, b in zip(out["title"], out["imdb_primary_title"], strict=False)
    ]
    jac_original = [
        _token_jaccard(a, b)
        for a, b in zip(out["title"], out["imdb_original_title"], strict=False)
    ]
    out["phase0b_v04_title_sequence_similarity"] = [max(a, b) for a, b in zip(seq_primary, seq_original, strict=False)]
    out["phase0b_v04_title_token_jaccard"] = [max(a, b) for a, b in zip(jac_primary, jac_original, strict=False)]
    out["phase0b_v04_title_similarity"] = out[[
        "phase0b_v04_title_sequence_similarity",
        "phase0b_v04_title_token_jaccard",
    ]].max(axis=1)

    if "phase0b_v03_identity_score" in out.columns:
        base = pd.to_numeric(out["phase0b_v03_identity_score"], errors="coerce").fillna(0.0)
    else:
        base = pd.Series(0.0, index=out.index)
    score = base.astype(float)
    score += out["phase0b_v04_director_match"].astype(float) * 45
    score += out["phase0b_v04_unambiguous_director_match"].astype(float) * 10
    score += out["phase0b_v04_writer_match"].astype(float) * 20
    score += out["phase0b_v04_unambiguous_writer_match"].astype(float) * 5
    score += out["phase0b_v04_title_similarity"].ge(0.95).astype(float) * 30
    score += out["phase0b_v04_title_similarity"].between(0.90, 0.95, inclusive="left").astype(float) * 20
    score += out["phase0b_v04_title_similarity"].between(0.80, 0.90, inclusive="left").astype(float) * 10
    score += out["phase0b_v04_year_diff"].eq(0).astype(float) * 20
    score += out["phase0b_v04_year_diff"].eq(1).astype(float) * 10
    score += out["phase0b_v04_year_diff"].eq(2).astype(float) * 3
    score += out["phase0b_v04_runtime_diff"].le(5).fillna(False).astype(float) * 15
    score += out["phase0b_v04_runtime_diff"].between(6, 10, inclusive="both").fillna(False).astype(float) * 8
    score -= out["phase0b_v04_severe_runtime_conflict"].astype(float) * 20
    out["phase0b_v04_identity_score"] = score
    return out


def rank_phase0b_v04_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Deterministically rank v0.4 candidates after crew evidence is attached."""
    assert_target_blind_record_linkage(candidates)
    if candidates.empty:
        return candidates.copy()
    out = candidates.copy()
    out["phase0b_v04_candidate_count"] = out.groupby("film_id")["imdb_id"].transform("nunique")
    out = out.sort_values(
        [
            "film_id",
            "phase0b_v04_identity_score",
            "phase0b_v04_unambiguous_director_match",
            "phase0b_v04_director_match",
            "phase0b_v04_writer_match",
            "phase0b_v04_title_similarity",
            "phase0b_v04_year_diff",
            "phase0b_v04_runtime_diff",
            "imdb_id",
        ],
        ascending=[True, False, False, False, False, False, True, True, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    out["phase0b_v04_candidate_rank"] = out.groupby("film_id").cumcount() + 1
    return out


def _v04_manual_reason(row: pd.Series, *, margin_threshold: float) -> str:
    reasons: list[str] = []
    if bool(row.get("phase0_manual_review_required", False)):
        reasons.append("phase0_identity_conflict_flag")
    if not bool(row.get("phase0b_v04_director_match", False)):
        reasons.append("no_exact_director_support")
    elif not bool(row.get("phase0b_v04_unambiguous_director_match", False)):
        reasons.append("director_name_mapping_ambiguous")
    if float(row.get("phase0b_v04_title_similarity", 0) or 0) < 0.90:
        reasons.append("title_similarity_below_auto_threshold")
    year_diff = pd.to_numeric(pd.Series([row.get("phase0b_v04_year_diff")]), errors="coerce").iloc[0]
    if pd.notna(year_diff) and year_diff > 1:
        reasons.append("release_year_difference_gt1")
    if bool(row.get("phase0b_v04_severe_runtime_conflict", False)):
        reasons.append("severe_runtime_conflict")
    count = int(pd.to_numeric(pd.Series([row.get("phase0b_v04_candidate_count")]), errors="coerce").fillna(0).iloc[0])
    margin = pd.to_numeric(pd.Series([row.get("phase0b_v04_top_score_margin")]), errors="coerce").iloc[0]
    if count > 1 and (pd.isna(margin) or margin < margin_threshold):
        reasons.append("insufficient_candidate_separation")
    return "|".join(reasons) if reasons else "identity_evidence_below_auto_acceptance_rule"


def resolve_phase0b_v04_crew_residual(
    v03_resolution: pd.DataFrame,
    annotated_candidates: pd.DataFrame,
    *,
    existing_singleton_min_score: float = 125,
    existing_multi_min_score: float = 145,
    residual_singleton_min_score: float = 100,
    residual_multi_min_score: float = 125,
    multi_min_margin: float = 20,
    title_similarity_min: float = 0.90,
    residual_missing_runtime_title_similarity_min: float = 0.95,
    max_auto_year_diff: int = 1,
    max_auto_runtime_diff: float = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve v0.4 while freezing every IMDb ID accepted through v0.3."""
    assert_target_blind_record_linkage(v03_resolution, annotated_candidates)
    if v03_resolution["film_id"].isna().any() or not v03_resolution["film_id"].is_unique:
        raise ValueError("v0.3 resolution must contain unique, non-null film_id values")
    frozen_before = v03_resolution.set_index("film_id")["accepted_imdb_id"].copy()
    unresolved_ids = set(v03_resolution.loc[v03_resolution["accepted_imdb_id"].isna(), "film_id"].astype(str))
    candidates = annotated_candidates.loc[
        annotated_candidates["film_id"].astype(str).isin(unresolved_ids)
    ].copy()
    ranked = rank_phase0b_v04_candidates(candidates)

    top_columns = [
        "film_id", "imdb_id", "imdb_primary_title", "imdb_original_title",
        "imdb_start_year", "imdb_runtime_minutes", "phase0b_v04_candidate_origin",
        "phase0b_v04_candidate_count", "phase0b_v04_director_match",
        "phase0b_v04_writer_match", "phase0b_v04_unambiguous_director_match",
        "phase0b_v04_unambiguous_writer_match", "phase0b_v04_title_similarity",
        "phase0b_v04_year_diff", "phase0b_v04_runtime_diff",
        "phase0b_v04_runtime_evidence_missing", "phase0b_v04_severe_runtime_conflict",
        "phase0b_v04_identity_score", "phase0b_v04_matched_director_nconsts",
        "phase0b_v04_matched_writer_nconsts",
    ]
    for col in top_columns:
        if col not in ranked.columns:
            ranked[col] = pd.NA
    if ranked.empty:
        top = pd.DataFrame(columns=top_columns)
        second = pd.DataFrame(columns=["film_id", "phase0b_v04_second_candidate_score"])
    else:
        top = ranked.loc[ranked["phase0b_v04_candidate_rank"].eq(1), top_columns].copy()
        second = ranked.loc[
            ranked["phase0b_v04_candidate_rank"].eq(2),
            ["film_id", "phase0b_v04_identity_score"],
        ].rename(columns={"phase0b_v04_identity_score": "phase0b_v04_second_candidate_score"})

    top = top.rename(columns={
        "imdb_id": "phase0b_v04_proposed_imdb_id",
        "imdb_primary_title": "phase0b_v04_proposed_imdb_primary_title",
        "imdb_original_title": "phase0b_v04_proposed_imdb_original_title",
        "imdb_start_year": "phase0b_v04_proposed_imdb_start_year",
        "imdb_runtime_minutes": "phase0b_v04_proposed_imdb_runtime_minutes",
        "phase0b_v04_identity_score": "phase0b_v04_top_candidate_score",
    })
    final = v03_resolution.copy()
    final = final.merge(top, on="film_id", how="left", validate="one_to_one")
    final = final.merge(second, on="film_id", how="left", validate="one_to_one")
    final["phase0b_v04_candidate_count"] = pd.to_numeric(
        final["phase0b_v04_candidate_count"], errors="coerce"
    ).fillna(0).astype(int)
    final["phase0b_v04_top_score_margin"] = (
        pd.to_numeric(final["phase0b_v04_top_candidate_score"], errors="coerce")
        - pd.to_numeric(final["phase0b_v04_second_candidate_score"], errors="coerce")
    )

    frozen = final["accepted_imdb_id"].notna()
    unresolved = ~frozen
    count = final["phase0b_v04_candidate_count"]
    has_candidate = unresolved & count.gt(0)
    singleton = unresolved & count.eq(1)
    multi = unresolved & count.gt(1)
    score = pd.to_numeric(final["phase0b_v04_top_candidate_score"], errors="coerce")
    margin = pd.to_numeric(final["phase0b_v04_top_score_margin"], errors="coerce")
    title_sim = pd.to_numeric(final["phase0b_v04_title_similarity"], errors="coerce")
    year_diff = pd.to_numeric(final["phase0b_v04_year_diff"], errors="coerce")
    runtime_diff = pd.to_numeric(final["phase0b_v04_runtime_diff"], errors="coerce")
    runtime_missing = final["phase0b_v04_runtime_evidence_missing"].astype("boolean").fillna(True).astype(bool)
    director = final["phase0b_v04_director_match"].astype("boolean").fillna(False).astype(bool)
    director_unambig = final["phase0b_v04_unambiguous_director_match"].astype("boolean").fillna(False).astype(bool)
    writer = final["phase0b_v04_writer_match"].astype("boolean").fillna(False).astype(bool)
    severe = final["phase0b_v04_severe_runtime_conflict"].astype("boolean").fillna(False).astype(bool)
    origin = final["phase0b_v04_candidate_origin"].astype("string").fillna("")
    preexisting_manual = final["phase0_manual_review_required"].astype("boolean").fillna(False).astype(bool)

    identity_core = director & director_unambig & year_diff.le(max_auto_year_diff) & ~severe
    runtime_ok = runtime_diff.le(max_auto_runtime_diff) | (
        runtime_missing & writer & title_sim.ge(residual_missing_runtime_title_similarity_min)
    )
    title_ok = title_sim.ge(title_similarity_min)
    existing = ~origin.eq("residual_exact_director_recovery")
    residual = origin.eq("residual_exact_director_recovery")

    existing_auto = identity_core & runtime_ok & title_ok & (
        (singleton & score.ge(existing_singleton_min_score))
        | (multi & score.ge(existing_multi_min_score) & margin.ge(multi_min_margin))
    ) & existing
    residual_auto = identity_core & runtime_ok & title_ok & (
        (singleton & score.ge(residual_singleton_min_score))
        | (multi & score.ge(residual_multi_min_score) & margin.ge(multi_min_margin))
    ) & residual
    new_auto = (existing_auto | residual_auto) & ~preexisting_manual

    final["phase0b_v04_resolution_status"] = "unmatched_after_residual_recovery"
    final["phase0b_v04_confidence_tier"] = "unresolved"
    final["phase0b_v04_resolution_action"] = "manual_or_future_identity_research"
    final["phase0b_v04_manual_review_required"] = False
    final["phase0b_v04_manual_review_reason"] = pd.NA
    final["phase0b_v04_newly_accepted"] = False
    final["phase0b_v04_acceptance_version"] = pd.NA

    final.loc[frozen, "phase0b_v04_resolution_status"] = "frozen_v03_accepted_match"
    final.loc[frozen, "phase0b_v04_confidence_tier"] = "high"
    final.loc[frozen, "phase0b_v04_resolution_action"] = "retain_v03_accepted_imdb_id"
    final.loc[frozen, "phase0b_v04_acceptance_version"] = final.loc[
        frozen, "phase0b_v03_acceptance_version"
    ].fillna("pre_v0.4")

    final.loc[new_auto, "phase0b_v04_resolution_status"] = "high_confidence_crew_auto_match"
    final.loc[new_auto, "phase0b_v04_confidence_tier"] = "high"
    final.loc[new_auto, "phase0b_v04_resolution_action"] = "accept_imdb_id"
    final.loc[new_auto, "phase0b_v04_newly_accepted"] = True
    final.loc[new_auto, "phase0b_v04_acceptance_version"] = "v0.4"
    final.loc[new_auto, "accepted_imdb_id"] = final.loc[new_auto, "phase0b_v04_proposed_imdb_id"]

    manual = has_candidate & ~new_auto
    final.loc[manual, "phase0b_v04_resolution_status"] = "manual_review_after_crew"
    final.loc[manual, "phase0b_v04_confidence_tier"] = "medium"
    final.loc[manual, "phase0b_v04_resolution_action"] = "manual_review"
    final.loc[manual, "phase0b_v04_manual_review_required"] = True
    if manual.any():
        final.loc[manual, "phase0b_v04_manual_review_reason"] = final.loc[manual].apply(
            _v04_manual_reason,
            axis=1,
            margin_threshold=multi_min_margin,
        )

    frozen_after = final.set_index("film_id")["accepted_imdb_id"]
    original = frozen_before.dropna().astype(str)
    observed = frozen_after.reindex(original.index).astype(str)
    if not original.equals(observed):
        changed = original.index[original.ne(observed)].tolist()[:10]
        raise AssertionError(f"v0.4 attempted to mutate frozen v0.3 accepted IMDb IDs: {changed}")
    if final.loc[~(frozen | new_auto), "accepted_imdb_id"].notna().any():
        raise AssertionError("Only frozen v0.3 or new v0.4 auto-matches may have accepted_imdb_id")
    if final.loc[new_auto, "accepted_imdb_id"].isna().any():
        raise AssertionError("Every v0.4 auto-match must receive accepted_imdb_id")
    if len(final) != len(v03_resolution) or not final["film_id"].is_unique:
        raise AssertionError("v0.4 resolution must preserve exactly one row per Phase 0B film")
    return final, ranked


def phase0b_v04_resolution_summary(final_resolution: pd.DataFrame, ranked_candidates: pd.DataFrame) -> dict:
    """Audit summary for crew-assisted v0.4 identity resolution."""
    assert_target_blind_record_linkage(final_resolution, ranked_candidates)
    frozen = int(final_resolution["phase0b_v04_resolution_status"].eq("frozen_v03_accepted_match").sum())
    new = int(final_resolution["phase0b_v04_newly_accepted"].sum())
    manual = int(final_resolution["phase0b_v04_manual_review_required"].sum())
    unmatched = int(final_resolution["phase0b_v04_resolution_status"].eq("unmatched_after_residual_recovery").sum())
    status = final_resolution["phase0b_v04_resolution_status"].value_counts(dropna=False)
    return {
        "phase": "0B_crew_assisted_disambiguation_residual_recovery_v0.4",
        "seed_rows": int(len(final_resolution)),
        "frozen_v03_accepted_matches": frozen,
        "v04_new_high_confidence_auto_matches": new,
        "total_accepted_imdb_ids_after_v04": int(final_resolution["accepted_imdb_id"].notna().sum()),
        "manual_review_rows_after_v04": manual,
        "unmatched_rows_after_v04": unmatched,
        "remaining_unresolved_rows": int(manual + unmatched),
        "ranked_v04_candidate_rows": int(len(ranked_candidates)),
        "films_with_v04_candidates": int(final_resolution["phase0b_v04_candidate_count"].gt(0).sum()),
        "frozen_v03_ids_changed": 0,
        "target_scores_used": False,
        "crew_evidence_role": "identity_disambiguation_only_not_model_predictor",
        "residual_director_recovery_role": "candidate_retrieval_only_not_auto_identity_by_itself",
        "status_counts": {str(k): int(v) for k, v in status.items()},
    }

# ---------------------------------------------------------------------------
# Phase 0B v0.5 — cast-assisted disambiguation & manual-review triage
# ---------------------------------------------------------------------------


def imdb_principal_cast_rows_for_chunk(
    candidate_imdb_ids: set[str],
    principals_chunk: pd.DataFrame,
    *,
    max_ordering: int = 10,
    categories: tuple[str, ...] = ("actor", "actress", "self"),
) -> pd.DataFrame:
    """Extract principal cast-like IMDb credits for candidate titles.

    The pinned Rotten Tomatoes movie source has no cast field, so these rows are
    reviewer context only. They must never be treated as automatic cross-source
    match evidence in Phase 0B v0.5.
    """
    required = {"tconst", "ordering", "nconst", "category"}
    missing = required - set(principals_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.principals chunk is missing columns: {sorted(missing)}")
    if not candidate_imdb_ids:
        return pd.DataFrame(columns=["imdb_id", "ordering", "imdb_person_id", "category"])
    rows = principals_chunk.loc[
        principals_chunk["tconst"].astype(str).isin(candidate_imdb_ids)
        & principals_chunk["category"].astype("string").isin(list(categories)),
        ["tconst", "ordering", "nconst", "category"],
    ].copy()
    if rows.empty:
        return pd.DataFrame(columns=["imdb_id", "ordering", "imdb_person_id", "category"])
    rows["ordering"] = pd.to_numeric(rows["ordering"], errors="coerce")
    rows = rows.loc[rows["ordering"].le(max_ordering)].copy()
    return rows.rename(columns={"tconst": "imdb_id", "nconst": "imdb_person_id"}).drop_duplicates()


def imdb_person_names_for_ids_chunk(
    person_ids: set[str],
    names_chunk: pd.DataFrame,
) -> pd.DataFrame:
    """Return IMDb person names for a requested set of nconst identifiers."""
    required = {"nconst", "primaryName"}
    missing = required - set(names_chunk.columns)
    if missing:
        raise ValueError(f"IMDb name.basics chunk is missing columns: {sorted(missing)}")
    if not person_ids:
        return pd.DataFrame(columns=["imdb_person_id", "imdb_person_name"])
    rows = names_chunk.loc[
        names_chunk["nconst"].astype(str).isin(person_ids), ["nconst", "primaryName"]
    ].copy()
    return rows.rename(
        columns={"nconst": "imdb_person_id", "primaryName": "imdb_person_name"}
    ).drop_duplicates("imdb_person_id")


def aggregate_imdb_principal_cast(
    principal_rows: pd.DataFrame,
    person_names: pd.DataFrame,
    *,
    top_n: int = 6,
) -> pd.DataFrame:
    """Aggregate top principal cast names into deterministic reviewer-context fields."""
    if principal_rows.empty:
        return pd.DataFrame(
            columns=[
                "imdb_id",
                "phase0b_v05_cast_names",
                "phase0b_v05_cast_nconsts",
                "phase0b_v05_cast_categories",
                "phase0b_v05_cast_count",
            ]
        )
    required = {"imdb_id", "ordering", "imdb_person_id", "category"}
    missing = required - set(principal_rows.columns)
    if missing:
        raise ValueError(f"Principal rows are missing columns: {sorted(missing)}")
    merged = principal_rows.merge(
        person_names,
        on="imdb_person_id",
        how="left",
        validate="many_to_one",
    )
    merged = merged.sort_values(
        ["imdb_id", "ordering", "imdb_person_id"], kind="mergesort", na_position="last"
    )
    merged = merged.groupby("imdb_id", group_keys=False, sort=False).head(top_n).copy()

    def _join_unique(values: pd.Series) -> str:
        seen: list[str] = []
        for value in values:
            if pd.isna(value):
                continue
            text = str(value).strip()
            if text and text not in seen:
                seen.append(text)
        return "|".join(seen)

    out = (
        merged.groupby("imdb_id", sort=True, dropna=False)
        .agg(
            phase0b_v05_cast_names=("imdb_person_name", _join_unique),
            phase0b_v05_cast_nconsts=("imdb_person_id", _join_unique),
            phase0b_v05_cast_categories=("category", _join_unique),
            phase0b_v05_cast_count=("imdb_person_id", "nunique"),
        )
        .reset_index()
    )
    return out


def residual_writer_title_links_for_chunk(
    residual_seed: pd.DataFrame,
    rt_name_matches: pd.DataFrame,
    crew_chunk: pd.DataFrame,
) -> pd.DataFrame:
    """Recover candidate title IDs through exact RT-writer -> IMDb nconst links.

    This is candidate retrieval only. Writer evidence is not cast evidence, and it
    is never sufficient by itself for automatic identity acceptance.
    """
    assert_target_blind_record_linkage(residual_seed, rt_name_matches)
    required = {"tconst", "directors", "writers"}
    missing = required - set(crew_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.crew chunk is missing columns: {sorted(missing)}")
    if residual_seed.empty or rt_name_matches.empty:
        return pd.DataFrame()

    residual_ids = set(residual_seed["film_id"].astype(str))
    writer_map = rt_name_matches.loc[
        rt_name_matches["film_id"].astype(str).isin(residual_ids)
        & rt_name_matches["phase0b_v04_rt_person_role"].eq("writer"),
        [
            "film_id",
            "imdb_person_id",
            "phase0b_v04_name_mapping_unambiguous",
            "phase0b_v04_rt_person_normalized",
        ],
    ].drop_duplicates()
    if writer_map.empty:
        return pd.DataFrame()
    person_ids = sorted(set(writer_map["imdb_person_id"].dropna().astype(str)))
    if not person_ids:
        return pd.DataFrame()

    # Vectorized token-boundary filter first; explode only the small matching subset.
    wanted = set(person_ids)
    escaped = [re.escape(x) for x in person_ids]
    pattern = r"(?:^|,)(?:" + "|".join(escaped) + r")(?:,|$)"
    mask = crew_chunk["writers"].astype("string").fillna("").str.contains(pattern, regex=True)
    matching = crew_chunk.loc[mask, ["tconst", "directors", "writers"]].copy()
    if matching.empty:
        return pd.DataFrame()
    candidate_rows: list[dict] = []
    for row in matching.itertuples(index=False):
        for person_id in sorted(set(_split_imdb_ids(row.writers)) & wanted):
            candidate_rows.append(
                {
                    "imdb_id": str(row.tconst),
                    "imdb_directors": row.directors,
                    "imdb_writers": row.writers,
                    "imdb_person_id": person_id,
                }
            )
    if not candidate_rows:
        return pd.DataFrame()
    titles = pd.DataFrame(candidate_rows)
    joined = writer_map.merge(titles, on="imdb_person_id", how="inner", validate="many_to_many")
    joined["phase0b_v05_candidate_origin"] = "residual_exact_writer_recovery"
    return joined.drop_duplicates(["film_id", "imdb_id", "imdb_person_id"]).reset_index(drop=True)


def imdb_basics_for_v05_candidates(
    candidate_links: pd.DataFrame,
    basics_chunk: pd.DataFrame,
    *,
    year_tolerance: int = 3,
) -> pd.DataFrame:
    """Attach movie-only IMDb basics metadata to v0.5 residual candidate links."""
    required = {
        "tconst", "titleType", "primaryTitle", "originalTitle",
        "startYear", "runtimeMinutes", "genres",
    }
    missing = required - set(basics_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.basics chunk is missing columns: {sorted(missing)}")
    if candidate_links.empty:
        return pd.DataFrame()
    ids = set(candidate_links["imdb_id"].dropna().astype(str))
    basics = basics_chunk.loc[
        basics_chunk["tconst"].astype(str).isin(ids)
        & basics_chunk["titleType"].astype("string").eq("movie")
    ].copy()
    if basics.empty:
        return pd.DataFrame()
    basics = basics.rename(
        columns={
            "tconst": "imdb_id",
            "primaryTitle": "imdb_primary_title",
            "originalTitle": "imdb_original_title",
            "startYear": "imdb_start_year",
            "runtimeMinutes": "imdb_runtime_minutes",
            "genres": "imdb_genres",
        }
    )
    joined = candidate_links.merge(
        basics[
            [
                "imdb_id", "imdb_primary_title", "imdb_original_title",
                "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
            ]
        ],
        on="imdb_id",
        how="inner",
        validate="many_to_one",
    )
    year_diff = (
        pd.to_numeric(joined["release_year"], errors="coerce")
        - pd.to_numeric(joined["imdb_start_year"], errors="coerce")
    ).abs()
    return joined.loc[year_diff.le(year_tolerance)].copy()


def _normalize_genres(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    text = normalize_match_title(value)
    replacements = {
        "science fiction": "sci fi",
        "mystery thriller": "thriller",
        "kids family": "family",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    tokens = [t.strip() for t in re.split(r"\s*,\s*|\s+and\s+|\s+", text) if t.strip()]
    # Keep only stable broad genre labels; reviewer triage signal, never a sole accept rule.
    vocab = {
        "action", "adventure", "animation", "biography", "comedy", "crime",
        "documentary", "drama", "family", "fantasy", "history", "horror",
        "music", "musical", "mystery", "romance", "sci", "fi", "sport",
        "thriller", "war", "western",
    }
    return {t for t in tokens if t in vocab}


def annotate_phase0b_v05_context(
    candidates: pd.DataFrame,
    cast_context: pd.DataFrame,
) -> pd.DataFrame:
    """Attach IMDb cast context and non-outcome triage evidence to v0.5 candidates."""
    assert_target_blind_record_linkage(candidates, cast_context)
    out = candidates.copy()
    if out.empty:
        return out
    if not cast_context.empty:
        out = out.merge(cast_context, on="imdb_id", how="left", validate="many_to_one")
    for col in [
        "phase0b_v05_cast_names",
        "phase0b_v05_cast_nconsts",
        "phase0b_v05_cast_categories",
    ]:
        if col not in out.columns:
            out[col] = pd.NA
    if "phase0b_v05_cast_count" not in out.columns:
        out["phase0b_v05_cast_count"] = 0
    out["phase0b_v05_cast_count"] = pd.to_numeric(
        out["phase0b_v05_cast_count"], errors="coerce"
    ).fillna(0).astype(int)

    if "genres_raw" not in out.columns:
        out["genres_raw"] = pd.NA
    if "imdb_genres" not in out.columns:
        out["imdb_genres"] = pd.NA
    rt_sets = out["genres_raw"].map(_normalize_genres)
    imdb_sets = out["imdb_genres"].map(_normalize_genres)
    overlaps = [len(a & b) for a, b in zip(rt_sets, imdb_sets, strict=False)]
    unions = [len(a | b) for a, b in zip(rt_sets, imdb_sets, strict=False)]
    out["phase0b_v05_genre_overlap_count"] = overlaps
    out["phase0b_v05_genre_jaccard"] = [
        (float(o / u) if u else float("nan")) for o, u in zip(overlaps, unions, strict=False)
    ]

    origin = out.get("phase0b_v05_candidate_origin", pd.Series("existing_v04_candidate", index=out.index))
    base_source = (
        out["phase0b_v04_identity_score"]
        if "phase0b_v04_identity_score" in out.columns
        else pd.Series(0.0, index=out.index)
    )
    base = pd.to_numeric(base_source, errors="coerce").fillna(0.0)
    writer_unambig = out.get(
        "phase0b_v04_unambiguous_writer_match", pd.Series(False, index=out.index)
    ).astype("boolean").fillna(False).astype(bool)
    score = base.astype(float)
    score += (
        origin.astype("string").eq("residual_exact_writer_recovery") & writer_unambig
    ).astype(float) * 20
    # Genre contributes only a small triage/ranking bonus and can never establish identity alone.
    score += pd.to_numeric(out["phase0b_v05_genre_jaccard"], errors="coerce").ge(0.5).fillna(False).astype(float) * 3
    out["phase0b_v05_identity_score"] = score
    out["phase0b_v05_cast_role"] = "manual_review_context_only_not_auto_match_evidence"
    return out


def rank_phase0b_v05_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """Deterministically rank v0.5 candidates; cast fields are tie-display only."""
    assert_target_blind_record_linkage(candidates)
    if candidates.empty:
        return candidates.copy()
    out = candidates.copy()
    out["phase0b_v05_candidate_count"] = out.groupby("film_id")["imdb_id"].transform("nunique")
    out = out.sort_values(
        [
            "film_id",
            "phase0b_v05_identity_score",
            "phase0b_v04_unambiguous_director_match",
            "phase0b_v04_unambiguous_writer_match",
            "phase0b_v04_title_similarity",
            "phase0b_v04_year_diff",
            "phase0b_v04_runtime_diff",
            "imdb_id",
        ],
        ascending=[True, False, False, False, False, True, True, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    out["phase0b_v05_candidate_rank"] = out.groupby("film_id").cumcount() + 1
    return out


def resolve_phase0b_v05_cast_triage(
    v04_resolution: pd.DataFrame,
    annotated_candidates: pd.DataFrame,
    *,
    writer_residual_singleton_min_score: float = 100,
    writer_residual_multi_min_score: float = 120,
    multi_min_margin: float = 25,
    title_similarity_min: float = 0.98,
    max_auto_year_diff: int = 0,
    max_auto_runtime_diff: float = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve only strict writer-recovered residuals; freeze all v0.4 accepted IDs.

    IMDb principal cast names are carried into the resolution table solely to make
    human review faster. They are deliberately excluded from the automatic rule.
    """
    assert_target_blind_record_linkage(v04_resolution, annotated_candidates)
    if v04_resolution["film_id"].isna().any() or not v04_resolution["film_id"].is_unique:
        raise ValueError("v0.4 resolution must contain unique, non-null film_id values")
    frozen_before = v04_resolution.set_index("film_id")["accepted_imdb_id"].copy()
    unresolved_ids = set(
        v04_resolution.loc[v04_resolution["accepted_imdb_id"].isna(), "film_id"].astype(str)
    )
    candidates = annotated_candidates.loc[
        annotated_candidates["film_id"].astype(str).isin(unresolved_ids)
    ].copy()
    ranked = rank_phase0b_v05_candidates(candidates)

    top_cols = [
        "film_id", "imdb_id", "imdb_primary_title", "imdb_original_title",
        "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
        "phase0b_v05_candidate_origin", "phase0b_v05_candidate_count",
        "phase0b_v04_director_match", "phase0b_v04_writer_match",
        "phase0b_v04_unambiguous_director_match", "phase0b_v04_unambiguous_writer_match",
        "phase0b_v04_title_similarity", "phase0b_v04_year_diff", "phase0b_v04_runtime_diff",
        "phase0b_v04_runtime_evidence_missing", "phase0b_v04_severe_runtime_conflict",
        "phase0b_v05_identity_score", "phase0b_v05_cast_names", "phase0b_v05_cast_nconsts",
        "phase0b_v05_cast_categories", "phase0b_v05_cast_count",
        "phase0b_v05_genre_overlap_count", "phase0b_v05_genre_jaccard",
    ]
    for col in top_cols:
        if col not in ranked.columns:
            ranked[col] = pd.NA
    if ranked.empty:
        top = pd.DataFrame(columns=top_cols)
        second = pd.DataFrame(columns=["film_id", "phase0b_v05_second_candidate_score"])
    else:
        top = ranked.loc[ranked["phase0b_v05_candidate_rank"].eq(1), top_cols].copy()
        second = ranked.loc[
            ranked["phase0b_v05_candidate_rank"].eq(2),
            ["film_id", "phase0b_v05_identity_score"],
        ].rename(columns={"phase0b_v05_identity_score": "phase0b_v05_second_candidate_score"})
    top = top.rename(
        columns={
            "imdb_id": "phase0b_v05_proposed_imdb_id",
            "imdb_primary_title": "phase0b_v05_proposed_imdb_primary_title",
            "imdb_original_title": "phase0b_v05_proposed_imdb_original_title",
            "imdb_start_year": "phase0b_v05_proposed_imdb_start_year",
            "imdb_runtime_minutes": "phase0b_v05_proposed_imdb_runtime_minutes",
            "imdb_genres": "phase0b_v05_proposed_imdb_genres",
            "phase0b_v05_identity_score": "phase0b_v05_top_candidate_score",
            "phase0b_v05_cast_names": "phase0b_v05_proposed_cast_names",
            "phase0b_v05_cast_nconsts": "phase0b_v05_proposed_cast_nconsts",
            "phase0b_v05_cast_categories": "phase0b_v05_proposed_cast_categories",
            "phase0b_v05_cast_count": "phase0b_v05_proposed_cast_count",
            "phase0b_v04_director_match": "phase0b_v05_top_director_match",
            "phase0b_v04_writer_match": "phase0b_v05_top_writer_match",
            "phase0b_v04_unambiguous_director_match": "phase0b_v05_top_unambiguous_director_match",
            "phase0b_v04_unambiguous_writer_match": "phase0b_v05_top_unambiguous_writer_match",
            "phase0b_v04_title_similarity": "phase0b_v05_top_title_similarity",
            "phase0b_v04_year_diff": "phase0b_v05_top_year_diff",
            "phase0b_v04_runtime_diff": "phase0b_v05_top_runtime_diff",
            "phase0b_v04_runtime_evidence_missing": "phase0b_v05_top_runtime_evidence_missing",
            "phase0b_v04_severe_runtime_conflict": "phase0b_v05_top_severe_runtime_conflict",
        }
    )
    final = v04_resolution.copy()
    final = final.merge(top, on="film_id", how="left", validate="one_to_one")
    final = final.merge(second, on="film_id", how="left", validate="one_to_one")
    final["phase0b_v05_candidate_count"] = pd.to_numeric(
        final["phase0b_v05_candidate_count"], errors="coerce"
    ).fillna(0).astype(int)
    final["phase0b_v05_top_score_margin"] = (
        pd.to_numeric(final["phase0b_v05_top_candidate_score"], errors="coerce")
        - pd.to_numeric(final["phase0b_v05_second_candidate_score"], errors="coerce")
    )

    frozen = final["accepted_imdb_id"].notna()
    unresolved = ~frozen
    count = final["phase0b_v05_candidate_count"]
    singleton = unresolved & count.eq(1)
    multi = unresolved & count.gt(1)
    score = pd.to_numeric(final["phase0b_v05_top_candidate_score"], errors="coerce")
    margin = pd.to_numeric(final["phase0b_v05_top_score_margin"], errors="coerce")
    title_sim = pd.to_numeric(final["phase0b_v05_top_title_similarity"], errors="coerce")
    year_diff = pd.to_numeric(final["phase0b_v05_top_year_diff"], errors="coerce")
    runtime_diff = pd.to_numeric(final["phase0b_v05_top_runtime_diff"], errors="coerce")
    severe = final["phase0b_v05_top_severe_runtime_conflict"].astype("boolean").fillna(False).astype(bool)
    writer_unambig = final["phase0b_v05_top_unambiguous_writer_match"].astype("boolean").fillna(False).astype(bool)
    origin = final["phase0b_v05_candidate_origin"].astype("string").fillna("")
    preexisting_manual = final["phase0_manual_review_required"].astype("boolean").fillna(False).astype(bool)

    writer_residual = origin.eq("residual_exact_writer_recovery")
    core = (
        writer_residual
        & writer_unambig
        & title_sim.ge(title_similarity_min)
        & year_diff.le(max_auto_year_diff)
        & runtime_diff.le(max_auto_runtime_diff)
        & ~severe
        & ~preexisting_manual
    )
    new_auto = core & (
        (singleton & score.ge(writer_residual_singleton_min_score))
        | (multi & score.ge(writer_residual_multi_min_score) & margin.ge(multi_min_margin))
    )

    final["phase0b_v05_resolution_status"] = "unmatched_after_v05"
    final["phase0b_v05_confidence_tier"] = "unresolved"
    final["phase0b_v05_resolution_action"] = "manual_or_future_identity_research"
    final["phase0b_v05_manual_review_required"] = False
    final["phase0b_v05_newly_accepted"] = False
    final["phase0b_v05_acceptance_version"] = pd.NA

    final.loc[frozen, "phase0b_v05_resolution_status"] = "frozen_v04_accepted_match"
    final.loc[frozen, "phase0b_v05_confidence_tier"] = "high"
    final.loc[frozen, "phase0b_v05_resolution_action"] = "retain_v04_accepted_imdb_id"
    final.loc[frozen, "phase0b_v05_acceptance_version"] = final.loc[
        frozen, "phase0b_v04_acceptance_version"
    ].fillna("pre_v0.5")

    final.loc[new_auto, "phase0b_v05_resolution_status"] = "high_confidence_writer_residual_auto_match"
    final.loc[new_auto, "phase0b_v05_confidence_tier"] = "high"
    final.loc[new_auto, "phase0b_v05_resolution_action"] = "accept_imdb_id"
    final.loc[new_auto, "phase0b_v05_newly_accepted"] = True
    final.loc[new_auto, "phase0b_v05_acceptance_version"] = "v0.5"
    final.loc[new_auto, "accepted_imdb_id"] = final.loc[new_auto, "phase0b_v05_proposed_imdb_id"]

    manual = unresolved & count.gt(0) & ~new_auto
    final.loc[manual, "phase0b_v05_resolution_status"] = "manual_review_cast_assisted"
    final.loc[manual, "phase0b_v05_confidence_tier"] = "medium"
    final.loc[manual, "phase0b_v05_resolution_action"] = "manual_review_with_cast_context"
    final.loc[manual, "phase0b_v05_manual_review_required"] = True

    frozen_after = final.set_index("film_id")["accepted_imdb_id"]
    original = frozen_before.dropna().astype(str)
    observed = frozen_after.reindex(original.index).astype(str)
    if not original.equals(observed):
        changed = original.index[original.ne(observed)].tolist()[:10]
        raise AssertionError(f"v0.5 attempted to mutate frozen v0.4 accepted IMDb IDs: {changed}")
    if final.loc[~(frozen | new_auto), "accepted_imdb_id"].notna().any():
        raise AssertionError("Only frozen v0.4 or strict new v0.5 writer-residual matches may have accepted_imdb_id")
    if len(final) != len(v04_resolution) or not final["film_id"].is_unique:
        raise AssertionError("v0.5 resolution must preserve exactly one row per Phase 0B film")
    return final, ranked


def build_phase0b_v05_manual_review_triage(final_resolution: pd.DataFrame) -> pd.DataFrame:
    """Create one-row-per-film prioritized human-review worksheet."""
    assert_target_blind_record_linkage(final_resolution)
    unresolved = final_resolution.loc[final_resolution["accepted_imdb_id"].isna()].copy()
    if unresolved.empty:
        return unresolved

    count = pd.to_numeric(unresolved["phase0b_v05_candidate_count"], errors="coerce").fillna(0).astype(int)
    def _numeric(name: str) -> pd.Series:
        source = unresolved[name] if name in unresolved.columns else pd.Series(pd.NA, index=unresolved.index)
        return pd.to_numeric(source, errors="coerce")
    title_sim = _numeric("phase0b_v05_top_title_similarity")
    year_diff = _numeric("phase0b_v05_top_year_diff")
    runtime_diff = _numeric("phase0b_v05_top_runtime_diff")
    margin = _numeric("phase0b_v05_top_score_margin")
    director = unresolved.get(
        "phase0b_v05_top_director_match", pd.Series(False, index=unresolved.index)
    ).astype("boolean").fillna(False).astype(bool)
    writer = unresolved.get(
        "phase0b_v05_top_writer_match", pd.Series(False, index=unresolved.index)
    ).astype("boolean").fillna(False).astype(bool)
    phase0_conflict = unresolved["phase0_manual_review_required"].astype("boolean").fillna(False).astype(bool)

    unresolved["phase0b_v05_review_priority_rank"] = 3
    unresolved["phase0b_v05_review_priority"] = "priority_3_weak_or_complex_evidence"
    unmatched = count.eq(0)
    unresolved.loc[unmatched, "phase0b_v05_review_priority_rank"] = 4
    unresolved.loc[unmatched, "phase0b_v05_review_priority"] = "priority_4_unmatched_research"

    near_auto = (
        count.eq(1)
        & title_sim.ge(0.95)
        & year_diff.le(1)
        & (runtime_diff.le(10) | runtime_diff.isna())
        & (director | writer)
    )
    unresolved.loc[near_auto, "phase0b_v05_review_priority_rank"] = 1
    unresolved.loc[near_auto, "phase0b_v05_review_priority"] = "priority_1_near_auto_singleton"

    ambiguous_strong = (
        count.gt(1)
        & title_sim.ge(0.90)
        & year_diff.le(1)
        & (director | writer)
        & (margin.isna() | margin.lt(25))
    )
    unresolved.loc[ambiguous_strong, "phase0b_v05_review_priority_rank"] = 2
    unresolved.loc[ambiguous_strong, "phase0b_v05_review_priority"] = "priority_2_ambiguous_strong_candidates"

    unresolved.loc[phase0_conflict, "phase0b_v05_review_priority_rank"] = 1
    unresolved.loc[phase0_conflict, "phase0b_v05_review_priority"] = "priority_1_phase0_identity_conflict"

    reasons: list[str] = []
    for row in unresolved.itertuples(index=False):
        parts: list[str] = []
        if bool(getattr(row, "phase0_manual_review_required", False)):
            parts.append("phase0_identity_conflict")
        c = int(getattr(row, "phase0b_v05_candidate_count", 0) or 0)
        if c == 0:
            parts.append("no_imdb_candidate")
        elif c == 1:
            parts.append("single_candidate")
        else:
            parts.append("multiple_candidates")
        if bool(getattr(row, "phase0b_v05_top_director_match", False)):
            parts.append("director_support")
        if bool(getattr(row, "phase0b_v05_top_writer_match", False)):
            parts.append("writer_support")
        cast_names = getattr(row, "phase0b_v05_proposed_cast_names", None)
        if cast_names is not None and not pd.isna(cast_names) and str(cast_names).strip():
            parts.append("cast_context_available")
        reasons.append("|".join(parts))
    unresolved["phase0b_v05_review_reason"] = reasons
    unresolved["manual_decision"] = ""
    unresolved["manual_imdb_id"] = ""
    unresolved["manual_notes"] = ""

    preferred = [
        "film_id", "title", "release_year", "runtime_minutes", "director_raw",
        "phase0b_v05_review_priority_rank", "phase0b_v05_review_priority",
        "phase0b_v05_review_reason", "phase0b_v05_candidate_count",
        "phase0b_v05_proposed_imdb_id", "phase0b_v05_proposed_imdb_primary_title",
        "phase0b_v05_proposed_imdb_original_title", "phase0b_v05_proposed_imdb_start_year",
        "phase0b_v05_proposed_imdb_runtime_minutes", "phase0b_v05_proposed_imdb_genres",
        "phase0b_v05_top_director_match", "phase0b_v05_top_writer_match",
        "phase0b_v05_top_title_similarity", "phase0b_v05_top_year_diff", "phase0b_v05_top_runtime_diff",
        "phase0b_v05_top_candidate_score", "phase0b_v05_top_score_margin",
        "phase0b_v05_proposed_cast_names", "phase0b_v05_proposed_cast_categories",
        "phase0b_v05_genre_overlap_count", "phase0b_v05_genre_jaccard",
        "manual_decision", "manual_imdb_id", "manual_notes",
    ]
    cols = [c for c in preferred if c in unresolved.columns]
    return unresolved[cols].sort_values(
        ["phase0b_v05_review_priority_rank", "film_id"], kind="mergesort"
    ).reset_index(drop=True)


def build_phase0b_v05_manual_candidate_sheet(
    ranked_candidates: pd.DataFrame,
    final_resolution: pd.DataFrame,
    *,
    top_n: int = 3,
) -> pd.DataFrame:
    """Return up to top_n IMDb candidates per unresolved film for human comparison."""
    assert_target_blind_record_linkage(ranked_candidates, final_resolution)
    unresolved_ids = set(
        final_resolution.loc[final_resolution["accepted_imdb_id"].isna(), "film_id"].astype(str)
    )
    if ranked_candidates.empty or not unresolved_ids:
        return pd.DataFrame()
    sheet = ranked_candidates.loc[
        ranked_candidates["film_id"].astype(str).isin(unresolved_ids)
        & ranked_candidates["phase0b_v05_candidate_rank"].le(top_n)
    ].copy()
    keep = [
        "film_id", "title", "release_year", "runtime_minutes", "director_raw", "writer_raw",
        "phase0b_v05_candidate_rank", "imdb_id", "imdb_primary_title", "imdb_original_title",
        "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
        "phase0b_v04_director_match", "phase0b_v04_writer_match",
        "phase0b_v04_unambiguous_director_match", "phase0b_v04_unambiguous_writer_match",
        "phase0b_v04_title_similarity", "phase0b_v04_year_diff", "phase0b_v04_runtime_diff",
        "phase0b_v05_identity_score", "phase0b_v05_cast_names", "phase0b_v05_cast_categories",
        "phase0b_v05_genre_overlap_count", "phase0b_v05_genre_jaccard",
    ]
    cols = [c for c in keep if c in sheet.columns]
    return sheet[cols].sort_values(
        ["film_id", "phase0b_v05_candidate_rank"], kind="mergesort"
    ).reset_index(drop=True)


def phase0b_v05_resolution_summary(
    final_resolution: pd.DataFrame,
    ranked_candidates: pd.DataFrame,
    triage: pd.DataFrame,
) -> dict:
    """Audit summary for v0.5 cast-context/manual-triage identity resolution."""
    assert_target_blind_record_linkage(final_resolution, ranked_candidates, triage)
    frozen = int(final_resolution["phase0b_v05_resolution_status"].eq("frozen_v04_accepted_match").sum())
    new = int(final_resolution["phase0b_v05_newly_accepted"].sum())
    manual = int(final_resolution["phase0b_v05_manual_review_required"].sum())
    unmatched = int(final_resolution["phase0b_v05_resolution_status"].eq("unmatched_after_v05").sum())
    priority_counts = (
        triage["phase0b_v05_review_priority"].value_counts(dropna=False).to_dict()
        if not triage.empty and "phase0b_v05_review_priority" in triage.columns else {}
    )
    return {
        "phase": "0B_cast_assisted_disambiguation_manual_review_triage_v0.5",
        "seed_rows": int(len(final_resolution)),
        "frozen_v04_accepted_matches": frozen,
        "v05_new_high_confidence_auto_matches": new,
        "total_accepted_imdb_ids_after_v05": int(final_resolution["accepted_imdb_id"].notna().sum()),
        "manual_review_rows_after_v05": manual,
        "unmatched_rows_after_v05": unmatched,
        "remaining_unresolved_rows": int(manual + unmatched),
        "ranked_v05_candidate_rows": int(len(ranked_candidates)),
        "frozen_v04_ids_changed": 0,
        "target_scores_used": False,
        "rt_cast_field_available": False,
        "cast_evidence_role": "IMDb_principal_cast_reviewer_context_only_not_automatic_cross_source_match_evidence",
        "writer_residual_recovery_role": "candidate_retrieval_plus_strict_title_year_runtime_identity_rule",
        "manual_review_priority_counts": {str(k): int(v) for k, v in priority_counts.items()},
    }


# ---------------------------------------------------------------------------
# Phase 0B v0.6 — Structured manual adjudication and identity freeze
# ---------------------------------------------------------------------------

V06_ALLOWED_MANUAL_DECISIONS = {
    "accept_candidate",
    "accept_external",
    "unresolved",
}
V06_ALLOWED_MANUAL_CONFIDENCE = {"high", "medium", "low"}
V06_IMDB_ID_PATTERN = re.compile(r"^tt\d{7,10}$")
V06_EDITABLE_COLUMNS = [
    "manual_decision",
    "manual_imdb_id",
    "manual_reviewer",
    "manual_review_date",
    "manual_confidence",
    "manual_evidence_url_1",
    "manual_evidence_url_2",
    "manual_notes",
]


def _v06_clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _v06_context_digest(row: pd.Series, columns: list[str]) -> str:
    """Stable per-row digest used to detect accidental edits to review context."""
    pieces: list[str] = []
    for col in columns:
        value = row.get(col, "")
        if value is None or pd.isna(value):
            rendered = ""
        elif isinstance(value, float):
            rendered = f"{value:.8g}"
        else:
            rendered = str(value).strip()
        pieces.append(f"{col}={rendered}")
    payload = "\x1f".join(pieces).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _v06_wide_candidates(candidate_sheet: pd.DataFrame, *, top_n: int = 3) -> pd.DataFrame:
    """Pivot the v0.5 candidate sheet into reviewer-friendly candidate 1..N columns."""
    assert_target_blind_record_linkage(candidate_sheet)
    if candidate_sheet.empty:
        return pd.DataFrame(columns=["film_id"])
    required = {"film_id", "phase0b_v05_candidate_rank", "imdb_id"}
    missing = required - set(candidate_sheet.columns)
    if missing:
        raise ValueError(f"v0.6 candidate sheet is missing required columns: {sorted(missing)}")

    source_fields = [
        "imdb_id", "imdb_primary_title", "imdb_original_title", "imdb_start_year",
        "imdb_runtime_minutes", "imdb_genres", "phase0b_v04_director_match",
        "phase0b_v04_writer_match", "phase0b_v04_title_similarity", "phase0b_v04_year_diff",
        "phase0b_v04_runtime_diff", "phase0b_v05_identity_score", "phase0b_v05_cast_names",
        "phase0b_v05_cast_categories",
    ]
    available = [c for c in source_fields if c in candidate_sheet.columns]
    parts: list[pd.DataFrame] = []
    for rank in range(1, top_n + 1):
        sub = candidate_sheet.loc[
            pd.to_numeric(candidate_sheet["phase0b_v05_candidate_rank"], errors="coerce").eq(rank),
            ["film_id"] + available,
        ].copy()
        if sub.empty:
            continue
        rename = {c: f"candidate_{rank}_{c}" for c in available}
        sub = sub.rename(columns=rename)
        imdb_col = f"candidate_{rank}_imdb_id"
        if imdb_col in sub.columns:
            sub[f"candidate_{rank}_imdb_url"] = sub[imdb_col].map(
                lambda x: f"https://www.imdb.com/title/{str(x).strip()}/" if _v06_clean_text(x) else ""
            )
        parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=["film_id"])
    out = parts[0]
    for part in parts[1:]:
        out = out.merge(part, on="film_id", how="outer", validate="one_to_one")
    return out


def build_phase0b_v06_adjudication_sheet(
    v05_resolution: pd.DataFrame,
    v05_triage: pd.DataFrame,
    v05_candidate_sheet: pd.DataFrame,
    *,
    top_n: int = 3,
    batch_size: int = 100,
    expected_unresolved_rows: int | None = None,
) -> pd.DataFrame:
    """Create the target-blind, one-row-per-unresolved-film manual decision ledger."""
    assert_target_blind_record_linkage(v05_resolution, v05_triage, v05_candidate_sheet)
    if v05_resolution["film_id"].isna().any() or not v05_resolution["film_id"].is_unique:
        raise ValueError("v0.5 resolution must contain unique, non-null film_id values")
    unresolved_ids = set(
        v05_resolution.loc[v05_resolution["accepted_imdb_id"].isna(), "film_id"].astype(str)
    )
    if expected_unresolved_rows is not None and len(unresolved_ids) != expected_unresolved_rows:
        raise ValueError(
            f"v0.6 expected {expected_unresolved_rows} unresolved v0.5 films; observed {len(unresolved_ids)}"
        )
    triage_ids = set(v05_triage["film_id"].astype(str))
    if unresolved_ids != triage_ids:
        missing = sorted(unresolved_ids - triage_ids)[:10]
        extra = sorted(triage_ids - unresolved_ids)[:10]
        raise ValueError(f"v0.5 triage does not reconcile to unresolved resolution rows; missing={missing}, extra={extra}")

    triage = v05_triage.copy()
    # Drop old editable placeholders; v0.6 owns the decision schema.
    triage = triage.drop(columns=[c for c in ["manual_decision", "manual_imdb_id", "manual_notes"] if c in triage.columns])
    wide = _v06_wide_candidates(v05_candidate_sheet, top_n=top_n)
    sheet = triage.merge(wide, on="film_id", how="left", validate="one_to_one")
    sort_cols = [c for c in ["phase0b_v05_review_priority_rank", "film_id"] if c in sheet.columns]
    sheet = sheet.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    sheet["phase0b_v06_review_sequence"] = range(1, len(sheet) + 1)
    sheet["phase0b_v06_review_batch"] = (
        ((sheet["phase0b_v06_review_sequence"] - 1) // int(batch_size)) + 1
    ).map(lambda n: f"batch_{int(n):03d}")
    sheet["phase0b_v06_adjudication_schema_version"] = "v0.6"

    for col in V06_EDITABLE_COLUMNS:
        sheet[col] = ""

    # Hash stable context only. Display-only similarity metrics can be edited by Excel
    # without changing the substantive row identity, so the digest focuses on identifiers
    # and human-readable identity evidence.
    context_cols = [
        c for c in [
            "film_id", "title", "release_year", "runtime_minutes", "director_raw", "writer_raw",
            "phase0b_v05_review_priority_rank", "phase0b_v05_review_priority",
            "phase0b_v05_review_reason", "phase0b_v05_candidate_count",
            "candidate_1_imdb_id", "candidate_1_imdb_primary_title", "candidate_1_imdb_original_title",
            "candidate_1_imdb_start_year", "candidate_1_imdb_runtime_minutes", "candidate_1_phase0b_v05_cast_names",
            "candidate_2_imdb_id", "candidate_2_imdb_primary_title", "candidate_2_imdb_original_title",
            "candidate_2_imdb_start_year", "candidate_2_imdb_runtime_minutes", "candidate_2_phase0b_v05_cast_names",
            "candidate_3_imdb_id", "candidate_3_imdb_primary_title", "candidate_3_imdb_original_title",
            "candidate_3_imdb_start_year", "candidate_3_imdb_runtime_minutes", "candidate_3_phase0b_v05_cast_names",
        ] if c in sheet.columns
    ]
    sheet["phase0b_v06_context_sha256"] = sheet.apply(
        lambda r: _v06_context_digest(r, context_cols), axis=1
    )

    # Put editable fields at the far right, after the context digest.
    non_editable = [c for c in sheet.columns if c not in V06_EDITABLE_COLUMNS]
    return sheet[non_editable + V06_EDITABLE_COLUMNS]


def _v06_candidate_ids_by_film(candidate_sheet: pd.DataFrame) -> dict[str, set[str]]:
    assert_target_blind_record_linkage(candidate_sheet)
    if candidate_sheet.empty:
        return {}
    out: dict[str, set[str]] = {}
    for film_id, group in candidate_sheet.groupby("film_id", sort=False):
        ids = {
            _v06_clean_text(v)
            for v in group.get("imdb_id", pd.Series(dtype="object"))
            if _v06_clean_text(v)
        }
        out[str(film_id)] = ids
    return out


def validate_phase0b_v06_adjudication(
    adjudication: pd.DataFrame,
    expected_sheet: pd.DataFrame,
    candidate_sheet: pd.DataFrame,
    *,
    require_complete: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Validate manual decisions and detect edits to non-editable worksheet context."""
    assert_target_blind_record_linkage(adjudication, expected_sheet, candidate_sheet)
    if adjudication["film_id"].isna().any() or not adjudication["film_id"].is_unique:
        raise ValueError("v0.6 adjudication must contain unique, non-null film_id values")
    if set(adjudication["film_id"].astype(str)) != set(expected_sheet["film_id"].astype(str)):
        raise ValueError("v0.6 adjudication film_id set does not match the prepared worksheet")
    missing_editable = set(V06_EDITABLE_COLUMNS) - set(adjudication.columns)
    if missing_editable:
        raise ValueError(f"v0.6 adjudication is missing editable columns: {sorted(missing_editable)}")

    # Recompute the stored context digest from the observed worksheet and compare it to
    # the expected digest generated from the authoritative v0.5 inputs.
    expected = expected_sheet.set_index("film_id").sort_index()
    observed = adjudication.set_index("film_id").sort_index()
    context_cols = [
        c for c in expected.columns
        if c not in V06_EDITABLE_COLUMNS and c not in {"phase0b_v06_context_sha256"}
    ]
    # Use the same stable subset used by the builder where possible.
    stable_cols = [
        c for c in context_cols
        if c in {
            "title", "release_year", "runtime_minutes", "director_raw", "writer_raw",
            "phase0b_v05_review_priority_rank", "phase0b_v05_review_priority",
            "phase0b_v05_review_reason", "phase0b_v05_candidate_count",
            "candidate_1_imdb_id", "candidate_1_imdb_primary_title", "candidate_1_imdb_original_title",
            "candidate_1_imdb_start_year", "candidate_1_imdb_runtime_minutes", "candidate_1_phase0b_v05_cast_names",
            "candidate_2_imdb_id", "candidate_2_imdb_primary_title", "candidate_2_imdb_original_title",
            "candidate_2_imdb_start_year", "candidate_2_imdb_runtime_minutes", "candidate_2_phase0b_v05_cast_names",
            "candidate_3_imdb_id", "candidate_3_imdb_primary_title", "candidate_3_imdb_original_title",
            "candidate_3_imdb_start_year", "candidate_3_imdb_runtime_minutes", "candidate_3_phase0b_v05_cast_names",
        }
    ]
    # film_id participates in digest as an explicit field.
    observed_reset = observed.reset_index()
    recomputed = observed_reset.apply(
        lambda r: _v06_context_digest(r, ["film_id"] + stable_cols), axis=1
    )
    recomputed.index = observed.index
    expected_hash = expected["phase0b_v06_context_sha256"].astype(str)
    changed = observed.index[recomputed.astype(str).ne(expected_hash.reindex(observed.index))].tolist()
    if changed:
        raise ValueError(f"v0.6 non-editable review context was modified; example film_id values={changed[:10]}")

    out = adjudication.copy()
    for col in V06_EDITABLE_COLUMNS:
        out[col] = out[col].map(_v06_clean_text)
    decisions = out["manual_decision"].str.casefold()
    out["manual_decision"] = decisions
    out["manual_confidence"] = out["manual_confidence"].str.casefold()
    pending = decisions.eq("")
    invalid_decisions = sorted(set(decisions[~pending]) - V06_ALLOWED_MANUAL_DECISIONS)
    if invalid_decisions:
        raise ValueError(f"Invalid v0.6 manual_decision values: {invalid_decisions}")
    if require_complete and pending.any():
        examples = out.loc[pending, "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"v0.6 identity freeze requires every row to be adjudicated; pending examples={examples}")

    candidate_map = _v06_candidate_ids_by_film(candidate_sheet)
    errors: list[str] = []
    for row in out.loc[~pending].itertuples(index=False):
        film_id = str(row.film_id)
        decision = _v06_clean_text(row.manual_decision).casefold()
        imdb_id = _v06_clean_text(row.manual_imdb_id)
        reviewer = _v06_clean_text(row.manual_reviewer)
        review_date = _v06_clean_text(row.manual_review_date)
        confidence = _v06_clean_text(row.manual_confidence).casefold()
        evidence1 = _v06_clean_text(row.manual_evidence_url_1)
        notes = _v06_clean_text(row.manual_notes)

        if not reviewer:
            errors.append(f"{film_id}: manual_reviewer is required")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", review_date):
            errors.append(f"{film_id}: manual_review_date must be YYYY-MM-DD")
        else:
            try:
                pd.Timestamp(review_date)
            except Exception:
                errors.append(f"{film_id}: manual_review_date is not a valid date")
        if confidence not in V06_ALLOWED_MANUAL_CONFIDENCE:
            errors.append(f"{film_id}: manual_confidence must be high, medium, or low")

        if decision == "accept_candidate":
            if not V06_IMDB_ID_PATTERN.fullmatch(imdb_id):
                errors.append(f"{film_id}: accept_candidate requires a valid tt... manual_imdb_id")
            elif imdb_id not in candidate_map.get(film_id, set()):
                errors.append(f"{film_id}: manual_imdb_id {imdb_id} is not a known v0.5 candidate")
        elif decision == "accept_external":
            if not V06_IMDB_ID_PATTERN.fullmatch(imdb_id):
                errors.append(f"{film_id}: accept_external requires a valid tt... manual_imdb_id")
            if not evidence1:
                errors.append(f"{film_id}: accept_external requires manual_evidence_url_1")
            if not notes:
                errors.append(f"{film_id}: accept_external requires manual_notes")
        elif decision == "unresolved":
            if imdb_id:
                errors.append(f"{film_id}: unresolved decision must leave manual_imdb_id blank")
            if not notes:
                errors.append(f"{film_id}: unresolved decision requires manual_notes")
    if errors:
        raise ValueError("Invalid v0.6 adjudication rows:\n" + "\n".join(errors[:25]))

    completed = int((~pending).sum())
    report = {
        "phase": "0B_structured_manual_adjudication_v0.6",
        "worksheet_rows": int(len(out)),
        "completed_rows": completed,
        "pending_rows": int(pending.sum()),
        "completion_share": float(completed / len(out)) if len(out) else 1.0,
        "decision_counts": {
            str(k): int(v) for k, v in decisions[~pending].value_counts().sort_index().items()
        },
        "context_rows_modified": 0,
        "target_scores_used": False,
        "require_complete": bool(require_complete),
    }
    return out, report


def freeze_phase0b_v06_identity(
    v05_resolution: pd.DataFrame,
    adjudication: pd.DataFrame,
    expected_sheet: pd.DataFrame,
    candidate_sheet: pd.DataFrame,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Apply complete manual decisions and create the immutable v0.6 identity ledger."""
    assert_target_blind_record_linkage(v05_resolution, adjudication, expected_sheet, candidate_sheet)
    validated, validation = validate_phase0b_v06_adjudication(
        adjudication, expected_sheet, candidate_sheet, require_complete=True
    )
    if v05_resolution["film_id"].isna().any() or not v05_resolution["film_id"].is_unique:
        raise ValueError("v0.5 resolution must contain unique, non-null film_id values")

    final = v05_resolution.copy()
    frozen_auto_before = final.set_index("film_id")["accepted_imdb_id"].copy()
    decisions = validated[
        ["film_id"] + V06_EDITABLE_COLUMNS
    ].copy()
    final = final.merge(decisions, on="film_id", how="left", validate="one_to_one")
    auto = final["accepted_imdb_id"].notna()
    manual_accept = final["manual_decision"].isin(["accept_candidate", "accept_external"])
    manual_unresolved = final["manual_decision"].eq("unresolved")

    # Manual decision columns must exist only on rows that were unresolved entering v0.6.
    if final.loc[auto, "manual_decision"].fillna("").astype(str).str.strip().ne("").any():
        raise AssertionError("v0.6 manual decisions may not override frozen v0.5 auto-accepted rows")

    final["final_imdb_id"] = final["accepted_imdb_id"]
    final.loc[manual_accept, "final_imdb_id"] = final.loc[manual_accept, "manual_imdb_id"]
    final["phase0b_v06_identity_status"] = "auto_accepted_pre_v06"
    final.loc[manual_accept & final["manual_decision"].eq("accept_candidate"), "phase0b_v06_identity_status"] = "manual_accepted_candidate"
    final.loc[manual_accept & final["manual_decision"].eq("accept_external"), "phase0b_v06_identity_status"] = "manual_accepted_external"
    final.loc[manual_unresolved, "phase0b_v06_identity_status"] = "manual_unresolved"

    final["phase0b_v06_identity_resolution_method"] = final["phase0b_v05_acceptance_version"].fillna("pre_v0.6_auto")
    final.loc[manual_accept & final["manual_decision"].eq("accept_candidate"), "phase0b_v06_identity_resolution_method"] = "manual_known_candidate_v0.6"
    final.loc[manual_accept & final["manual_decision"].eq("accept_external"), "phase0b_v06_identity_resolution_method"] = "manual_external_research_v0.6"
    final.loc[manual_unresolved, "phase0b_v06_identity_resolution_method"] = "manual_unresolved_v0.6"
    final["phase0b_v06_identity_frozen"] = True
    final["phase0b_v06_identity_freeze_version"] = "v0.6"
    final["phase0b_v06_final_imdb_url"] = final["final_imdb_id"].map(
        lambda x: f"https://www.imdb.com/title/{str(x).strip()}/" if _v06_clean_text(x) else ""
    )

    # Verify all v0.5 accepted IDs remain unchanged.
    before = frozen_auto_before.dropna().astype(str)
    after = final.set_index("film_id")["final_imdb_id"].reindex(before.index).astype(str)
    if not before.equals(after):
        changed = before.index[before.ne(after)].tolist()[:10]
        raise AssertionError(f"v0.6 attempted to mutate frozen v0.5 accepted IMDb IDs: {changed}")

    # Duplicate IMDb mappings are not silently collapsed; report them for the later
    # rerelease/duplicate population-scope stage.
    counts = final["final_imdb_id"].dropna().astype(str).value_counts()
    final["phase0b_v06_imdb_id_row_count"] = final["final_imdb_id"].map(counts).fillna(0).astype(int)
    final["phase0b_v06_duplicate_imdb_identity"] = final["phase0b_v06_imdb_id_row_count"].gt(1)
    collisions = final.loc[
        final["phase0b_v06_duplicate_imdb_identity"],
        ["film_id", "title", "final_imdb_id", "phase0b_v06_identity_status", "phase0b_v06_imdb_id_row_count"],
    ].copy().sort_values(["final_imdb_id", "film_id"], kind="mergesort")

    preferred = [
        "film_id", "title", "release_year", "runtime_minutes", "director_raw", "writer_raw",
        "final_imdb_id", "phase0b_v06_final_imdb_url", "phase0b_v06_identity_status",
        "phase0b_v06_identity_resolution_method", "phase0b_v06_identity_frozen",
        "phase0b_v06_identity_freeze_version", "phase0b_v06_imdb_id_row_count",
        "phase0b_v06_duplicate_imdb_identity", "accepted_imdb_id", "phase0b_v05_acceptance_version",
        "manual_decision", "manual_imdb_id", "manual_reviewer", "manual_review_date",
        "manual_confidence", "manual_evidence_url_1", "manual_evidence_url_2", "manual_notes",
    ]
    identity = final[[c for c in preferred if c in final.columns]].copy()
    if len(identity) != len(v05_resolution) or not identity["film_id"].is_unique:
        raise AssertionError("v0.6 identity freeze must preserve the one-row-per-Phase-0-film contract")

    summary = {
        "phase": "0B_structured_manual_adjudication_identity_freeze_v0.6",
        "seed_rows": int(len(identity)),
        "frozen_v05_auto_accepted_rows": int(auto.sum()),
        "manual_accepted_candidate_rows": int((final["phase0b_v06_identity_status"] == "manual_accepted_candidate").sum()),
        "manual_accepted_external_rows": int((final["phase0b_v06_identity_status"] == "manual_accepted_external").sum()),
        "manual_unresolved_rows": int((final["phase0b_v06_identity_status"] == "manual_unresolved").sum()),
        "final_imdb_ids_populated": int(identity["final_imdb_id"].notna().sum()),
        "final_imdb_ids_missing": int(identity["final_imdb_id"].isna().sum()),
        "duplicate_imdb_identity_rows": int(identity["phase0b_v06_duplicate_imdb_identity"].sum()),
        "duplicate_imdb_identity_ids": int(counts[counts.gt(1)].shape[0]),
        "frozen_v05_ids_changed": 0,
        "all_identity_rows_frozen": bool(identity["phase0b_v06_identity_frozen"].all()),
        "target_scores_used": False,
        "adjudication_validation": validation,
        "downstream_mutation_policy": "final_imdb_id_may_change_only_in_an_explicit_new_identity-freeze_version",
        "duplicate_identity_policy": "report_and_preserve_not_silently_deduplicate; resolve_in_population_scope/rerelease_stage",
    }
    return identity, summary, collisions

# ---------------------------------------------------------------------------
# Phase 0B v0.7 — provisional scope bridge and U.S.-theatrical evidence
# ---------------------------------------------------------------------------

V07_SCOPE_VERSION = "v0.7"
V07_TMDB_US_COUNTRY = "US"
V07_TMDB_THEATRICAL_TYPES = {2, 3}


def build_phase0b_v07_working_identity(
    v05_resolution: pd.DataFrame,
    *,
    adjudication: pd.DataFrame | None = None,
    expected_sheet: pd.DataFrame | None = None,
    candidate_sheet: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Create a provisional identity bridge without requiring v0.6 to be complete.

    The bridge is intentionally *not* the v0.6 identity freeze. It uses all frozen
    v0.5 auto-accepted IDs plus any already-completed, structurally valid v0.6 manual
    accept decisions. Pending and explicitly unresolved rows remain without a working
    IMDb ID and can be added later by rerunning this stage.
    """
    if v05_resolution["film_id"].isna().any() or not v05_resolution["film_id"].is_unique:
        raise ValueError("v0.7 working identity requires unique, non-null film_id values")
    required = {"film_id", "accepted_imdb_id"}
    missing = required - set(v05_resolution.columns)
    if missing:
        raise ValueError(f"v0.7 working identity missing columns: {sorted(missing)}")

    out = v05_resolution.copy()
    out["phase0b_v07_working_imdb_id"] = out["accepted_imdb_id"]
    out["phase0b_v07_identity_source"] = "v05_auto_accepted"
    out["phase0b_v07_identity_state"] = "available_for_provisional_scope"
    auto = out["accepted_imdb_id"].notna()
    out.loc[~auto, "phase0b_v07_identity_source"] = "v06_manual_pending_or_not_loaded"
    out.loc[~auto, "phase0b_v07_identity_state"] = "identity_pending"

    manual_report = None
    if adjudication is not None:
        if expected_sheet is None or candidate_sheet is None:
            raise ValueError(
                "When v0.6 adjudication is supplied, expected_sheet and candidate_sheet are required"
            )
        validated, manual_report = validate_phase0b_v06_adjudication(
            adjudication, expected_sheet, candidate_sheet, require_complete=False
        )
        manual = validated[["film_id"] + V06_EDITABLE_COLUMNS].copy()
        out = out.merge(manual, on="film_id", how="left", validate="one_to_one")
        decision = out["manual_decision"].fillna("").astype(str).str.strip().str.casefold()
        manual_accept = decision.isin(["accept_candidate", "accept_external"])
        manual_unresolved = decision.eq("unresolved")
        manual_pending = (~auto) & decision.eq("")

        if out.loc[auto, "manual_decision"].fillna("").astype(str).str.strip().ne("").any():
            raise AssertionError("v0.7 manual decisions may not override frozen v0.5 auto IDs")

        out.loc[manual_accept, "phase0b_v07_working_imdb_id"] = out.loc[
            manual_accept, "manual_imdb_id"
        ]
        out.loc[manual_accept & decision.eq("accept_candidate"), "phase0b_v07_identity_source"] = (
            "v06_completed_accept_candidate_provisional"
        )
        out.loc[manual_accept & decision.eq("accept_external"), "phase0b_v07_identity_source"] = (
            "v06_completed_accept_external_provisional"
        )
        out.loc[manual_accept, "phase0b_v07_identity_state"] = "available_for_provisional_scope"
        out.loc[manual_unresolved, "phase0b_v07_identity_source"] = "v06_completed_unresolved"
        out.loc[manual_unresolved, "phase0b_v07_identity_state"] = "identity_explicitly_unresolved"
        out.loc[manual_pending, "phase0b_v07_identity_source"] = "v06_manual_pending"
        out.loc[manual_pending, "phase0b_v07_identity_state"] = "identity_pending"
    else:
        # Keep columns predictable even before a v0.6 worksheet is prepared.
        for col in V06_EDITABLE_COLUMNS:
            if col not in out.columns:
                out[col] = ""

    # Frozen auto links must remain byte-for-byte identical in the working bridge.
    before = out.loc[auto, "accepted_imdb_id"].astype(str)
    after = out.loc[auto, "phase0b_v07_working_imdb_id"].astype(str)
    if not before.equals(after):
        raise AssertionError("v0.7 attempted to mutate a frozen v0.5 accepted IMDb ID")

    out["phase0b_v07_identity_is_provisional"] = True
    out["phase0b_v07_identity_bridge_version"] = V07_SCOPE_VERSION
    out["phase0b_v07_working_imdb_url"] = out["phase0b_v07_working_imdb_id"].map(
        lambda x: f"https://www.imdb.com/title/{str(x).strip()}/"
        if x is not None and not pd.isna(x) and str(x).strip()
        else ""
    )

    populated = int(out["phase0b_v07_working_imdb_id"].notna().sum())
    auto_count = int(auto.sum())
    manual_added = populated - auto_count
    summary = {
        "phase": "0B_provisional_identity_bridge_v0.7",
        "seed_rows": int(len(out)),
        "frozen_v05_auto_accepted_rows": auto_count,
        "completed_manual_accepts_incorporated": int(manual_added),
        "working_imdb_ids_populated": populated,
        "identity_rows_pending_or_unresolved": int(len(out) - populated),
        "manual_adjudication_loaded": adjudication is not None,
        "manual_adjudication_progress": manual_report,
        "identity_semantics": "provisional_working_bridge_not_final_v0.6_identity_freeze",
        "later_update_policy": "rerun_v0.7_after_new_valid_v0.6_manual_decisions; do_not_rewrite_prior_source_evidence",
        "target_scores_used": False,
    }
    return out, summary


def imdb_basics_metadata_for_ids_chunk(
    imdb_ids: set[str], basics_chunk: pd.DataFrame
) -> pd.DataFrame:
    """Extract title-type/runtime metadata for a set of already-resolved IMDb IDs."""
    required = {
        "tconst", "titleType", "primaryTitle", "originalTitle", "startYear",
        "runtimeMinutes", "genres",
    }
    missing = required - set(basics_chunk.columns)
    if missing:
        raise ValueError(f"IMDb title.basics chunk is missing columns: {sorted(missing)}")
    if not imdb_ids:
        return pd.DataFrame(columns=[
            "imdb_id", "imdb_title_type", "imdb_primary_title", "imdb_original_title",
            "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
        ])
    selected = basics_chunk.loc[basics_chunk["tconst"].astype(str).isin(imdb_ids)].copy()
    if selected.empty:
        return pd.DataFrame(columns=[
            "imdb_id", "imdb_title_type", "imdb_primary_title", "imdb_original_title",
            "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
        ])
    selected = selected.rename(columns={
        "tconst": "imdb_id",
        "titleType": "imdb_title_type",
        "primaryTitle": "imdb_primary_title",
        "originalTitle": "imdb_original_title",
        "startYear": "imdb_start_year",
        "runtimeMinutes": "imdb_runtime_minutes",
        "genres": "imdb_genres",
    })
    selected["imdb_start_year"] = pd.to_numeric(selected["imdb_start_year"], errors="coerce")
    selected["imdb_runtime_minutes"] = pd.to_numeric(
        selected["imdb_runtime_minutes"], errors="coerce"
    )
    return selected[[
        "imdb_id", "imdb_title_type", "imdb_primary_title", "imdb_original_title",
        "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
    ]].drop_duplicates("imdb_id")


def classify_phase0b_v07_feature_scope(
    working_identity: pd.DataFrame,
    imdb_metadata: pd.DataFrame,
    *,
    feature_minutes: int = 40,
) -> tuple[pd.DataFrame, dict]:
    """Attach provisional feature-film evidence without making thesis exclusions.

    IMDb title type is the primary format evidence. IMDb runtime is preferred; RT
    runtime is retained as a fallback diagnostic when IMDb runtime is missing.
    """
    required = {"film_id", "phase0b_v07_working_imdb_id", "runtime_minutes"}
    missing = required - set(working_identity.columns)
    if missing:
        raise ValueError(f"v0.7 feature scope missing working-identity columns: {sorted(missing)}")
    meta_required = {"imdb_id", "imdb_title_type", "imdb_runtime_minutes"}
    meta_missing = meta_required - set(imdb_metadata.columns)
    if meta_missing:
        raise ValueError(f"v0.7 feature scope missing IMDb metadata: {sorted(meta_missing)}")

    meta = imdb_metadata.copy().rename(columns={"imdb_id": "phase0b_v07_working_imdb_id"})
    out = working_identity.merge(meta, on="phase0b_v07_working_imdb_id", how="left", validate="many_to_one")
    has_id = out["phase0b_v07_working_imdb_id"].notna()
    title_type = out["imdb_title_type"].astype("string")
    imdb_runtime = pd.to_numeric(out["imdb_runtime_minutes"], errors="coerce")
    rt_runtime = pd.to_numeric(out["runtime_minutes"], errors="coerce")

    out["phase0b_v07_feature_status"] = "identity_pending"
    out.loc[has_id & title_type.ne("movie") & title_type.notna(), "phase0b_v07_feature_status"] = (
        "review_non_movie_imdb_title_type"
    )
    movie = has_id & title_type.eq("movie")
    out.loc[movie & imdb_runtime.gt(feature_minutes), "phase0b_v07_feature_status"] = (
        "feature_confirmed_imdb_movie_gt40"
    )
    out.loc[movie & imdb_runtime.le(feature_minutes), "phase0b_v07_feature_status"] = (
        "review_imdb_movie_runtime_le40"
    )
    out.loc[movie & imdb_runtime.isna() & rt_runtime.gt(feature_minutes), "phase0b_v07_feature_status"] = (
        "feature_provisional_rt_runtime_fallback_gt40"
    )
    out.loc[movie & imdb_runtime.isna() & rt_runtime.le(feature_minutes), "phase0b_v07_feature_status"] = (
        "review_rt_runtime_fallback_le40"
    )
    out.loc[movie & imdb_runtime.isna() & rt_runtime.isna(), "phase0b_v07_feature_status"] = (
        "review_runtime_missing_both_sources"
    )
    out.loc[has_id & title_type.isna(), "phase0b_v07_feature_status"] = "review_imdb_basics_missing"

    out["phase0b_v07_feature_usable_provisionally"] = out["phase0b_v07_feature_status"].isin([
        "feature_confirmed_imdb_movie_gt40",
        "feature_provisional_rt_runtime_fallback_gt40",
    ])
    out["phase0b_v07_feature_rule_version"] = V07_SCOPE_VERSION

    counts = out["phase0b_v07_feature_status"].value_counts(dropna=False).to_dict()
    summary = {
        "phase": "0B_provisional_feature_scope_v0.7",
        "seed_rows": int(len(out)),
        "working_identity_rows": int(has_id.sum()),
        "feature_usable_provisionally": int(out["phase0b_v07_feature_usable_provisionally"].sum()),
        "feature_review_or_identity_pending": int((~out["phase0b_v07_feature_usable_provisionally"]).sum()),
        "feature_minutes_boundary": int(feature_minutes),
        "status_counts": {str(k): int(v) for k, v in counts.items()},
        "final_exclusions_made": 0,
        "target_scores_used": False,
    }
    return out, summary


def summarize_tmdb_us_release_payload(
    *,
    imdb_id: str,
    tmdb_movie_id: int | None,
    find_result_count: int,
    release_dates_payload: dict | None,
) -> dict:
    """Reduce one TMDB release-dates payload to auditable U.S. theatrical evidence."""
    row = {
        "imdb_id": str(imdb_id),
        "tmdb_movie_id": tmdb_movie_id,
        "tmdb_find_movie_result_count": int(find_result_count),
        "tmdb_us_release_entry_count": 0,
        "tmdb_us_theatrical_release_count": 0,
        "tmdb_us_limited_theatrical_count": 0,
        "tmdb_us_wide_theatrical_count": 0,
        "tmdb_first_us_theatrical_date": "",
        "tmdb_us_theatrical_dates": "",
        "phase0b_v07_tmdb_release_status": "tmdb_unmatched",
    }
    if find_result_count > 1:
        row["phase0b_v07_tmdb_release_status"] = "tmdb_ambiguous_multiple_movie_results"
        return row
    if find_result_count == 0 or tmdb_movie_id is None:
        return row
    if release_dates_payload is None:
        row["phase0b_v07_tmdb_release_status"] = "tmdb_release_payload_missing"
        return row

    us_entries: list[dict] = []
    for country in release_dates_payload.get("results", []) or []:
        if str(country.get("iso_3166_1", "")).upper() != V07_TMDB_US_COUNTRY:
            continue
        us_entries.extend(country.get("release_dates", []) or [])
    row["tmdb_us_release_entry_count"] = len(us_entries)
    theatrical = [x for x in us_entries if int(x.get("type", -1)) in V07_TMDB_THEATRICAL_TYPES]
    limited = [x for x in theatrical if int(x.get("type", -1)) == 2]
    wide = [x for x in theatrical if int(x.get("type", -1)) == 3]
    dates = sorted({str(x.get("release_date", ""))[:10] for x in theatrical if x.get("release_date")})
    row["tmdb_us_theatrical_release_count"] = len(theatrical)
    row["tmdb_us_limited_theatrical_count"] = len(limited)
    row["tmdb_us_wide_theatrical_count"] = len(wide)
    row["tmdb_us_theatrical_dates"] = "|".join(dates)
    row["tmdb_first_us_theatrical_date"] = dates[0] if dates else ""
    if theatrical:
        row["phase0b_v07_tmdb_release_status"] = "us_theatrical_documented_tmdb_type_2_or_3"
    elif us_entries:
        row["phase0b_v07_tmdb_release_status"] = "us_release_entries_but_no_tmdb_type_2_or_3"
    else:
        row["phase0b_v07_tmdb_release_status"] = "no_us_release_entries_in_tmdb_payload"
    return row


def build_phase0b_v07_provisional_scope(
    feature_table: pd.DataFrame,
    tmdb_evidence: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Combine provisional identity, feature, and U.S.-release evidence.

    A `provisional_in_scope` label is allowed for ongoing downstream exploration, but
    every other state remains pending/review rather than being treated as a final
    thesis exclusion. Re-running after later identity corrections is expected.
    """
    required = {
        "film_id", "phase0b_v07_working_imdb_id", "phase0b_v07_feature_status",
        "phase0b_v07_feature_usable_provisionally",
    }
    missing = required - set(feature_table.columns)
    if missing:
        raise ValueError(f"v0.7 provisional scope missing columns: {sorted(missing)}")
    ev = tmdb_evidence.copy()
    if not ev.empty:
        if "imdb_id" not in ev.columns:
            raise ValueError("TMDB evidence requires imdb_id")
        ev = ev.rename(columns={"imdb_id": "phase0b_v07_working_imdb_id"})
        if ev["phase0b_v07_working_imdb_id"].duplicated().any():
            raise ValueError("TMDB evidence must have at most one row per IMDb ID")
    out = feature_table.merge(ev, on="phase0b_v07_working_imdb_id", how="left", validate="many_to_one")
    has_id = out["phase0b_v07_working_imdb_id"].notna()
    feature_ok = out["phase0b_v07_feature_usable_provisionally"].fillna(False).astype(bool)
    release_status = out.get("phase0b_v07_tmdb_release_status", pd.Series(pd.NA, index=out.index)).astype("string")
    us_ok = release_status.eq("us_theatrical_documented_tmdb_type_2_or_3")

    out["phase0b_v07_provisional_scope_status"] = "identity_pending"
    out.loc[has_id & ~feature_ok, "phase0b_v07_provisional_scope_status"] = "feature_scope_review"
    out.loc[has_id & feature_ok & release_status.isna(), "phase0b_v07_provisional_scope_status"] = "tmdb_evidence_not_fetched"
    out.loc[has_id & feature_ok & release_status.eq("tmdb_unmatched"), "phase0b_v07_provisional_scope_status"] = "tmdb_mapping_unmatched_review"
    out.loc[has_id & feature_ok & release_status.eq("tmdb_ambiguous_multiple_movie_results"), "phase0b_v07_provisional_scope_status"] = "tmdb_mapping_ambiguous_review"
    out.loc[has_id & feature_ok & release_status.isin([
        "us_release_entries_but_no_tmdb_type_2_or_3",
        "no_us_release_entries_in_tmdb_payload",
    ]), "phase0b_v07_provisional_scope_status"] = "us_theatrical_not_documented_in_tmdb_review"
    out.loc[has_id & feature_ok & release_status.eq("tmdb_release_payload_missing"), "phase0b_v07_provisional_scope_status"] = "tmdb_release_payload_retry"
    out.loc[has_id & feature_ok & us_ok, "phase0b_v07_provisional_scope_status"] = "provisional_in_scope"

    out["phase0b_v07_provisional_in_scope"] = out["phase0b_v07_provisional_scope_status"].eq(
        "provisional_in_scope"
    )
    out["phase0b_v07_scope_is_final"] = False
    out["phase0b_v07_scope_version"] = V07_SCOPE_VERSION
    counts = out["phase0b_v07_provisional_scope_status"].value_counts(dropna=False).to_dict()
    summary = {
        "phase": "0B_provisional_us_theatrical_feature_scope_v0.7",
        "seed_rows": int(len(out)),
        "provisional_in_scope_rows": int(out["phase0b_v07_provisional_in_scope"].sum()),
        "not_yet_provisional_in_scope_rows": int((~out["phase0b_v07_provisional_in_scope"]).sum()),
        "status_counts": {str(k): int(v) for k, v in counts.items()},
        "scope_is_final": False,
        "final_exclusions_made": 0,
        "later_identity_update_policy": "rerun bridge, feature metadata join, and TMDB evidence only for new/changed IMDb IDs",
        "target_scores_used": False,
    }
    return out, summary

# ---------------------------------------------------------------------------
# Phase 0B v0.8 — provisional scope audit and selection diagnostics
# ---------------------------------------------------------------------------

V08_AUDIT_VERSION = "v0.8"
V08_SCOPE_GROUP_IN = "provisional_in_scope"
V08_SCOPE_GROUP_PENDING = "retained_pending_review"


def _v08_clean_group_value(value: object) -> str:
    if value is None or pd.isna(value):
        return "<missing>"
    text = str(value).strip()
    return text if text else "<missing>"


def _v08_primary_genre(value: object) -> str:
    text = _v08_clean_group_value(value)
    if text == "<missing>":
        return text
    # RT genre strings in the pinned source are comma-separated. A semicolon/pipe
    # fallback is included only for defensive parsing of future compatible snapshots.
    first = re.split(r"\s*[,;|]\s*", text, maxsplit=1)[0].strip()
    return first if first else "<missing>"


def _v08_tmdb_theatrical_type_bucket(row: pd.Series) -> str:
    limited = pd.to_numeric(row.get("tmdb_us_limited_theatrical_count"), errors="coerce")
    wide = pd.to_numeric(row.get("tmdb_us_wide_theatrical_count"), errors="coerce")
    if pd.isna(limited) and pd.isna(wide):
        return "tmdb_evidence_unavailable"
    limited = 0 if pd.isna(limited) else int(limited)
    wide = 0 if pd.isna(wide) else int(wide)
    if limited > 0 and wide > 0:
        return "both_type_2_limited_and_type_3_theatrical"
    if limited > 0:
        return "type_2_limited_only"
    if wide > 0:
        return "type_3_theatrical_only"
    return "no_type_2_or_3_documented"


def attach_phase0_targets_for_v08(scope: pd.DataFrame, phase0: pd.DataFrame) -> pd.DataFrame:
    """Attach Phase 0 target columns to the v0.7 scope table by film_id.

    v0.7 intentionally carries only scope/identity evidence. v0.8 needs critic and
    audience scores *after* scope construction for descriptive selection diagnostics.
    This helper performs a strict one-to-one merge and refuses to repair mismatched
    IDs or disagreeing pre-existing target values silently.
    """
    scope_required = {"film_id"}
    phase0_required = {"film_id", "critic_score", "audience_score"}
    missing_scope = scope_required - set(scope.columns)
    missing_phase0 = phase0_required - set(phase0.columns)
    if missing_scope:
        raise ValueError(f"v0.8 scope table missing merge columns: {sorted(missing_scope)}")
    if missing_phase0:
        raise ValueError(f"v0.8 Phase 0 target source missing columns: {sorted(missing_phase0)}")
    if scope["film_id"].isna().any() or not scope["film_id"].is_unique:
        raise ValueError("v0.8 scope target join requires unique, non-null film_id values")
    if phase0["film_id"].isna().any() or not phase0["film_id"].is_unique:
        raise ValueError("v0.8 Phase 0 target join requires unique, non-null film_id values")

    targets = phase0[["film_id", "critic_score", "audience_score"]].copy()
    out = scope.copy()

    # If a caller already supplied target columns, verify them against canonical Phase 0.
    preexisting = [c for c in ("critic_score", "audience_score") if c in out.columns]
    if preexisting:
        check = out[["film_id", *preexisting]].merge(
            targets[["film_id", *preexisting]],
            on="film_id",
            how="left",
            validate="one_to_one",
            suffixes=("_scope", "_phase0"),
            indicator=True,
        )
        if not check["_merge"].eq("both").all():
            missing_ids = check.loc[check["_merge"].ne("both"), "film_id"].astype(str).head(10).tolist()
            raise ValueError(f"v0.8 scope contains film_id values absent from canonical Phase 0: {missing_ids}")
        for col in preexisting:
            left = pd.to_numeric(check[f"{col}_scope"], errors="coerce")
            right = pd.to_numeric(check[f"{col}_phase0"], errors="coerce")
            same = (left.eq(right)) | (left.isna() & right.isna())
            if not same.all():
                examples = check.loc[~same, "film_id"].astype(str).head(10).tolist()
                raise ValueError(f"v0.8 pre-existing {col} disagrees with canonical Phase 0 for film_id values: {examples}")
        out = out.drop(columns=preexisting)

    merged = out.merge(targets, on="film_id", how="left", validate="one_to_one", indicator=True)
    if len(merged) != len(scope):
        raise AssertionError("v0.8 Phase 0 target join changed the number of scope rows")
    if not merged["_merge"].eq("both").all():
        missing_ids = merged.loc[merged["_merge"].ne("both"), "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"v0.8 scope contains film_id values absent from canonical Phase 0: {missing_ids}")
    merged = merged.drop(columns=["_merge"])
    if merged[["critic_score", "audience_score"]].isna().any().any():
        bad = merged.loc[merged[["critic_score", "audience_score"]].isna().any(axis=1), "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"v0.8 canonical Phase 0 target join produced missing target values: {bad}")

    # Hard invariant: target attachment cannot mutate imported scope decisions.
    if "phase0b_v07_provisional_in_scope" in scope.columns:
        before = scope["phase0b_v07_provisional_in_scope"].astype(bool).to_numpy()
        after = merged["phase0b_v07_provisional_in_scope"].astype(bool).to_numpy()
        if not (before == after).all():
            raise AssertionError("v0.8 target attachment mutated the v0.7 scope flag")
    return merged


def add_phase0b_v08_audit_columns(scope: pd.DataFrame) -> pd.DataFrame:
    """Add audit-only columns while preserving the v0.7 scope decision exactly.

    v0.8 is intentionally diagnostic. It must never recompute or alter the v0.7
    provisional inclusion flag. Outcome variables may be summarized *after* scope
    construction solely to diagnose possible selection effects.
    """
    required = {
        "film_id",
        "phase0b_v07_provisional_in_scope",
        "phase0b_v07_provisional_scope_status",
        "release_date_theaters",
        "critic_score",
        "audience_score",
    }
    missing = required - set(scope.columns)
    if missing:
        raise ValueError(f"v0.8 scope audit missing columns: {sorted(missing)}")
    if scope["film_id"].isna().any() or not scope["film_id"].is_unique:
        raise ValueError("v0.8 scope audit requires unique, non-null film_id values")

    original_flag = scope["phase0b_v07_provisional_in_scope"].astype(bool).copy()
    status_flag = scope["phase0b_v07_provisional_scope_status"].astype("string").eq(
        V08_SCOPE_GROUP_IN
    )
    if not (original_flag.to_numpy(dtype=bool) == status_flag.fillna(False).to_numpy(dtype=bool)).all():
        raise ValueError(
            "v0.8 found inconsistent v0.7 scope status/flag values; audit will not repair them silently"
        )

    out = scope.copy()
    out["phase0b_v08_scope_group"] = V08_SCOPE_GROUP_PENDING
    out.loc[original_flag, "phase0b_v08_scope_group"] = V08_SCOPE_GROUP_IN

    dates = pd.to_datetime(out["release_date_theaters"], errors="coerce")
    years = pd.to_numeric(out.get("release_year", dates.dt.year), errors="coerce")
    years = years.fillna(dates.dt.year)
    out["phase0b_v08_release_decade"] = ((years // 10) * 10).astype("Int64")
    out["phase0b_v08_release_decade_label"] = out["phase0b_v08_release_decade"].map(
        lambda x: f"{int(x)}s" if x is not None and not pd.isna(x) else "<missing>"
    )

    if "genres_raw" in out.columns:
        out["phase0b_v08_primary_genre"] = out["genres_raw"].map(_v08_primary_genre)
    else:
        out["phase0b_v08_primary_genre"] = "<missing>"
    if "original_language_raw" in out.columns:
        out["phase0b_v08_original_language"] = out["original_language_raw"].map(
            _v08_clean_group_value
        )
    else:
        out["phase0b_v08_original_language"] = "<missing>"

    out["phase0b_v08_tmdb_theatrical_type_bucket"] = out.apply(
        _v08_tmdb_theatrical_type_bucket, axis=1
    )
    out["phase0b_v08_audit_version"] = V08_AUDIT_VERSION
    out["phase0b_v08_audit_only"] = True

    # A hard invariant: adding audit columns may not alter the imported v0.7 decision.
    if not (original_flag.to_numpy(dtype=bool) == out["phase0b_v07_provisional_in_scope"].astype(bool).to_numpy(dtype=bool)).all():
        raise AssertionError("v0.8 attempted to mutate the v0.7 provisional scope flag")
    return out


def phase0b_v08_group_scope_rates(audited: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Return seed counts and provisional-scope rates for one observable grouping."""
    if group_col not in audited.columns:
        raise ValueError(f"v0.8 grouping column not found: {group_col}")
    if "phase0b_v07_provisional_in_scope" not in audited.columns:
        raise ValueError("v0.8 group diagnostics require phase0b_v07_provisional_in_scope")

    temp = audited[[group_col, "phase0b_v07_provisional_in_scope"]].copy()
    temp[group_col] = temp[group_col].map(_v08_clean_group_value)
    temp["_in"] = temp["phase0b_v07_provisional_in_scope"].astype(bool).astype(int)
    grouped = temp.groupby(group_col, dropna=False, sort=True)["_in"].agg(["count", "sum"]).reset_index()
    grouped = grouped.rename(
        columns={group_col: "group_value", "count": "seed_rows", "sum": "provisional_in_scope_rows"}
    )
    grouped["retained_pending_review_rows"] = (
        grouped["seed_rows"] - grouped["provisional_in_scope_rows"]
    )
    grouped["provisional_in_scope_rate"] = (
        grouped["provisional_in_scope_rows"] / grouped["seed_rows"]
    )
    grouped["share_of_seed"] = grouped["seed_rows"] / len(audited)
    grouped.insert(0, "grouping_variable", group_col)
    return grouped


def phase0b_v08_scope_status_counts(audited: pd.DataFrame) -> pd.DataFrame:
    status = audited["phase0b_v07_provisional_scope_status"].map(_v08_clean_group_value)
    out = status.value_counts(dropna=False).rename_axis("phase0b_v07_provisional_scope_status").reset_index(
        name="film_count"
    )
    out["share_of_seed"] = out["film_count"] / len(audited)
    out["is_provisional_in_scope_status"] = out["phase0b_v07_provisional_scope_status"].eq(
        V08_SCOPE_GROUP_IN
    )
    return out


def phase0b_v08_duplicate_imdb_id_rows(audited: pd.DataFrame) -> pd.DataFrame:
    """Report every RT row participating in a duplicated working IMDb identity."""
    id_col = "phase0b_v07_working_imdb_id"
    if id_col not in audited.columns:
        return pd.DataFrame(columns=[id_col, "duplicate_rt_row_count", "film_id"])
    ids = audited[id_col].astype("string")
    valid = ids.notna() & ids.str.strip().ne("")
    counts = ids.loc[valid].value_counts()
    duplicate_ids = set(counts.loc[counts.gt(1)].index.astype(str))
    if not duplicate_ids:
        return pd.DataFrame(columns=[id_col, "duplicate_rt_row_count", "film_id"])
    keep = audited.loc[ids.astype(str).isin(duplicate_ids)].copy()
    keep["duplicate_rt_row_count"] = keep[id_col].astype(str).map(counts.to_dict()).astype("Int64")
    preferred = [
        id_col,
        "duplicate_rt_row_count",
        "film_id",
        "title",
        "release_date_theaters",
        "phase0b_v07_identity_source",
        "phase0b_v07_provisional_scope_status",
        "phase0b_v07_provisional_in_scope",
    ]
    cols = [c for c in preferred if c in keep.columns] + [
        c for c in keep.columns if c not in preferred
    ]
    return keep[cols].sort_values([id_col, "film_id"], kind="stable").reset_index(drop=True)


def _v08_smd(a: pd.Series, b: pd.Series) -> float | None:
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = ((a.var(ddof=1) + b.var(ddof=1)) / 2.0) ** 0.5
    if pooled == 0 or pd.isna(pooled):
        return 0.0 if a.mean() == b.mean() else None
    return float((a.mean() - b.mean()) / pooled)


def phase0b_v08_target_selection_diagnostics(audited: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe outcome differences *after* target-blind scope construction.

    These diagnostics are explicitly post hoc and must never be consumed by scope
    classification code. They quantify possible selection effects rather than justify
    inclusion or exclusion.
    """
    required = {"critic_score", "audience_score", "phase0b_v07_provisional_in_scope"}
    missing = required - set(audited.columns)
    if missing:
        raise ValueError(f"v0.8 target diagnostics missing columns: {sorted(missing)}")
    temp = audited.copy()
    temp["score_gap"] = pd.to_numeric(temp["audience_score"], errors="coerce") - pd.to_numeric(
        temp["critic_score"], errors="coerce"
    )
    critic = pd.to_numeric(temp["critic_score"], errors="coerce")
    audience = pd.to_numeric(temp["audience_score"], errors="coerce")
    temp["polarized_60"] = ((critic >= 60) & (audience < 60)) | ((critic < 60) & (audience >= 60))
    temp["scope_group"] = temp["phase0b_v07_provisional_in_scope"].map(
        {True: V08_SCOPE_GROUP_IN, False: V08_SCOPE_GROUP_PENDING}
    )

    summary_rows: list[dict] = []
    for group, part in temp.groupby("scope_group", sort=True):
        summary_rows.append({
            "scope_group": group,
            "film_count": int(len(part)),
            "critic_score_mean": float(pd.to_numeric(part["critic_score"], errors="coerce").mean()),
            "critic_score_median": float(pd.to_numeric(part["critic_score"], errors="coerce").median()),
            "audience_score_mean": float(pd.to_numeric(part["audience_score"], errors="coerce").mean()),
            "audience_score_median": float(pd.to_numeric(part["audience_score"], errors="coerce").median()),
            "score_gap_mean": float(pd.to_numeric(part["score_gap"], errors="coerce").mean()),
            "score_gap_median": float(pd.to_numeric(part["score_gap"], errors="coerce").median()),
            "polarized_60_share": float(part["polarized_60"].mean()),
        })
    group_summary = pd.DataFrame(summary_rows)

    in_scope = temp.loc[temp["phase0b_v07_provisional_in_scope"].astype(bool)]
    pending = temp.loc[~temp["phase0b_v07_provisional_in_scope"].astype(bool)]
    compare_rows: list[dict] = []
    for variable in ["critic_score", "audience_score", "score_gap"]:
        a = pd.to_numeric(in_scope[variable], errors="coerce")
        b = pd.to_numeric(pending[variable], errors="coerce")
        compare_rows.append({
            "variable": variable,
            "provisional_in_scope_mean": float(a.mean()),
            "retained_pending_review_mean": float(b.mean()),
            "mean_difference_in_minus_pending": float(a.mean() - b.mean()),
            "standardized_mean_difference_in_minus_pending": _v08_smd(a, b),
            "interpretation": "post_scope_selection_diagnostic_only_not_an_inclusion_input",
        })
    compare_rows.append({
        "variable": "polarized_60",
        "provisional_in_scope_mean": float(in_scope["polarized_60"].mean()),
        "retained_pending_review_mean": float(pending["polarized_60"].mean()),
        "mean_difference_in_minus_pending": float(
            in_scope["polarized_60"].mean() - pending["polarized_60"].mean()
        ),
        "standardized_mean_difference_in_minus_pending": _v08_smd(
            in_scope["polarized_60"].astype(float), pending["polarized_60"].astype(float)
        ),
        "interpretation": "post_scope_selection_diagnostic_only_not_an_inclusion_input",
    })
    return group_summary, pd.DataFrame(compare_rows)


def build_phase0b_v08_scope_audit(scope: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    audited = add_phase0b_v08_audit_columns(scope)
    in_scope = audited["phase0b_v07_provisional_in_scope"].astype(bool)

    grouping_specs = {
        "by_decade": "phase0b_v08_release_decade_label",
        "by_language": "phase0b_v08_original_language",
        "by_primary_genre": "phase0b_v08_primary_genre",
        "by_identity_state": "phase0b_v07_identity_state",
        "by_identity_source": "phase0b_v07_identity_source",
        "by_feature_status": "phase0b_v07_feature_status",
        "by_tmdb_release_status": "phase0b_v07_tmdb_release_status",
        "by_tmdb_theatrical_type": "phase0b_v08_tmdb_theatrical_type_bucket",
    }
    tables: dict[str, pd.DataFrame] = {
        "status_counts": phase0b_v08_scope_status_counts(audited),
        "duplicate_imdb_ids": phase0b_v08_duplicate_imdb_id_rows(audited),
    }
    for name, col in grouping_specs.items():
        if col in audited.columns:
            tables[name] = phase0b_v08_group_scope_rates(audited, col)
        else:
            tables[name] = pd.DataFrame(
                columns=[
                    "grouping_variable", "group_value", "seed_rows",
                    "provisional_in_scope_rows", "retained_pending_review_rows",
                    "provisional_in_scope_rate", "share_of_seed",
                ]
            )
    target_group, target_compare = phase0b_v08_target_selection_diagnostics(audited)
    tables["target_group_summary"] = target_group
    tables["target_selection_comparison"] = target_compare

    duplicate_table = tables["duplicate_imdb_ids"]
    duplicate_id_count = (
        int(duplicate_table["phase0b_v07_working_imdb_id"].nunique())
        if not duplicate_table.empty and "phase0b_v07_working_imdb_id" in duplicate_table.columns
        else 0
    )
    summary = {
        "phase": "0B_provisional_scope_audit_and_selection_diagnostics_v0.8",
        "seed_rows": int(len(audited)),
        "provisional_in_scope_rows": int(in_scope.sum()),
        "retained_pending_review_rows": int((~in_scope).sum()),
        "provisional_in_scope_rate": float(in_scope.mean()),
        "scope_assignment_copied_from_v07_without_reclassification": True,
        "scope_is_final": False,
        "final_thesis_exclusions_made": 0,
        "duplicate_working_imdb_ids": duplicate_id_count,
        "duplicate_rt_rows_involved": int(len(duplicate_table)),
        "target_scores_used_to_define_scope": False,
        "target_scores_used_post_hoc_for_selection_diagnostics": True,
        "selection_diagnostic_semantics": (
            "descriptive_association_only; differences may reflect external-database coverage, "
            "identity resolution, release documentation, historical era, or other selection mechanisms"
        ),
        "next_stage": "Phase_1A_provisional_metadata_enrichment_after_review_of_v0.8_diagnostics",
    }
    return audited, tables, summary

# ---------------------------------------------------------------------------
# Phase 0B v0.8.2 — audit corrections, genre repair, identity override
# ---------------------------------------------------------------------------

V082_CORRECTION_VERSION = "v0.8.2"
V082_REQUIRED_OVERRIDE_COLUMNS = {
    "film_id",
    "prior_working_imdb_id",
    "corrected_imdb_id",
    "correction_reason",
    "evidence_url_1",
    "evidence_url_2",
    "reviewed_by",
    "review_date",
    "correction_version",
}


def attach_phase0_genre_for_v082(scope: pd.DataFrame, phase0: pd.DataFrame) -> pd.DataFrame:
    """Attach canonical RT genre to a scope table with a strict film_id join.

    v0.7 did not carry `genres_raw`, which caused the v0.8 genre diagnostic to
    collapse to `<missing>`. Genre is non-target metadata and is attached here from
    the already-frozen canonical Phase 0 cohort. No scope decision is recomputed.
    """
    required_scope = {"film_id"}
    required_phase0 = {"film_id", "genres_raw"}
    missing_scope = required_scope - set(scope.columns)
    missing_phase0 = required_phase0 - set(phase0.columns)
    if missing_scope:
        raise ValueError(f"v0.8.2 scope table missing merge columns: {sorted(missing_scope)}")
    if missing_phase0:
        raise ValueError(f"v0.8.2 canonical Phase 0 source missing columns: {sorted(missing_phase0)}")
    if scope["film_id"].isna().any() or not scope["film_id"].is_unique:
        raise ValueError("v0.8.2 genre join requires unique, non-null scope film_id values")
    if phase0["film_id"].isna().any() or not phase0["film_id"].is_unique:
        raise ValueError("v0.8.2 genre join requires unique, non-null Phase 0 film_id values")

    canonical = phase0[["film_id", "genres_raw"]].copy()
    out = scope.copy()
    if "genres_raw" in out.columns:
        check = out[["film_id", "genres_raw"]].merge(
            canonical,
            on="film_id",
            how="left",
            validate="one_to_one",
            suffixes=("_scope", "_phase0"),
            indicator=True,
        )
        if not check["_merge"].eq("both").all():
            ids = check.loc[check["_merge"].ne("both"), "film_id"].astype(str).head(10).tolist()
            raise ValueError(f"v0.8.2 scope contains film_id values absent from canonical Phase 0: {ids}")
        left = check["genres_raw_scope"].astype("string").fillna("").str.strip()
        right = check["genres_raw_phase0"].astype("string").fillna("").str.strip()
        if not left.eq(right).all():
            ids = check.loc[~left.eq(right), "film_id"].astype(str).head(10).tolist()
            raise ValueError(f"v0.8.2 pre-existing genres_raw disagrees with canonical Phase 0: {ids}")
        return out

    merged = out.merge(canonical, on="film_id", how="left", validate="one_to_one", indicator=True)
    if len(merged) != len(scope):
        raise AssertionError("v0.8.2 canonical genre join changed row count")
    if not merged["_merge"].eq("both").all():
        ids = merged.loc[merged["_merge"].ne("both"), "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"v0.8.2 scope contains film_id values absent from canonical Phase 0: {ids}")
    return merged.drop(columns=["_merge"])


def validate_phase0b_v082_identity_overrides(
    scope: pd.DataFrame, overrides: pd.DataFrame
) -> pd.DataFrame:
    """Validate a small, explicit correction ledger against frozen v0.7 identities.

    The historical v0.7 ID is never overwritten. Each override must name the exact
    prior ID expected in the frozen artifact, a corrected IMDb tconst, a reason, two
    evidence URLs, reviewer/date fields, and the correction version.
    """
    if "film_id" not in scope.columns or "phase0b_v07_working_imdb_id" not in scope.columns:
        raise ValueError("v0.8.2 override validation requires v0.7 film_id and working IMDb ID")
    missing = V082_REQUIRED_OVERRIDE_COLUMNS - set(overrides.columns)
    if missing:
        raise ValueError(f"v0.8.2 identity override file missing columns: {sorted(missing)}")
    if scope["film_id"].isna().any() or not scope["film_id"].is_unique:
        raise ValueError("v0.8.2 override validation requires unique, non-null scope film_id values")
    if overrides["film_id"].isna().any() or overrides["film_id"].astype(str).str.strip().eq("").any():
        raise ValueError("v0.8.2 identity overrides require nonblank film_id")
    if overrides["film_id"].duplicated().any():
        raise ValueError("v0.8.2 identity overrides may contain at most one row per film_id")

    out = overrides.copy()
    for col in V082_REQUIRED_OVERRIDE_COLUMNS:
        out[col] = out[col].fillna("").astype(str).str.strip()
    blank_required = [
        "prior_working_imdb_id", "corrected_imdb_id", "correction_reason",
        "evidence_url_1", "evidence_url_2", "reviewed_by", "review_date", "correction_version",
    ]
    for col in blank_required:
        if out[col].eq("").any():
            raise ValueError(f"v0.8.2 identity overrides require nonblank {col}")
    if not out["prior_working_imdb_id"].str.fullmatch(r"tt\d+").all():
        raise ValueError("v0.8.2 prior_working_imdb_id must be IMDb tconst values")
    if not out["corrected_imdb_id"].str.fullmatch(r"tt\d+").all():
        raise ValueError("v0.8.2 corrected_imdb_id must be IMDb tconst values")
    if out["prior_working_imdb_id"].eq(out["corrected_imdb_id"]).any():
        raise ValueError("v0.8.2 corrected IMDb ID must differ from prior working IMDb ID")
    if not out["correction_version"].eq(V082_CORRECTION_VERSION).all():
        raise ValueError(f"v0.8.2 correction_version must equal {V082_CORRECTION_VERSION}")
    if not out["review_date"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
        raise ValueError("v0.8.2 review_date must use YYYY-MM-DD")
    for col in ("evidence_url_1", "evidence_url_2"):
        if not out[col].str.match(r"https?://", case=False).all():
            raise ValueError(f"v0.8.2 {col} must contain http(s) URLs")

    current = scope[["film_id", "phase0b_v07_working_imdb_id"]].copy()
    check = out.merge(current, on="film_id", how="left", validate="one_to_one", indicator=True)
    if not check["_merge"].eq("both").all():
        ids = check.loc[check["_merge"].ne("both"), "film_id"].astype(str).tolist()
        raise ValueError(f"v0.8.2 override film_id not found in v0.7 scope: {ids}")
    actual = check["phase0b_v07_working_imdb_id"].fillna("").astype(str).str.strip()
    expected = check["prior_working_imdb_id"]
    if not actual.eq(expected).all():
        bad = check.loc[~actual.eq(expected), ["film_id", "prior_working_imdb_id", "phase0b_v07_working_imdb_id"]]
        raise ValueError(
            "v0.8.2 override prior_working_imdb_id does not match frozen v0.7 identity: "
            + bad.to_dict("records").__repr__()
        )
    return out.sort_values("film_id", kind="stable").reset_index(drop=True)


def _v082_feature_from_metadata(row: pd.Series, *, feature_minutes: int = 40) -> tuple[str, bool]:
    title_type = row.get("imdb_title_type")
    title_type = "" if title_type is None or pd.isna(title_type) else str(title_type).strip()
    imdb_runtime = pd.to_numeric(row.get("imdb_runtime_minutes"), errors="coerce")
    rt_runtime = pd.to_numeric(row.get("runtime_minutes"), errors="coerce")
    if not title_type:
        return "review_imdb_basics_missing", False
    if title_type != "movie":
        return "review_non_movie_imdb_title_type", False
    if pd.notna(imdb_runtime):
        if float(imdb_runtime) > feature_minutes:
            return "feature_confirmed_imdb_movie_gt40", True
        return "review_imdb_movie_runtime_le40", False
    if pd.notna(rt_runtime):
        if float(rt_runtime) > feature_minutes:
            return "feature_provisional_rt_runtime_fallback_gt40", True
        return "review_rt_runtime_fallback_le40", False
    return "review_runtime_missing_both_sources", False


def _v082_scope_status(has_id: bool, feature_ok: bool, release_status: object) -> str:
    if not has_id:
        return "identity_pending"
    if not feature_ok:
        return "feature_scope_review"
    if release_status is None or pd.isna(release_status) or not str(release_status).strip():
        return "tmdb_evidence_not_fetched"
    release_status = str(release_status)
    if release_status == "tmdb_unmatched":
        return "tmdb_mapping_unmatched_review"
    if release_status == "tmdb_ambiguous_multiple_movie_results":
        return "tmdb_mapping_ambiguous_review"
    if release_status in {"us_release_entries_but_no_tmdb_type_2_or_3", "no_us_release_entries_in_tmdb_payload"}:
        return "us_theatrical_not_documented_in_tmdb_review"
    if release_status == "tmdb_release_payload_missing":
        return "tmdb_release_payload_retry"
    if release_status == "us_theatrical_documented_tmdb_type_2_or_3":
        return "provisional_in_scope"
    return "tmdb_evidence_not_fetched"


def build_phase0b_v082_effective_scope(
    v07_scope: pd.DataFrame,
    overrides: pd.DataFrame,
    override_imdb_metadata: pd.DataFrame,
    override_tmdb_evidence: pd.DataFrame,
    *,
    feature_minutes: int = 40,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply documented identity corrections without mutating historical v0.7 fields.

    Non-overridden rows must retain their v0.7 scope decision exactly. Only rows in
    the validated correction ledger may receive a new effective identity and have the
    existing feature/U.S.-theatrical rule reapplied using evidence for that identity.
    """
    required = {
        "film_id", "phase0b_v07_working_imdb_id", "phase0b_v07_identity_source",
        "phase0b_v07_feature_status", "phase0b_v07_feature_usable_provisionally",
        "phase0b_v07_tmdb_release_status", "phase0b_v07_provisional_scope_status",
        "phase0b_v07_provisional_in_scope", "runtime_minutes",
    }
    missing = required - set(v07_scope.columns)
    if missing:
        raise ValueError(f"v0.8.2 effective scope missing v0.7 columns: {sorted(missing)}")
    validated = validate_phase0b_v082_identity_overrides(v07_scope, overrides)
    corrected_ids = set(validated["corrected_imdb_id"].astype(str))

    meta_required = {
        "imdb_id", "imdb_title_type", "imdb_primary_title", "imdb_original_title",
        "imdb_start_year", "imdb_runtime_minutes", "imdb_genres",
    }
    if corrected_ids:
        meta_missing = meta_required - set(override_imdb_metadata.columns)
        if meta_missing:
            raise ValueError(f"v0.8.2 override IMDb metadata missing columns: {sorted(meta_missing)}")
        meta = override_imdb_metadata.copy()
        if meta["imdb_id"].duplicated().any():
            raise ValueError("v0.8.2 override IMDb metadata must be unique by imdb_id")
        missing_meta = corrected_ids - set(meta["imdb_id"].dropna().astype(str))
        if missing_meta:
            raise ValueError(f"v0.8.2 corrected IMDb IDs absent from title.basics: {sorted(missing_meta)}")
    else:
        meta = pd.DataFrame(columns=sorted(meta_required))

    if corrected_ids:
        if "imdb_id" not in override_tmdb_evidence.columns or "phase0b_v07_tmdb_release_status" not in override_tmdb_evidence.columns:
            raise ValueError("v0.8.2 override TMDB evidence requires imdb_id and release status")
        ev = override_tmdb_evidence.copy()
        if ev["imdb_id"].duplicated().any():
            raise ValueError("v0.8.2 override TMDB evidence must be unique by imdb_id")
        missing_ev = corrected_ids - set(ev["imdb_id"].dropna().astype(str))
        if missing_ev:
            raise ValueError(
                "v0.8.2 corrected IMDb IDs lack TMDB evidence; run "
                "scripts/fetch_phase0b_v082_override_tmdb_evidence.py first: "
                + repr(sorted(missing_ev))
            )
    else:
        ev = pd.DataFrame(columns=["imdb_id", "phase0b_v07_tmdb_release_status"])

    out = v07_scope.copy()
    # Historical v0.7 columns remain untouched. v0.8.2 fields are the effective layer.
    out["phase0b_v082_identity_override_applied"] = False
    out["phase0b_v082_prior_working_imdb_id"] = pd.NA
    out["phase0b_v082_effective_imdb_id"] = out["phase0b_v07_working_imdb_id"]
    out["phase0b_v082_identity_source"] = out["phase0b_v07_identity_source"]
    out["phase0b_v082_effective_imdb_url"] = out["phase0b_v082_effective_imdb_id"].map(
        lambda x: f"https://www.imdb.com/title/{str(x).strip()}/"
        if x is not None and not pd.isna(x) and str(x).strip() else ""
    )
    out["phase0b_v082_correction_reason"] = ""
    out["phase0b_v082_evidence_url_1"] = ""
    out["phase0b_v082_evidence_url_2"] = ""
    out["phase0b_v082_reviewed_by"] = ""
    out["phase0b_v082_review_date"] = ""

    # Effective IMDb metadata initially mirrors v0.7 evidence.
    mapping = {
        "imdb_title_type": "phase0b_v082_imdb_title_type",
        "imdb_primary_title": "phase0b_v082_imdb_primary_title",
        "imdb_original_title": "phase0b_v082_imdb_original_title",
        "imdb_start_year": "phase0b_v082_imdb_start_year",
        "imdb_runtime_minutes": "phase0b_v082_imdb_runtime_minutes",
        "imdb_genres": "phase0b_v082_imdb_genres",
    }
    for src, dst in mapping.items():
        out[dst] = out[src] if src in out.columns else pd.NA

    out["phase0b_v082_feature_status"] = out["phase0b_v07_feature_status"]
    out["phase0b_v082_feature_usable_provisionally"] = out[
        "phase0b_v07_feature_usable_provisionally"
    ].fillna(False).astype(bool)

    tmdb_map = {
        "tmdb_movie_id": "phase0b_v082_tmdb_movie_id",
        "tmdb_find_movie_result_count": "phase0b_v082_tmdb_find_movie_result_count",
        "tmdb_us_release_entry_count": "phase0b_v082_tmdb_us_release_entry_count",
        "tmdb_us_theatrical_release_count": "phase0b_v082_tmdb_us_theatrical_release_count",
        "tmdb_us_limited_theatrical_count": "phase0b_v082_tmdb_us_limited_theatrical_count",
        "tmdb_us_wide_theatrical_count": "phase0b_v082_tmdb_us_wide_theatrical_count",
        "tmdb_first_us_theatrical_date": "phase0b_v082_tmdb_first_us_theatrical_date",
        "tmdb_us_theatrical_dates": "phase0b_v082_tmdb_us_theatrical_dates",
        "phase0b_v07_tmdb_release_status": "phase0b_v082_tmdb_release_status",
        "tmdb_retrieved_at_utc": "phase0b_v082_tmdb_retrieved_at_utc",
    }
    for src, dst in tmdb_map.items():
        out[dst] = out[src] if src in out.columns else pd.NA

    out["phase0b_v082_provisional_scope_status"] = out["phase0b_v07_provisional_scope_status"]
    out["phase0b_v082_provisional_in_scope"] = out["phase0b_v07_provisional_in_scope"].astype(bool)
    out["phase0b_v082_scope_is_final"] = False
    out["phase0b_v082_scope_version"] = V082_CORRECTION_VERSION

    meta_index = meta.set_index("imdb_id", drop=False) if not meta.empty else pd.DataFrame()
    ev_index = ev.set_index("imdb_id", drop=False) if not ev.empty else pd.DataFrame()

    for rec in validated.to_dict("records"):
        film_id = rec["film_id"]
        corrected = rec["corrected_imdb_id"]
        mask = out["film_id"].astype(str).eq(film_id)
        if int(mask.sum()) != 1:
            raise AssertionError(f"v0.8.2 expected exactly one scope row for {film_id}")
        idx = out.index[mask][0]
        out.at[idx, "phase0b_v082_identity_override_applied"] = True
        out.at[idx, "phase0b_v082_prior_working_imdb_id"] = rec["prior_working_imdb_id"]
        out.at[idx, "phase0b_v082_effective_imdb_id"] = corrected
        out.at[idx, "phase0b_v082_identity_source"] = "v082_documented_identity_override"
        out.at[idx, "phase0b_v082_effective_imdb_url"] = f"https://www.imdb.com/title/{corrected}/"
        out.at[idx, "phase0b_v082_correction_reason"] = rec["correction_reason"]
        out.at[idx, "phase0b_v082_evidence_url_1"] = rec["evidence_url_1"]
        out.at[idx, "phase0b_v082_evidence_url_2"] = rec["evidence_url_2"]
        out.at[idx, "phase0b_v082_reviewed_by"] = rec["reviewed_by"]
        out.at[idx, "phase0b_v082_review_date"] = rec["review_date"]

        m = meta_index.loc[corrected]
        if isinstance(m, pd.DataFrame):
            raise ValueError(f"v0.8.2 duplicate title.basics rows for {corrected}")
        for src, dst in mapping.items():
            out.at[idx, dst] = m.get(src, pd.NA)
        feature_row = pd.Series({
            "imdb_title_type": m.get("imdb_title_type", pd.NA),
            "imdb_runtime_minutes": m.get("imdb_runtime_minutes", pd.NA),
            "runtime_minutes": out.at[idx, "runtime_minutes"],
        })
        feature_status, feature_ok = _v082_feature_from_metadata(
            feature_row, feature_minutes=feature_minutes
        )
        out.at[idx, "phase0b_v082_feature_status"] = feature_status
        out.at[idx, "phase0b_v082_feature_usable_provisionally"] = bool(feature_ok)

        e = ev_index.loc[corrected]
        if isinstance(e, pd.DataFrame):
            raise ValueError(f"v0.8.2 duplicate TMDB evidence rows for {corrected}")
        for src, dst in tmdb_map.items():
            if src in e.index:
                out.at[idx, dst] = e.get(src, pd.NA)
        release_status = e.get("phase0b_v07_tmdb_release_status", pd.NA)
        scope_status = _v082_scope_status(True, bool(feature_ok), release_status)
        out.at[idx, "phase0b_v082_provisional_scope_status"] = scope_status
        out.at[idx, "phase0b_v082_provisional_in_scope"] = scope_status == "provisional_in_scope"

    override_mask = out["phase0b_v082_identity_override_applied"].astype(bool)
    non_override = ~override_mask
    if not (
        out.loc[non_override, "phase0b_v082_effective_imdb_id"].astype("string").fillna("").to_numpy()
        == out.loc[non_override, "phase0b_v07_working_imdb_id"].astype("string").fillna("").to_numpy()
    ).all():
        raise AssertionError("v0.8.2 changed a non-overridden working IMDb identity")
    if not (
        out.loc[non_override, "phase0b_v082_provisional_in_scope"].astype(bool).to_numpy()
        == out.loc[non_override, "phase0b_v07_provisional_in_scope"].astype(bool).to_numpy()
    ).all():
        raise AssertionError("v0.8.2 changed a non-overridden v0.7 scope decision")

    out["phase0b_v082_scope_changed_from_v07"] = (
        out["phase0b_v082_provisional_in_scope"].astype(bool)
        != out["phase0b_v07_provisional_in_scope"].astype(bool)
    )
    out["phase0b_v082_identity_changed_from_v07"] = (
        out["phase0b_v082_effective_imdb_id"].astype("string").fillna("")
        != out["phase0b_v07_working_imdb_id"].astype("string").fillna("")
    )

    audit_cols = [
        "film_id", "title", "release_date_theaters",
        "phase0b_v07_working_imdb_id", "phase0b_v082_effective_imdb_id",
        "phase0b_v082_identity_override_applied", "phase0b_v082_correction_reason",
        "phase0b_v082_evidence_url_1", "phase0b_v082_evidence_url_2",
        "phase0b_v07_feature_status", "phase0b_v082_feature_status",
        "phase0b_v07_tmdb_release_status", "phase0b_v082_tmdb_release_status",
        "phase0b_v07_provisional_scope_status", "phase0b_v082_provisional_scope_status",
        "phase0b_v07_provisional_in_scope", "phase0b_v082_provisional_in_scope",
        "phase0b_v082_scope_changed_from_v07",
    ]
    correction_audit = out.loc[override_mask, [c for c in audit_cols if c in out.columns]].copy()

    summary = {
        "phase": "0B_audit_corrections_genre_repair_identity_override_v0.8.2",
        "seed_rows": int(len(out)),
        "identity_overrides_applied": int(override_mask.sum()),
        "non_override_rows_preserved": int(non_override.sum()),
        "non_override_scope_changes": int((
            out.loc[non_override, "phase0b_v082_provisional_in_scope"].astype(bool)
            != out.loc[non_override, "phase0b_v07_provisional_in_scope"].astype(bool)
        ).sum()),
        "scope_changes_due_to_documented_overrides": int(out["phase0b_v082_scope_changed_from_v07"].sum()),
        "provisional_in_scope_rows": int(out["phase0b_v082_provisional_in_scope"].sum()),
        "retained_pending_review_rows": int((~out["phase0b_v082_provisional_in_scope"].astype(bool)).sum()),
        "scope_is_final": False,
        "final_thesis_exclusions_made": 0,
        "target_scores_used_to_apply_identity_overrides": False,
        "target_scores_used_to_define_scope": False,
        "historical_v07_identity_columns_mutated": False,
    }
    return out, correction_audit, summary


def _v082_tmdb_theatrical_type_bucket(row: pd.Series) -> str:
    limited = pd.to_numeric(row.get("phase0b_v082_tmdb_us_limited_theatrical_count"), errors="coerce")
    wide = pd.to_numeric(row.get("phase0b_v082_tmdb_us_wide_theatrical_count"), errors="coerce")
    if pd.isna(limited) and pd.isna(wide):
        return "tmdb_evidence_unavailable"
    limited = 0 if pd.isna(limited) else int(limited)
    wide = 0 if pd.isna(wide) else int(wide)
    if limited > 0 and wide > 0:
        return "both_type_2_limited_and_type_3_theatrical"
    if limited > 0:
        return "type_2_limited_only"
    if wide > 0:
        return "type_3_theatrical_only"
    return "no_type_2_or_3_documented"


def add_phase0b_v082_audit_columns(scope: pd.DataFrame) -> pd.DataFrame:
    required = {
        "film_id", "release_date_theaters", "genres_raw", "original_language_raw",
        "critic_score", "audience_score", "phase0b_v082_provisional_in_scope",
        "phase0b_v082_provisional_scope_status",
    }
    missing = required - set(scope.columns)
    if missing:
        raise ValueError(f"v0.8.2 scope audit missing columns: {sorted(missing)}")
    if scope["film_id"].isna().any() or not scope["film_id"].is_unique:
        raise ValueError("v0.8.2 scope audit requires unique, non-null film_id values")

    out = scope.copy()
    flag = out["phase0b_v082_provisional_in_scope"].astype(bool)
    status_flag = out["phase0b_v082_provisional_scope_status"].astype("string").eq("provisional_in_scope")
    if not (flag.to_numpy() == status_flag.fillna(False).to_numpy()).all():
        raise ValueError("v0.8.2 found inconsistent effective scope status/flag values")
    out["phase0b_v082_scope_group"] = V08_SCOPE_GROUP_PENDING
    out.loc[flag, "phase0b_v082_scope_group"] = V08_SCOPE_GROUP_IN
    dates = pd.to_datetime(out["release_date_theaters"], errors="coerce")
    years = pd.to_numeric(out.get("release_year", dates.dt.year), errors="coerce").fillna(dates.dt.year)
    out["phase0b_v082_release_decade"] = ((years // 10) * 10).astype("Int64")
    out["phase0b_v082_release_decade_label"] = out["phase0b_v082_release_decade"].map(
        lambda x: f"{int(x)}s" if x is not None and not pd.isna(x) else "<missing>"
    )
    out["phase0b_v082_primary_genre"] = out["genres_raw"].map(_v08_primary_genre)
    out["phase0b_v082_original_language"] = out["original_language_raw"].map(_v08_clean_group_value)
    out["phase0b_v082_tmdb_theatrical_type_bucket"] = out.apply(
        _v082_tmdb_theatrical_type_bucket, axis=1
    )
    out["phase0b_v082_audit_version"] = V082_CORRECTION_VERSION
    out["phase0b_v082_audit_only"] = True
    return out


def phase0b_v082_group_scope_rates(audited: pd.DataFrame, group_col: str) -> pd.DataFrame:
    temp = audited.copy()
    temp["phase0b_v07_provisional_in_scope"] = temp["phase0b_v082_provisional_in_scope"].astype(bool)
    return phase0b_v08_group_scope_rates(temp, group_col)


def phase0b_v082_scope_status_counts(audited: pd.DataFrame) -> pd.DataFrame:
    status = audited["phase0b_v082_provisional_scope_status"].map(_v08_clean_group_value)
    out = status.value_counts(dropna=False).rename_axis("phase0b_v082_provisional_scope_status").reset_index(
        name="film_count"
    )
    out["share_of_seed"] = out["film_count"] / len(audited)
    out["is_provisional_in_scope_status"] = out["phase0b_v082_provisional_scope_status"].eq(
        V08_SCOPE_GROUP_IN
    )
    return out


def phase0b_v082_duplicate_imdb_id_rows(audited: pd.DataFrame) -> pd.DataFrame:
    id_col = "phase0b_v082_effective_imdb_id"
    ids = audited[id_col].astype("string")
    valid = ids.notna() & ids.str.strip().ne("")
    counts = ids.loc[valid].value_counts()
    duplicate_ids = set(counts.loc[counts.gt(1)].index.astype(str))
    if not duplicate_ids:
        return pd.DataFrame(columns=[id_col, "duplicate_rt_row_count", "film_id"])
    keep = audited.loc[ids.astype(str).isin(duplicate_ids)].copy()
    keep["duplicate_rt_row_count"] = keep[id_col].astype(str).map(counts.to_dict()).astype("Int64")
    preferred = [
        id_col, "duplicate_rt_row_count", "film_id", "title", "release_date_theaters",
        "phase0b_v082_identity_source", "phase0b_v082_provisional_scope_status",
        "phase0b_v082_provisional_in_scope",
    ]
    cols = [c for c in preferred if c in keep.columns] + [c for c in keep.columns if c not in preferred]
    return keep[cols].sort_values([id_col, "film_id"], kind="stable").reset_index(drop=True)


def phase0b_v082_target_selection_diagnostics(audited: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    temp = audited.copy()
    temp["phase0b_v07_provisional_in_scope"] = temp["phase0b_v082_provisional_in_scope"].astype(bool)
    return phase0b_v08_target_selection_diagnostics(temp)


def build_phase0b_v082_scope_audit(
    effective_scope_with_targets: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict]:
    audited = add_phase0b_v082_audit_columns(effective_scope_with_targets)
    in_scope = audited["phase0b_v082_provisional_in_scope"].astype(bool)
    grouping_specs = {
        "by_decade": "phase0b_v082_release_decade_label",
        "by_language": "phase0b_v082_original_language",
        "by_primary_genre": "phase0b_v082_primary_genre",
        "by_identity_state": "phase0b_v07_identity_state",
        "by_identity_source": "phase0b_v082_identity_source",
        "by_feature_status": "phase0b_v082_feature_status",
        "by_tmdb_release_status": "phase0b_v082_tmdb_release_status",
        "by_tmdb_theatrical_type": "phase0b_v082_tmdb_theatrical_type_bucket",
    }
    tables: dict[str, pd.DataFrame] = {
        "status_counts": phase0b_v082_scope_status_counts(audited),
        "duplicate_imdb_ids": phase0b_v082_duplicate_imdb_id_rows(audited),
    }
    for name, col in grouping_specs.items():
        tables[name] = phase0b_v082_group_scope_rates(audited, col)
    target_group, target_compare = phase0b_v082_target_selection_diagnostics(audited)
    tables["target_group_summary"] = target_group
    tables["target_selection_comparison"] = target_compare

    dup = tables["duplicate_imdb_ids"]
    duplicate_id_count = int(dup["phase0b_v082_effective_imdb_id"].nunique()) if not dup.empty else 0
    genre_missing = int(audited["phase0b_v082_primary_genre"].eq("<missing>").sum())
    summary = {
        "phase": "0B_audit_corrections_genre_repair_identity_override_v0.8.2",
        "seed_rows": int(len(audited)),
        "provisional_in_scope_rows": int(in_scope.sum()),
        "retained_pending_review_rows": int((~in_scope).sum()),
        "provisional_in_scope_rate": float(in_scope.mean()),
        "scope_is_final": False,
        "final_thesis_exclusions_made": 0,
        "identity_overrides_applied": int(audited["phase0b_v082_identity_override_applied"].sum()),
        "scope_changes_from_v07": int(audited["phase0b_v082_scope_changed_from_v07"].sum()),
        "non_override_scope_changes": int(audited.loc[
            ~audited["phase0b_v082_identity_override_applied"].astype(bool),
            "phase0b_v082_scope_changed_from_v07",
        ].sum()),
        "duplicate_effective_imdb_ids": duplicate_id_count,
        "duplicate_rt_rows_involved": int(len(dup)),
        "primary_genre_missing_rows": genre_missing,
        "primary_genre_nonmissing_rows": int(len(audited) - genre_missing),
        "genre_source": "canonical_phase0_genres_raw_strict_film_id_join",
        "target_scores_used_to_define_scope": False,
        "target_scores_used_to_apply_identity_overrides": False,
        "target_scores_used_post_hoc_for_selection_diagnostics": True,
        "selection_diagnostic_semantics": (
            "descriptive_association_only; differences may reflect external-database coverage, "
            "identity resolution, release documentation, historical era, or other selection mechanisms"
        ),
        "next_stage": "Phase_1A_provisional_metadata_enrichment_baseline",
    }
    return audited, tables, summary

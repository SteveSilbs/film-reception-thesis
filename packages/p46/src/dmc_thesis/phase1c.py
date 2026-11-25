from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .labels import add_gap_sensitivity_columns, add_target_columns
from .phase1a import assert_phase1a_v01_target_free_columns

PHASE1C_V01_VERSION = "modeling_design_temporal_split_preflight_v0.1.1"
PHASE1C_V01_EXPECTED_ROWS = 13_180

PRIMARY_GAP_THRESHOLD = 10
POSITIVE_SCORE_THRESHOLD = 60
SENSITIVITY_GAP_THRESHOLDS = (5, 15)

PRIMARY_GAP_CLASSES = ("critic_higher", "similar_reception", "audience_higher")

# The split is predeclared. Candidate alternatives are diagnostic only; they never
# compete on model performance and the builder will not silently switch to one.
PREFERRED_SPLIT_ID = "preferred_2015_2018_validation_2019_2023_test"
TEMPORAL_SPLIT_CANDIDATES = (
    {
        "split_id": "alternative_2013_2017_validation_2018_2023_test",
        "train_start_year": 1970,
        "train_end_year": 2012,
        "validation_start_year": 2013,
        "validation_end_year": 2017,
        "test_start_year": 2018,
        "test_end_year": 2023,
        "preferred": False,
    },
    {
        "split_id": "alternative_2014_2018_validation_2019_2023_test",
        "train_start_year": 1970,
        "train_end_year": 2013,
        "validation_start_year": 2014,
        "validation_end_year": 2018,
        "test_start_year": 2019,
        "test_end_year": 2023,
        "preferred": False,
    },
    {
        "split_id": PREFERRED_SPLIT_ID,
        "train_start_year": 1970,
        "train_end_year": 2014,
        "validation_start_year": 2015,
        "validation_end_year": 2018,
        "test_start_year": 2019,
        "test_end_year": 2023,
        "preferred": True,
    },
    {
        "split_id": "alternative_2016_2019_validation_2020_2023_test",
        "train_start_year": 1970,
        "train_end_year": 2015,
        "validation_start_year": 2016,
        "validation_end_year": 2019,
        "test_start_year": 2020,
        "test_end_year": 2023,
        "preferred": False,
    },
)

PREFERRED_SPLIT_ADEQUACY = {
    "min_train_rows": 7_000,
    "min_validation_rows": 800,
    "min_test_rows": 800,
    "min_train_rows_per_primary_class": 500,
    "min_validation_rows_per_primary_class": 100,
    "min_test_rows_per_primary_class": 100,
    "min_validation_polarized_rows": 100,
    "min_validation_not_polarized_rows": 100,
    "min_test_polarized_rows": 100,
    "min_test_not_polarized_rows": 100,
}

# Expanding-window folds live entirely inside the frozen 1970-2014 training era.
INNER_TEMPORAL_FOLDS = (
    {
        "fold_id": "inner_1",
        "train_start_year": 1970,
        "train_end_year": 1999,
        "validation_start_year": 2000,
        "validation_end_year": 2004,
    },
    {
        "fold_id": "inner_2",
        "train_start_year": 1970,
        "train_end_year": 2004,
        "validation_start_year": 2005,
        "validation_end_year": 2008,
    },
    {
        "fold_id": "inner_3",
        "train_start_year": 1970,
        "train_end_year": 2008,
        "validation_start_year": 2009,
        "validation_end_year": 2011,
    },
    {
        "fold_id": "inner_4",
        "train_start_year": 1970,
        "train_end_year": 2011,
        "validation_start_year": 2012,
        "validation_end_year": 2014,
    },
)


TARGET_COLUMNS = (
    "critic_score",
    "audience_score",
    "score_gap",
    "gap_direction_class",
    "gap_direction_t5",
    "gap_direction_t15",
    "polarity_class",
    "polarization_direction",
    "is_polarized",
)


def _require_unique_ids(df: pd.DataFrame, label: str) -> None:
    if "film_id" not in df.columns:
        raise ValueError(f"{label} missing film_id")
    if df["film_id"].isna().any() or not df["film_id"].is_unique:
        raise ValueError(f"{label} must contain unique, non-null film_id values")


def attach_phase1c_outcomes_v01(
    feature_candidates: pd.DataFrame,
    phase0: pd.DataFrame,
    *,
    gap_threshold: int = PRIMARY_GAP_THRESHOLD,
    positive_threshold: int = POSITIVE_SCORE_THRESHOLD,
) -> pd.DataFrame:
    """Create the outcome table without altering the target-free predictor frame.

    Outcomes are attached only after Phase 1B feature engineering has been frozen.
    The function never returns predictor columns other than identity keys.
    """
    assert_phase1a_v01_target_free_columns(feature_candidates.columns)
    _require_unique_ids(feature_candidates, "Phase 1B feature candidates")
    _require_unique_ids(phase0, "Canonical Phase 0 cohort")

    required_phase0 = {"film_id", "critic_score", "audience_score"}
    missing = required_phase0 - set(phase0.columns)
    if missing:
        raise ValueError(f"Phase 1C canonical Phase 0 cohort missing: {sorted(missing)}")

    ids = feature_candidates[["film_id", "imdb_id"]].copy()
    targets = phase0[["film_id", "critic_score", "audience_score"]].copy()
    merged = ids.merge(targets, on="film_id", how="left", validate="one_to_one")
    if len(merged) != len(ids):
        raise AssertionError("Phase 1C outcome attachment changed row count")
    if merged[["critic_score", "audience_score"]].isna().any().any():
        bad = merged.loc[
            merged[["critic_score", "audience_score"]].isna().any(axis=1), "film_id"
        ].astype(str).head(10).tolist()
        raise ValueError(f"Phase 1C target attachment missing scores for: {bad}")

    merged = add_target_columns(
        merged,
        critic_col="critic_score",
        audience_col="audience_score",
        gap_threshold=gap_threshold,
        positive_threshold=positive_threshold,
    )
    merged = add_gap_sensitivity_columns(
        merged,
        gap_col="score_gap",
        thresholds=SENSITIVITY_GAP_THRESHOLDS,
    )
    merged["phase1c_outcome_version"] = PHASE1C_V01_VERSION
    return merged.sort_values("film_id", kind="stable").reset_index(drop=True)


def build_temporal_split_assignments_v01(
    feature_candidates: pd.DataFrame,
    *,
    split_spec: dict,
) -> pd.DataFrame:
    required = {"film_id", "imdb_id", "release_date_us", "release_year_us"}
    missing = required - set(feature_candidates.columns)
    if missing:
        raise ValueError(f"Phase 1C split assignment missing columns: {sorted(missing)}")
    _require_unique_ids(feature_candidates, "Phase 1B feature candidates")

    out = feature_candidates[["film_id", "imdb_id", "release_date_us", "release_year_us"]].copy()
    out["release_date_us"] = pd.to_datetime(out["release_date_us"], errors="coerce")
    out["release_year_us"] = pd.to_numeric(out["release_year_us"], errors="coerce").astype("Int64")
    if out[["release_date_us", "release_year_us"]].isna().any().any():
        raise ValueError("Phase 1C requires complete canonical analysis release dates/years")
    study_start = pd.Timestamp("1970-01-01")
    study_end = pd.Timestamp("2023-04-12")
    outside = ~out["release_date_us"].between(study_start, study_end, inclusive="both")
    if outside.any():
        bad = out.loc[outside, ["film_id", "release_date_us"]].head(10).to_dict("records")
        raise ValueError(
            "Phase 1C analysis chronology falls outside the frozen Phase 0 study window "
            f"1970-01-01..2023-04-12: {bad}"
        )

    train = out["release_year_us"].between(
        split_spec["train_start_year"], split_spec["train_end_year"], inclusive="both"
    )
    validation = out["release_year_us"].between(
        split_spec["validation_start_year"], split_spec["validation_end_year"], inclusive="both"
    )
    test = out["release_year_us"].between(
        split_spec["test_start_year"], split_spec["test_end_year"], inclusive="both"
    )
    membership_count = train.astype(int) + validation.astype(int) + test.astype(int)
    if not membership_count.eq(1).all():
        bad = out.loc[~membership_count.eq(1), "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"Phase 1C split does not assign every film exactly once: {bad}")
    out["split"] = np.select(
        [train, validation, test], ["train", "validation", "test"], default="UNASSIGNED"
    )
    out["split_spec_id"] = split_spec["split_id"]
    out["phase1c_split_version"] = PHASE1C_V01_VERSION

    # Strict chronological boundary check at the date level, not merely year labels.
    train_max = out.loc[out["split"].eq("train"), "release_date_us"].max()
    val_min = out.loc[out["split"].eq("validation"), "release_date_us"].min()
    val_max = out.loc[out["split"].eq("validation"), "release_date_us"].max()
    test_min = out.loc[out["split"].eq("test"), "release_date_us"].min()
    if not (train_max < val_min and val_max < test_min):
        raise ValueError("Phase 1C temporal split boundaries overlap chronologically")
    return out.sort_values(["release_date_us", "film_id"], kind="stable").reset_index(drop=True)


def _primary_class_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["gap_direction_class"].value_counts(dropna=False)
    return {label: int(counts.get(label, 0)) for label in PRIMARY_GAP_CLASSES}


def evaluate_split_spec_v01(
    feature_candidates: pd.DataFrame,
    outcomes: pd.DataFrame,
    split_spec: dict,
) -> dict[str, object]:
    assignments = build_temporal_split_assignments_v01(feature_candidates, split_spec=split_spec)
    joined = assignments.merge(
        outcomes[["film_id", "gap_direction_class", "is_polarized", "score_gap"]],
        on="film_id",
        how="left",
        validate="one_to_one",
    )
    rec: dict[str, object] = {
        "split_id": split_spec["split_id"],
        "preferred": bool(split_spec.get("preferred", False)),
        "train_years": f"{split_spec['train_start_year']}-{split_spec['train_end_year']}",
        "validation_years": f"{split_spec['validation_start_year']}-{split_spec['validation_end_year']}",
        "test_years": f"{split_spec['test_start_year']}-{split_spec['test_end_year']}",
    }
    for split in ["train", "validation", "test"]:
        part = joined.loc[joined["split"].eq(split)]
        rec[f"{split}_rows"] = int(len(part))
        counts = _primary_class_counts(part)
        for label, n in counts.items():
            rec[f"{split}_{label}_rows"] = n
        rec[f"{split}_polarized_rows"] = int(part["is_polarized"].astype(bool).sum())
        rec[f"{split}_not_polarized_rows"] = int((~part["is_polarized"].astype(bool)).sum())
        rec[f"{split}_score_gap_mean"] = float(pd.to_numeric(part["score_gap"], errors="coerce").mean())
        rec[f"{split}_score_gap_sd"] = float(pd.to_numeric(part["score_gap"], errors="coerce").std(ddof=1))
    return rec


def preferred_split_adequacy_v01(record: dict[str, object]) -> tuple[bool, list[str]]:
    c = PREFERRED_SPLIT_ADEQUACY
    failures: list[str] = []
    checks = [
        ("train_rows", c["min_train_rows"]),
        ("validation_rows", c["min_validation_rows"]),
        ("test_rows", c["min_test_rows"]),
    ]
    for key, minimum in checks:
        if int(record[key]) < int(minimum):
            failures.append(f"{key}<{minimum}")
    for split, minimum_key in [
        ("train", "min_train_rows_per_primary_class"),
        ("validation", "min_validation_rows_per_primary_class"),
        ("test", "min_test_rows_per_primary_class"),
    ]:
        minimum = int(c[minimum_key])
        for label in PRIMARY_GAP_CLASSES:
            key = f"{split}_{label}_rows"
            if int(record[key]) < minimum:
                failures.append(f"{key}<{minimum}")
    for key in [
        "validation_polarized_rows",
        "validation_not_polarized_rows",
        "test_polarized_rows",
        "test_not_polarized_rows",
    ]:
        minimum = int(c[f"min_{key}"])
        if int(record[key]) < minimum:
            failures.append(f"{key}<{minimum}")
    return len(failures) == 0, failures


def build_split_candidate_diagnostics_v01(
    feature_candidates: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    rows = [evaluate_split_spec_v01(feature_candidates, outcomes, spec) for spec in TEMPORAL_SPLIT_CANDIDATES]
    out = pd.DataFrame(rows)
    preferred_mask = out["split_id"].eq(PREFERRED_SPLIT_ID)
    if preferred_mask.sum() != 1:
        raise AssertionError("Phase 1C preferred split must appear exactly once")
    ok, failures = preferred_split_adequacy_v01(out.loc[preferred_mask].iloc[0].to_dict())
    out["passes_frozen_adequacy"] = False
    out.loc[preferred_mask, "passes_frozen_adequacy"] = ok
    out["adequacy_failures"] = "not_evaluated_for_selection"
    out.loc[preferred_mask, "adequacy_failures"] = "" if ok else ";".join(failures)
    return out


def split_target_summary_v01(
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    joined = assignments.merge(outcomes, on=["film_id", "imdb_id"], how="left", validate="one_to_one")
    gap_rows: list[dict[str, object]] = []
    pol_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    for split in ["train", "validation", "test"]:
        part = joined.loc[joined["split"].eq(split)].copy()
        counts = part["gap_direction_class"].value_counts()
        for label in PRIMARY_GAP_CLASSES:
            n = int(counts.get(label, 0))
            gap_rows.append({"split": split, "gap_direction_class": label, "rows": n, "share": n / len(part)})
        for label in [False, True]:
            n = int(part["is_polarized"].astype(bool).eq(label).sum())
            pol_rows.append({"split": split, "is_polarized": label, "rows": n, "share": n / len(part)})
        gap = pd.to_numeric(part["score_gap"], errors="coerce")
        score_rows.append({
            "split": split,
            "rows": int(len(part)),
            "mean": float(gap.mean()),
            "sd": float(gap.std(ddof=1)),
            "median": float(gap.median()),
            "q25": float(gap.quantile(0.25)),
            "q75": float(gap.quantile(0.75)),
            "min": float(gap.min()),
            "max": float(gap.max()),
        })
    return pd.DataFrame(gap_rows), pd.DataFrame(pol_rows), pd.DataFrame(score_rows)


def inner_temporal_fold_diagnostics_v01(
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    joined = assignments.merge(
        outcomes[["film_id", "gap_direction_class", "is_polarized"]],
        on="film_id", how="left", validate="one_to_one"
    )
    train_pool = joined.loc[joined["split"].eq("train")].copy()
    rows: list[dict[str, object]] = []
    for spec in INNER_TEMPORAL_FOLDS:
        fit = train_pool["release_year_us"].between(spec["train_start_year"], spec["train_end_year"])
        val = train_pool["release_year_us"].between(spec["validation_start_year"], spec["validation_end_year"])
        if (fit & val).any():
            raise AssertionError("Inner temporal fold overlap")
        fit_part = train_pool.loc[fit]
        val_part = train_pool.loc[val]
        rec: dict[str, object] = {
            "fold_id": spec["fold_id"],
            "fit_years": f"{spec['train_start_year']}-{spec['train_end_year']}",
            "validation_years": f"{spec['validation_start_year']}-{spec['validation_end_year']}",
            "fit_rows": int(len(fit_part)),
            "validation_rows": int(len(val_part)),
        }
        for prefix, part in [("fit", fit_part), ("validation", val_part)]:
            counts = _primary_class_counts(part)
            for label, n in counts.items():
                rec[f"{prefix}_{label}_rows"] = n
            rec[f"{prefix}_polarized_rows"] = int(part["is_polarized"].astype(bool).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def modeling_task_registry_v01() -> pd.DataFrame:
    rows = [
        {
            "task_id": "primary_gap_direction_t10",
            "role": "primary",
            "target": "gap_direction_class",
            "target_definition": "critic_higher if audience-minus-critic < -10; audience_higher if > +10; otherwise similar_reception",
            "problem_type": "multiclass_classification",
            "primary_metric": "macro_f1",
            "secondary_metrics": "balanced_accuracy|multiclass_log_loss|accuracy|per_class_precision_recall_f1",
            "predictor_set": "core_primary",
            "test_set_used_for_selection": False,
        },
        {
            "task_id": "secondary_score_gap_regression",
            "role": "secondary",
            "target": "score_gap",
            "target_definition": "audience_score_minus_critic_score",
            "problem_type": "regression",
            "primary_metric": "mae",
            "secondary_metrics": "rmse|r2",
            "predictor_set": "core_primary",
            "test_set_used_for_selection": False,
        },
        {
            "task_id": "secondary_polarization_binary",
            "role": "secondary",
            "target": "is_polarized",
            "target_definition": "critic and audience scores fall on opposite sides of the 60-point positivity threshold",
            "problem_type": "binary_classification",
            "primary_metric": "balanced_accuracy",
            "secondary_metrics": "macro_f1|roc_auc|average_precision|log_loss|brier_score",
            "predictor_set": "core_primary",
            "test_set_used_for_selection": False,
        },
        {
            "task_id": "sensitivity_gap_direction_t5",
            "role": "sensitivity",
            "target": "gap_direction_t5",
            "target_definition": "same directional classification with plus/minus 5-point threshold",
            "problem_type": "multiclass_classification",
            "primary_metric": "macro_f1",
            "secondary_metrics": "balanced_accuracy",
            "predictor_set": "core_primary",
            "test_set_used_for_selection": False,
        },
        {
            "task_id": "sensitivity_gap_direction_t15",
            "role": "sensitivity",
            "target": "gap_direction_t15",
            "target_definition": "same directional classification with plus/minus 15-point threshold",
            "problem_type": "multiclass_classification",
            "primary_metric": "macro_f1",
            "secondary_metrics": "balanced_accuracy",
            "predictor_set": "core_primary",
            "test_set_used_for_selection": False,
        },
    ]
    return pd.DataFrame(rows)


def model_family_registry_v01() -> pd.DataFrame:
    rows = [
        ("primary_gap_direction_t10", "dummy_prior", "baseline", "DummyClassifier(strategy='prior')", "none", "none"),
        ("primary_gap_direction_t10", "multinomial_logistic_l2", "linear", "multinomial logistic regression with L2 regularization", "C in [0.01,0.1,1,10]", "inner_expanding_temporal_folds"),
        ("primary_gap_direction_t10", "hist_gradient_boosting", "nonlinear", "histogram gradient boosting classifier", "small predeclared grid", "inner_expanding_temporal_folds"),
        ("secondary_score_gap_regression", "dummy_median", "baseline", "DummyRegressor(strategy='median')", "none", "none"),
        ("secondary_score_gap_regression", "ridge", "linear", "ridge regression", "alpha in [0.1,1,10,100]", "inner_expanding_temporal_folds"),
        ("secondary_score_gap_regression", "hist_gradient_boosting", "nonlinear", "histogram gradient boosting regressor", "small predeclared grid", "inner_expanding_temporal_folds"),
        ("secondary_polarization_binary", "dummy_prior", "baseline", "DummyClassifier(strategy='prior')", "none", "none"),
        ("secondary_polarization_binary", "logistic_l2", "linear", "binary logistic regression with L2 regularization", "C in [0.01,0.1,1,10]", "inner_expanding_temporal_folds"),
        ("secondary_polarization_binary", "hist_gradient_boosting", "nonlinear", "histogram gradient boosting classifier", "small predeclared grid", "inner_expanding_temporal_folds"),
    ]
    return pd.DataFrame(rows, columns=["task_id", "model_id", "model_family", "specification", "hyperparameter_search", "selection_scope"])


def preprocessing_freeze_v01() -> pd.DataFrame:
    rows = [
        ("core_numeric", "numeric core features", "median imputation if needed; standardize for linear models only", "training_fold_only", "No global scaling or imputation."),
        ("core_binary", "boolean/binary indicators", "cast to 0/1; no target encoding", "deterministic", "No fitting required."),
        ("core_categorical", "release day, MPA group, TMDB release pattern", "one-hot encode; handle unseen levels", "training_fold_only", "Unknown future levels must not alter training schema."),
        ("secondary_numeric", "age/career/runtime-squared/rating-content count", "median imputation with missing indicators where applicable; standardize for linear models", "training_fold_only", "Secondary predictor sensitivity only."),
        ("secondary_high_cardinality", "distributor and language_base", "rare-level grouping then one-hot; minimum training-fold count 20; unseen levels map to other/unknown", "training_fold_only", "No global top-N or frequency grouping."),
        ("feature_selection", "all predictors", "no univariate target-screening outside training folds; regularization/model-intrinsic selection only in primary workflow", "training_fold_only", "Test set never informs feature retention."),
        ("class_weighting", "classification tasks", "none in primary specification; balanced weighting only as predeclared sensitivity", "training_fold_only", "Avoid tuning class weights on test prevalence."),
    ]
    return pd.DataFrame(rows, columns=["component", "applies_to", "frozen_rule", "fit_scope", "rationale"])


def sensitivity_plan_v01() -> pd.DataFrame:
    rows = [
        ("gap_threshold_5", "Rebuild directional target at ±5 points.", "sensitivity_gap_direction_t5"),
        ("gap_threshold_15", "Rebuild directional target at ±15 points.", "sensitivity_gap_direction_t15"),
        ("expanded_predictors", "Repeat primary task using core + Phase 1B secondary predictors with all preprocessing learned inside training folds.", "primary_gap_direction_t10"),
        ("critic_support_5_10_20_40", "Repeat evaluation on predeclared minimum archived critic-review support thresholds; support is never a predictor or weight.", "all"),
        ("balanced_class_weight", "Compare balanced class weighting with unweighted primary classifiers.", "classification"),
        ("calendar_subgroups", "Report held-out performance by release-year subgroup/policy era where sample size permits; subgroup results do not select models.", "all"),
        ("tmdb_scope_date_window", "Sensitivity analysis excludes films whose current TMDB qualifying U.S.-theatrical evidence falls outside the Phase 0 study window; this diagnostic must not redefine primary chronology.", "all"),
        ("scope_refresh", "If Phase 0B manual identity/scope corrections materially change the corpus, rebuild Phase 1A-1C and issue a new design-freeze version before refitting.", "all"),
    ]
    return pd.DataFrame(rows, columns=["sensitivity_id", "frozen_analysis", "applies_to"])


def build_design_freeze_payload_v01(
    *,
    preferred_record: dict[str, object],
    core_feature_names: Iterable[str],
) -> dict[str, object]:
    ok, failures = preferred_split_adequacy_v01(preferred_record)
    if not ok:
        raise ValueError(
            "Preferred Phase 1C temporal split failed predeclared adequacy criteria. "
            "Do not silently choose an alternative split; revise the design explicitly. "
            f"Failures: {failures}"
        )
    preferred_spec = next(s for s in TEMPORAL_SPLIT_CANDIDATES if s["split_id"] == PREFERRED_SPLIT_ID)
    return {
        "phase": PHASE1C_V01_VERSION,
        "design_frozen": True,
        "model_fitting_performed_in_phase1c": False,
        "preferred_temporal_split": preferred_spec,
        "preferred_split_adequacy_criteria": PREFERRED_SPLIT_ADEQUACY,
        "alternative_split_diagnostics_role": "diagnostic_only_never_selected_by_model_performance",
        "split_selection_rule": "use_predeclared_preferred_split_if_adequacy_passes_else_stop_and_version_a_revised_design",
        "inner_temporal_validation_folds": list(INNER_TEMPORAL_FOLDS),
        "primary_task": "primary_gap_direction_t10",
        "primary_predictor_set": "phase1b_core_predictor_matrix_v01",
        "primary_metric": "macro_f1",
        "secondary_tasks": ["secondary_score_gap_regression", "secondary_polarization_binary"],
        "test_set_policy": "held_out_until_model_family_hyperparameters_and_preprocessing_are_frozen; one final evaluation per frozen model specification",
        "validation_set_policy": "used for model-family selection/checkpointing only after inner training-era tuning; never merged into training until final specification is frozen",
        "hyperparameter_tuning_policy": "inner expanding-window temporal folds inside 1970-2014 training period only",
        "random_split_allowed": False,
        "random_seed": 750,
        "probability_calibration_policy": "not part of primary model selection; sigmoid calibration may be reported as a predeclared sensitivity using validation-era data only after model specification is fixed",
        "target_aware_encoding_allowed": False,
        "global_future_frequency_grouping_allowed": False,
        "test_set_feature_selection_allowed": False,
        "core_feature_count": len(list(core_feature_names)),
        "outcomes_attached_after_feature_engineering": True,
        "scope_is_still_provisional": True,
        "rebuild_trigger": "any material Phase 0B scope/identity change requires a new Phase 1A/1B/1C build and new design-freeze version before refitting",
    }

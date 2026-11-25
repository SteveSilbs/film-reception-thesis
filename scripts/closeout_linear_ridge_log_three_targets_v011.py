#!/usr/bin/env python
"""
DMC Film Reception Thesis
Linear / Ridge / Log Temporal Benchmark
v0.1.1 REPORTING-COMPARISON HOTFIX

Purpose
-------
This is a reporting-only closeout patch for:

    reports/linear_ridge_log_three_targets_v01/

The original v0.1 linear-family run correctly produced:
    * OLS predictions
    * sequentially selected Ridge predictions
    * Log-Feature OLS predictions
    * median-dummy predictions
    * Ridge selection history

But it omitted the current nonlinear incumbent predictions from the saved
BT2-BT5 outer predictions / pooled comparison tables.

This v0.1.1 patch DOES NOT:
    * refit OLS
    * refit Ridge
    * refit Log-Feature OLS
    * change the Ridge alpha grid
    * change selected Ridge alphas
    * change feature sets
    * change temporal folds
    * perform feature selection
    * inspect any 2020+ outcome

Instead it:
    1. Reads the already-frozen v0.1 row-level predictions.
    2. Reconstructs ONLY the missing nonlinear incumbent predictions using the
       previously established historical incumbent path.
    3. Verifies that the original linear-model metrics recomputed from the
       row-level prediction file match the original v0.1 pooled metrics.
    4. Adds:
         - current incumbent pooled metrics
         - paired bootstrap MAE comparisons vs incumbent
         - fold win/tie/loss counts vs incumbent
         - augmented row-level predictions
         - incumbent fold metrics
         - RF seed metrics for Audience
    5. Writes a separate v0.1.1 output directory.

Historical incumbent path
-------------------------
critic_score:
    BT2 -> HGBT H06
    BT3 -> HGBT H05
    BT4 -> HGBT H05
    BT5 -> HGBT H05

audience_score:
    BT2-BT5 -> RF-62 ensemble
              600 trees x 10 seeds
              max_depth=12
              min_samples_leaf=5
              max_features=0.5

score_gap:
    BT2-BT5 -> HGBT H06

HGBT configurations
-------------------
H05:
    learning_rate=0.05
    max_iter=300
    max_leaf_nodes=31
    min_samples_leaf=30
    l2_regularization=1.0

H06:
    learning_rate=0.05
    max_iter=300
    max_leaf_nodes=63
    min_samples_leaf=30
    l2_regularization=1.0

Usage
-----
From repo root:

python scripts/closeout_linear_ridge_log_three_targets_v011.py

Optional smoke test:
python scripts/closeout_linear_ridge_log_three_targets_v011.py `
  --smoke `
  --output-dir reports/linear_ridge_log_three_targets_v011_SMOKE

Default output:
reports/linear_ridge_log_three_targets_v011/

Interpretation
--------------
Positive paired MAE improvement means the LINEAR candidate has lower MAE than
the reference.

This patch preserves the original v0.1 linear predictions as the source of truth.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


# =============================================================================
# INPUT / OUTPUT
# =============================================================================

DEFAULT_DATA = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
)
DEFAULT_V01_DIR = Path("reports/linear_ridge_log_three_targets_v01")
DEFAULT_OUTPUT = Path("reports/linear_ridge_log_three_targets_v011")

V01_PREDICTIONS = "linear_family_nested_outer_predictions.csv"
V01_POOLED_METRICS = "linear_family_nested_pooled_outer_metrics.csv"
V01_RIDGE_SELECTION = "ridge_nested_selected_path.csv"
V01_SELECTED_RIDGE = "selected_ridge_development_configs.json"

DATE_COL = "release_date_theaters"
TARGETS = ["critic_score", "audience_score", "score_gap"]

DEFAULT_RF_SEEDS = [163, 271, 397, 503, 617, 733, 859, 977, 1091, 1213]


# =============================================================================
# FEATURE DESIGN — IDENTICAL TO v0.1 / CURRENT INCUMBENTS
# =============================================================================

CATEGORICAL_RAW = {
    "mpa_rating_group",
    "tmdb_release_pattern",
    "language_base",
}

ALL_63_FEATURES = [
    "release_year",
    "runtime_minutes",
    "genre_count",
    "language_english",
    "language_missing",
    "director_count",
    "writer_count",
    "principal_cast_count",
    "release_month_sin",
    "release_month_cos",
    "genre_action",
    "genre_adventure",
    "genre_animation",
    "genre_anime",
    "genre_biography",
    "genre_comedy",
    "genre_crime",
    "genre_documentary",
    "genre_drama",
    "genre_fantasy",
    "genre_history",
    "genre_holiday",
    "genre_horror",
    "genre_kids_family",
    "genre_lgbtq",
    "genre_music",
    "genre_musical",
    "genre_mystery_thriller",
    "genre_romance",
    "genre_sci_fi",
    "genre_sports",
    "genre_sports_fitness",
    "genre_war",
    "genre_western",
    "rating_contents_count",
    "rating_content_violence",
    "rating_content_language",
    "rating_content_sexual",
    "rating_content_nudity",
    "rating_content_substance",
    "rating_content_frightening",
    "rating_content_thematic",
    "rating_content_peril",
    "director_prior_corpus_films_mean",
    "director_prior_corpus_films_max",
    "director_share_with_prior_corpus_film",
    "director_age_mean_years",
    "director_age_known_share",
    "writer_prior_corpus_films_mean",
    "writer_prior_corpus_films_max",
    "writer_share_with_prior_corpus_film",
    "writer_age_mean_years",
    "writer_age_known_share",
    "principal_cast_prior_corpus_films_mean",
    "principal_cast_prior_corpus_films_max",
    "principal_cast_share_with_prior_corpus_film",
    "principal_cast_age_mean_years",
    "principal_cast_age_known_share",
    "us_theatrical_release_day_of_year_sin",
    "us_theatrical_release_day_of_year_cos",
    "mpa_rating_group",
    "tmdb_release_pattern",
    "language_base",
]

TARGET_CONFIG = {
    "critic_score": {
        "features": list(ALL_63_FEATURES),
        "feature_set_label": "all_63",
    },
    "audience_score": {
        "features": [
            f for f in ALL_63_FEATURES
            if f != "release_year"
        ],
        "feature_set_label": "all_62_minus_release_year",
    },
    "score_gap": {
        "features": [
            f for f in ALL_63_FEATURES
            if f not in {
                "us_theatrical_release_day_of_year_sin",
                "us_theatrical_release_day_of_year_cos",
            }
        ],
        "feature_set_label": "all_61_minus_us_timing",
    },
}


# =============================================================================
# TEMPORAL FOLDS
# =============================================================================

@dataclass(frozen=True)
class TemporalFold:
    fold: str
    train_start: str
    train_end: str
    eval_start: str
    eval_end: str


HISTORICAL_FOLDS = [
    TemporalFold("BT1", "1970-01-01", "1994-12-31", "1995-01-01", "1999-12-31"),
    TemporalFold("BT2", "1970-01-01", "1999-12-31", "2000-01-01", "2004-12-31"),
    TemporalFold("BT3", "1970-01-01", "2004-12-31", "2005-01-01", "2008-12-31"),
    TemporalFold("BT4", "1970-01-01", "2008-12-31", "2009-01-01", "2011-12-31"),
    TemporalFold("BT5", "1970-01-01", "2011-12-31", "2012-01-01", "2015-06-11"),
]
FOLD_BY_NAME = {f.fold: f for f in HISTORICAL_FOLDS}


# =============================================================================
# CURRENT INCUMBENTS — FROZEN FROM PRIOR HGBT/RF WORK
# =============================================================================

HGB_CONFIGS = {
    "H05": {
        "config_id": "H05_lr005_i300_leaf31_min30_l21",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
    },
    "H06": {
        "config_id": "H06_lr005_i300_leaf63_min30_l21",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
    },
}

NESTED_INCUMBENT_PATH = {
    "critic_score": {
        "BT2": ("HGBT", "H06"),
        "BT3": ("HGBT", "H05"),
        "BT4": ("HGBT", "H05"),
        "BT5": ("HGBT", "H05"),
    },
    "audience_score": {
        "BT2": ("RF", "RF62"),
        "BT3": ("RF", "RF62"),
        "BT4": ("RF", "RF62"),
        "BT5": ("RF", "RF62"),
    },
    "score_gap": {
        "BT2": ("HGBT", "H06"),
        "BT3": ("HGBT", "H06"),
        "BT4": ("HGBT", "H06"),
        "BT5": ("HGBT", "H06"),
    },
}


# =============================================================================
# HELPERS
# =============================================================================

def parse_int_list(value: str) -> List[int]:
    values = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not values:
        raise ValueError("At least one RF seed is required.")
    return values


def load_table(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError("Input must be .parquet, .csv, or .csv.gz")


def derive_score_gap_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "score_gap" not in out.columns:
        if {"critic_score", "audience_score"}.issubset(out.columns):
            out["score_gap"] = (
                pd.to_numeric(out["audience_score"], errors="coerce")
                - pd.to_numeric(out["critic_score"], errors="coerce")
            )
        else:
            raise KeyError(
                "score_gap is missing and cannot be derived because "
                "critic_score and/or audience_score is missing."
            )

    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def paired_bootstrap_mae(
    y_true: np.ndarray,
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> Dict[str, float]:
    """
    Positive improvement = candidate lower MAE / better.
    """
    y = np.asarray(y_true, dtype=float)
    c = np.asarray(candidate, dtype=float)
    r = np.asarray(reference, dtype=float)

    delta = np.abs(y - r) - np.abs(y - c)
    point = float(delta.mean())

    if reps <= 0:
        return {
            "mae_improvement_candidate_vs_reference": point,
            "ci_low": math.nan,
            "ci_high": math.nan,
            "bootstrap_reps": 0,
        }

    rng = np.random.default_rng(seed)
    n = len(delta)
    boot = np.empty(reps, dtype=float)

    for i in range(reps):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(delta[idx].mean())

    lo, hi = np.quantile(boot, [0.025, 0.975])

    return {
        "mae_improvement_candidate_vs_reference": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "bootstrap_reps": int(reps),
    }


def target_complete(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = df.copy()
    out[target] = pd.to_numeric(out[target], errors="coerce")
    return out[out[target].notna()].copy()


def fold_train_frame(
    td: pd.DataFrame,
    fold: TemporalFold,
) -> pd.DataFrame:
    train = td[
        (td["_model_date"] >= pd.Timestamp(fold.train_start))
        & (td["_model_date"] <= pd.Timestamp(fold.train_end))
    ].copy()

    if len(train) == 0:
        raise RuntimeError(f"{fold.fold}: empty training set.")

    return train


def usable_features(
    train: pd.DataFrame,
    requested: Sequence[str],
) -> Tuple[List[str], List[str]]:
    usable = []
    dropped = []

    for col in requested:
        if train[col].notna().any():
            usable.append(col)
        else:
            dropped.append(col)

    if not usable:
        raise RuntimeError("All requested predictors are missing in training.")

    return usable, dropped


def prepare_frame(
    df: pd.DataFrame,
    features: Sequence[str],
) -> pd.DataFrame:
    out = df.loc[:, list(features)].copy()

    for col in features:
        if col in CATEGORICAL_RAW:
            out[col] = out[col].astype("object")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


# =============================================================================
# HGBT INCUMBENT
# =============================================================================

def make_hgb_pipeline(
    features: Sequence[str],
    config: dict,
    *,
    smoke: bool,
) -> Pipeline:
    cat_cols = [c for c in features if c in CATEGORICAL_RAW]
    num_cols = [c for c in features if c not in CATEGORICAL_RAW]

    transformers = []

    if num_cols:
        transformers.append(("num", "passthrough", num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                    ),
                ),
                (
                    "ordinal",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                        dtype=np.float64,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )

    categorical_mask = [False] * len(num_cols) + [True] * len(cat_cols)

    max_iter = min(config["max_iter"], 50) if smoke else config["max_iter"]

    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=config["learning_rate"],
        max_iter=max_iter,
        max_leaf_nodes=config["max_leaf_nodes"],
        max_depth=None,
        min_samples_leaf=config["min_samples_leaf"],
        l2_regularization=config["l2_regularization"],
        max_bins=255,
        categorical_features=categorical_mask,
        early_stopping=False,
        random_state=163,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def fit_predict_hgb(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    requested_features: Sequence[str],
    config_key: str,
    smoke: bool,
) -> Tuple[np.ndarray, str, List[str]]:
    features, dropped = usable_features(train, requested_features)

    pipe = make_hgb_pipeline(
        features,
        HGB_CONFIGS[config_key],
        smoke=smoke,
    )

    pipe.fit(
        prepare_frame(train, features),
        train[target].to_numpy(dtype=float),
    )

    pred = pipe.predict(
        prepare_frame(ev, features)
    )

    return (
        pred,
        HGB_CONFIGS[config_key]["config_id"],
        dropped,
    )


# =============================================================================
# RF-62 AUDIENCE INCUMBENT
# =============================================================================

def make_rf62_pipeline(
    features: Sequence[str],
    *,
    n_estimators: int,
    seed: int,
    n_jobs: int,
) -> Pipeline:
    cat_cols = [c for c in features if c in CATEGORICAL_RAW]
    num_cols = [c for c in features if c not in CATEGORICAL_RAW]

    transformers = []

    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                    ),
                ),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        criterion="squared_error",
        max_depth=12,
        min_samples_leaf=5,
        max_features=0.5,
        bootstrap=True,
        max_samples=None,
        random_state=seed,
        n_jobs=n_jobs,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def fit_predict_rf62_ensemble(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    requested_features: Sequence[str],
    seeds: Sequence[int],
    n_estimators: int,
    n_jobs: int,
    fold_label: str,
) -> Tuple[np.ndarray, List[dict], List[str]]:
    features, dropped = usable_features(train, requested_features)

    x_train = prepare_frame(train, features)
    x_eval = prepare_frame(ev, features)

    y_train = train[target].to_numpy(dtype=float)
    y_eval = ev[target].to_numpy(dtype=float)

    preds = []
    seed_rows = []

    for seed in seeds:
        print(
            f"      RF-62 incumbent | {target} | {fold_label} | "
            f"seed={seed} | trees={n_estimators}"
        )

        pipe = make_rf62_pipeline(
            features,
            n_estimators=n_estimators,
            seed=seed,
            n_jobs=n_jobs,
        )

        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_eval)
        preds.append(pred)

        seed_rows.append(
            {
                "target": target,
                "outer_fold": fold_label,
                "incumbent_label": "rf62_all_minus_release_year",
                "seed": seed,
                "train_rows": len(train),
                "eval_rows": len(ev),
                "feature_count": len(features),
                "all_missing_features_dropped": "|".join(dropped),
                **regression_metrics(y_eval, pred),
            }
        )

    ensemble = np.mean(np.vstack(preds), axis=0)
    return ensemble, seed_rows, dropped


# =============================================================================
# VERIFICATION OF ORIGINAL v0.1 PREDICTIONS
# =============================================================================

LINEAR_PRED_COLUMNS = {
    "ols": "pred_ols",
    "ridge_nested_selected": "pred_ridge",
    "log_feature_ols": "pred_log_feature_ols",
    "median_dummy": "pred_dummy",
}


def recompute_original_pooled_metrics(
    preds: pd.DataFrame,
    targets: Sequence[str],
) -> pd.DataFrame:
    rows = []

    for target in targets:
        p = preds[preds["target"] == target].copy()
        y = p["y_true"].to_numpy(dtype=float)

        if len(p) == 0:
            raise RuntimeError(f"No v0.1 outer predictions found for {target}.")

        for spec, col in LINEAR_PRED_COLUMNS.items():
            rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "pooled_outer_rows": len(p),
                    **regression_metrics(
                        y,
                        p[col].to_numpy(dtype=float),
                    ),
                }
            )

    return pd.DataFrame(rows)


def compare_original_metrics(
    recomputed: pd.DataFrame,
    original: pd.DataFrame,
    *,
    tolerance: float = 1e-9,
) -> Tuple[bool, pd.DataFrame]:
    merged = recomputed.merge(
        original,
        on=["target", "spec", "pooled_outer_rows"],
        suffixes=("_recomputed", "_original"),
        how="left",
        validate="one_to_one",
    )

    if merged[["mae_original", "rmse_original", "r2_original"]].isna().any().any():
        raise RuntimeError(
            "Original v0.1 pooled metrics are missing one or more expected rows."
        )

    for metric in ["mae", "rmse", "r2"]:
        merged[f"{metric}_abs_diff"] = np.abs(
            merged[f"{metric}_recomputed"]
            - merged[f"{metric}_original"]
        )

    max_diff = float(
        merged[
            ["mae_abs_diff", "rmse_abs_diff", "r2_abs_diff"]
        ].to_numpy().max()
    )

    return bool(max_diff <= tolerance), merged


# =============================================================================
# PATCH EXECUTION
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "v0.1.1 reporting hotfix: add missing nonlinear incumbent "
            "comparisons to the completed DMC linear/Ridge/log benchmark."
        )
    )

    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--v01-dir", type=Path, default=DEFAULT_V01_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)

    parser.add_argument(
        "--rf-seeds",
        default=",".join(str(x) for x in DEFAULT_RF_SEEDS),
    )
    parser.add_argument("--rf-n-estimators", type=int, default=600)
    parser.add_argument("--rf-n-jobs", type=int, default=-1)

    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261022)

    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Operational test: critic_score only, reduced HGBT iterations. "
            "Does not alter any v0.1 linear predictions."
        ),
    )

    args = parser.parse_args()

    rf_seeds = parse_int_list(args.rf_seeds)

    if args.rf_n_estimators < 1:
        raise ValueError("--rf-n-estimators must be >= 1")

    if args.bootstrap_reps < 0:
        raise ValueError("--bootstrap-reps must be >= 0")

    if args.smoke:
        # Critic uses HGBT only, so RF settings are immaterial in smoke mode.
        targets = ["critic_score"]
        args.bootstrap_reps = 500
    else:
        targets = list(TARGETS)

    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    pred_path = args.v01_dir / V01_PREDICTIONS
    pooled_path = args.v01_dir / V01_POOLED_METRICS
    ridge_path = args.v01_dir / V01_RIDGE_SELECTION
    selected_ridge_path = args.v01_dir / V01_SELECTED_RIDGE

    required_files = [
        args.data,
        pred_path,
        pooled_path,
        ridge_path,
        selected_ridge_path,
    ]
    missing = [str(p) for p in required_files if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Required input files are missing:\n  "
            + "\n  ".join(missing)
        )

    print("=" * 92)
    print("DMC LINEAR / RIDGE / LOG v0.1.1 REPORTING HOTFIX")
    print("=" * 92)
    print(f"scikit-learn:      {sklearn.__version__}")
    print(f"Data:              {args.data}")
    print(f"v0.1 source:       {args.v01_dir}")
    print(f"v0.1.1 output:     {outdir}")
    print(f"Targets:           {targets}")
    print(f"Bootstrap reps:    {args.bootstrap_reps}")
    print("Linear refitting:  NONE")
    print("Ridge reselection: NONE")
    print("Feature changes:   NONE")
    print("2020+ evaluation:  NONE")
    print()

    # -------------------------------------------------------------------------
    # Load original outputs and canonical data.
    # -------------------------------------------------------------------------
    df = derive_score_gap_if_needed(load_table(args.data))
    df["_model_date"] = pd.to_datetime(df[DATE_COL], errors="coerce")

    if df["_model_date"].isna().any():
        raise ValueError(
            f"{DATE_COL} contains "
            f"{int(df['_model_date'].isna().sum())} missing/unparseable dates."
        )

    original_preds = pd.read_csv(pred_path)
    original_pooled = pd.read_csv(pooled_path)
    original_ridge_path = pd.read_csv(ridge_path)
    selected_ridge = json.loads(
        selected_ridge_path.read_text(encoding="utf-8")
    )

    # Preserve only requested smoke targets if needed.
    original_preds = original_preds[
        original_preds["target"].isin(targets)
    ].copy()

    original_pooled_subset = original_pooled[
        original_pooled["target"].isin(targets)
    ].copy()

    # -------------------------------------------------------------------------
    # Verify original v0.1 outputs before doing any incumbent fitting.
    # -------------------------------------------------------------------------
    recomputed_original = recompute_original_pooled_metrics(original_preds, targets)
    unchanged, metric_audit = compare_original_metrics(
        recomputed_original,
        original_pooled_subset,
        tolerance=1e-9,
    )

    metric_audit.to_csv(
        outdir / "v011_original_linear_metric_integrity_audit.csv",
        index=False,
    )

    if not unchanged:
        max_diff = metric_audit[
            ["mae_abs_diff", "rmse_abs_diff", "r2_abs_diff"]
        ].to_numpy().max()

        raise RuntimeError(
            "v0.1 integrity check FAILED: recomputed linear metrics do not "
            f"match the original pooled metrics. Max absolute difference={max_diff}"
        )

    print("PASS — original v0.1 linear pooled metrics reproduced exactly.")

    # Validate required prediction columns.
    required_pred_cols = {
        "target",
        "outer_fold",
        "row_index",
        "release_date_theaters",
        "y_true",
        "pred_ols",
        "pred_ridge",
        "pred_log_feature_ols",
        "pred_dummy",
        "selected_ridge_alpha",
    }

    missing_pred_cols = sorted(
        required_pred_cols.difference(original_preds.columns)
    )
    if missing_pred_cols:
        raise KeyError(
            "v0.1 prediction file is missing required columns:\n  "
            + "\n  ".join(missing_pred_cols)
        )

    # -------------------------------------------------------------------------
    # Fit ONLY missing incumbents.
    # -------------------------------------------------------------------------
    augmented_parts = []
    incumbent_fold_rows = []
    rf_seed_rows = []

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)

        print("\n" + "=" * 92)
        print(f"ADD CURRENT INCUMBENT — {target}")
        print("=" * 92)

        target_preds = original_preds[
            original_preds["target"] == target
        ].copy()

        for fold_name in ["BT2", "BT3", "BT4", "BT5"]:
            fold = FOLD_BY_NAME[fold_name]

            p = target_preds[
                target_preds["outer_fold"] == fold_name
            ].copy()

            if len(p) == 0:
                raise RuntimeError(
                    f"No v0.1 predictions found for {target} {fold_name}."
                )

            # Preserve original row order for the augmented file.
            p = p.reset_index(drop=True)

            row_index = p["row_index"].astype(int).to_numpy()

            if len(np.unique(row_index)) != len(row_index):
                raise RuntimeError(
                    f"Duplicate row_index values in {target} {fold_name} "
                    "v0.1 predictions."
                )

            # Retrieve exactly the original evaluation rows by original index.
            try:
                ev = td.loc[row_index].copy()
            except KeyError as exc:
                raise RuntimeError(
                    f"One or more original row_index values are absent from "
                    f"the canonical data for {target} {fold_name}."
                ) from exc

            # loc with index array preserves requested order for a unique index.
            ev = ev.loc[row_index].copy()

            # Verify dates.
            original_dates = pd.to_datetime(
                p["release_date_theaters"],
                errors="coerce",
            ).dt.normalize().to_numpy()

            canonical_dates = (
                ev["_model_date"]
                .dt.normalize()
                .to_numpy()
            )

            if not np.array_equal(original_dates, canonical_dates):
                raise RuntimeError(
                    f"Date alignment mismatch for {target} {fold_name}."
                )

            # Verify all evaluation rows are inside expected historical window.
            expected_mask = (
                (ev["_model_date"] >= pd.Timestamp(fold.eval_start))
                & (ev["_model_date"] <= pd.Timestamp(fold.eval_end))
            )
            if not bool(expected_mask.all()):
                raise RuntimeError(
                    f"v0.1 evaluation rows fall outside {fold_name} "
                    "date boundaries."
                )

            # Verify y_true exactly (within floating tolerance).
            canonical_y = ev[target].to_numpy(dtype=float)
            original_y = p["y_true"].to_numpy(dtype=float)

            if not np.allclose(
                canonical_y,
                original_y,
                rtol=0.0,
                atol=1e-10,
                equal_nan=False,
            ):
                max_diff = float(
                    np.max(np.abs(canonical_y - original_y))
                )
                raise RuntimeError(
                    f"y_true alignment mismatch for {target} {fold_name}; "
                    f"max difference={max_diff}."
                )

            train = fold_train_frame(td, fold)

            family, key = NESTED_INCUMBENT_PATH[target][fold_name]

            if family == "HGBT":
                print(
                    f"  {fold_name}: HGBT {HGB_CONFIGS[key]['config_id']}"
                )

                incumbent_pred, incumbent_label, dropped = fit_predict_hgb(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["features"],
                    config_key=key,
                    smoke=args.smoke,
                )

            elif family == "RF" and key == "RF62":
                print(
                    f"  {fold_name}: RF-62 ensemble "
                    f"({len(rf_seeds)} seeds x {args.rf_n_estimators} trees)"
                )

                incumbent_pred, seed_rows, dropped = fit_predict_rf62_ensemble(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["features"],
                    seeds=rf_seeds,
                    n_estimators=args.rf_n_estimators,
                    n_jobs=args.rf_n_jobs,
                    fold_label=fold_name,
                )

                incumbent_label = "rf62_all_minus_release_year"
                rf_seed_rows.extend(seed_rows)

            else:
                raise RuntimeError(
                    f"Unsupported incumbent {family}/{key} "
                    f"for {target} {fold_name}."
                )

            m = regression_metrics(canonical_y, incumbent_pred)

            incumbent_fold_rows.append(
                {
                    "target": target,
                    "outer_fold": fold_name,
                    "spec": "current_incumbent",
                    "incumbent_family": family,
                    "incumbent_label": incumbent_label,
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    "feature_set_label": cfg["feature_set_label"],
                    "feature_count": len(cfg["features"]),
                    "all_missing_features_dropped": "|".join(dropped),
                    **m,
                }
            )

            p["pred_incumbent"] = incumbent_pred
            p["incumbent_family"] = family
            p["incumbent_label"] = incumbent_label

            augmented_parts.append(p)

    augmented = pd.concat(augmented_parts, ignore_index=True)

    # Restore intuitive target/fold ordering.
    target_order = {t: i for i, t in enumerate(TARGETS)}
    fold_order = {f: i for i, f in enumerate(["BT2", "BT3", "BT4", "BT5"])}

    augmented["_target_order"] = augmented["target"].map(target_order)
    augmented["_fold_order"] = augmented["outer_fold"].map(fold_order)

    augmented = (
        augmented.sort_values(
            ["_target_order", "_fold_order", "row_index"],
            kind="mergesort",
        )
        .drop(columns=["_target_order", "_fold_order"])
        .reset_index(drop=True)
    )

    incumbent_fold_metrics = pd.DataFrame(incumbent_fold_rows)
    rf_seed_metrics = pd.DataFrame(rf_seed_rows)

    augmented.to_csv(
        outdir / "linear_family_v011_nested_outer_predictions.csv",
        index=False,
    )
    incumbent_fold_metrics.to_csv(
        outdir / "linear_family_v011_incumbent_fold_metrics.csv",
        index=False,
    )

    if len(rf_seed_metrics):
        rf_seed_metrics.to_csv(
            outdir / "linear_family_v011_incumbent_rf_seed_metrics.csv",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Build complete pooled table.
    # -------------------------------------------------------------------------
    pooled_rows = []
    paired_rows = []
    win_rows = []

    pred_columns = {
        "ols": "pred_ols",
        "ridge_nested_selected": "pred_ridge",
        "log_feature_ols": "pred_log_feature_ols",
        "current_incumbent": "pred_incumbent",
        "median_dummy": "pred_dummy",
    }

    for target in targets:
        p = augmented[
            augmented["target"] == target
        ].copy()

        y = p["y_true"].to_numpy(dtype=float)

        pred_map = {
            spec: p[col].to_numpy(dtype=float)
            for spec, col in pred_columns.items()
        }

        for spec, pred in pred_map.items():
            pooled_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "pooled_outer_rows": len(p),
                    **regression_metrics(y, pred),
                }
            )

        # Requested linear-vs-incumbent comparisons.
        for cand in [
            "ols",
            "ridge_nested_selected",
            "log_feature_ols",
        ]:
            for ref in [
                "current_incumbent",
                "median_dummy",
            ]:
                paired_rows.append(
                    {
                        "target": target,
                        "candidate": cand,
                        "reference": ref,
                        "pooled_outer_rows": len(p),
                        **paired_bootstrap_mae(
                            y,
                            pred_map[cand],
                            pred_map[ref],
                            reps=args.bootstrap_reps,
                            seed=(
                                args.bootstrap_seed
                                + len(paired_rows)
                                + 1
                            ),
                        ),
                    }
                )

        # Preserve informative within-linear comparisons from v0.1.
        for cand in [
            "ridge_nested_selected",
            "log_feature_ols",
        ]:
            paired_rows.append(
                {
                    "target": target,
                    "candidate": cand,
                    "reference": "ols",
                    "pooled_outer_rows": len(p),
                    **paired_bootstrap_mae(
                        y,
                        pred_map[cand],
                        pred_map["ols"],
                        reps=args.bootstrap_reps,
                        seed=(
                            args.bootstrap_seed
                            + len(paired_rows)
                            + 1
                        ),
                    ),
                }
            )

        # Fold win/tie/loss against incumbent and median.
        for cand in [
            "ols",
            "ridge_nested_selected",
            "log_feature_ols",
        ]:
            for ref in [
                "current_incumbent",
                "median_dummy",
            ]:
                wins = ties = losses = 0

                for fold_name in ["BT2", "BT3", "BT4", "BT5"]:
                    pf = p[
                        p["outer_fold"] == fold_name
                    ].copy()

                    yf = pf["y_true"].to_numpy(dtype=float)
                    cp = pf[pred_columns[cand]].to_numpy(dtype=float)
                    rp = pf[pred_columns[ref]].to_numpy(dtype=float)

                    c_mae = float(mean_absolute_error(yf, cp))
                    r_mae = float(mean_absolute_error(yf, rp))

                    if c_mae < r_mae - 1e-12:
                        wins += 1
                    elif c_mae > r_mae + 1e-12:
                        losses += 1
                    else:
                        ties += 1

                win_rows.append(
                    {
                        "target": target,
                        "candidate": cand,
                        "reference": ref,
                        "outer_fold_wins": wins,
                        "outer_fold_ties": ties,
                        "outer_fold_losses": losses,
                    }
                )

    pooled = pd.DataFrame(pooled_rows)
    paired = pd.DataFrame(paired_rows)
    wins = pd.DataFrame(win_rows)

    pooled.to_csv(
        outdir / "linear_family_v011_nested_pooled_outer_metrics.csv",
        index=False,
    )
    paired.to_csv(
        outdir / "linear_family_v011_nested_pooled_paired_mae_comparisons.csv",
        index=False,
    )
    wins.to_csv(
        outdir / "linear_family_v011_nested_outer_fold_win_counts.csv",
        index=False,
    )

    # -------------------------------------------------------------------------
    # Full v0.1.1 outer-fold metrics: append incumbent rows to original rows.
    # -------------------------------------------------------------------------
    original_outer_metrics_path = (
        args.v01_dir / "linear_family_nested_outer_fold_metrics.csv"
    )

    if original_outer_metrics_path.exists():
        original_outer_metrics = pd.read_csv(original_outer_metrics_path)
        original_outer_metrics = original_outer_metrics[
            original_outer_metrics["target"].isin(targets)
        ].copy()

        incumbent_for_append = incumbent_fold_metrics.copy()

        # Add columns needed to align with the original schema.
        for col in original_outer_metrics.columns:
            if col not in incumbent_for_append.columns:
                incumbent_for_append[col] = np.nan

        # Preserve incumbent metadata in extra columns by unioning schemas.
        for col in incumbent_for_append.columns:
            if col not in original_outer_metrics.columns:
                original_outer_metrics[col] = np.nan

        combined_outer = pd.concat(
            [
                original_outer_metrics,
                incumbent_for_append[original_outer_metrics.columns],
            ],
            ignore_index=True,
        )

        combined_outer.to_csv(
            outdir / "linear_family_v011_nested_outer_fold_metrics.csv",
            index=False,
        )

    # -------------------------------------------------------------------------
    # Freeze provenance / closeout summary.
    # -------------------------------------------------------------------------
    summary = {
        "status": "PASS",
        "patch_version": "v0.1.1",
        "patch_type": "REPORTING_COMPARISON_ONLY",
        "source_v01_dir": str(args.v01_dir),
        "data": str(args.data),
        "targets": targets,
        "original_linear_models_refit": False,
        "ridge_reselected": False,
        "feature_sets_changed": False,
        "temporal_folds_changed": False,
        "original_linear_metrics_reproduced_exactly": bool(unchanged),
        "bootstrap_reps": int(args.bootstrap_reps),
        "rf_seeds": rf_seeds,
        "rf_n_estimators": int(args.rf_n_estimators),
        "incumbent_path": NESTED_INCUMBENT_PATH,
        "historical_folds": [asdict(f) for f in HISTORICAL_FOLDS],
        "2020_plus_evaluation_performed": False,
        "selected_ridge_development_configs_preserved": selected_ridge,
        "ridge_nested_selected_path_source": str(ridge_path),
    }

    (outdir / "linear_family_v011_patch_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console output.
    # -------------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("v0.1.1 COMPLETE POOLED OUTER RESULTS — BT2-BT5")
    print("=" * 92)
    print(
        pooled.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 92)
    print("v0.1.1 LINEAR CANDIDATES vs CURRENT INCUMBENT")
    print("Positive improvement = linear candidate lower MAE / better")
    print("=" * 92)

    vs_inc = paired[
        paired["reference"] == "current_incumbent"
    ].copy()

    print(
        vs_inc.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 92)
    print("v0.1.1 FOLD WIN COUNTS vs CURRENT INCUMBENT")
    print("=" * 92)

    wins_inc = wins[
        wins["reference"] == "current_incumbent"
    ].copy()

    print(wins_inc.to_string(index=False))

    print("\nPASS — v0.1.1 reporting/comparison hotfix complete.")
    print(f"Outputs written to: {outdir}")


if __name__ == "__main__":
    main()

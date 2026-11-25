#!/usr/bin/env python
"""
DMC Film Reception Thesis
HGBT Three-Target Temporal Model Competition v0.1

Targets
-------
1. critic_score
2. audience_score
3. score_gap  (audience_score - critic_score)

Purpose
-------
Begin a controlled HistGradientBoostingRegressor (HGBT) model-family
competition against the current frozen Random Forest incumbents.

The script deliberately DOES NOT perform feature selection.

To isolate model-family effects, HGBT and RF receive the SAME target-specific
raw predictor sets:

    critic_score:
        63 predictors (current RF-63 incumbent)

    audience_score:
        62 predictors (all 63 except release_year; current frozen RF-62)

    score_gap:
        61 predictors (all 63 except
        us_theatrical_release_day_of_year_sin and
        us_theatrical_release_day_of_year_cos;
        current frozen RF-61 specification)

Primary metric
--------------
Mean Absolute Error (MAE).

HGBT loss
---------
absolute_error

Why early_stopping=False?
-------------------------
scikit-learn's built-in HGBT early stopping normally creates an internal
validation subset. That is convenient for IID data but is not ideal for this
chronological thesis design. We instead predeclare learning-rate/max-iteration
pairs and evaluate them using explicit temporal folds.

Design
------
A. NESTED TEMPORAL MODEL-FAMILY COMPARISON

For outer folds BT2-BT5:
    * HGBT configuration is selected using ONLY earlier historical folds.
    * The selected HGBT is evaluated on the current outer fold.
    * The frozen target-specific RF incumbent is evaluated on the same fold.
    * A median DummyRegressor is evaluated on the same fold.

Thus the current outer fold is not used to select its HGBT configuration.

B. FINAL DEVELOPMENT CONFIGURATION SELECTION

After the nested comparison is complete, all predeclared HGBT configurations
are evaluated across BT1-BT5. One final target-specific HGBT configuration is
selected by mean temporal MAE.

This selected configuration is a DEVELOPMENT specification. The performance
used to select it is not an independent final-test estimate.

C. OPTIONAL EXPOSED 2015-2020 BENCHMARK

With --run-exposed-2015-2020, the frozen HGBT specification is trained through
2015-06-11 and compared with the frozen RF incumbent on 2015-06-12 through
2020-02-14.

This period has already been used elsewhere in DMC development and MUST be
reported as PREVIOUSLY EXPOSED / NON-INDEPENDENT.

No 2020+ final-period evaluation occurs in this script.

Default input
-------------
data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet

Default output
--------------
reports/hgb_three_targets_temporal_competition_v01/

Typical full run
----------------
python scripts/build_hgb_three_targets_temporal_competition_v01.py

Smoke test
----------
python scripts/build_hgb_three_targets_temporal_competition_v01.py `
  --smoke `
  --output-dir reports/hgb_three_targets_temporal_competition_v01_SMOKE

Optional exposed 2015-2020 benchmark
------------------------------------
Run only AFTER reviewing the nested results:

python scripts/build_hgb_three_targets_temporal_competition_v01.py `
  --run-exposed-2015-2020
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


# =============================================================================
# FROZEN DATA / FEATURE DESIGN
# =============================================================================

DEFAULT_DATA = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
)
DEFAULT_OUTPUT = Path("reports/hgb_three_targets_temporal_competition_v01")
DATE_COL = "release_date_theaters"

TARGETS_DEFAULT = ["critic_score", "audience_score", "score_gap"]

RF_SEEDS_DEFAULT = [163, 271, 397, 503, 617, 733, 859, 977, 1091, 1213]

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
        "rf_label": "rf63_all_features",
        "rf_max_depth": None,
        "rf_min_samples_leaf": 5,
        "rf_max_features": 0.5,
    },
    "audience_score": {
        "features": [f for f in ALL_63_FEATURES if f != "release_year"],
        "feature_set_label": "all_62_minus_release_year",
        "rf_label": "rf62_all_minus_release_year",
        "rf_max_depth": 12,
        "rf_min_samples_leaf": 5,
        "rf_max_features": 0.5,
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
        "rf_label": "rf61_all_minus_us_timing",
        "rf_max_depth": None,
        "rf_min_samples_leaf": 5,
        "rf_max_features": 0.5,
    },
}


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

DEVELOPMENT_END = pd.Timestamp("2015-06-11")
EXPOSED_2015_2020_END = pd.Timestamp("2020-02-14")


# =============================================================================
# PREDECLARED HGBT GRID
# =============================================================================
#
# Learning-rate / iteration pairs are intentionally coupled so that each
# configuration receives roughly comparable total boosting opportunity.
#
# The grid includes the earlier DMC HGB neighborhood around:
# learning_rate=.05, max_leaf_nodes=31, l2=0.
#
# No search-space expansion should occur after viewing results.
# =============================================================================

HGB_GRID = [
    {
        "config_id": "H01_lr003_i500_leaf15_min20_l20",
        "learning_rate": 0.03,
        "max_iter": 500,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
    },
    {
        "config_id": "H02_lr003_i500_leaf31_min20_l21",
        "learning_rate": 0.03,
        "max_iter": 500,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
    {
        "config_id": "H03_lr005_i300_leaf15_min20_l20",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
    },
    {
        "config_id": "H04_lr005_i300_leaf31_min20_l20",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 0.0,
    },
    {
        "config_id": "H05_lr005_i300_leaf31_min30_l21",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
    },
    {
        "config_id": "H06_lr005_i300_leaf63_min30_l21",
        "learning_rate": 0.05,
        "max_iter": 300,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
    },
    {
        "config_id": "H07_lr010_i150_leaf15_min20_l21",
        "learning_rate": 0.10,
        "max_iter": 150,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
    {
        "config_id": "H08_lr010_i150_leaf31_min30_l21",
        "learning_rate": 0.10,
        "max_iter": 150,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
    },
]


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def parse_csv_list(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_int_list(value: str) -> List[int]:
    out = [int(x) for x in parse_csv_list(value)]
    if not out:
        raise ValueError("At least one integer value is required.")
    return out


def load_table(path: Path) -> pd.DataFrame:
    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError("Input must be .parquet, .csv, or .csv.gz")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def derive_score_gap_if_needed(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "score_gap" not in out.columns:
        if {"audience_score", "critic_score"}.issubset(out.columns):
            out["score_gap"] = (
                pd.to_numeric(out["audience_score"], errors="coerce")
                - pd.to_numeric(out["critic_score"], errors="coerce")
            )
        else:
            raise KeyError(
                "score_gap is absent and cannot be derived because critic_score "
                "and/or audience_score are missing."
            )
    return out


def audit_score_gap(df: pd.DataFrame) -> Dict[str, object]:
    if not {"score_gap", "audience_score", "critic_score"}.issubset(df.columns):
        return {"audited": False}

    stored = pd.to_numeric(df["score_gap"], errors="coerce")
    derived = (
        pd.to_numeric(df["audience_score"], errors="coerce")
        - pd.to_numeric(df["critic_score"], errors="coerce")
    )
    mask = stored.notna() & derived.notna()
    if mask.sum() == 0:
        return {"audited": True, "comparable_rows": 0, "consistent": None}

    max_abs_diff = float(np.max(np.abs(stored[mask].to_numpy() - derived[mask].to_numpy())))
    return {
        "audited": True,
        "comparable_rows": int(mask.sum()),
        "max_abs_difference": max_abs_diff,
        "consistent_with_audience_minus_critic": bool(max_abs_diff < 1e-9),
    }


def assert_design(df: pd.DataFrame, targets: Sequence[str]) -> None:
    required = {DATE_COL} | set(ALL_63_FEATURES) | set(targets)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(
            "Dataset is missing required columns:\n  " + "\n  ".join(missing)
        )

    forbidden_targets = {
        "critic_score",
        "audience_score",
        "score_gap",
        "absolute_gap",
        "absolute_score_gap",
    }
    for target in targets:
        leaked = sorted(
            forbidden_targets.intersection(TARGET_CONFIG[target]["features"])
        )
        if leaked:
            raise RuntimeError(
                f"TARGET LEAKAGE in {target} predictor set: {leaked}"
            )


def target_complete(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = df.copy()
    out[target] = pd.to_numeric(out[target], errors="coerce")
    return out[out[target].notna()].copy()


def fold_frames(
    td: pd.DataFrame,
    fold: TemporalFold,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = td[
        (td["_model_date"] >= pd.Timestamp(fold.train_start))
        & (td["_model_date"] <= pd.Timestamp(fold.train_end))
    ].copy()
    ev = td[
        (td["_model_date"] >= pd.Timestamp(fold.eval_start))
        & (td["_model_date"] <= pd.Timestamp(fold.eval_end))
    ].copy()

    if len(train) == 0 or len(ev) == 0:
        raise RuntimeError(
            f"{fold.fold}: empty training or evaluation period "
            f"(train={len(train)}, eval={len(ev)})."
        )
    return train, ev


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
        raise RuntimeError("All predictors are missing in this training period.")
    return usable, dropped


# =============================================================================
# HGBT PIPELINE
# =============================================================================

def make_hgb_pipeline(
    features: Sequence[str],
    config: dict,
    *,
    random_state: int = 163,
) -> Pipeline:
    """
    Fold-local preprocessing:
      numeric: passthrough (HGBT handles NaN natively)
      categorical: constant missing fill + fold-local ordinal encoding

    The ordinal-coded categorical columns are explicitly marked categorical
    in HGBT, so they are NOT treated as ordered numeric quantities.
    """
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
                    SimpleImputer(strategy="constant", fill_value="__MISSING__"),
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

    hgb_kwargs = dict(
        loss="absolute_error",
        learning_rate=config["learning_rate"],
        max_iter=config["max_iter"],
        max_leaf_nodes=config["max_leaf_nodes"],
        max_depth=None,
        min_samples_leaf=config["min_samples_leaf"],
        l2_regularization=config["l2_regularization"],
        max_bins=255,
        categorical_features=categorical_mask,
        early_stopping=False,
        random_state=random_state,
    )

    hgb = HistGradientBoostingRegressor(**hgb_kwargs)

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("hgb", hgb),
        ]
    )


def categorical_cardinality_audit(
    train: pd.DataFrame,
    features: Sequence[str],
) -> Dict[str, int]:
    """
    HGBT categorical features must fit within max_bins categories.

    Missing is imputed to one explicit category. Unknown evaluation categories
    are encoded -1 and treated as missing by HGBT.
    """
    result = {}
    for col in features:
        if col in CATEGORICAL_RAW:
            n = int(train[col].astype("object").fillna("__MISSING__").nunique())
            result[col] = n
            if n > 255:
                raise ValueError(
                    f"Categorical feature {col} has {n} training categories, "
                    "which exceeds HGBT max_bins=255."
                )
    return result


def fit_predict_hgb(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    requested_features: Sequence[str],
    config: dict,
) -> Tuple[np.ndarray, dict]:
    features, dropped = usable_features(train, requested_features)
    cardinality = categorical_cardinality_audit(train, features)

    pipe = make_hgb_pipeline(features, config)
    pipe.fit(train[features], train[target].to_numpy(dtype=float))
    pred = pipe.predict(ev[features])

    meta = {
        "requested_feature_count": len(requested_features),
        "usable_feature_count": len(features),
        "all_missing_features_dropped": "|".join(dropped),
        "categorical_cardinality": cardinality,
        "n_iter_fitted": int(pipe.named_steps["hgb"].n_iter_),
    }
    return pred, meta


# =============================================================================
# RANDOM FOREST INCUMBENT PIPELINE
# =============================================================================

def make_rf_pipeline(
    features: Sequence[str],
    cfg: dict,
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
            steps=[("imputer", SimpleImputer(strategy="median"))]
        )
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="constant", fill_value="__MISSING__"),
                ),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        criterion="squared_error",
        max_depth=cfg["rf_max_depth"],
        min_samples_leaf=cfg["rf_min_samples_leaf"],
        max_features=cfg["rf_max_features"],
        max_samples=None,
        bootstrap=True,
        random_state=seed,
        n_jobs=n_jobs,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("rf", rf),
        ]
    )


def fit_predict_rf_ensemble(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    cfg: dict,
    seeds: Sequence[int],
    n_estimators: int,
    n_jobs: int,
    fold_label: str,
) -> Tuple[np.ndarray, List[dict]]:
    requested = cfg["features"]
    features, dropped = usable_features(train, requested)

    preds = []
    seed_rows = []

    for seed in seeds:
        print(
            f"      RF incumbent | {target} | {fold_label} | "
            f"seed={seed} | features={len(features)}"
        )
        pipe = make_rf_pipeline(
            features,
            cfg,
            n_estimators=n_estimators,
            seed=seed,
            n_jobs=n_jobs,
        )
        pipe.fit(train[features], train[target].to_numpy(dtype=float))
        pred = pipe.predict(ev[features])
        preds.append(pred)

        m = regression_metrics(ev[target].to_numpy(dtype=float), pred)
        seed_rows.append(
            {
                "target": target,
                "fold": fold_label,
                "spec": cfg["rf_label"],
                "seed": seed,
                "train_rows": len(train),
                "eval_rows": len(ev),
                "feature_count": len(features),
                "all_missing_features_dropped": "|".join(dropped),
                **m,
            }
        )

    ensemble = np.mean(np.vstack(preds), axis=0)
    return ensemble, seed_rows


def fit_predict_dummy(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    target: str,
) -> np.ndarray:
    model = DummyRegressor(strategy="median")
    model.fit(
        np.zeros((len(train), 1)),
        train[target].to_numpy(dtype=float),
    )
    return model.predict(np.zeros((len(ev), 1)))


# =============================================================================
# SELECTION / UNCERTAINTY HELPERS
# =============================================================================

def select_best_config(summary: pd.DataFrame) -> pd.Series:
    """
    Predeclared tie hierarchy:
      1. lower mean MAE
      2. lower mean RMSE
      3. lower MAE standard deviation
      4. fewer max_leaf_nodes
      5. larger min_samples_leaf
      6. lower max_iter
      7. config_id lexical order
    """
    s = summary.copy()
    s["_neg_min_samples_leaf"] = -s["min_samples_leaf"]
    s = s.sort_values(
        [
            "mean_mae",
            "mean_rmse",
            "sd_mae",
            "max_leaf_nodes",
            "_neg_min_samples_leaf",
            "max_iter",
            "config_id",
        ],
        ascending=True,
        kind="mergesort",
    )
    return s.iloc[0]


def paired_bootstrap_mae_difference(
    y_true: np.ndarray,
    pred_hgb: np.ndarray,
    pred_reference: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> dict:
    """
    Positive value = HGBT has lower MAE than reference.
    """
    y = np.asarray(y_true, dtype=float)
    h = np.abs(y - np.asarray(pred_hgb, dtype=float))
    r = np.abs(y - np.asarray(pred_reference, dtype=float))
    delta = r - h

    point = float(delta.mean())
    if reps <= 0:
        return {
            "mae_improvement_hgb_vs_reference": point,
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

    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "mae_improvement_hgb_vs_reference": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_reps": int(reps),
    }


# =============================================================================
# INNER TEMPORAL GRID EVALUATION
# =============================================================================

def evaluate_hgb_grid_on_folds(
    td: pd.DataFrame,
    *,
    target: str,
    folds: Sequence[TemporalFold],
    grid: Sequence[dict],
    verbose_prefix: str,
) -> pd.DataFrame:
    rows = []

    for config in grid:
        for fold in folds:
            train, ev = fold_frames(td, fold)

            print(
                f"      {verbose_prefix} | {target} | {fold.fold} | "
                f"{config['config_id']}"
            )

            pred, meta = fit_predict_hgb(
                train,
                ev,
                target=target,
                requested_features=TARGET_CONFIG[target]["features"],
                config=config,
            )
            m = regression_metrics(ev[target].to_numpy(dtype=float), pred)

            rows.append(
                {
                    "target": target,
                    "fold": fold.fold,
                    "config_id": config["config_id"],
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **config,
                    **{
                        "requested_feature_count": meta["requested_feature_count"],
                        "usable_feature_count": meta["usable_feature_count"],
                        "all_missing_features_dropped": meta[
                            "all_missing_features_dropped"
                        ],
                        "n_iter_fitted": meta["n_iter_fitted"],
                    },
                    **m,
                }
            )

    return pd.DataFrame(rows)


def summarize_candidate_metrics(candidate_df: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "target",
        "config_id",
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
    ]
    summary = (
        candidate_df.groupby(keys, as_index=False)
        .agg(
            folds=("fold", "nunique"),
            mean_mae=("mae", "mean"),
            sd_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
        )
    )
    summary["sd_mae"] = summary["sd_mae"].fillna(0.0)
    return summary


# =============================================================================
# NESTED TEMPORAL MODEL-FAMILY COMPARISON
# =============================================================================

def run_nested_temporal_comparison(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    grid: Sequence[dict],
    rf_seeds: Sequence[int],
    rf_n_estimators: int,
    rf_n_jobs: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    outdir: Path,
) -> dict:
    """
    Single-pass chronological nested comparison.

    Each HGBT candidate is fit exactly once per target/fold.

    For BT2-BT5, the HGBT config used for the OUTER comparison is selected
    strictly from candidate metrics already observed in earlier folds. Only
    after that selection is frozen do we fit/evaluate the selected config on
    the current fold. The remaining configs are then evaluated on the current
    fold solely so their results become available for selection in later
    folds and for the final BT1-BT5 development summary.
    """
    all_candidate_rows: List[dict] = []
    inner_selection_rows: List[dict] = []
    outer_metric_rows: List[dict] = []
    outer_prediction_rows: List[dict] = []
    rf_seed_rows: List[dict] = []
    outer_comparison_rows: List[dict] = []
    selected_final: Dict[str, dict] = {}

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)
        target_candidate_rows: List[dict] = []

        print("\n" + "=" * 88)
        print(f"SEQUENTIAL NESTED TEMPORAL MODEL-FAMILY COMPARISON — {target}")
        print("=" * 88)

        for fold_idx, fold in enumerate(HISTORICAL_FOLDS):
            train, ev = fold_frames(td, fold)
            y = ev[target].to_numpy(dtype=float)

            selected_id = None
            selected_cfg = None

            if fold_idx >= 1:
                prior_df = pd.DataFrame(target_candidate_rows)
                prior_df = prior_df[
                    prior_df["fold"].isin(
                        [f.fold for f in HISTORICAL_FOLDS[:fold_idx]]
                    )
                ].copy()
                prior_summary = summarize_candidate_metrics(prior_df)
                best = select_best_config(prior_summary)
                selected_id = str(best["config_id"])
                selected_cfg = next(
                    c for c in grid if c["config_id"] == selected_id
                )

                inner_selection_rows.append(
                    {
                        "target": target,
                        "outer_fold": fold.fold,
                        "inner_folds": "|".join(
                            f.fold for f in HISTORICAL_FOLDS[:fold_idx]
                        ),
                        "selected_config_id": selected_id,
                        "inner_mean_mae": float(best["mean_mae"]),
                        "inner_mean_rmse": float(best["mean_rmse"]),
                        "inner_mean_r2": float(best["mean_r2"]),
                        **selected_cfg,
                    }
                )

                print(
                    f"\n  {fold.fold}: selected HGBT from PRIOR folds only: "
                    f"{selected_id}"
                )
            else:
                print(
                    "\n  BT1: development grid initialization only; "
                    "no outer model-family comparison."
                )

            # Fit the preselected outer HGBT first. No current-fold candidate
            # result exists before this outer prediction is generated.
            selected_pred = None
            if selected_cfg is not None:
                print(
                    f"      OUTER HGBT | {target} | {fold.fold} | "
                    f"{selected_id}"
                )
                selected_pred, meta = fit_predict_hgb(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["features"],
                    config=selected_cfg,
                )
                m = regression_metrics(y, selected_pred)
                row = {
                    "target": target,
                    "fold": fold.fold,
                    "config_id": selected_cfg["config_id"],
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **selected_cfg,
                    "requested_feature_count": meta["requested_feature_count"],
                    "usable_feature_count": meta["usable_feature_count"],
                    "all_missing_features_dropped": meta[
                        "all_missing_features_dropped"
                    ],
                    "n_iter_fitted": meta["n_iter_fitted"],
                    **m,
                }
                target_candidate_rows.append(row)
                all_candidate_rows.append(row)

            # Evaluate every remaining HGBT candidate on this fold only AFTER
            # the current-fold selected model is frozen/evaluated. These rows
            # become eligible for subsequent-fold selection and final dev grid.
            for config in grid:
                if selected_id is not None and config["config_id"] == selected_id:
                    continue

                print(
                    f"      DEV GRID | {target} | {fold.fold} | "
                    f"{config['config_id']}"
                )
                pred, meta = fit_predict_hgb(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["features"],
                    config=config,
                )
                m = regression_metrics(y, pred)
                row = {
                    "target": target,
                    "fold": fold.fold,
                    "config_id": config["config_id"],
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **config,
                    "requested_feature_count": meta["requested_feature_count"],
                    "usable_feature_count": meta["usable_feature_count"],
                    "all_missing_features_dropped": meta[
                        "all_missing_features_dropped"
                    ],
                    "n_iter_fitted": meta["n_iter_fitted"],
                    **m,
                }
                target_candidate_rows.append(row)
                all_candidate_rows.append(row)

            # BT1 has no prior history from which to select an HGBT config.
            if fold_idx == 0:
                continue

            # Frozen RF incumbent and dummy on the same outer fold.
            rf_pred, rf_rows = fit_predict_rf_ensemble(
                train,
                ev,
                target=target,
                cfg=cfg,
                seeds=rf_seeds,
                n_estimators=rf_n_estimators,
                n_jobs=rf_n_jobs,
                fold_label=fold.fold,
            )
            rf_seed_rows.extend(rf_rows)
            dummy_pred = fit_predict_dummy(train, ev, target)

            hgb_m = regression_metrics(y, selected_pred)
            rf_m = regression_metrics(y, rf_pred)
            dummy_m = regression_metrics(y, dummy_pred)

            for spec, pred_m in [
                ("hgb_nested_selected", hgb_m),
                (cfg["rf_label"], rf_m),
                ("median_dummy", dummy_m),
            ]:
                outer_metric_rows.append(
                    {
                        "target": target,
                        "outer_fold": fold.fold,
                        "spec": spec,
                        "selected_hgb_config": (
                            selected_id if spec == "hgb_nested_selected" else ""
                        ),
                        "train_rows": len(train),
                        "eval_rows": len(ev),
                        "feature_set_label": cfg["feature_set_label"],
                        "feature_count": len(cfg["features"]),
                        **pred_m,
                    }
                )

            cmp_rf = paired_bootstrap_mae_difference(
                y,
                selected_pred,
                rf_pred,
                reps=bootstrap_reps,
                seed=bootstrap_seed + len(outer_comparison_rows) + 1,
            )
            cmp_dummy = paired_bootstrap_mae_difference(
                y,
                selected_pred,
                dummy_pred,
                reps=bootstrap_reps,
                seed=bootstrap_seed + len(outer_comparison_rows) + 1001,
            )
            outer_comparison_rows.extend(
                [
                    {
                        "target": target,
                        "outer_fold": fold.fold,
                        "candidate": "hgb_nested_selected",
                        "reference": cfg["rf_label"],
                        "selected_hgb_config": selected_id,
                        **cmp_rf,
                    },
                    {
                        "target": target,
                        "outer_fold": fold.fold,
                        "candidate": "hgb_nested_selected",
                        "reference": "median_dummy",
                        "selected_hgb_config": selected_id,
                        **cmp_dummy,
                    },
                ]
            )

            for i in range(len(ev)):
                outer_prediction_rows.append(
                    {
                        "target": target,
                        "outer_fold": fold.fold,
                        "row_index": int(ev.index[i]),
                        "release_date_theaters": str(
                            ev["_model_date"].iloc[i].date()
                        ),
                        "y_true": float(y[i]),
                        "pred_hgb": float(selected_pred[i]),
                        "pred_rf": float(rf_pred[i]),
                        "pred_dummy": float(dummy_pred[i]),
                        "selected_hgb_config": selected_id,
                        "rf_reference": cfg["rf_label"],
                    }
                )

        # After BT1-BT5 are complete, select ONE development HGBT config using
        # all five historical folds. This does not alter nested outer results.
        target_grid_df = pd.DataFrame(target_candidate_rows)
        final_summary = summarize_candidate_metrics(target_grid_df)
        best = select_best_config(final_summary)
        best_id = str(best["config_id"])
        best_cfg = next(c for c in grid if c["config_id"] == best_id)

        selected_final[target] = {
            "target": target,
            "selected_config_id": best_id,
            "feature_set_label": cfg["feature_set_label"],
            "feature_count": len(cfg["features"]),
            "features": cfg["features"],
            "selection_metric": "mean temporal MAE across BT1-BT5",
            "development_mean_mae": float(best["mean_mae"]),
            "development_sd_mae": float(best["sd_mae"]),
            "development_mean_rmse": float(best["mean_rmse"]),
            "development_mean_r2": float(best["mean_r2"]),
            "hgb": {
                "loss": "absolute_error",
                "early_stopping": False,
                "max_depth": None,
                "max_bins": 255,
                "random_state": 163,
                **best_cfg,
            },
            "status": "DEVELOPMENT_SELECTED_NOT_INDEPENDENTLY_TESTED",
        }

    candidate_df = pd.DataFrame(all_candidate_rows)
    candidate_summary_parts = []
    for target in targets:
        candidate_summary_parts.append(
            summarize_candidate_metrics(
                candidate_df[candidate_df["target"] == target].copy()
            )
        )
    candidate_summary_df = pd.concat(candidate_summary_parts, ignore_index=True)

    inner_selections = pd.DataFrame(inner_selection_rows)
    outer_metrics = pd.DataFrame(outer_metric_rows)
    outer_predictions = pd.DataFrame(outer_prediction_rows)
    rf_seed_metrics = pd.DataFrame(rf_seed_rows)
    outer_comparisons = pd.DataFrame(outer_comparison_rows)

    candidate_df.to_csv(
        outdir / "development_grid_fold_metrics.csv", index=False
    )
    # Compatibility alias: this contains all chronologically accumulated
    # candidate/fold results used for later-fold selection.
    candidate_df.to_csv(
        outdir / "nested_inner_candidate_metrics.csv", index=False
    )
    candidate_summary_df.to_csv(
        outdir / "development_grid_summary.csv", index=False
    )
    inner_selections.to_csv(
        outdir / "nested_inner_selected_configs.csv", index=False
    )
    outer_metrics.to_csv(
        outdir / "nested_outer_fold_metrics.csv", index=False
    )
    outer_predictions.to_csv(
        outdir / "nested_outer_predictions.csv", index=False
    )
    rf_seed_metrics.to_csv(
        outdir / "nested_rf_seed_metrics.csv", index=False
    )
    outer_comparisons.to_csv(
        outdir / "nested_outer_fold_paired_mae_comparisons.csv", index=False
    )

    (outdir / "selected_hgb_development_configs.json").write_text(
        json.dumps(selected_final, indent=2),
        encoding="utf-8",
    )

    # Pooled outer-fold comparison (BT2-BT5 only).
    pooled_rows = []
    pooled_cmp_rows = []
    win_rows = []

    for target in targets:
        cfg = TARGET_CONFIG[target]
        p = outer_predictions[outer_predictions["target"] == target].copy()
        y = p["y_true"].to_numpy(dtype=float)
        h = p["pred_hgb"].to_numpy(dtype=float)
        r = p["pred_rf"].to_numpy(dtype=float)
        d = p["pred_dummy"].to_numpy(dtype=float)

        for spec, pred in [
            ("hgb_nested_selected", h),
            (cfg["rf_label"], r),
            ("median_dummy", d),
        ]:
            pooled_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "pooled_outer_rows": len(p),
                    **regression_metrics(y, pred),
                }
            )

        for ref_label, ref_pred in [
            (cfg["rf_label"], r),
            ("median_dummy", d),
        ]:
            pooled_cmp_rows.append(
                {
                    "target": target,
                    "candidate": "hgb_nested_selected",
                    "reference": ref_label,
                    "pooled_outer_rows": len(p),
                    **paired_bootstrap_mae_difference(
                        y,
                        h,
                        ref_pred,
                        reps=bootstrap_reps,
                        seed=bootstrap_seed + 5000 + len(pooled_cmp_rows),
                    ),
                }
            )

        target_metrics = outer_metrics[outer_metrics["target"] == target]
        for ref_label in [cfg["rf_label"], "median_dummy"]:
            wins = ties = losses = 0
            for fold in HISTORICAL_FOLDS[1:]:
                hm = float(
                    target_metrics[
                        (target_metrics["outer_fold"] == fold.fold)
                        & (target_metrics["spec"] == "hgb_nested_selected")
                    ]["mae"].iloc[0]
                )
                rm = float(
                    target_metrics[
                        (target_metrics["outer_fold"] == fold.fold)
                        & (target_metrics["spec"] == ref_label)
                    ]["mae"].iloc[0]
                )
                if hm < rm - 1e-12:
                    wins += 1
                elif hm > rm + 1e-12:
                    losses += 1
                else:
                    ties += 1

            win_rows.append(
                {
                    "target": target,
                    "candidate": "hgb_nested_selected",
                    "reference": ref_label,
                    "outer_fold_wins": wins,
                    "outer_fold_ties": ties,
                    "outer_fold_losses": losses,
                }
            )

    pooled_metrics = pd.DataFrame(pooled_rows)
    pooled_comparisons = pd.DataFrame(pooled_cmp_rows)
    win_counts = pd.DataFrame(win_rows)

    pooled_metrics.to_csv(
        outdir / "nested_pooled_outer_metrics.csv", index=False
    )
    pooled_comparisons.to_csv(
        outdir / "nested_pooled_paired_mae_comparisons.csv", index=False
    )
    win_counts.to_csv(
        outdir / "nested_outer_fold_win_counts.csv", index=False
    )

    return {
        "candidate_fold_metrics": candidate_df,
        "candidate_summary": candidate_summary_df,
        "inner_selections": inner_selections,
        "outer_metrics": outer_metrics,
        "outer_predictions": outer_predictions,
        "pooled_metrics": pooled_metrics,
        "pooled_comparisons": pooled_comparisons,
        "win_counts": win_counts,
        "selected_configs": selected_final,
    }


# =============================================================================
# OPTIONAL EXPOSED 2015-2020 BENCHMARK
# =============================================================================

def run_exposed_2015_2020(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    selected_configs: Dict[str, dict],
    rf_seeds: Sequence[int],
    rf_n_estimators: int,
    rf_n_jobs: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    outdir: Path,
) -> None:
    print("\n" + "!" * 88)
    print("EXPOSED 2015-2020 BENCHMARK — PREVIOUSLY EXPOSED / NON-INDEPENDENT")
    print("This benchmark MUST NOT be described as a new final test.")
    print("!" * 88)

    metric_rows = []
    comparison_rows = []
    prediction_rows = []
    rf_seed_rows = []

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)

        train = td[td["_model_date"] <= DEVELOPMENT_END].copy()
        ev = td[
            (td["_model_date"] > DEVELOPMENT_END)
            & (td["_model_date"] <= EXPOSED_2015_2020_END)
        ].copy()

        if len(train) == 0 or len(ev) == 0:
            raise RuntimeError(
                f"{target}: empty exposed 2015-2020 train/evaluation set."
            )

        selected_id = selected_configs[target]["selected_config_id"]
        selected_cfg = {
            k: selected_configs[target]["hgb"][k]
            for k in [
                "config_id", "learning_rate", "max_iter",
                "max_leaf_nodes", "min_samples_leaf",
                "l2_regularization",
            ]
        }

        hgb_pred, _ = fit_predict_hgb(
            train,
            ev,
            target=target,
            requested_features=cfg["features"],
            config=selected_cfg,
        )
        rf_pred, rf_rows = fit_predict_rf_ensemble(
            train,
            ev,
            target=target,
            cfg=cfg,
            seeds=rf_seeds,
            n_estimators=rf_n_estimators,
            n_jobs=rf_n_jobs,
            fold_label="EXPOSED_2015_2020",
        )
        rf_seed_rows.extend(rf_rows)

        dummy_pred = fit_predict_dummy(train, ev, target)
        y = ev[target].to_numpy(dtype=float)

        for spec, pred in [
            ("hgb_frozen_development", hgb_pred),
            (cfg["rf_label"], rf_pred),
            ("median_dummy", dummy_pred),
        ]:
            metric_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "selected_hgb_config": (
                        selected_id if spec == "hgb_frozen_development" else ""
                    ),
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **regression_metrics(y, pred),
                }
            )

        for ref_label, ref_pred in [
            (cfg["rf_label"], rf_pred),
            ("median_dummy", dummy_pred),
        ]:
            comparison_rows.append(
                {
                    "target": target,
                    "candidate": "hgb_frozen_development",
                    "reference": ref_label,
                    "selected_hgb_config": selected_id,
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                    **paired_bootstrap_mae_difference(
                        y,
                        hgb_pred,
                        ref_pred,
                        reps=bootstrap_reps,
                        seed=bootstrap_seed + 9000 + len(comparison_rows),
                    ),
                }
            )

        for i in range(len(ev)):
            prediction_rows.append(
                {
                    "target": target,
                    "row_index": int(ev.index[i]),
                    "release_date_theaters": str(
                        ev["_model_date"].iloc[i].date()
                    ),
                    "y_true": float(y[i]),
                    "pred_hgb": float(hgb_pred[i]),
                    "pred_rf": float(rf_pred[i]),
                    "pred_dummy": float(dummy_pred[i]),
                    "selected_hgb_config": selected_id,
                    "rf_reference": cfg["rf_label"],
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                }
            )

    pd.DataFrame(metric_rows).to_csv(
        outdir / "exposed_2015_2020_metrics.csv", index=False
    )
    pd.DataFrame(comparison_rows).to_csv(
        outdir / "exposed_2015_2020_paired_mae_comparisons.csv",
        index=False,
    )
    pd.DataFrame(prediction_rows).to_csv(
        outdir / "exposed_2015_2020_predictions.csv", index=False
    )
    pd.DataFrame(rf_seed_rows).to_csv(
        outdir / "exposed_2015_2020_rf_seed_metrics.csv", index=False
    )


# =============================================================================
# OPTIONAL FIT OF DEVELOPMENT MODELS
# =============================================================================

def fit_development_models(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    selected_configs: Dict[str, dict],
    outdir: Path,
) -> None:
    model_dir = outdir / "development_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)
        train = td[td["_model_date"] <= DEVELOPMENT_END].copy()

        config_id = selected_configs[target]["selected_config_id"]
        config = {
            k: selected_configs[target]["hgb"][k]
            for k in [
                "config_id", "learning_rate", "max_iter",
                "max_leaf_nodes", "min_samples_leaf",
                "l2_regularization",
            ]
        }

        features, dropped = usable_features(train, cfg["features"])
        pipe = make_hgb_pipeline(features, config)
        pipe.fit(train[features], train[target].to_numpy(dtype=float))

        payload = {
            "target": target,
            "model_family": "HistGradientBoostingRegressor",
            "status": "DEVELOPMENT_MODEL_NOT_INDEPENDENTLY_TESTED",
            "training_end": str(DEVELOPMENT_END.date()),
            "feature_set_label": cfg["feature_set_label"],
            "features": features,
            "all_missing_features_dropped": dropped,
            "selected_config_id": config_id,
            "config": config,
            "model": pipe,
        }

        path = model_dir / f"hgb_{target}_development.joblib"
        joblib.dump(payload, path, compress=3)
        print(f"Saved DEVELOPMENT HGBT: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Nested temporal HGBT model-family competition for DMC Critic, "
            "Audience, and Signed Score Gap regression."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--targets",
        default=",".join(TARGETS_DEFAULT),
        help="Comma-separated subset of critic_score,audience_score,score_gap.",
    )
    parser.add_argument(
        "--rf-seeds",
        default=",".join(str(x) for x in RF_SEEDS_DEFAULT),
    )
    parser.add_argument("--rf-n-estimators", type=int, default=600)
    parser.add_argument("--rf-n-jobs", type=int, default=-1)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261022)
    parser.add_argument(
        "--run-exposed-2015-2020",
        action="store_true",
        help="Run previously exposed/non-independent 2015-2020 benchmark.",
    )
    parser.add_argument(
        "--fit-development-models",
        action="store_true",
        help=(
            "Fit selected HGBT specifications through 2015-06-11 and save "
            "joblib DEVELOPMENT models. Do this only after reviewing results."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Operational smoke test: critic_score only, first 2 HGBT configs, "
            "50-tree RF, 2 RF seeds, 500 bootstrap reps. Not substantive."
        ),
    )
    args = parser.parse_args()

    targets = parse_csv_list(args.targets)
    unknown = [t for t in targets if t not in TARGET_CONFIG]
    if unknown:
        raise ValueError(
            f"Unknown targets: {unknown}. Allowed: {list(TARGET_CONFIG)}"
        )

    rf_seeds = parse_int_list(args.rf_seeds)
    grid = list(HGB_GRID)

    if args.smoke:
        targets = ["critic_score"]
        grid = []
        for base_cfg in HGB_GRID[:2]:
            c = dict(base_cfg)
            c["config_id"] = c["config_id"] + "_SMOKE"
            c["max_iter"] = min(int(c["max_iter"]), 50)
            grid.append(c)
        rf_seeds = [163, 271]
        args.rf_n_estimators = 50
        args.bootstrap_reps = 500

    if args.rf_n_estimators < 1:
        raise ValueError("--rf-n-estimators must be >= 1")
    if args.bootstrap_reps < 0:
        raise ValueError("--bootstrap-reps must be >= 0")

    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("DMC HGBT THREE-TARGET TEMPORAL MODEL COMPETITION v0.1")
    print("=" * 88)
    print(f"scikit-learn:      {sklearn.__version__}")
    print(f"Data:              {args.data}")
    print(f"Output:            {outdir}")
    print(f"Targets:           {targets}")
    print(f"HGBT configs:      {len(grid)}")
    print("HGBT loss:         absolute_error")
    print("HGBT early stop:   False")
    print(f"RF trees / seed:   {args.rf_n_estimators}")
    print(f"RF seeds:          {rf_seeds}")
    print(f"Bootstrap reps:    {args.bootstrap_reps}")
    print("Feature selection: NONE")
    print("Target leakage:    PROHIBITED")
    print()

    if not args.data.exists():
        raise FileNotFoundError(f"Input data not found: {args.data}")

    # Basic API compatibility audit before fitting anything expensive.
    hgb_signature = inspect.signature(HistGradientBoostingRegressor)
    if "categorical_features" not in hgb_signature.parameters:
        raise RuntimeError(
            "Installed scikit-learn lacks HGBT categorical_features support. "
            "Upgrade scikit-learn before running this script."
        )

    df = load_table(args.data)
    df = derive_score_gap_if_needed(df)
    df["_model_date"] = pd.to_datetime(df[DATE_COL], errors="coerce")

    if df["_model_date"].isna().any():
        raise ValueError(
            f"{DATE_COL} has {int(df['_model_date'].isna().sum())} "
            "missing/unparseable dates."
        )

    assert_design(df, targets)
    gap_audit = audit_score_gap(df)

    # Write frozen design before fitting.
    pd.DataFrame(grid).to_csv(outdir / "hgb_grid_definition.csv", index=False)

    design = {
        "script": "build_hgb_three_targets_temporal_competition_v01.py",
        "method": "nested_temporal_model_family_competition",
        "input": str(args.data),
        "rows": int(len(df)),
        "scikit_learn_version": sklearn.__version__,
        "date_column": DATE_COL,
        "targets": {},
        "historical_folds": [asdict(f) for f in HISTORICAL_FOLDS],
        "nested_outer_folds": [f.fold for f in HISTORICAL_FOLDS[1:]],
        "hgb_grid": grid,
        "hgb_common": {
            "loss": "absolute_error",
            "max_depth": None,
            "max_bins": 255,
            "categorical_handling": (
                "fold-local OrdinalEncoder + HGBT categorical mask"
            ),
            "early_stopping": False,
            "random_state": 163,
        },
        "rf_seeds": rf_seeds,
        "rf_n_estimators": args.rf_n_estimators,
        "bootstrap_reps": args.bootstrap_reps,
        "score_gap_audit": gap_audit,
        "methodological_status": {
            "feature_selection_performed": False,
            "hgb_grid_expansion_after_results_permitted": False,
            "outer_fold_used_for_its_own_hgb_selection": False,
            "nested_outer_result_status": (
                "TEMPORALLY_NESTED_DEVELOPMENT_GENERALIZATION_ESTIMATE"
            ),
            "final_bt1_bt5_config_status": (
                "DEVELOPMENT_SELECTED_NOT_INDEPENDENTLY_TESTED"
            ),
            "exposed_2015_2020_status": (
                "PREVIOUSLY_EXPOSED_NON_INDEPENDENT"
            ),
            "2020_plus_evaluation_performed": False,
        },
    }

    for target in targets:
        cfg = TARGET_CONFIG[target]
        design["targets"][target] = {
            "feature_set_label": cfg["feature_set_label"],
            "feature_count": len(cfg["features"]),
            "features": cfg["features"],
            "rf_reference": {
                "label": cfg["rf_label"],
                "max_depth": cfg["rf_max_depth"],
                "min_samples_leaf": cfg["rf_min_samples_leaf"],
                "max_features": cfg["rf_max_features"],
                "bootstrap": True,
            },
        }
        (outdir / f"features_{target}.txt").write_text(
            "\n".join(cfg["features"]) + "\n",
            encoding="utf-8",
        )

    (outdir / "hgb_competition_design.json").write_text(
        json.dumps(design, indent=2),
        encoding="utf-8",
    )

    nested = run_nested_temporal_comparison(
        df,
        targets=targets,
        grid=grid,
        rf_seeds=rf_seeds,
        rf_n_estimators=args.rf_n_estimators,
        rf_n_jobs=args.rf_n_jobs,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        outdir=outdir,
    )

    selected = nested["selected_configs"]

    if args.run_exposed_2015_2020:
        run_exposed_2015_2020(
            df,
            targets=targets,
            selected_configs=selected,
            rf_seeds=rf_seeds,
            rf_n_estimators=args.rf_n_estimators,
            rf_n_jobs=args.rf_n_jobs,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            outdir=outdir,
        )

    if args.fit_development_models:
        fit_development_models(
            df,
            targets=targets,
            selected_configs=selected,
            outdir=outdir,
        )

    print("\n" + "=" * 88)
    print("NESTED POOLED OUTER RESULTS — BT2-BT5")
    print("=" * 88)
    print(
        nested["pooled_metrics"].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 88)
    print("NESTED POOLED HGBT vs REFERENCE MAE")
    print("Positive improvement = HGBT lower MAE / better")
    print("=" * 88)
    print(
        nested["pooled_comparisons"].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 88)
    print("NESTED OUTER-FOLD WIN COUNTS")
    print("=" * 88)
    print(nested["win_counts"].to_string(index=False))

    print("\n" + "=" * 88)
    print("FINAL DEVELOPMENT HGBT CONFIGURATIONS")
    print("=" * 88)
    for target in targets:
        s = selected[target]
        print(
            f"{target}: {s['selected_config_id']} | "
            f"mean MAE={s['development_mean_mae']:.6f} | "
            f"feature_set={s['feature_set_label']}"
        )

    run_summary = {
        "status": "PASS",
        "smoke_mode": bool(args.smoke),
        "targets": targets,
        "nested_temporal_comparison_complete": True,
        "final_development_config_selection_complete": True,
        "exposed_2015_2020_run": bool(args.run_exposed_2015_2020),
        "development_models_fit": bool(args.fit_development_models),
        "2020_plus_evaluation_performed": False,
        "next_decision": (
            "Review nested pooled MAE, paired uncertainty, outer-fold win "
            "counts, and selected-config stability before any exposed benchmark."
        ),
    }
    (outdir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2),
        encoding="utf-8",
    )

    print("\nPASS — HGBT three-target temporal competition complete.")
    print(f"Outputs written to: {outdir}")


if __name__ == "__main__":
    main()

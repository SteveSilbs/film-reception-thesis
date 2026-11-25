#!/usr/bin/env python
"""
DMC Film Reception Thesis
XGBoost Three-Target Nested Temporal Competition v0.1

Targets
-------
1. critic_score
2. audience_score
3. score_gap = audience_score - critic_score

Purpose
-------
Evaluate XGBRegressor as a controlled model-family challenger for the three
continuous DMC targets while preserving the target-specific predictor sets and
chronological evaluation logic already established in the project.

PRIMARY METRIC
--------------
MAE

XGBOOST OBJECTIVE
-----------------
reg:absoluteerror

CORE DESIGN
-----------
1. No feature selection occurs here.
2. XGBoost receives the SAME target-specific raw predictor sets as the current
   preferred DMC models:
      critic_score   -> 63 raw predictors
      audience_score -> 62 raw predictors (release_year excluded)
      score_gap      -> 61 raw predictors
                        (US theatrical day-of-year sin/cos excluded)
3. Hyperparameter selection is nested chronologically:
      BT1 initializes candidate evidence.
      BT2 is selected using BT1 only.
      BT3 is selected using BT1-BT2 only.
      BT4 is selected using BT1-BT3 only.
      BT5 is selected using BT1-BT4 only.
4. Each selected XGBoost model is compared on the same outer fold against the
   CURRENT INCUMBENT MODEL PATH:
      critic_score:
          BT2 -> HGBT H06
          BT3 -> HGBT H05
          BT4 -> HGBT H05
          BT5 -> HGBT H05

      audience_score:
          BT2-BT5 -> RF-62 (all predictors except release_year)

      score_gap:
          BT2-BT5 -> HGBT H06

   Those HGBT paths reproduce the prior sequential HGBT experiment rather than
   retrospectively giving the incumbent a different HGBT configuration on each
   fold after looking at that fold.
5. After nested comparison, a final DEVELOPMENT XGBoost configuration is chosen
   from BT1-BT5 mean MAE.
6. Optional exposed benchmark:
      --run-exposed-2015-2020
   compares the frozen final XGBoost configuration with the frozen final current
   incumbent:
      critic_score   -> HGBT H05
      audience_score -> RF-62
      score_gap      -> HGBT H02
   on 2015-06-12 through 2020-02-14.

   This period is PREVIOUSLY EXPOSED / NON-INDEPENDENT and MUST NOT be called
   a new final test.

NO 2020+ EVALUATION OCCURS IN THIS SCRIPT.

DEFAULT INPUT
-------------
data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet

DEFAULT OUTPUT
--------------
reports/xgb_three_targets_temporal_competition_v01/

SMOKE TEST
----------
python scripts/build_xgb_three_targets_temporal_competition_v01.py `
  --smoke `
  --output-dir reports/xgb_three_targets_temporal_competition_v01_SMOKE

FULL RUN
--------
python scripts/build_xgb_three_targets_temporal_competition_v01.py

OPTIONAL EXPOSED BENCHMARK
--------------------------
Run only after reviewing the nested results:

python scripts/build_xgb_three_targets_temporal_competition_v01.py `
  --run-exposed-2015-2020 `
  --output-dir reports/xgb_three_targets_temporal_competition_v01_EXPOSED
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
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
DEFAULT_OUTPUT = Path("reports/xgb_three_targets_temporal_competition_v01")
DATE_COL = "release_date_theaters"

DEFAULT_TARGETS = ["critic_score", "audience_score", "score_gap"]
DEFAULT_RF_SEEDS = [163, 271, 397, 503, 617, 733, 859, 977, 1091, 1213]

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
        "current_incumbent_family": "HGBT",
        "current_incumbent_label": "hgb_current_incumbent",
    },
    "audience_score": {
        "features": [f for f in ALL_63_FEATURES if f != "release_year"],
        "feature_set_label": "all_62_minus_release_year",
        "current_incumbent_family": "RF",
        "current_incumbent_label": "rf62_all_minus_release_year",
    },
    "score_gap": {
        "features": [
            f
            for f in ALL_63_FEATURES
            if f
            not in {
                "us_theatrical_release_day_of_year_sin",
                "us_theatrical_release_day_of_year_cos",
            }
        ],
        "feature_set_label": "all_61_minus_us_timing",
        "current_incumbent_family": "HGBT",
        "current_incumbent_label": "hgb_current_incumbent",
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
# PREDECLARED XGBOOST GRID
# =============================================================================
#
# Grid intentionally kept small. Learning-rate / n-estimator pairs are coupled
# so that lower learning rates receive more boosting rounds.
#
# No search-space expansion should occur after viewing results.
# =============================================================================

XGB_GRID = [
    {
        "config_id": "X01_lr003_n500_d3_mcw5_sub085_col080_l21_a0",
        "learning_rate": 0.03,
        "n_estimators": 500,
        "max_depth": 3,
        "min_child_weight": 5.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X02_lr003_n500_d4_mcw5_sub085_col080_l21_a0",
        "learning_rate": 0.03,
        "n_estimators": 500,
        "max_depth": 4,
        "min_child_weight": 5.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X03_lr005_n300_d3_mcw5_sub085_col080_l21_a0",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "max_depth": 3,
        "min_child_weight": 5.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X04_lr005_n300_d4_mcw5_sub085_col080_l21_a0",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "max_depth": 4,
        "min_child_weight": 5.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X05_lr005_n300_d5_mcw10_sub085_col080_l22_a0",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "max_depth": 5,
        "min_child_weight": 10.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 2.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X06_lr005_n300_d4_mcw10_sub100_col085_l25_a0",
        "learning_rate": 0.05,
        "n_estimators": 300,
        "max_depth": 4,
        "min_child_weight": 10.0,
        "subsample": 1.00,
        "colsample_bytree": 0.85,
        "reg_lambda": 5.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X07_lr010_n150_d3_mcw5_sub085_col080_l21_a0",
        "learning_rate": 0.10,
        "n_estimators": 150,
        "max_depth": 3,
        "min_child_weight": 5.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 1.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    },
    {
        "config_id": "X08_lr010_n150_d4_mcw10_sub085_col080_l22_a005",
        "learning_rate": 0.10,
        "n_estimators": 150,
        "max_depth": 4,
        "min_child_weight": 10.0,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "reg_lambda": 2.0,
        "reg_alpha": 0.05,
        "gamma": 0.0,
    },
]


# =============================================================================
# FROZEN HGBT INCUMBENT SPECIFICATIONS FROM THE PRIOR DMC COMPETITION
# =============================================================================

HGB_CONFIGS = {
    "H02": {
        "config_id": "H02_lr003_i500_leaf31_min20_l21",
        "learning_rate": 0.03,
        "max_iter": 500,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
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

# Sequential incumbent path observed BEFORE this XGBoost experiment.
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

# Frozen final-development incumbent used ONLY for optional exposed benchmark.
FINAL_INCUMBENT = {
    "critic_score": ("HGBT", "H05"),
    "audience_score": ("RF", "RF62"),
    "score_gap": ("HGBT", "H02"),
}


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def parse_csv_list(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_int_list(value: str) -> List[int]:
    values = [int(x) for x in parse_csv_list(value)]
    if not values:
        raise ValueError("At least one integer value is required.")
    return values


def version_tuple(version: str) -> Tuple[int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", version)[:3]]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])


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
                "score_gap is absent and cannot be derived because critic_score "
                "and/or audience_score is missing."
            )
    return out


def audit_score_gap(df: pd.DataFrame) -> dict:
    if not {"score_gap", "critic_score", "audience_score"}.issubset(df.columns):
        return {"audited": False}

    stored = pd.to_numeric(df["score_gap"], errors="coerce")
    derived = (
        pd.to_numeric(df["audience_score"], errors="coerce")
        - pd.to_numeric(df["critic_score"], errors="coerce")
    )
    mask = stored.notna() & derived.notna()

    if int(mask.sum()) == 0:
        return {"audited": True, "comparable_rows": 0, "consistent": None}

    max_abs_diff = float(
        np.max(np.abs(stored[mask].to_numpy() - derived[mask].to_numpy()))
    )
    return {
        "audited": True,
        "comparable_rows": int(mask.sum()),
        "max_abs_difference": max_abs_diff,
        "consistent_with_audience_minus_critic": bool(max_abs_diff < 1e-9),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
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
        overlap = sorted(
            forbidden_targets.intersection(TARGET_CONFIG[target]["features"])
        )
        if overlap:
            raise RuntimeError(
                f"TARGET LEAKAGE detected for {target}: {overlap}"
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
            f"{fold.fold}: empty train/evaluation period "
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
        raise RuntimeError("All requested predictors are missing in training.")
    return usable, dropped


def prepare_raw_frame(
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
# XGBOOST PIPELINE
# =============================================================================

def make_xgb_pipeline(
    features: Sequence[str],
    config: dict,
    *,
    n_jobs: int,
    random_state: int = 163,
) -> Pipeline:
    """
    Stable comparison-oriented preprocessing:

    numeric:
        passthrough; XGBoost handles NaN natively.

    categorical:
        fold-local constant missing imputation + OneHotEncoder(handle_unknown).

    Native XGBoost categorical support exists, but one-hot preprocessing is used
    here deliberately to keep category handling explicit, deterministic, and
    robust across training/evaluation folds.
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
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                    ),
                ),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )

    reg = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        eval_metric="mae",
        booster="gbtree",
        tree_method="hist",
        learning_rate=config["learning_rate"],
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_child_weight=config["min_child_weight"],
        subsample=config["subsample"],
        colsample_bytree=config["colsample_bytree"],
        reg_lambda=config["reg_lambda"],
        reg_alpha=config["reg_alpha"],
        gamma=config["gamma"],
        random_state=random_state,
        n_jobs=n_jobs,
        verbosity=0,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("xgb", reg),
        ]
    )


def fit_predict_xgb(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    requested_features: Sequence[str],
    config: dict,
    n_jobs: int,
) -> Tuple[np.ndarray, dict]:
    features, dropped = usable_features(train, requested_features)

    x_train = prepare_raw_frame(train, features)
    x_eval = prepare_raw_frame(ev, features)
    y_train = train[target].to_numpy(dtype=float)

    pipe = make_xgb_pipeline(
        features,
        config,
        n_jobs=n_jobs,
    )
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_eval)

    return pred, {
        "requested_feature_count": len(requested_features),
        "usable_feature_count": len(features),
        "all_missing_features_dropped": "|".join(dropped),
    }


# =============================================================================
# HGBT INCUMBENT PIPELINE
# =============================================================================

def make_hgb_pipeline(
    features: Sequence[str],
    config: dict,
    *,
    smoke: bool = False,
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

    max_iter = min(config["max_iter"], 50) if smoke else config["max_iter"]

    hgb = HistGradientBoostingRegressor(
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
            ("hgb", hgb),
        ]
    )


def fit_predict_hgb(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    requested_features: Sequence[str],
    hgb_key: str,
    smoke: bool,
) -> np.ndarray:
    features, _ = usable_features(train, requested_features)
    x_train = prepare_raw_frame(train, features)
    x_eval = prepare_raw_frame(ev, features)

    pipe = make_hgb_pipeline(
        features,
        HGB_CONFIGS[hgb_key],
        smoke=smoke,
    )
    pipe.fit(x_train, train[target].to_numpy(dtype=float))
    return pipe.predict(x_eval)


# =============================================================================
# RF INCUMBENT PIPELINE — AUDIENCE ONLY
# =============================================================================

def make_rf_pipeline(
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
                    SimpleImputer(strategy="constant", fill_value="__MISSING__"),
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

    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        criterion="squared_error",
        max_depth=12,
        min_samples_leaf=5,
        max_features=0.5,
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
) -> Tuple[np.ndarray, List[dict]]:
    features, dropped = usable_features(train, requested_features)
    x_train = prepare_raw_frame(train, features)
    x_eval = prepare_raw_frame(ev, features)
    y_train = train[target].to_numpy(dtype=float)
    y_eval = ev[target].to_numpy(dtype=float)

    preds = []
    seed_rows = []

    for seed in seeds:
        print(
            f"      RF incumbent | {target} | {fold_label} | "
            f"seed={seed} | features={len(features)}"
        )
        pipe = make_rf_pipeline(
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
                "fold": fold_label,
                "spec": "rf62_all_minus_release_year",
                "seed": seed,
                "train_rows": len(train),
                "eval_rows": len(ev),
                "feature_count": len(features),
                "all_missing_features_dropped": "|".join(dropped),
                **regression_metrics(y_eval, pred),
            }
        )

    return np.mean(np.vstack(preds), axis=0), seed_rows


# =============================================================================
# BASELINE / COMPARISON HELPERS
# =============================================================================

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


def summarize_xgb_history(history: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "target",
        "config_id",
        "learning_rate",
        "n_estimators",
        "max_depth",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "gamma",
    ]

    out = (
        history.groupby(keys, as_index=False)
        .agg(
            folds=("fold", "nunique"),
            mean_mae=("mae", "mean"),
            sd_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
        )
    )
    out["sd_mae"] = out["sd_mae"].fillna(0.0)
    return out


def select_best_xgb(summary: pd.DataFrame) -> pd.Series:
    """
    Tie hierarchy:
      1. lower mean MAE
      2. lower mean RMSE
      3. lower MAE SD
      4. shallower tree
      5. larger min_child_weight
      6. fewer estimators
      7. config_id
    """
    s = summary.copy()
    s["_neg_mcw"] = -s["min_child_weight"]

    s = s.sort_values(
        [
            "mean_mae",
            "mean_rmse",
            "sd_mae",
            "max_depth",
            "_neg_mcw",
            "n_estimators",
            "config_id",
        ],
        ascending=True,
        kind="mergesort",
    )
    return s.iloc[0]


def paired_bootstrap_mae_improvement(
    y_true: np.ndarray,
    pred_xgb: np.ndarray,
    pred_reference: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> dict:
    """
    Positive value means XGBoost has LOWER MAE / is better.
    """
    y = np.asarray(y_true, dtype=float)
    xerr = np.abs(y - np.asarray(pred_xgb, dtype=float))
    rerr = np.abs(y - np.asarray(pred_reference, dtype=float))
    delta = rerr - xerr

    point = float(delta.mean())

    if reps <= 0:
        return {
            "mae_improvement_xgb_vs_reference": point,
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
        "mae_improvement_xgb_vs_reference": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_reps": int(reps),
    }


def get_incumbent_prediction(
    train: pd.DataFrame,
    ev: pd.DataFrame,
    *,
    target: str,
    fold_label: str,
    family: str,
    key: str,
    rf_seeds: Sequence[int],
    rf_n_estimators: int,
    rf_n_jobs: int,
    smoke: bool,
) -> Tuple[np.ndarray, str, List[dict]]:
    cfg = TARGET_CONFIG[target]

    if family == "HGBT":
        print(
            f"      HGBT incumbent | {target} | {fold_label} | "
            f"{HGB_CONFIGS[key]['config_id']}"
        )
        pred = fit_predict_hgb(
            train,
            ev,
            target=target,
            requested_features=cfg["features"],
            hgb_key=key,
            smoke=smoke,
        )
        return pred, HGB_CONFIGS[key]["config_id"], []

    if family == "RF" and key == "RF62":
        pred, seed_rows = fit_predict_rf62_ensemble(
            train,
            ev,
            target=target,
            requested_features=cfg["features"],
            seeds=rf_seeds,
            n_estimators=rf_n_estimators,
            n_jobs=rf_n_jobs,
            fold_label=fold_label,
        )
        return pred, "rf62_all_minus_release_year", seed_rows

    raise ValueError(
        f"Unknown incumbent family/key combination: {family}/{key}"
    )


# =============================================================================
# NESTED XGBOOST TEMPORAL COMPETITION
# =============================================================================

def run_nested_xgb_competition(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    grid: Sequence[dict],
    xgb_n_jobs: int,
    rf_seeds: Sequence[int],
    rf_n_estimators: int,
    rf_n_jobs: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    smoke: bool,
    outdir: Path,
) -> dict:
    all_history_parts = []
    selected_path_rows = []
    outer_metric_rows = []
    outer_prediction_rows = []
    outer_comparison_rows = []
    rf_seed_rows = []
    final_selected = {}

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)

        print("\n" + "=" * 92)
        print(f"SEQUENTIAL NESTED XGBOOST COMPETITION — {target}")
        print("=" * 92)

        history_rows = []

        # ---------------------------------------------------------------------
        # BT1: evaluate every XGBoost candidate. No outer comparison.
        # ---------------------------------------------------------------------
        bt1_train, bt1_eval = fold_frames(td, HISTORICAL_FOLDS[0])
        y_bt1 = bt1_eval[target].to_numpy(dtype=float)

        print("\n  BT1: candidate-grid initialization only; no outer comparison.")

        for config in grid:
            print(
                f"      XGB GRID | {target} | BT1 | {config['config_id']}"
            )
            pred, meta = fit_predict_xgb(
                bt1_train,
                bt1_eval,
                target=target,
                requested_features=cfg["features"],
                config=config,
                n_jobs=xgb_n_jobs,
            )
            history_rows.append(
                {
                    "target": target,
                    "fold": "BT1",
                    **config,
                    "train_rows": len(bt1_train),
                    "eval_rows": len(bt1_eval),
                    **meta,
                    **regression_metrics(y_bt1, pred),
                }
            )

        # ---------------------------------------------------------------------
        # BT2-BT5: select from PRIOR folds, evaluate current fold, then add the
        # current fold's grid results for use by FUTURE folds.
        # ---------------------------------------------------------------------
        for outer_idx in range(1, len(HISTORICAL_FOLDS)):
            outer_fold = HISTORICAL_FOLDS[outer_idx]

            history_df = pd.DataFrame(history_rows)
            summary = summarize_xgb_history(history_df)
            best = select_best_xgb(summary)
            selected_id = str(best["config_id"])
            selected_cfg = next(
                c for c in grid if c["config_id"] == selected_id
            )

            prior_folds = sorted(history_df["fold"].unique().tolist())

            selected_path_rows.append(
                {
                    "target": target,
                    "outer_fold": outer_fold.fold,
                    "prior_folds_used_for_selection": "|".join(prior_folds),
                    "selected_config_id": selected_id,
                    "prior_mean_mae": float(best["mean_mae"]),
                    "prior_mean_rmse": float(best["mean_rmse"]),
                    "prior_mean_r2": float(best["mean_r2"]),
                    **selected_cfg,
                }
            )

            print(
                f"\n  {outer_fold.fold}: selected XGBoost from PRIOR folds only: "
                f"{selected_id}"
            )

            train, ev = fold_frames(td, outer_fold)
            y = ev[target].to_numpy(dtype=float)

            print(
                f"      OUTER XGB | {target} | {outer_fold.fold} | "
                f"{selected_id}"
            )
            xgb_pred, selected_meta = fit_predict_xgb(
                train,
                ev,
                target=target,
                requested_features=cfg["features"],
                config=selected_cfg,
                n_jobs=xgb_n_jobs,
            )
            xgb_m = regression_metrics(y, xgb_pred)

            # Add selected config's current-fold result to future candidate history.
            history_rows.append(
                {
                    "target": target,
                    "fold": outer_fold.fold,
                    **selected_cfg,
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **selected_meta,
                    **xgb_m,
                }
            )

            # Fit remaining candidate configs on current fold for FUTURE selection.
            for config in grid:
                if config["config_id"] == selected_id:
                    continue

                print(
                    f"      XGB GRID | {target} | {outer_fold.fold} | "
                    f"{config['config_id']}"
                )
                pred, meta = fit_predict_xgb(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["features"],
                    config=config,
                    n_jobs=xgb_n_jobs,
                )
                history_rows.append(
                    {
                        "target": target,
                        "fold": outer_fold.fold,
                        **config,
                        "train_rows": len(train),
                        "eval_rows": len(ev),
                        **meta,
                        **regression_metrics(y, pred),
                    }
                )

            # Current incumbent comparator follows the PREVIOUS HGBT/RF result.
            family, key = NESTED_INCUMBENT_PATH[target][outer_fold.fold]
            incumbent_pred, incumbent_label, rf_rows = get_incumbent_prediction(
                train,
                ev,
                target=target,
                fold_label=outer_fold.fold,
                family=family,
                key=key,
                rf_seeds=rf_seeds,
                rf_n_estimators=rf_n_estimators,
                rf_n_jobs=rf_n_jobs,
                smoke=smoke,
            )
            rf_seed_rows.extend(rf_rows)

            dummy_pred = fit_predict_dummy(train, ev, target)

            incumbent_m = regression_metrics(y, incumbent_pred)
            dummy_m = regression_metrics(y, dummy_pred)

            for spec, pred_m in [
                ("xgb_nested_selected", xgb_m),
                ("current_incumbent", incumbent_m),
                ("median_dummy", dummy_m),
            ]:
                outer_metric_rows.append(
                    {
                        "target": target,
                        "outer_fold": outer_fold.fold,
                        "spec": spec,
                        "selected_xgb_config": (
                            selected_id if spec == "xgb_nested_selected" else ""
                        ),
                        "incumbent_label": (
                            incumbent_label if spec == "current_incumbent" else ""
                        ),
                        "train_rows": len(train),
                        "eval_rows": len(ev),
                        "feature_set_label": cfg["feature_set_label"],
                        "feature_count": len(cfg["features"]),
                        **pred_m,
                    }
                )

            cmp_inc = paired_bootstrap_mae_improvement(
                y,
                xgb_pred,
                incumbent_pred,
                reps=bootstrap_reps,
                seed=bootstrap_seed + len(outer_comparison_rows) + 1,
            )
            cmp_dummy = paired_bootstrap_mae_improvement(
                y,
                xgb_pred,
                dummy_pred,
                reps=bootstrap_reps,
                seed=bootstrap_seed + len(outer_comparison_rows) + 1001,
            )

            outer_comparison_rows.extend(
                [
                    {
                        "target": target,
                        "outer_fold": outer_fold.fold,
                        "candidate": "xgb_nested_selected",
                        "reference": "current_incumbent",
                        "reference_detail": incumbent_label,
                        "selected_xgb_config": selected_id,
                        **cmp_inc,
                    },
                    {
                        "target": target,
                        "outer_fold": outer_fold.fold,
                        "candidate": "xgb_nested_selected",
                        "reference": "median_dummy",
                        "reference_detail": "median_dummy",
                        "selected_xgb_config": selected_id,
                        **cmp_dummy,
                    },
                ]
            )

            for i in range(len(ev)):
                outer_prediction_rows.append(
                    {
                        "target": target,
                        "outer_fold": outer_fold.fold,
                        "row_index": int(ev.index[i]),
                        "release_date_theaters": str(
                            ev["_model_date"].iloc[i].date()
                        ),
                        "y_true": float(y[i]),
                        "pred_xgb": float(xgb_pred[i]),
                        "pred_incumbent": float(incumbent_pred[i]),
                        "pred_dummy": float(dummy_pred[i]),
                        "selected_xgb_config": selected_id,
                        "incumbent_label": incumbent_label,
                    }
                )

        # Full BT1-BT5 candidate history is now available.
        history_df = pd.DataFrame(history_rows)
        all_history_parts.append(history_df)

        final_summary = summarize_xgb_history(history_df)
        final_best = select_best_xgb(final_summary)
        final_id = str(final_best["config_id"])
        final_cfg = next(c for c in grid if c["config_id"] == final_id)

        final_selected[target] = {
            "target": target,
            "selected_config_id": final_id,
            "feature_set_label": cfg["feature_set_label"],
            "feature_count": len(cfg["features"]),
            "features": cfg["features"],
            "selection_metric": "mean temporal MAE across BT1-BT5",
            "development_mean_mae": float(final_best["mean_mae"]),
            "development_sd_mae": float(final_best["sd_mae"]),
            "development_mean_rmse": float(final_best["mean_rmse"]),
            "development_mean_r2": float(final_best["mean_r2"]),
            "xgb": {
                "objective": "reg:absoluteerror",
                "eval_metric": "mae",
                "booster": "gbtree",
                "tree_method": "hist",
                "random_state": 163,
                **final_cfg,
            },
            "status": "DEVELOPMENT_SELECTED_NOT_INDEPENDENTLY_TESTED",
        }

    history_all = pd.concat(all_history_parts, ignore_index=True)
    selected_path = pd.DataFrame(selected_path_rows)
    outer_metrics = pd.DataFrame(outer_metric_rows)
    outer_predictions = pd.DataFrame(outer_prediction_rows)
    outer_comparisons = pd.DataFrame(outer_comparison_rows)
    rf_seed_metrics = pd.DataFrame(rf_seed_rows)

    history_all.to_csv(
        outdir / "xgb_candidate_fold_metrics.csv",
        index=False,
    )
    selected_path.to_csv(
        outdir / "xgb_nested_selected_path.csv",
        index=False,
    )
    outer_metrics.to_csv(
        outdir / "xgb_nested_outer_fold_metrics.csv",
        index=False,
    )
    outer_predictions.to_csv(
        outdir / "xgb_nested_outer_predictions.csv",
        index=False,
    )
    outer_comparisons.to_csv(
        outdir / "xgb_nested_outer_fold_paired_mae_comparisons.csv",
        index=False,
    )
    rf_seed_metrics.to_csv(
        outdir / "xgb_nested_rf_seed_metrics.csv",
        index=False,
    )

    # Final grid summaries.
    summary_parts = []
    for target in targets:
        s = summarize_xgb_history(
            history_all[history_all["target"] == target].copy()
        )
        summary_parts.append(s)
    final_grid_summary = pd.concat(summary_parts, ignore_index=True)
    final_grid_summary.to_csv(
        outdir / "xgb_final_development_grid_summary.csv",
        index=False,
    )

    (outdir / "selected_xgb_development_configs.json").write_text(
        json.dumps(final_selected, indent=2),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Pooled outer metrics / paired comparisons / win counts.
    # -------------------------------------------------------------------------
    pooled_metric_rows = []
    pooled_comparison_rows = []
    win_rows = []

    for target in targets:
        p = outer_predictions[outer_predictions["target"] == target].copy()
        y = p["y_true"].to_numpy(dtype=float)
        xpred = p["pred_xgb"].to_numpy(dtype=float)
        ipred = p["pred_incumbent"].to_numpy(dtype=float)
        dpred = p["pred_dummy"].to_numpy(dtype=float)

        for spec, pred in [
            ("xgb_nested_selected", xpred),
            ("current_incumbent", ipred),
            ("median_dummy", dpred),
        ]:
            pooled_metric_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "pooled_outer_rows": len(p),
                    **regression_metrics(y, pred),
                }
            )

        for ref_label, ref_pred in [
            ("current_incumbent", ipred),
            ("median_dummy", dpred),
        ]:
            pooled_comparison_rows.append(
                {
                    "target": target,
                    "candidate": "xgb_nested_selected",
                    "reference": ref_label,
                    "pooled_outer_rows": len(p),
                    **paired_bootstrap_mae_improvement(
                        y,
                        xpred,
                        ref_pred,
                        reps=bootstrap_reps,
                        seed=bootstrap_seed + 5000 + len(pooled_comparison_rows),
                    ),
                }
            )

        tm = outer_metrics[outer_metrics["target"] == target].copy()

        for reference in ["current_incumbent", "median_dummy"]:
            wins = ties = losses = 0

            for fold in HISTORICAL_FOLDS[1:]:
                xm = float(
                    tm[
                        (tm["outer_fold"] == fold.fold)
                        & (tm["spec"] == "xgb_nested_selected")
                    ]["mae"].iloc[0]
                )
                rm = float(
                    tm[
                        (tm["outer_fold"] == fold.fold)
                        & (tm["spec"] == reference)
                    ]["mae"].iloc[0]
                )

                if xm < rm - 1e-12:
                    wins += 1
                elif xm > rm + 1e-12:
                    losses += 1
                else:
                    ties += 1

            win_rows.append(
                {
                    "target": target,
                    "candidate": "xgb_nested_selected",
                    "reference": reference,
                    "outer_fold_wins": wins,
                    "outer_fold_ties": ties,
                    "outer_fold_losses": losses,
                }
            )

    pooled_metrics = pd.DataFrame(pooled_metric_rows)
    pooled_comparisons = pd.DataFrame(pooled_comparison_rows)
    win_counts = pd.DataFrame(win_rows)

    pooled_metrics.to_csv(
        outdir / "xgb_nested_pooled_outer_metrics.csv",
        index=False,
    )
    pooled_comparisons.to_csv(
        outdir / "xgb_nested_pooled_paired_mae_comparisons.csv",
        index=False,
    )
    win_counts.to_csv(
        outdir / "xgb_nested_outer_fold_win_counts.csv",
        index=False,
    )

    return {
        "history": history_all,
        "selected_path": selected_path,
        "outer_metrics": outer_metrics,
        "outer_predictions": outer_predictions,
        "pooled_metrics": pooled_metrics,
        "pooled_comparisons": pooled_comparisons,
        "win_counts": win_counts,
        "final_selected": final_selected,
        "final_grid_summary": final_grid_summary,
    }


# =============================================================================
# OPTIONAL EXPOSED 2015-2020 BENCHMARK
# =============================================================================

def run_exposed_2015_2020(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    grid: Sequence[dict],
    final_selected: Dict[str, dict],
    xgb_n_jobs: int,
    rf_seeds: Sequence[int],
    rf_n_estimators: int,
    rf_n_jobs: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    smoke: bool,
    outdir: Path,
) -> None:
    print("\n" + "!" * 92)
    print("EXPOSED 2015-2020 BENCHMARK — PREVIOUSLY EXPOSED / NON-INDEPENDENT")
    print("This benchmark MUST NOT be described as a new final test.")
    print("!" * 92)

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

        selected_id = final_selected[target]["selected_config_id"]
        selected_cfg = next(
            c for c in grid if c["config_id"] == selected_id
        )

        print(
            f"  EXPOSED XGB | {target} | selected={selected_id}"
        )
        xgb_pred, _ = fit_predict_xgb(
            train,
            ev,
            target=target,
            requested_features=cfg["features"],
            config=selected_cfg,
            n_jobs=xgb_n_jobs,
        )

        family, key = FINAL_INCUMBENT[target]
        incumbent_pred, incumbent_label, rf_rows = get_incumbent_prediction(
            train,
            ev,
            target=target,
            fold_label="EXPOSED_2015_2020",
            family=family,
            key=key,
            rf_seeds=rf_seeds,
            rf_n_estimators=rf_n_estimators,
            rf_n_jobs=rf_n_jobs,
            smoke=smoke,
        )
        rf_seed_rows.extend(rf_rows)

        dummy_pred = fit_predict_dummy(train, ev, target)
        y = ev[target].to_numpy(dtype=float)

        for spec, pred in [
            ("xgb_frozen_development", xgb_pred),
            ("current_frozen_incumbent", incumbent_pred),
            ("median_dummy", dummy_pred),
        ]:
            metric_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "selected_xgb_config": (
                        selected_id if spec == "xgb_frozen_development" else ""
                    ),
                    "incumbent_label": (
                        incumbent_label
                        if spec == "current_frozen_incumbent"
                        else ""
                    ),
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **regression_metrics(y, pred),
                }
            )

        for ref_label, ref_pred in [
            ("current_frozen_incumbent", incumbent_pred),
            ("median_dummy", dummy_pred),
        ]:
            comparison_rows.append(
                {
                    "target": target,
                    "candidate": "xgb_frozen_development",
                    "reference": ref_label,
                    "reference_detail": (
                        incumbent_label
                        if ref_label == "current_frozen_incumbent"
                        else "median_dummy"
                    ),
                    "selected_xgb_config": selected_id,
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                    **paired_bootstrap_mae_improvement(
                        y,
                        xgb_pred,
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
                    "pred_xgb": float(xgb_pred[i]),
                    "pred_incumbent": float(incumbent_pred[i]),
                    "pred_dummy": float(dummy_pred[i]),
                    "selected_xgb_config": selected_id,
                    "incumbent_label": incumbent_label,
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                }
            )

    pd.DataFrame(metric_rows).to_csv(
        outdir / "xgb_exposed_2015_2020_metrics.csv",
        index=False,
    )
    pd.DataFrame(comparison_rows).to_csv(
        outdir / "xgb_exposed_2015_2020_paired_mae_comparisons.csv",
        index=False,
    )
    pd.DataFrame(prediction_rows).to_csv(
        outdir / "xgb_exposed_2015_2020_predictions.csv",
        index=False,
    )
    pd.DataFrame(rf_seed_rows).to_csv(
        outdir / "xgb_exposed_2015_2020_rf_seed_metrics.csv",
        index=False,
    )


# =============================================================================
# OPTIONAL DEVELOPMENT-MODEL FITS
# =============================================================================

def fit_development_xgb_models(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    grid: Sequence[dict],
    final_selected: Dict[str, dict],
    xgb_n_jobs: int,
    outdir: Path,
) -> None:
    model_dir = outdir / "development_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)
        train = td[td["_model_date"] <= DEVELOPMENT_END].copy()

        selected_id = final_selected[target]["selected_config_id"]
        selected_cfg = next(
            c for c in grid if c["config_id"] == selected_id
        )

        features, dropped = usable_features(train, cfg["features"])
        pipe = make_xgb_pipeline(
            features,
            selected_cfg,
            n_jobs=xgb_n_jobs,
        )
        pipe.fit(
            prepare_raw_frame(train, features),
            train[target].to_numpy(dtype=float),
        )

        payload = {
            "target": target,
            "model_family": "XGBRegressor",
            "status": "DEVELOPMENT_MODEL_NOT_INDEPENDENTLY_TESTED",
            "training_end": str(DEVELOPMENT_END.date()),
            "feature_set_label": cfg["feature_set_label"],
            "features": features,
            "all_missing_features_dropped": dropped,
            "selected_config_id": selected_id,
            "config": selected_cfg,
            "xgboost_version": xgb.__version__,
            "model": pipe,
        }

        path = model_dir / f"xgb_{target}_development.joblib"
        joblib.dump(payload, path, compress=3)
        print(f"Saved DEVELOPMENT XGBoost model: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Nested temporal XGBoost model-family competition for DMC Critic, "
            "Audience, and Signed Score Gap regression."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--targets",
        default=",".join(DEFAULT_TARGETS),
        help="Comma-separated subset of critic_score,audience_score,score_gap.",
    )
    parser.add_argument("--xgb-n-jobs", type=int, default=-1)
    parser.add_argument(
        "--rf-seeds",
        default=",".join(str(x) for x in DEFAULT_RF_SEEDS),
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
            "Fit selected XGBoost configurations through 2015-06-11 and save "
            "joblib DEVELOPMENT models. Use only after reviewing results."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Operational smoke test: critic_score only, first 2 XGB configs, "
            "50 boosting rounds, 2 RF seeds, 50-tree RF if needed, 500 bootstraps. "
            "Not substantive."
        ),
    )
    args = parser.parse_args()

    # XGBoost L1 objective was introduced in 1.7.0.
    if version_tuple(xgb.__version__) < (1, 7, 0):
        raise RuntimeError(
            f"XGBoost {xgb.__version__} is too old. "
            "This script requires xgboost >= 1.7.0 because it uses "
            "objective='reg:absoluteerror'."
        )

    targets = parse_csv_list(args.targets)
    unknown = [t for t in targets if t not in TARGET_CONFIG]
    if unknown:
        raise ValueError(
            f"Unknown targets: {unknown}. Allowed: {list(TARGET_CONFIG)}"
        )

    rf_seeds = parse_int_list(args.rf_seeds)
    grid = [dict(x) for x in XGB_GRID]

    if args.smoke:
        targets = ["critic_score"]
        grid = [dict(x) for x in XGB_GRID[:2]]
        for c in grid:
            c["config_id"] = c["config_id"] + "_SMOKE"
            c["n_estimators"] = min(c["n_estimators"], 50)
        rf_seeds = [163, 271]
        args.rf_n_estimators = 50
        args.bootstrap_reps = 500

    if args.bootstrap_reps < 0:
        raise ValueError("--bootstrap-reps must be >= 0")
    if args.rf_n_estimators < 1:
        raise ValueError("--rf-n-estimators must be >= 1")

    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 92)
    print("DMC XGBOOST THREE-TARGET NESTED TEMPORAL COMPETITION v0.1")
    print("=" * 92)
    print(f"xgboost:           {xgb.__version__}")
    print(f"scikit-learn:      {sklearn.__version__}")
    print(f"Data:              {args.data}")
    print(f"Output:            {outdir}")
    print(f"Targets:           {targets}")
    print(f"XGB configs:       {len(grid)}")
    print("XGB objective:     reg:absoluteerror")
    print("XGB tree method:   hist")
    print(f"XGB n_jobs:        {args.xgb_n_jobs}")
    print(f"RF trees / seed:   {args.rf_n_estimators}")
    print(f"RF seeds:          {rf_seeds}")
    print(f"Bootstrap reps:    {args.bootstrap_reps}")
    print("Feature selection: NONE")
    print("Target leakage:    PROHIBITED")
    print()

    if not args.data.exists():
        raise FileNotFoundError(f"Input data not found: {args.data}")

    df = load_table(args.data)
    df = derive_score_gap_if_needed(df)
    df["_model_date"] = pd.to_datetime(df[DATE_COL], errors="coerce")

    if df["_model_date"].isna().any():
        raise ValueError(
            f"{DATE_COL} contains "
            f"{int(df['_model_date'].isna().sum()):,} missing/unparseable dates."
        )

    assert_design(df, targets)
    gap_audit = audit_score_gap(df)

    pd.DataFrame(grid).to_csv(
        outdir / "xgb_grid_definition.csv",
        index=False,
    )

    design = {
        "script": "build_xgb_three_targets_temporal_competition_v01.py",
        "method": "sequential_nested_temporal_model_family_competition",
        "input": str(args.data),
        "rows": int(len(df)),
        "xgboost_version": xgb.__version__,
        "scikit_learn_version": sklearn.__version__,
        "date_column": DATE_COL,
        "targets": {},
        "historical_folds": [asdict(f) for f in HISTORICAL_FOLDS],
        "nested_outer_folds": [f.fold for f in HISTORICAL_FOLDS[1:]],
        "xgb_grid": grid,
        "xgb_common": {
            "objective": "reg:absoluteerror",
            "eval_metric": "mae",
            "booster": "gbtree",
            "tree_method": "hist",
            "categorical_preprocessing": (
                "fold-local missing-value imputation + OneHotEncoder "
                "handle_unknown=ignore"
            ),
            "numeric_preprocessing": (
                "numeric passthrough; XGBoost handles missing values"
            ),
            "early_stopping": False,
            "random_state": 163,
        },
        "nested_incumbent_path": NESTED_INCUMBENT_PATH,
        "final_incumbent": FINAL_INCUMBENT,
        "rf_seeds": rf_seeds,
        "rf_n_estimators": args.rf_n_estimators,
        "bootstrap_reps": args.bootstrap_reps,
        "score_gap_audit": gap_audit,
        "methodological_status": {
            "feature_selection_performed": False,
            "xgb_grid_expansion_after_results_permitted": False,
            "outer_fold_used_for_its_own_xgb_selection": False,
            "nested_outer_status": (
                "TEMPORALLY_NESTED_DEVELOPMENT_GENERALIZATION_ESTIMATE"
            ),
            "final_xgb_selection_status": (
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
            "current_incumbent_family": cfg["current_incumbent_family"],
            "current_incumbent_label": cfg["current_incumbent_label"],
        }

        (outdir / f"features_{target}.txt").write_text(
            "\n".join(cfg["features"]) + "\n",
            encoding="utf-8",
        )

    (outdir / "xgb_competition_design.json").write_text(
        json.dumps(design, indent=2),
        encoding="utf-8",
    )

    results = run_nested_xgb_competition(
        df,
        targets=targets,
        grid=grid,
        xgb_n_jobs=args.xgb_n_jobs,
        rf_seeds=rf_seeds,
        rf_n_estimators=args.rf_n_estimators,
        rf_n_jobs=args.rf_n_jobs,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        smoke=args.smoke,
        outdir=outdir,
    )

    if args.run_exposed_2015_2020:
        run_exposed_2015_2020(
            df,
            targets=targets,
            grid=grid,
            final_selected=results["final_selected"],
            xgb_n_jobs=args.xgb_n_jobs,
            rf_seeds=rf_seeds,
            rf_n_estimators=args.rf_n_estimators,
            rf_n_jobs=args.rf_n_jobs,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            smoke=args.smoke,
            outdir=outdir,
        )

    if args.fit_development_models:
        fit_development_xgb_models(
            df,
            targets=targets,
            grid=grid,
            final_selected=results["final_selected"],
            xgb_n_jobs=args.xgb_n_jobs,
            outdir=outdir,
        )

    print("\n" + "=" * 92)
    print("NESTED POOLED OUTER RESULTS — BT2-BT5")
    print("=" * 92)
    print(
        results["pooled_metrics"].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 92)
    print("NESTED POOLED XGBOOST vs REFERENCE MAE")
    print("Positive improvement = XGBoost lower MAE / better")
    print("=" * 92)
    print(
        results["pooled_comparisons"].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 92)
    print("NESTED OUTER-FOLD WIN COUNTS")
    print("=" * 92)
    print(results["win_counts"].to_string(index=False))

    print("\n" + "=" * 92)
    print("FINAL DEVELOPMENT XGBOOST CONFIGURATIONS")
    print("=" * 92)
    for target in targets:
        s = results["final_selected"][target]
        print(
            f"{target}: {s['selected_config_id']} | "
            f"mean MAE={s['development_mean_mae']:.6f} | "
            f"feature_set={s['feature_set_label']}"
        )

    summary = {
        "status": "PASS",
        "smoke_mode": bool(args.smoke),
        "targets": targets,
        "nested_temporal_competition_complete": True,
        "final_development_xgb_selection_complete": True,
        "exposed_2015_2020_run": bool(args.run_exposed_2015_2020),
        "development_models_fit": bool(args.fit_development_models),
        "2020_plus_evaluation_performed": False,
        "next_decision": (
            "Review nested pooled MAE, paired bootstrap intervals, outer-fold "
            "win counts, and selected-config stability before any exposed "
            "benchmark or final model fit."
        ),
    }

    (outdir / "run_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nPASS — XGBoost three-target temporal competition complete.")
    print(f"Outputs written to: {outdir}")


if __name__ == "__main__":
    main()

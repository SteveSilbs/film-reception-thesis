#!/usr/bin/env python
"""
DMC Film Reception Thesis
RF-19 Forward-Selected Temporal Validation v0.1

Purpose
-------
Validate the forward-selected 19-feature Random Forest specifications for:
    1) critic_score
    2) audience_score

The script compares each RF-19 model against the appropriate pre-existing
Random Forest incumbent using the same five historical expanding-window
backtests and a 10-seed ensemble.

IMPORTANT METHODOLOGICAL LABELS
-------------------------------
1. The five historical windows are RETROSPECTIVE POST-SELECTION ROBUSTNESS
   TESTS. The RF-19 feature sets were selected later using the 2015-2020
   validation period, so these historical windows are not pristine prospective
   tests of the feature-selection decision.

2. The optional 2020-2023 benchmark is PREVIOUSLY EXPOSED / NON-INDEPENDENT.
   Earlier DMC modeling already examined these outcomes. It may be reported as
   a historical/post-selection benchmark, but NOT as a new independent test.

3. No feature selection or hyperparameter tuning occurs in this script.
   The RF-19 sets and RF hyperparameters are frozen constants.

Default input
-------------
data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet

Default output
--------------
reports/rf19_forward_temporal_validation_v01/

Typical usage
-------------
python scripts/build_rf19_forward_temporal_validation_v01.py

Optional exposed benchmark:
python scripts/build_rf19_forward_temporal_validation_v01.py --run-exposed-benchmark

Quick smoke test:
python scripts/build_rf19_forward_temporal_validation_v01.py `
  --targets critic_score `
  --n-estimators 50 `
  --seeds 163,271 `
  --bootstrap-reps 500 `
  --output-dir reports/rf19_forward_temporal_validation_v01_SMOKE
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =============================================================================
# FROZEN DESIGN
# =============================================================================

DEFAULT_DATA = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
)
DEFAULT_OUTPUT = Path("reports/rf19_forward_temporal_validation_v01")
DATE_COL = "release_date_theaters"

DEFAULT_SEEDS = [163, 271, 397, 503, 617, 733, 859, 977, 1091, 1213]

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

CRITIC_RF19 = [
    "genre_documentary",
    "language_base",
    "tmdb_release_pattern",
    "genre_drama",
    "genre_count",
    "genre_biography",
    "director_share_with_prior_corpus_film",
    "runtime_minutes",
    "genre_action",
    "principal_cast_age_known_share",
    "rating_content_thematic",
    "genre_crime",
    "director_count",
    "director_prior_corpus_films_max",
    "genre_romance",
    "language_missing",
    "principal_cast_count",
    "language_english",
    "genre_western",
]

AUDIENCE_RF19 = [
    "genre_documentary",
    "runtime_minutes",
    "genre_mystery_thriller",
    "language_base",
    "genre_drama",
    "principal_cast_age_known_share",
    "rating_content_thematic",
    "genre_horror",
    "tmdb_release_pattern",
    "release_month_sin",
    "rating_content_sexual",
    "genre_action",
    "genre_animation",
    "principal_cast_prior_corpus_films_mean",
    "genre_biography",
    "release_month_cos",
    "genre_comedy",
    "rating_content_nudity",
    "genre_count",
]

TARGET_CONFIG = {
    "critic_score": {
        "rf19_features": CRITIC_RF19,
        "incumbent_features": ALL_63_FEATURES,
        "max_depth": None,
        "min_samples_leaf": 5,
        "max_features": 0.5,
        "selection_validation_metrics": {
            "mae": 19.88423228057682,
            "rmse": 24.130481192368478,
            "r2": 0.27088059200639947,
        },
        "incumbent_label": "rf63_all_features",
    },
    "audience_score": {
        "rf19_features": AUDIENCE_RF19,
        # v0.4 frozen Audience specification removed release_year.
        "incumbent_features": [f for f in ALL_63_FEATURES if f != "release_year"],
        "max_depth": 12,
        "min_samples_leaf": 5,
        "max_features": 0.5,
        "selection_validation_metrics": {
            "mae": 14.16984161387186,
            "rmse": 17.449950152143057,
            "r2": 0.3252049658810646,
        },
        "incumbent_label": "rf62_all_minus_release_year",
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

EXPOSED_TRAIN_END = pd.Timestamp("2020-02-14")
ORIGINAL_TRAIN_END = pd.Timestamp("2015-06-11")


# =============================================================================
# HELPERS
# =============================================================================


def load_input_table(path: Path) -> pd.DataFrame:
    """Load the canonical input; parquet is preferred, CSV is supported for testing."""
    name = path.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(path)
    if name.endswith(".csv") or name.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(
        f"Unsupported input format for {path}. Use .parquet, .csv, or .csv.gz."
    )


def parse_csv_list(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_int_list(value: str) -> List[int]:
    out = []
    for x in parse_csv_list(value):
        out.append(int(x))
    if not out:
        raise ValueError("At least one seed is required.")
    return out


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def prepare_raw_frame(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    x = df.loc[:, list(features)].copy()
    for col in features:
        if col in CATEGORICAL_RAW:
            # Object/string avoids pandas categorical fill-value edge cases.
            x[col] = x[col].astype("object")
        else:
            x[col] = pd.to_numeric(x[col], errors="coerce")
    return x


def usable_features_from_train(
    train_df: pd.DataFrame,
    requested_features: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """
    Remove only features that are completely missing in the current training fold.
    This mirrors the earlier DMC convention that all-missing train columns are not
    passed to the estimator.
    """
    usable = []
    dropped = []
    for col in requested_features:
        if train_df[col].notna().any():
            usable.append(col)
        else:
            dropped.append(col)
    if not usable:
        raise RuntimeError("All requested predictors are missing in the training fold.")
    return usable, dropped


def make_pipeline(
    features: Sequence[str],
    *,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: float,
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
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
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


def fit_predict_seed_ensemble(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    *,
    target: str,
    requested_features: Sequence[str],
    seeds: Sequence[int],
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: float,
    n_jobs: int,
    spec_label: str,
    fold_label: str,
) -> Tuple[np.ndarray, List[dict], List[str], List[str]]:
    usable, dropped_all_missing = usable_features_from_train(
        train_df, requested_features
    )

    x_train = prepare_raw_frame(train_df, usable)
    x_eval = prepare_raw_frame(eval_df, usable)
    y_train = pd.to_numeric(train_df[target], errors="coerce").to_numpy(dtype=float)
    y_eval = pd.to_numeric(eval_df[target], errors="coerce").to_numpy(dtype=float)

    seed_predictions = []
    seed_rows = []

    for seed in seeds:
        print(
            f"    {target} | {fold_label} | {spec_label} | seed={seed} "
            f"| features={len(usable)}"
        )
        pipe = make_pipeline(
            usable,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            seed=seed,
            n_jobs=n_jobs,
        )
        pipe.fit(x_train, y_train)
        pred = pipe.predict(x_eval)
        seed_predictions.append(pred)

        m = metrics(y_eval, pred)
        seed_rows.append(
            {
                "target": target,
                "fold": fold_label,
                "spec": spec_label,
                "seed": seed,
                "train_rows": len(train_df),
                "eval_rows": len(eval_df),
                "requested_feature_count": len(requested_features),
                "usable_feature_count": len(usable),
                "all_missing_features_dropped": "|".join(dropped_all_missing),
                **m,
            }
        )

    ensemble_pred = np.mean(np.vstack(seed_predictions), axis=0)
    return ensemble_pred, seed_rows, usable, dropped_all_missing


def fit_dummy(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    target: str,
) -> np.ndarray:
    y_train = pd.to_numeric(train_df[target], errors="coerce").to_numpy(dtype=float)
    dummy = DummyRegressor(strategy="median")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    return dummy.predict(np.zeros((len(eval_df), 1)))


def paired_bootstrap_mae_improvement(
    y_true: np.ndarray,
    pred_candidate: np.ndarray,
    pred_reference: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> Dict[str, float]:
    """
    Positive values mean the candidate has LOWER MAE than the reference.

    Per-row statistic:
        |reference error| - |candidate error|
    """
    y_true = np.asarray(y_true, dtype=float)
    cand = np.abs(y_true - np.asarray(pred_candidate, dtype=float))
    ref = np.abs(y_true - np.asarray(pred_reference, dtype=float))
    delta = ref - cand

    point = float(delta.mean())
    if reps <= 0:
        return {
            "mae_improvement": point,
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
        "mae_improvement": point,
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_reps": int(reps),
    }


def assert_required_columns(
    df: pd.DataFrame,
    targets: Sequence[str],
) -> None:
    required = set([DATE_COL]) | set(targets) | set(ALL_63_FEATURES)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(
            "Canonical dataset is missing required columns:\n  "
            + "\n  ".join(missing)
        )

    forbidden = {
        "critic_score",
        "audience_score",
        "score_gap",
        "absolute_gap",
        "absolute_score_gap",
    }
    for target in targets:
        for spec_name in ("rf19_features", "incumbent_features"):
            overlap = sorted(forbidden.intersection(TARGET_CONFIG[target][spec_name]))
            if overlap:
                raise RuntimeError(
                    f"Target leakage detected in {target}/{spec_name}: {overlap}"
                )


def target_complete_subset(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = df.copy()
    out[target] = pd.to_numeric(out[target], errors="coerce")
    return out[out[target].notna()].copy()


def summarize_ensemble_fold(
    *,
    target: str,
    fold: str,
    spec: str,
    y_true: np.ndarray,
    pred: np.ndarray,
    train_rows: int,
    eval_rows: int,
    feature_count: int,
    dropped: Sequence[str],
    seed_metrics: pd.DataFrame,
) -> dict:
    m = metrics(y_true, pred)
    subset = seed_metrics[
        (seed_metrics["target"] == target)
        & (seed_metrics["fold"] == fold)
        & (seed_metrics["spec"] == spec)
    ]
    return {
        "target": target,
        "fold": fold,
        "spec": spec,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "feature_count": feature_count,
        "all_missing_features_dropped": "|".join(dropped),
        "ensemble_mae": m["mae"],
        "ensemble_rmse": m["rmse"],
        "ensemble_r2": m["r2"],
        "mean_seed_mae": float(subset["mae"].mean()),
        "sd_seed_mae": float(subset["mae"].std(ddof=1))
        if len(subset) > 1
        else 0.0,
        "mean_seed_rmse": float(subset["rmse"].mean()),
        "mean_seed_r2": float(subset["r2"].mean()),
    }


# =============================================================================
# HISTORICAL VALIDATION
# =============================================================================

def run_historical_validation(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    seeds: Sequence[int],
    n_estimators: int,
    n_jobs: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    outdir: Path,
) -> dict:
    seed_rows: List[dict] = []
    fold_rows: List[dict] = []
    prediction_rows: List[dict] = []
    comparison_rows: List[dict] = []

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete_subset(df, target)

        print("\n" + "=" * 80)
        print(f"HISTORICAL TEMPORAL VALIDATION — {target}")
        print("=" * 80)

        for fold in HISTORICAL_FOLDS:
            train_start = pd.Timestamp(fold.train_start)
            train_end = pd.Timestamp(fold.train_end)
            eval_start = pd.Timestamp(fold.eval_start)
            eval_end = pd.Timestamp(fold.eval_end)

            train = td[
                (td["_model_date"] >= train_start)
                & (td["_model_date"] <= train_end)
            ].copy()
            ev = td[
                (td["_model_date"] >= eval_start)
                & (td["_model_date"] <= eval_end)
            ].copy()

            if len(train) == 0 or len(ev) == 0:
                raise RuntimeError(
                    f"{target}/{fold.fold}: empty train or evaluation fold."
                )

            y_true = ev[target].to_numpy(dtype=float)

            rf19_pred, rf19_seed_rows, rf19_usable, rf19_dropped = (
                fit_predict_seed_ensemble(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["rf19_features"],
                    seeds=seeds,
                    n_estimators=n_estimators,
                    max_depth=cfg["max_depth"],
                    min_samples_leaf=cfg["min_samples_leaf"],
                    max_features=cfg["max_features"],
                    n_jobs=n_jobs,
                    spec_label="rf19_forward",
                    fold_label=fold.fold,
                )
            )
            seed_rows.extend(rf19_seed_rows)

            incumbent_pred, inc_seed_rows, inc_usable, inc_dropped = (
                fit_predict_seed_ensemble(
                    train,
                    ev,
                    target=target,
                    requested_features=cfg["incumbent_features"],
                    seeds=seeds,
                    n_estimators=n_estimators,
                    max_depth=cfg["max_depth"],
                    min_samples_leaf=cfg["min_samples_leaf"],
                    max_features=cfg["max_features"],
                    n_jobs=n_jobs,
                    spec_label=cfg["incumbent_label"],
                    fold_label=fold.fold,
                )
            )
            seed_rows.extend(inc_seed_rows)

            dummy_pred = fit_dummy(train, ev, target)

            seed_df = pd.DataFrame(seed_rows)

            fold_rows.append(
                summarize_ensemble_fold(
                    target=target,
                    fold=fold.fold,
                    spec="rf19_forward",
                    y_true=y_true,
                    pred=rf19_pred,
                    train_rows=len(train),
                    eval_rows=len(ev),
                    feature_count=len(rf19_usable),
                    dropped=rf19_dropped,
                    seed_metrics=seed_df,
                )
            )
            fold_rows.append(
                summarize_ensemble_fold(
                    target=target,
                    fold=fold.fold,
                    spec=cfg["incumbent_label"],
                    y_true=y_true,
                    pred=incumbent_pred,
                    train_rows=len(train),
                    eval_rows=len(ev),
                    feature_count=len(inc_usable),
                    dropped=inc_dropped,
                    seed_metrics=seed_df,
                )
            )

            dm = metrics(y_true, dummy_pred)
            fold_rows.append(
                {
                    "target": target,
                    "fold": fold.fold,
                    "spec": "median_dummy",
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    "feature_count": 0,
                    "all_missing_features_dropped": "",
                    "ensemble_mae": dm["mae"],
                    "ensemble_rmse": dm["rmse"],
                    "ensemble_r2": dm["r2"],
                    "mean_seed_mae": dm["mae"],
                    "sd_seed_mae": 0.0,
                    "mean_seed_rmse": dm["rmse"],
                    "mean_seed_r2": dm["r2"],
                }
            )

            cmp_inc = paired_bootstrap_mae_improvement(
                y_true,
                rf19_pred,
                incumbent_pred,
                reps=bootstrap_reps,
                seed=bootstrap_seed + len(comparison_rows) + 1,
            )
            cmp_dummy = paired_bootstrap_mae_improvement(
                y_true,
                rf19_pred,
                dummy_pred,
                reps=bootstrap_reps,
                seed=bootstrap_seed + len(comparison_rows) + 1001,
            )
            comparison_rows.extend(
                [
                    {
                        "target": target,
                        "fold": fold.fold,
                        "candidate": "rf19_forward",
                        "reference": cfg["incumbent_label"],
                        **cmp_inc,
                    },
                    {
                        "target": target,
                        "fold": fold.fold,
                        "candidate": "rf19_forward",
                        "reference": "median_dummy",
                        **cmp_dummy,
                    },
                ]
            )

            for i, row in enumerate(ev.itertuples(index=False)):
                prediction_rows.append(
                    {
                        "target": target,
                        "fold": fold.fold,
                        "row_index": int(ev.index[i]),
                        "release_date_theaters": str(ev["_model_date"].iloc[i].date()),
                        "y_true": float(y_true[i]),
                        "pred_rf19": float(rf19_pred[i]),
                        "pred_incumbent": float(incumbent_pred[i]),
                        "pred_dummy": float(dummy_pred[i]),
                        "incumbent_label": cfg["incumbent_label"],
                    }
                )

    seed_df = pd.DataFrame(seed_rows)
    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.DataFrame(prediction_rows)
    comparison_df = pd.DataFrame(comparison_rows)

    seed_df.to_csv(outdir / "historical_seed_metrics.csv", index=False)
    fold_df.to_csv(outdir / "historical_fold_metrics.csv", index=False)
    pred_df.to_csv(outdir / "historical_predictions.csv", index=False)
    comparison_df.to_csv(outdir / "historical_fold_paired_mae_comparisons.csv", index=False)

    pooled_rows = []
    pooled_cmp_rows = []

    for target in targets:
        cfg = TARGET_CONFIG[target]
        p = pred_df[pred_df["target"] == target].copy()
        y = p["y_true"].to_numpy(dtype=float)

        specs = {
            "rf19_forward": p["pred_rf19"].to_numpy(dtype=float),
            cfg["incumbent_label"]: p["pred_incumbent"].to_numpy(dtype=float),
            "median_dummy": p["pred_dummy"].to_numpy(dtype=float),
        }

        for spec, pred in specs.items():
            pooled_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "pooled_eval_rows": len(p),
                    **metrics(y, pred),
                }
            )

        for ref_label, ref_pred in [
            (
                cfg["incumbent_label"],
                p["pred_incumbent"].to_numpy(dtype=float),
            ),
            (
                "median_dummy",
                p["pred_dummy"].to_numpy(dtype=float),
            ),
        ]:
            pooled_cmp_rows.append(
                {
                    "target": target,
                    "candidate": "rf19_forward",
                    "reference": ref_label,
                    "pooled_eval_rows": len(p),
                    **paired_bootstrap_mae_improvement(
                        y,
                        p["pred_rf19"].to_numpy(dtype=float),
                        ref_pred,
                        reps=bootstrap_reps,
                        seed=bootstrap_seed + 5000 + len(pooled_cmp_rows),
                    ),
                }
            )

    pooled_df = pd.DataFrame(pooled_rows)
    pooled_cmp_df = pd.DataFrame(pooled_cmp_rows)

    pooled_df.to_csv(outdir / "historical_pooled_metrics.csv", index=False)
    pooled_cmp_df.to_csv(
        outdir / "historical_pooled_paired_mae_comparisons.csv",
        index=False,
    )

    # Count fold wins by MAE.
    win_rows = []
    for target in targets:
        cfg = TARGET_CONFIG[target]
        f = fold_df[fold_df["target"] == target]
        for ref in [cfg["incumbent_label"], "median_dummy"]:
            wins = 0
            ties = 0
            losses = 0
            for fold_name in [x.fold for x in HISTORICAL_FOLDS]:
                rf_mae = float(
                    f[
                        (f["fold"] == fold_name)
                        & (f["spec"] == "rf19_forward")
                    ]["ensemble_mae"].iloc[0]
                )
                ref_mae = float(
                    f[
                        (f["fold"] == fold_name)
                        & (f["spec"] == ref)
                    ]["ensemble_mae"].iloc[0]
                )
                if rf_mae < ref_mae - 1e-12:
                    wins += 1
                elif rf_mae > ref_mae + 1e-12:
                    losses += 1
                else:
                    ties += 1

            win_rows.append(
                {
                    "target": target,
                    "candidate": "rf19_forward",
                    "reference": ref,
                    "fold_wins": wins,
                    "fold_ties": ties,
                    "fold_losses": losses,
                }
            )

    wins_df = pd.DataFrame(win_rows)
    wins_df.to_csv(outdir / "historical_fold_win_counts.csv", index=False)

    return {
        "seed_metrics": seed_df,
        "fold_metrics": fold_df,
        "pooled_metrics": pooled_df,
        "pooled_comparisons": pooled_cmp_df,
        "fold_wins": wins_df,
    }


# =============================================================================
# OPTIONAL PREVIOUSLY EXPOSED 2020-2023 BENCHMARK
# =============================================================================

def run_exposed_benchmark(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    seeds: Sequence[int],
    n_estimators: int,
    n_jobs: int,
    bootstrap_reps: int,
    bootstrap_seed: int,
    outdir: Path,
) -> dict:
    metric_rows = []
    comparison_rows = []
    pred_rows = []

    print("\n" + "!" * 80)
    print("PREVIOUSLY EXPOSED POST-SELECTION BENCHMARK — NOT AN INDEPENDENT TEST")
    print("Train: through 2020-02-14 | Evaluate: after 2020-02-14")
    print("!" * 80)

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete_subset(df, target)

        train = td[td["_model_date"] <= EXPOSED_TRAIN_END].copy()
        ev = td[td["_model_date"] > EXPOSED_TRAIN_END].copy()

        if len(train) == 0 or len(ev) == 0:
            raise RuntimeError(f"{target}: empty exposed benchmark train/eval set.")

        y = ev[target].to_numpy(dtype=float)

        rf19, _, rf19_usable, rf19_dropped = fit_predict_seed_ensemble(
            train,
            ev,
            target=target,
            requested_features=cfg["rf19_features"],
            seeds=seeds,
            n_estimators=n_estimators,
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            n_jobs=n_jobs,
            spec_label="rf19_forward",
            fold_label="EXPOSED_2020_2023",
        )
        incumbent, _, inc_usable, inc_dropped = fit_predict_seed_ensemble(
            train,
            ev,
            target=target,
            requested_features=cfg["incumbent_features"],
            seeds=seeds,
            n_estimators=n_estimators,
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=cfg["max_features"],
            n_jobs=n_jobs,
            spec_label=cfg["incumbent_label"],
            fold_label="EXPOSED_2020_2023",
        )
        dummy = fit_dummy(train, ev, target)

        for spec, pred, feat_count, dropped in [
            ("rf19_forward", rf19, len(rf19_usable), rf19_dropped),
            (
                cfg["incumbent_label"],
                incumbent,
                len(inc_usable),
                inc_dropped,
            ),
            ("median_dummy", dummy, 0, []),
        ]:
            metric_rows.append(
                {
                    "target": target,
                    "spec": spec,
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    "feature_count": feat_count,
                    "all_missing_features_dropped": "|".join(dropped),
                    **metrics(y, pred),
                }
            )

        for ref_label, ref_pred in [
            (cfg["incumbent_label"], incumbent),
            ("median_dummy", dummy),
        ]:
            comparison_rows.append(
                {
                    "target": target,
                    "candidate": "rf19_forward",
                    "reference": ref_label,
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                    **paired_bootstrap_mae_improvement(
                        y,
                        rf19,
                        ref_pred,
                        reps=bootstrap_reps,
                        seed=bootstrap_seed + 9000 + len(comparison_rows),
                    ),
                }
            )

        for i in range(len(ev)):
            pred_rows.append(
                {
                    "target": target,
                    "row_index": int(ev.index[i]),
                    "release_date_theaters": str(ev["_model_date"].iloc[i].date()),
                    "y_true": float(y[i]),
                    "pred_rf19": float(rf19[i]),
                    "pred_incumbent": float(incumbent[i]),
                    "pred_dummy": float(dummy[i]),
                    "incumbent_label": cfg["incumbent_label"],
                    "status": "PREVIOUSLY_EXPOSED_NON_INDEPENDENT",
                }
            )

    metric_df = pd.DataFrame(metric_rows)
    comparison_df = pd.DataFrame(comparison_rows)
    pred_df = pd.DataFrame(pred_rows)

    metric_df.to_csv(outdir / "exposed_2020_2023_metrics.csv", index=False)
    comparison_df.to_csv(
        outdir / "exposed_2020_2023_paired_mae_comparisons.csv",
        index=False,
    )
    pred_df.to_csv(outdir / "exposed_2020_2023_predictions.csv", index=False)

    return {
        "metrics": metric_df,
        "comparisons": comparison_df,
    }


# =============================================================================
# OPTIONAL FINAL ALL-DATA RF-19 FIT
# =============================================================================

def fit_final_models(
    df: pd.DataFrame,
    *,
    targets: Sequence[str],
    seeds: Sequence[int],
    n_estimators: int,
    n_jobs: int,
    outdir: Path,
) -> None:
    model_dir = outdir / "final_models"
    model_dir.mkdir(parents=True, exist_ok=True)

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete_subset(df, target)
        usable, dropped = usable_features_from_train(td, cfg["rf19_features"])
        x = prepare_raw_frame(td, usable)
        y = td[target].to_numpy(dtype=float)

        fitted = []
        for seed in seeds:
            print(f"FINAL FIT | {target} | seed={seed}")
            pipe = make_pipeline(
                usable,
                n_estimators=n_estimators,
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                max_features=cfg["max_features"],
                seed=seed,
                n_jobs=n_jobs,
            )
            pipe.fit(x, y)
            fitted.append(pipe)

        payload = {
            "target": target,
            "spec": "rf19_forward",
            "features": usable,
            "all_missing_features_dropped": dropped,
            "seeds": list(seeds),
            "n_estimators_per_seed": n_estimators,
            "prediction_rule": "mean of each seed model's prediction",
            "models": fitted,
        }
        path = model_dir / f"rf19_forward_{target}_ensemble.joblib"
        joblib.dump(payload, path, compress=3)

        print(f"Saved final ensemble: {path}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate DMC RF-19 forward-selected Critic/Audience Random Forest "
            "specifications across historical temporal folds."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--targets",
        default="critic_score,audience_score",
        help="Comma-separated subset of critic_score,audience_score.",
    )
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument(
        "--seeds",
        default=",".join(str(x) for x in DEFAULT_SEEDS),
        help="Comma-separated RF seeds.",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261021)
    parser.add_argument(
        "--run-exposed-benchmark",
        action="store_true",
        help=(
            "Also evaluate after 2020-02-14. This period is previously exposed "
            "and will be labeled NON-INDEPENDENT."
        ),
    )
    parser.add_argument(
        "--fit-final",
        action="store_true",
        help=(
            "After validation, fit and save 10-seed RF-19 ensembles on all "
            "available labeled rows. Use only after reviewing validation."
        ),
    )
    args = parser.parse_args()

    targets = parse_csv_list(args.targets)
    unknown = [t for t in targets if t not in TARGET_CONFIG]
    if unknown:
        raise ValueError(
            f"Unknown targets: {unknown}. Allowed: {list(TARGET_CONFIG)}"
        )

    seeds = parse_int_list(args.seeds)
    if args.n_estimators < 1:
        raise ValueError("--n-estimators must be >= 1.")
    if args.bootstrap_reps < 0:
        raise ValueError("--bootstrap-reps must be >= 0.")

    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DMC RF-19 FORWARD-SELECTED TEMPORAL VALIDATION v0.1")
    print("=" * 80)
    print(f"Data:             {args.data}")
    print(f"Output:           {outdir}")
    print(f"Targets:          {targets}")
    print(f"Seeds:            {seeds}")
    print(f"Trees / seed:     {args.n_estimators}")
    print(f"Bootstrap reps:   {args.bootstrap_reps}")
    print("Feature tuning:   NONE")
    print("Hyperparam tuning:NONE")
    print()

    if not args.data.exists():
        raise FileNotFoundError(f"Input parquet not found: {args.data}")

    df = load_input_table(args.data)
    df = df.copy()

    assert_required_columns(df, targets)

    df["_model_date"] = pd.to_datetime(df[DATE_COL], errors="coerce")
    if df["_model_date"].isna().any():
        n = int(df["_model_date"].isna().sum())
        raise ValueError(
            f"{DATE_COL} contains {n:,} unparseable/missing dates."
        )

    # Freeze/audit artifacts.
    design = {
        "script": "build_rf19_forward_temporal_validation_v01.py",
        "method": "post_selection_temporal_validation",
        "input": str(args.data),
        "row_count": int(len(df)),
        "date_column": DATE_COL,
        "targets": {},
        "historical_folds": [asdict(f) for f in HISTORICAL_FOLDS],
        "seeds": seeds,
        "n_estimators": args.n_estimators,
        "bootstrap_reps": args.bootstrap_reps,
        "methodological_status": {
            "historical_folds": (
                "RETROSPECTIVE_POST_SELECTION_ROBUSTNESS; not pristine "
                "prospective tests because feature sets were selected later."
            ),
            "exposed_2020_2023": (
                "PREVIOUSLY_EXPOSED_NON_INDEPENDENT; only run when explicitly "
                "requested."
            ),
            "feature_reselection_performed": False,
            "hyperparameter_retuning_performed": False,
        },
    }

    for target in targets:
        cfg = TARGET_CONFIG[target]
        design["targets"][target] = {
            "rf19_features": cfg["rf19_features"],
            "rf19_feature_count": len(cfg["rf19_features"]),
            "incumbent_features": cfg["incumbent_features"],
            "incumbent_feature_count": len(cfg["incumbent_features"]),
            "incumbent_label": cfg["incumbent_label"],
            "rf": {
                "criterion": "squared_error",
                "max_depth": cfg["max_depth"],
                "min_samples_leaf": cfg["min_samples_leaf"],
                "max_features": cfg["max_features"],
                "bootstrap": True,
                "max_samples": None,
            },
            "original_forward_selection_validation_metrics": (
                cfg["selection_validation_metrics"]
            ),
        }

        (outdir / f"rf19_features_{target}.txt").write_text(
            "\n".join(cfg["rf19_features"]) + "\n",
            encoding="utf-8",
        )

    (outdir / "rf19_validation_design.json").write_text(
        json.dumps(design, indent=2),
        encoding="utf-8",
    )

    historical = run_historical_validation(
        df,
        targets=targets,
        seeds=seeds,
        n_estimators=args.n_estimators,
        n_jobs=args.n_jobs,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_seed=args.bootstrap_seed,
        outdir=outdir,
    )

    exposed = None
    if args.run_exposed_benchmark:
        exposed = run_exposed_benchmark(
            df,
            targets=targets,
            seeds=seeds,
            n_estimators=args.n_estimators,
            n_jobs=args.n_jobs,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            outdir=outdir,
        )

    if args.fit_final:
        fit_final_models(
            df,
            targets=targets,
            seeds=seeds,
            n_estimators=args.n_estimators,
            n_jobs=args.n_jobs,
            outdir=outdir,
        )

    # Console summary.
    print("\n" + "=" * 80)
    print("HISTORICAL POOLED RESULTS")
    print("=" * 80)
    print(
        historical["pooled_metrics"].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 80)
    print("RF-19 PAIRED POOLED MAE COMPARISONS")
    print("Positive MAE improvement = RF-19 better")
    print("=" * 80)
    print(
        historical["pooled_comparisons"].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print("\n" + "=" * 80)
    print("FOLD WIN COUNTS")
    print("=" * 80)
    print(historical["fold_wins"].to_string(index=False))

    summary = {
        "status": "PASS",
        "historical_validation_complete": True,
        "exposed_benchmark_run": bool(args.run_exposed_benchmark),
        "final_models_fit": bool(args.fit_final),
        "note": (
            "RF-19 should only replace the incumbent after reviewing temporal "
            "fold consistency, pooled MAE, paired uncertainty, and seed stability."
        ),
    }
    (outdir / "run_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nPASS — RF-19 temporal validation complete.")
    print(f"Outputs written to: {outdir}")


if __name__ == "__main__":
    main()

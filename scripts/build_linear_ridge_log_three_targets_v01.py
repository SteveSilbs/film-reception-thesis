#!/usr/bin/env python
"""
DMC Film Reception Thesis
Linear / Ridge / Logarithmic Regression Temporal Benchmarks v0.1

Targets
-------
1. critic_score
2. audience_score
3. score_gap = audience_score - critic_score

Models
------
1. OLS Linear Regression
2. Ridge Regression with alpha chosen from PRIOR temporal folds only
3. Log-Feature OLS: numeric predictors are transformed as
       sign(x) * log1p(abs(x))
   before standardization and OLS fitting.

Why the target is NOT logged
----------------------------
Signed score_gap can be negative. Logging the target would therefore require an
arbitrary offset and would destroy direct MAE interpretability in original score
points. The logarithmic benchmark instead transforms numeric predictors only.

Temporal protocol
-----------------
BT1: initialize Ridge-alpha evidence; no outer selection claim.
BT2: select Ridge alpha using BT1 only; evaluate on BT2.
BT3: select using BT1-BT2; evaluate on BT3.
BT4: select using BT1-BT3; evaluate on BT4.
BT5: select using BT1-BT4; evaluate on BT5.

OLS and Log-Feature OLS are fixed specifications and are evaluated on BT1-BT5.
Primary metric is MAE; RMSE and R^2 are secondary.

Target-specific raw predictor sets
----------------------------------
critic_score   : 63 predictors
audience_score : 62 predictors (release_year excluded)
score_gap      : 61 predictors (US day-of-year sin/cos excluded)

No feature selection occurs. No 2020+ evaluation occurs.

Typical usage
-------------
Smoke test:
python scripts/build_linear_ridge_log_three_targets_v01.py `
  --smoke `
  --output-dir reports/linear_ridge_log_three_targets_v01_SMOKE

Full run:
python scripts/build_linear_ridge_log_three_targets_v01.py

Optional development-model fit after reviewing results:
python scripts/build_linear_ridge_log_three_targets_v01.py --fit-development-models
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


DEFAULT_DATA = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
)
DEFAULT_OUTPUT = Path("reports/linear_ridge_log_three_targets_v01")
DATE_COL = "release_date_theaters"
DEFAULT_TARGETS = ["critic_score", "audience_score", "score_gap"]

CATEGORICAL_RAW = {"mpa_rating_group", "tmdb_release_pattern", "language_base"}

ALL_63_FEATURES = [
    "release_year","runtime_minutes","genre_count","language_english","language_missing",
    "director_count","writer_count","principal_cast_count","release_month_sin","release_month_cos",
    "genre_action","genre_adventure","genre_animation","genre_anime","genre_biography","genre_comedy",
    "genre_crime","genre_documentary","genre_drama","genre_fantasy","genre_history","genre_holiday",
    "genre_horror","genre_kids_family","genre_lgbtq","genre_music","genre_musical","genre_mystery_thriller",
    "genre_romance","genre_sci_fi","genre_sports","genre_sports_fitness","genre_war","genre_western",
    "rating_contents_count","rating_content_violence","rating_content_language","rating_content_sexual",
    "rating_content_nudity","rating_content_substance","rating_content_frightening","rating_content_thematic",
    "rating_content_peril","director_prior_corpus_films_mean","director_prior_corpus_films_max",
    "director_share_with_prior_corpus_film","director_age_mean_years","director_age_known_share",
    "writer_prior_corpus_films_mean","writer_prior_corpus_films_max","writer_share_with_prior_corpus_film",
    "writer_age_mean_years","writer_age_known_share","principal_cast_prior_corpus_films_mean",
    "principal_cast_prior_corpus_films_max","principal_cast_share_with_prior_corpus_film",
    "principal_cast_age_mean_years","principal_cast_age_known_share",
    "us_theatrical_release_day_of_year_sin","us_theatrical_release_day_of_year_cos",
    "mpa_rating_group","tmdb_release_pattern","language_base",
]

TARGET_CONFIG = {
    "critic_score": {
        "features": list(ALL_63_FEATURES),
        "feature_set_label": "all_63",
    },
    "audience_score": {
        "features": [f for f in ALL_63_FEATURES if f != "release_year"],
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

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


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


def parse_csv_list(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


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
            raise KeyError("score_gap missing and cannot be derived")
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
    if not mask.any():
        return {"audited": True, "comparable_rows": 0, "consistent": None}
    max_diff = float(np.max(np.abs(stored[mask].to_numpy() - derived[mask].to_numpy())))
    return {
        "audited": True,
        "comparable_rows": int(mask.sum()),
        "max_abs_difference": max_diff,
        "consistent_with_audience_minus_critic": bool(max_diff < 1e-9),
    }


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
    }


def assert_design(df: pd.DataFrame, targets: Sequence[str]) -> None:
    required = {DATE_COL} | set(ALL_63_FEATURES) | set(targets)
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError("Missing required columns:\n  " + "\n  ".join(missing))

    forbidden = {"critic_score", "audience_score", "score_gap", "absolute_gap", "absolute_score_gap"}
    for target in targets:
        overlap = sorted(forbidden.intersection(TARGET_CONFIG[target]["features"]))
        if overlap:
            raise RuntimeError(f"TARGET LEAKAGE for {target}: {overlap}")


def target_complete(df: pd.DataFrame, target: str) -> pd.DataFrame:
    out = df.copy()
    out[target] = pd.to_numeric(out[target], errors="coerce")
    return out[out[target].notna()].copy()


def fold_frames(td: pd.DataFrame, fold: TemporalFold) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = td[(td["_model_date"] >= pd.Timestamp(fold.train_start)) & (td["_model_date"] <= pd.Timestamp(fold.train_end))].copy()
    ev = td[(td["_model_date"] >= pd.Timestamp(fold.eval_start)) & (td["_model_date"] <= pd.Timestamp(fold.eval_end))].copy()
    if len(train) == 0 or len(ev) == 0:
        raise RuntimeError(f"{fold.fold}: empty train/eval set")
    return train, ev


def usable_features(train: pd.DataFrame, requested: Sequence[str]) -> Tuple[List[str], List[str]]:
    usable, dropped = [], []
    for col in requested:
        (usable if train[col].notna().any() else dropped).append(col)
    if not usable:
        raise RuntimeError("All requested predictors are missing in training")
    return usable, dropped


def prepare_frame(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    out = df.loc[:, list(features)].copy()
    for col in features:
        if col in CATEGORICAL_RAW:
            out[col] = out[col].astype("object")
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def signed_log1p_array(x):
    arr = np.asarray(x, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))


def make_preprocessor(features: Sequence[str], log_numeric: bool) -> ColumnTransformer:
    cat_cols = [c for c in features if c in CATEGORICAL_RAW]
    num_cols = [c for c in features if c not in CATEGORICAL_RAW]
    transformers = []

    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if log_numeric:
            steps.append(("signed_log1p", FunctionTransformer(signed_log1p_array, validate=False, feature_names_out="one-to-one")))
        steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_cols))

    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def make_model(features: Sequence[str], kind: str, alpha: float | None = None) -> Pipeline:
    if kind == "ols":
        return Pipeline([
            ("preprocess", make_preprocessor(features, log_numeric=False)),
            ("model", LinearRegression()),
        ])
    if kind == "log_feature_ols":
        return Pipeline([
            ("preprocess", make_preprocessor(features, log_numeric=True)),
            ("model", LinearRegression()),
        ])
    if kind == "ridge":
        if alpha is None:
            raise ValueError("Ridge requires alpha")
        return Pipeline([
            ("preprocess", make_preprocessor(features, log_numeric=False)),
            ("model", Ridge(alpha=float(alpha), solver="auto")),
        ])
    raise ValueError(f"Unknown kind: {kind}")


def fit_predict(train, ev, *, target, requested_features, kind, alpha=None):
    features, dropped = usable_features(train, requested_features)
    x_train = prepare_frame(train, features)
    x_eval = prepare_frame(ev, features)
    y_train = train[target].to_numpy(dtype=float)
    pipe = make_model(features, kind, alpha)
    pipe.fit(x_train, y_train)
    pred = pipe.predict(x_eval)
    transformed_count = int(pipe.named_steps["preprocess"].transform(x_train.iloc[:1]).shape[1])
    return pred, pipe, {
        "requested_feature_count": len(requested_features),
        "usable_feature_count": len(features),
        "all_missing_features_dropped": "|".join(dropped),
        "transformed_feature_count": transformed_count,
    }


def fit_dummy(train, ev, target):
    model = DummyRegressor(strategy="median")
    model.fit(np.zeros((len(train), 1)), train[target].to_numpy(dtype=float))
    return model.predict(np.zeros((len(ev), 1)))


def summarize_ridge(history: pd.DataFrame) -> pd.DataFrame:
    out = history.groupby(["target", "alpha"], as_index=False).agg(
        folds=("fold", "nunique"),
        mean_mae=("mae", "mean"),
        sd_mae=("mae", "std"),
        mean_rmse=("rmse", "mean"),
        mean_r2=("r2", "mean"),
    )
    out["sd_mae"] = out["sd_mae"].fillna(0.0)
    return out


def select_ridge(summary: pd.DataFrame) -> pd.Series:
    s = summary.copy()
    s["_neg_alpha"] = -s["alpha"]
    return s.sort_values(
        ["mean_mae", "mean_rmse", "sd_mae", "_neg_alpha"],
        ascending=True,
        kind="mergesort",
    ).iloc[0]


def paired_bootstrap(y, candidate, reference, reps, seed):
    y = np.asarray(y, dtype=float)
    delta = np.abs(y - np.asarray(reference)) - np.abs(y - np.asarray(candidate))
    point = float(delta.mean())
    if reps <= 0:
        return {"mae_improvement_candidate_vs_reference": point, "ci_low": math.nan, "ci_high": math.nan, "bootstrap_reps": 0}
    rng = np.random.default_rng(seed)
    n = len(delta)
    boot = np.empty(reps, dtype=float)
    for i in range(reps):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(delta[idx].mean())
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"mae_improvement_candidate_vs_reference": point, "ci_low": float(lo), "ci_high": float(hi), "bootstrap_reps": int(reps)}


def coefficient_table(pipe: Pipeline, target: str, model_name: str, alpha: float | None) -> pd.DataFrame:
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    model = pipe.named_steps["model"]
    coef = np.asarray(model.coef_).reshape(-1)
    out = pd.DataFrame({
        "target": target,
        "model": model_name,
        "ridge_alpha": np.nan if alpha is None else float(alpha),
        "feature": names,
        "coefficient": coef,
        "abs_coefficient": np.abs(coef),
        "intercept": float(np.asarray(model.intercept_).reshape(-1)[0]),
    })
    return out.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def run_benchmark(df, targets, ridge_alphas, bootstrap_reps, bootstrap_seed, outdir):
    ridge_hist_all = []
    ridge_selected_rows = []
    outer_metric_rows = []
    outer_pred_rows = []
    dev_metric_rows = []
    selected_final = {}

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)
        ridge_history = []

        print("\n" + "=" * 88)
        print(f"LINEAR / RIDGE / LOG TEMPORAL BENCHMARK — {target}")
        print("=" * 88)

        for fold_idx, fold in enumerate(HISTORICAL_FOLDS):
            train, ev = fold_frames(td, fold)
            y = ev[target].to_numpy(dtype=float)

            print(f"  {fold.fold}: OLS")
            ols_pred, _, ols_meta = fit_predict(train, ev, target=target, requested_features=cfg["features"], kind="ols")
            om = metrics(y, ols_pred)
            dev_metric_rows.append({"target": target, "fold": fold.fold, "spec": "ols", "alpha": np.nan, **ols_meta, **om})

            print(f"  {fold.fold}: Log-Feature OLS")
            log_pred, _, log_meta = fit_predict(train, ev, target=target, requested_features=cfg["features"], kind="log_feature_ols")
            lm = metrics(y, log_pred)
            dev_metric_rows.append({"target": target, "fold": fold.fold, "spec": "log_feature_ols", "alpha": np.nan, **log_meta, **lm})

            if fold_idx == 0:
                selected_alpha = None
            else:
                prior = pd.DataFrame(ridge_history)
                best = select_ridge(summarize_ridge(prior))
                selected_alpha = float(best["alpha"])
                ridge_selected_rows.append({
                    "target": target,
                    "outer_fold": fold.fold,
                    "prior_folds_used_for_selection": "|".join(sorted(prior["fold"].unique())),
                    "selected_alpha": selected_alpha,
                    "prior_mean_mae": float(best["mean_mae"]),
                })
                print(f"  {fold.fold}: selected Ridge alpha={selected_alpha:g} from PRIOR folds only")
                ridge_pred, _, ridge_meta = fit_predict(train, ev, target=target, requested_features=cfg["features"], kind="ridge", alpha=selected_alpha)
                rm = metrics(y, ridge_pred)
                dummy_pred = fit_dummy(train, ev, target)
                dm = metrics(y, dummy_pred)

                for spec, pred, m, meta in [
                    ("ols", ols_pred, om, ols_meta),
                    ("ridge_nested_selected", ridge_pred, rm, ridge_meta),
                    ("log_feature_ols", log_pred, lm, log_meta),
                    ("median_dummy", dummy_pred, dm, {}),
                ]:
                    outer_metric_rows.append({
                        "target": target,
                        "outer_fold": fold.fold,
                        "spec": spec,
                        "selected_ridge_alpha": selected_alpha if spec == "ridge_nested_selected" else np.nan,
                        "train_rows": len(train),
                        "eval_rows": len(ev),
                        "feature_set_label": cfg["feature_set_label"],
                        "feature_count": len(cfg["features"]),
                        "transformed_feature_count": meta.get("transformed_feature_count", np.nan),
                        **m,
                    })

                for i in range(len(ev)):
                    outer_pred_rows.append({
                        "target": target,
                        "outer_fold": fold.fold,
                        "row_index": int(ev.index[i]),
                        "release_date_theaters": str(ev["_model_date"].iloc[i].date()),
                        "y_true": float(y[i]),
                        "pred_ols": float(ols_pred[i]),
                        "pred_ridge": float(ridge_pred[i]),
                        "pred_log_feature_ols": float(log_pred[i]),
                        "pred_dummy": float(dummy_pred[i]),
                        "selected_ridge_alpha": selected_alpha,
                    })

            # Evaluate entire Ridge grid on CURRENT fold for future selection.
            for alpha in ridge_alphas:
                if selected_alpha is not None and float(alpha) == selected_alpha:
                    pred, meta, m = ridge_pred, ridge_meta, rm
                else:
                    print(f"      Ridge grid | {fold.fold} | alpha={alpha:g}")
                    pred, _, meta = fit_predict(train, ev, target=target, requested_features=cfg["features"], kind="ridge", alpha=alpha)
                    m = metrics(y, pred)
                ridge_history.append({
                    "target": target,
                    "fold": fold.fold,
                    "alpha": float(alpha),
                    "train_rows": len(train),
                    "eval_rows": len(ev),
                    **meta,
                    **m,
                })
                dev_metric_rows.append({"target": target, "fold": fold.fold, "spec": "ridge_candidate", "alpha": float(alpha), **meta, **m})

        ridge_df = pd.DataFrame(ridge_history)
        ridge_hist_all.append(ridge_df)
        final_best = select_ridge(summarize_ridge(ridge_df))
        selected_final[target] = {
            "target": target,
            "selected_alpha": float(final_best["alpha"]),
            "feature_set_label": cfg["feature_set_label"],
            "feature_count": len(cfg["features"]),
            "features": cfg["features"],
            "development_mean_mae": float(final_best["mean_mae"]),
            "development_sd_mae": float(final_best["sd_mae"]),
            "development_mean_rmse": float(final_best["mean_rmse"]),
            "development_mean_r2": float(final_best["mean_r2"]),
            "status": "DEVELOPMENT_SELECTED_NOT_INDEPENDENTLY_TESTED",
        }

    ridge_history = pd.concat(ridge_hist_all, ignore_index=True)
    ridge_selected = pd.DataFrame(ridge_selected_rows)
    outer_metrics = pd.DataFrame(outer_metric_rows)
    outer_preds = pd.DataFrame(outer_pred_rows)
    dev_metrics = pd.DataFrame(dev_metric_rows)

    ridge_history.to_csv(outdir / "ridge_candidate_fold_metrics.csv", index=False)
    ridge_selected.to_csv(outdir / "ridge_nested_selected_path.csv", index=False)
    dev_metrics.to_csv(outdir / "linear_family_development_fold_metrics.csv", index=False)
    outer_metrics.to_csv(outdir / "linear_family_nested_outer_fold_metrics.csv", index=False)
    outer_preds.to_csv(outdir / "linear_family_nested_outer_predictions.csv", index=False)

    ridge_summary = pd.concat([
        summarize_ridge(ridge_history[ridge_history["target"] == t].copy())
        for t in targets
    ], ignore_index=True)
    ridge_summary.to_csv(outdir / "ridge_final_development_grid_summary.csv", index=False)
    (outdir / "selected_ridge_development_configs.json").write_text(json.dumps(selected_final, indent=2), encoding="utf-8")

    pooled_rows, paired_rows, win_rows = [], [], []
    for target in targets:
        p = outer_preds[outer_preds["target"] == target].copy()
        y = p["y_true"].to_numpy(dtype=float)
        preds = {
            "ols": p["pred_ols"].to_numpy(dtype=float),
            "ridge_nested_selected": p["pred_ridge"].to_numpy(dtype=float),
            "log_feature_ols": p["pred_log_feature_ols"].to_numpy(dtype=float),
            "median_dummy": p["pred_dummy"].to_numpy(dtype=float),
        }
        for spec, pred in preds.items():
            pooled_rows.append({"target": target, "spec": spec, "pooled_outer_rows": len(p), **metrics(y, pred)})

        for cand in ["ols", "ridge_nested_selected", "log_feature_ols"]:
            for ref in ["median_dummy", "ols"]:
                if cand == ref:
                    continue
                paired_rows.append({
                    "target": target,
                    "candidate": cand,
                    "reference": ref,
                    "pooled_outer_rows": len(p),
                    **paired_bootstrap(y, preds[cand], preds[ref], bootstrap_reps, bootstrap_seed + len(paired_rows) + 1),
                })

        tm = outer_metrics[outer_metrics["target"] == target]
        for cand in ["ols", "ridge_nested_selected", "log_feature_ols"]:
            wins = ties = losses = 0
            for fold in HISTORICAL_FOLDS[1:]:
                cm = float(tm[(tm["outer_fold"] == fold.fold) & (tm["spec"] == cand)]["mae"].iloc[0])
                dm = float(tm[(tm["outer_fold"] == fold.fold) & (tm["spec"] == "median_dummy")]["mae"].iloc[0])
                if cm < dm - 1e-12:
                    wins += 1
                elif cm > dm + 1e-12:
                    losses += 1
                else:
                    ties += 1
            win_rows.append({"target": target, "candidate": cand, "reference": "median_dummy", "outer_fold_wins": wins, "outer_fold_ties": ties, "outer_fold_losses": losses})

    pooled = pd.DataFrame(pooled_rows)
    paired = pd.DataFrame(paired_rows)
    wins = pd.DataFrame(win_rows)
    pooled.to_csv(outdir / "linear_family_nested_pooled_outer_metrics.csv", index=False)
    paired.to_csv(outdir / "linear_family_nested_pooled_paired_mae_comparisons.csv", index=False)
    wins.to_csv(outdir / "linear_family_nested_outer_fold_win_counts.csv", index=False)

    return {
        "selected_final": selected_final,
        "pooled": pooled,
        "paired": paired,
        "wins": wins,
    }


def fit_development_models(df, targets, selected_final, outdir):
    model_dir = outdir / "development_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    coef_parts = []

    for target in targets:
        cfg = TARGET_CONFIG[target]
        td = target_complete(df, target)
        train = td[td["_model_date"] <= DEVELOPMENT_END].copy()
        alpha = float(selected_final[target]["selected_alpha"])

        for kind, label, a in [
            ("ols", "ols", None),
            ("ridge", "ridge", alpha),
            ("log_feature_ols", "log_feature_ols", None),
        ]:
            features, dropped = usable_features(train, cfg["features"])
            pipe = make_model(features, kind, a)
            pipe.fit(prepare_frame(train, features), train[target].to_numpy(dtype=float))
            payload = {
                "target": target,
                "model_family": label,
                "training_end": str(DEVELOPMENT_END.date()),
                "feature_set_label": cfg["feature_set_label"],
                "features": features,
                "all_missing_features_dropped": dropped,
                "ridge_alpha": a,
                "scikit_learn_version": sklearn.__version__,
                "status": "DEVELOPMENT_MODEL_NOT_INDEPENDENTLY_TESTED",
                "model": pipe,
            }
            joblib.dump(payload, model_dir / f"{label}_{target}_development.joblib", compress=3)
            coef_parts.append(coefficient_table(pipe, target, label, a))

    pd.concat(coef_parts, ignore_index=True).to_csv(outdir / "development_linear_coefficients.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--ridge-alphas", default=",".join(str(x) for x in RIDGE_ALPHAS))
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261022)
    parser.add_argument("--fit-development-models", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    targets = parse_csv_list(args.targets)
    unknown = [t for t in targets if t not in TARGET_CONFIG]
    if unknown:
        raise ValueError(f"Unknown targets: {unknown}")

    ridge_alphas = [float(x) for x in parse_csv_list(args.ridge_alphas)]
    if not ridge_alphas or any(a <= 0 for a in ridge_alphas):
        raise ValueError("All Ridge alphas must be positive")

    if args.smoke:
        targets = ["critic_score"]
        ridge_alphas = [0.1, 10.0]
        args.bootstrap_reps = 500

    outdir = args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("DMC LINEAR / RIDGE / LOG TEMPORAL BENCHMARK v0.1")
    print("=" * 88)
    print(f"scikit-learn:      {sklearn.__version__}")
    print(f"Data:              {args.data}")
    print(f"Output:            {outdir}")
    print(f"Targets:           {targets}")
    print(f"Ridge alphas:      {ridge_alphas}")
    print("Log model:         signed-log numeric predictors + OLS")
    print("Target transforms: NONE")
    print("Feature selection: NONE")
    print("Target leakage:    PROHIBITED")
    print()

    if not args.data.exists():
        raise FileNotFoundError(args.data)

    df = load_table(args.data)
    df = derive_score_gap_if_needed(df)
    df["_model_date"] = pd.to_datetime(df[DATE_COL], errors="coerce")
    if df["_model_date"].isna().any():
        raise ValueError(f"{DATE_COL} has missing/unparseable dates")

    assert_design(df, targets)
    gap_audit = audit_score_gap(df)

    design = {
        "script": "build_linear_ridge_log_three_targets_v01.py",
        "input": str(args.data),
        "rows": int(len(df)),
        "scikit_learn_version": sklearn.__version__,
        "targets": {t: {
            "feature_set_label": TARGET_CONFIG[t]["feature_set_label"],
            "feature_count": len(TARGET_CONFIG[t]["features"]),
            "features": TARGET_CONFIG[t]["features"],
        } for t in targets},
        "historical_folds": [asdict(f) for f in HISTORICAL_FOLDS],
        "ridge_alpha_grid": ridge_alphas,
        "primary_metric": "MAE",
        "logarithmic_model_definition": "signed-log1p transform of numeric predictors; target remains untransformed",
        "score_gap_audit": gap_audit,
        "methodological_status": {
            "feature_selection_performed": False,
            "outer_fold_used_for_its_own_ridge_alpha_selection": False,
            "2020_plus_evaluation_performed": False,
        },
    }
    (outdir / "linear_family_design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    pd.DataFrame({"alpha": ridge_alphas}).to_csv(outdir / "ridge_alpha_grid_definition.csv", index=False)

    result = run_benchmark(df, targets, ridge_alphas, args.bootstrap_reps, args.bootstrap_seed, outdir)

    if args.fit_development_models:
        fit_development_models(df, targets, result["selected_final"], outdir)

    print("\n" + "=" * 88)
    print("NESTED POOLED OUTER RESULTS — BT2-BT5")
    print("=" * 88)
    print(result["pooled"].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n" + "=" * 88)
    print("PAIRED POOLED MAE COMPARISONS")
    print("Positive improvement = candidate lower MAE / better")
    print("=" * 88)
    print(result["paired"].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n" + "=" * 88)
    print("OUTER-FOLD WIN COUNTS VS MEDIAN DUMMY")
    print("=" * 88)
    print(result["wins"].to_string(index=False))

    print("\n" + "=" * 88)
    print("FINAL DEVELOPMENT RIDGE ALPHAS")
    print("=" * 88)
    for target in targets:
        s = result["selected_final"][target]
        print(f"{target}: alpha={s['selected_alpha']:g} | mean MAE={s['development_mean_mae']:.6f} | feature_set={s['feature_set_label']}")

    summary = {
        "status": "PASS",
        "smoke_mode": bool(args.smoke),
        "targets": targets,
        "models": ["ols", "ridge", "log_feature_ols"],
        "fit_development_models": bool(args.fit_development_models),
        "2020_plus_evaluation_performed": False,
    }
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nPASS — Linear / Ridge / Log temporal benchmark complete.")
    print(f"Outputs written to: {outdir}")


if __name__ == "__main__":
    main()

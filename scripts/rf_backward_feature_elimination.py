#!/usr/bin/env python
"""
rf_backward_feature_elimination.py
==================================

Greedy backward feature elimination for scikit-learn RandomForestRegressor models.

Design goals
------------
1. Eliminate RAW predictors, not individual one-hot dummy columns.
2. Keep preprocessing inside every candidate model:
   - numeric: median imputation
   - categorical: explicit missing level + OneHotEncoder(handle_unknown="ignore")
3. Evaluate candidate removals on a VALIDATION set only.
4. Never use a later/final test period during feature elimination.
5. Hold the Random Forest hyperparameters fixed while evaluating feature subsets.
6. Save a complete audit trail.

At each step, the program tests removing each currently removable raw predictor. The
removal with the best validation objective is accepted if it improves the objective or
degrades it by no more than --max-degradation. With the default max_degradation=0,
a feature is removed only when its removal is neutral or beneficial on the selection
metric.

For MAE/RMSE, "degradation" is an increase in error. For R^2, it is a decrease in R^2.

Important methodological note
-----------------------------
Feature elimination belongs inside model development. Do not repeatedly inspect a final
test set while deciding what to remove. In chronological mode, rows after
--validation-end are automatically quarantined.

Example for the DMC thesis
--------------------------
python scripts/rf_backward_feature_elimination.py ^
  --data data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet ^
  --target critic_score ^
  --date-col release_date_theaters ^
  --train-end 2015-06-11 ^
  --validation-end 2020-02-14 ^
  --categorical mpa_rating_group,tmdb_release_pattern,language_base ^
  --features-file reports/rf_four_targets_70_20_10_v01/rf_v01_predictor_manifest.csv ^
  --feature-column feature ^
  --n-estimators 600 ^
  --max-depth none ^
  --min-samples-leaf 5 ^
  --max-features-rf 0.5 ^
  --seed 163 ^
  --metric mae ^
  --max-degradation 0.00 ^
  --min-features 1 ^
  --output-dir reports/rf_backward_critic

Computational cost
------------------
Exact greedy backward elimination is expensive. Starting with p raw predictors, one full
pass tests p different removals, the next p-1, and so on. Use --min-features to set a
reasonable stopping floor. A positive --max-degradation creates a "simpler within
tolerance" rule; zero is the strict default.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def comma_list(value: str | None) -> list[str]:
    if value is None or not str(value).strip():
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def parse_seeds(value: str) -> list[int]:
    seeds = [int(x.strip()) for x in value.split(",") if x.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def parse_optional_int(value: str):
    if value is None:
        return None
    if str(value).strip().lower() in {"none", "null", ""}:
        return None
    return int(value)


def parse_max_features_rf(value: str):
    v = str(value).strip().lower()
    if v in {"sqrt", "log2"}:
        return v
    try:
        if any(ch in v for ch in [".", "e"]):
            return float(v)
        return int(v)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--max-features-rf must be sqrt, log2, an integer, or a float."
        ) from exc


def load_table(path: Path) -> pd.DataFrame:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        return pd.read_parquet(path)
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported input format: {path}")


def read_feature_file(path: Path, feature_column: str | None) -> list[str]:
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        df = pd.read_csv(path, low_memory=False)
        if feature_column:
            if feature_column not in df.columns:
                raise KeyError(
                    f"Feature column {feature_column!r} not found in {path}. "
                    f"Columns: {list(df.columns)}"
                )
            values = df[feature_column]
        elif len(df.columns) == 1:
            values = df.iloc[:, 0]
        else:
            for candidate in ("feature", "predictor", "variable", "column"):
                if candidate in df.columns:
                    values = df[candidate]
                    break
            else:
                raise ValueError(
                    "CSV feature file has multiple columns. Supply --feature-column."
                )
        return [str(x).strip() for x in values.dropna() if str(x).strip()]

    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def build_preprocessor(features: list[str], categorical: set[str]) -> ColumnTransformer:
    num_cols = [c for c in features if c not in categorical]
    cat_cols = [c for c in features if c in categorical]

    transformers = []

    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                num_cols,
            )
        )

    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="__MISSING__",
                            ),
                        ),
                        ("onehot", make_one_hot_encoder()),
                    ]
                ),
                cat_cols,
            )
        )

    if not transformers:
        raise ValueError("No usable features were supplied.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,
    )


def build_rf_pipeline(
    features: list[str],
    categorical: set[str],
    *,
    seed: int,
    n_estimators: int,
    max_depth: int | None,
    min_samples_leaf: int,
    max_features_rf,
    max_samples: float | None,
    n_jobs: int,
) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(features, categorical)),
            (
                "rf",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    criterion="squared_error",
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features=max_features_rf,
                    max_samples=max_samples,
                    bootstrap=True,
                    random_state=seed,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def utility_from_metrics(m: dict[str, float], metric: str) -> float:
    # Higher utility is always better.
    if metric == "mae":
        return -m["mae"]
    if metric == "rmse":
        return -m["rmse"]
    if metric == "r2":
        return m["r2"]
    raise ValueError(metric)


def evaluate_subset(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    target: str,
    features: list[str],
    categorical: set[str],
    seeds: list[int],
    args,
) -> dict[str, float]:
    seed_rows = []

    X_train = train[features]
    y_train = pd.to_numeric(train[target], errors="raise").to_numpy(dtype=float)
    X_val = validation[features]
    y_val = pd.to_numeric(validation[target], errors="raise").to_numpy(dtype=float)

    for seed in seeds:
        model = build_rf_pipeline(
            features,
            categorical,
            seed=seed,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf,
            max_features_rf=args.max_features_rf,
            max_samples=args.max_samples,
            n_jobs=args.n_jobs,
        )
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        seed_rows.append(metrics(y_val, pred))

    result = {}
    for key in ("mae", "rmse", "r2"):
        vals = np.asarray([row[key] for row in seed_rows], dtype=float)
        result[key] = float(vals.mean())
        result[f"{key}_sd_across_seeds"] = (
            float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        )
    result["utility"] = utility_from_metrics(result, args.metric)
    return result


def split_data(df: pd.DataFrame, args) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    if args.split_col:
        if args.split_col not in df.columns:
            raise KeyError(args.split_col)
        train = df[df[args.split_col].astype(str) == args.train_label].copy()
        validation = df[
            df[args.split_col].astype(str) == args.validation_label
        ].copy()
        used = train.index.union(validation.index)
        quarantined = int((~df.index.isin(used)).sum())
        return train, validation, quarantined

    if args.date_col:
        if not args.train_end or not args.validation_end:
            raise ValueError(
                "Chronological mode requires --train-end and --validation-end."
            )
        if args.date_col not in df.columns:
            raise KeyError(args.date_col)

        dates = pd.to_datetime(df[args.date_col], errors="raise").dt.normalize()
        train_end = pd.Timestamp(args.train_end)
        validation_end = pd.Timestamp(args.validation_end)

        if validation_end <= train_end:
            raise ValueError("--validation-end must be later than --train-end.")

        train = df[dates <= train_end].copy()
        validation = df[(dates > train_end) & (dates <= validation_end)].copy()
        quarantined = int((dates > validation_end).sum())
        return train, validation, quarantined

    if args.random_validation:
        from sklearn.model_selection import train_test_split

        train, validation = train_test_split(
            df,
            test_size=args.validation_fraction,
            random_state=args.seed,
            shuffle=True,
        )
        return train.copy(), validation.copy(), 0

    raise ValueError(
        "No validation design supplied. Use either --split-col, chronological "
        "--date-col/--train-end/--validation-end, or explicitly request "
        "--random-validation."
    )


def validate_predictors(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    categorical: set[str],
) -> None:
    missing = [c for c in [target, *features] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    if target in features:
        raise ValueError("Target leakage: target column appears in predictors.")

    for c in features:
        if c in categorical:
            continue
        converted = pd.to_numeric(df[c], errors="coerce")
        original_nonmissing = df[c].notna().sum()
        converted_nonmissing = converted.notna().sum()
        if original_nonmissing != converted_nonmissing:
            raise TypeError(
                f"Predictor {c!r} is not fully numeric but was not declared "
                "categorical. Add it to --categorical or clean the column."
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Greedy backward feature elimination for RandomForestRegressor."
    )

    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--target", required=True)
    p.add_argument("--output-dir", required=True, type=Path)

    # Predictor specification.
    p.add_argument(
        "--features",
        default=None,
        help="Comma-separated raw predictor names. If omitted, infer after exclusions.",
    )
    p.add_argument("--features-file", type=Path, default=None)
    p.add_argument("--feature-column", default=None)
    p.add_argument(
        "--categorical",
        default="",
        help="Comma-separated raw categorical predictors.",
    )
    p.add_argument(
        "--exclude",
        default="",
        help="Comma-separated columns excluded when predictors are inferred.",
    )
    p.add_argument(
        "--protected",
        default="",
        help="Comma-separated predictors that backward elimination may not remove.",
    )

    # Validation design.
    p.add_argument("--split-col", default=None)
    p.add_argument("--train-label", default="train")
    p.add_argument("--validation-label", default="validation")
    p.add_argument("--date-col", default=None)
    p.add_argument("--train-end", default=None)
    p.add_argument("--validation-end", default=None)
    p.add_argument("--random-validation", action="store_true")
    p.add_argument("--validation-fraction", type=float, default=0.20)

    # RF configuration.
    p.add_argument("--n-estimators", type=int, default=600)
    p.add_argument("--max-depth", type=parse_optional_int, default=None)
    p.add_argument("--min-samples-leaf", type=int, default=5)
    p.add_argument("--max-features-rf", type=parse_max_features_rf, default=0.5)
    p.add_argument("--max-samples", type=float, default=None)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=163)
    p.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated RF seeds; overrides --seed.",
    )

    # Elimination rule.
    p.add_argument("--metric", choices=["mae", "rmse", "r2"], default="mae")
    p.add_argument(
        "--max-degradation",
        type=float,
        default=0.0,
        help=(
            "Maximum tolerated worsening when removing a feature. "
            "For MAE/RMSE this is the allowed increase in error; for R2 the "
            "allowed decrease. Default 0 means removal must be neutral or better."
        ),
    )
    p.add_argument(
        "--min-features",
        type=int,
        default=1,
        help="Never reduce the model below this many raw predictors.",
    )
    p.add_argument(
        "--force-to-min",
        action="store_true",
        help=(
            "Continue removing the least damaging feature until --min-features "
            "even if the degradation rule is exceeded. Use only when an exact "
            "feature-count budget is required."
        ),
    )

    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = load_table(args.data)

    target_numeric = pd.to_numeric(df[args.target], errors="coerce")
    dropped_target_missing = int(target_numeric.isna().sum())
    df = df.loc[target_numeric.notna()].copy()
    df[args.target] = pd.to_numeric(df[args.target], errors="raise")

    categorical = set(comma_list(args.categorical))
    exclude = set(comma_list(args.exclude))
    protected = set(comma_list(args.protected))

    if args.features_file:
        features = read_feature_file(args.features_file, args.feature_column)
    elif args.features:
        features = comma_list(args.features)
    else:
        auto_exclude = {
            args.target,
            args.date_col,
            args.split_col,
        } | exclude
        features = [c for c in df.columns if c not in auto_exclude and c is not None]

    seen = set()
    features = [
        c for c in features
        if not (c in seen or seen.add(c)) and c not in exclude
    ]

    if not features:
        raise ValueError("No candidate predictors remain.")

    if args.min_features < 1 or args.min_features > len(features):
        raise ValueError(
            "--min-features must be between 1 and the starting feature count."
        )

    missing_protected = sorted(protected - set(features))
    if missing_protected:
        raise ValueError(
            f"Protected predictors are not in the feature list: {missing_protected}"
        )

    if len(protected) > args.min_features:
        raise ValueError(
            "Protected feature count exceeds --min-features; increase --min-features."
        )

    validate_predictors(df, args.target, features, categorical)

    # Normalize all declared numeric predictors after validation. This keeps
    # numeric-looking CSV columns compatible with median imputation.
    for c in features:
        if c not in categorical:
            df[c] = pd.to_numeric(df[c], errors="raise")

    train, validation, quarantined = split_data(df, args)

    if len(train) == 0 or len(validation) == 0:
        raise ValueError(
            f"Empty train/validation partition: train={len(train)}, "
            f"validation={len(validation)}"
        )

    seeds = parse_seeds(args.seeds) if args.seeds else [args.seed]

    print("=" * 78)
    print("RANDOM FOREST BACKWARD FEATURE ELIMINATION")
    print("=" * 78)
    print(f"Data:                 {args.data}")
    print(f"Target:               {args.target}")
    print(f"Starting features:    {len(features)}")
    print(f"Protected features:   {len(protected)}")
    print(f"Categorical features: {len(categorical & set(features))}")
    print(f"Train rows:           {len(train):,}")
    print(f"Validation rows:      {len(validation):,}")
    print(f"Quarantined rows:     {quarantined:,}")
    print(f"RF seeds:             {seeds}")
    print(f"Selection metric:     {args.metric}")
    print(f"Max degradation:      {args.max_degradation}")
    print(f"Minimum feature count:{args.min_features}")
    print("Final/test rows used for elimination: NO")
    print()

    current = list(features)

    print("Evaluating full starting model...")
    current_metrics = evaluate_subset(
        train,
        validation,
        args.target,
        current,
        categorical,
        seeds,
        args,
    )

    path_rows = [
        {
            "step": 0,
            "action": "full_model",
            "feature": "",
            "n_features": len(current),
            "features": "|".join(current),
            "mae": current_metrics["mae"],
            "rmse": current_metrics["rmse"],
            "r2": current_metrics["r2"],
            "mae_sd_across_seeds": current_metrics["mae_sd_across_seeds"],
            "rmse_sd_across_seeds": current_metrics["rmse_sd_across_seeds"],
            "r2_sd_across_seeds": current_metrics["r2_sd_across_seeds"],
            "utility": current_metrics["utility"],
            "improvement": np.nan,
            "degradation": np.nan,
        }
    ]

    candidate_rows = []
    step = 0

    while len(current) > args.min_features:
        removable = [f for f in current if f not in protected]

        if not removable:
            print("STOP — all remaining predictors are protected.")
            break

        step += 1
        print(
            f"STEP {step} — current={len(current)} features; "
            f"testing {len(removable)} possible removals"
        )

        best_removed = None
        best_metrics = None
        step_results = []

        for i, feature in enumerate(removable, start=1):
            subset = [f for f in current if f != feature]
            started = time.time()

            result = evaluate_subset(
                train,
                validation,
                args.target,
                subset,
                categorical,
                seeds,
                args,
            )

            elapsed = time.time() - started

            row = {
                "step": step,
                "candidate_removed": feature,
                "n_features_if_removed": len(subset),
                "mae": result["mae"],
                "rmse": result["rmse"],
                "r2": result["r2"],
                "mae_sd_across_seeds": result["mae_sd_across_seeds"],
                "rmse_sd_across_seeds": result["rmse_sd_across_seeds"],
                "r2_sd_across_seeds": result["r2_sd_across_seeds"],
                "utility": result["utility"],
                "seconds": elapsed,
            }
            step_results.append(row)

            if best_metrics is None or result["utility"] > best_metrics["utility"]:
                best_removed = feature
                best_metrics = result

            print(
                f"  [{i:>3}/{len(removable):>3}] remove {feature:<38} "
                f"MAE={result['mae']:.6f} RMSE={result['rmse']:.6f} "
                f"R2={result['r2']:.6f}"
            )

        improvement = best_metrics["utility"] - current_metrics["utility"]
        degradation = max(0.0, -improvement)

        for row in step_results:
            row["chosen_this_step"] = row["candidate_removed"] == best_removed
            row["current_subset_before"] = "|".join(current)
            row["best_step_improvement"] = improvement
            row["best_step_degradation"] = degradation
            candidate_rows.append(row)

        print(
            f"Best removal: {best_removed} | "
            f"improvement={improvement:+.6f} | "
            f"degradation={degradation:.6f}"
        )

        permitted = degradation <= args.max_degradation + 1e-15

        if not permitted and not args.force_to_min:
            print(
                "STOP — every candidate removal exceeds the maximum-degradation rule."
            )
            break

        current.remove(best_removed)
        current_metrics = best_metrics

        path_rows.append(
            {
                "step": step,
                "action": "remove_forced" if not permitted else "remove",
                "feature": best_removed,
                "n_features": len(current),
                "features": "|".join(current),
                "mae": current_metrics["mae"],
                "rmse": current_metrics["rmse"],
                "r2": current_metrics["r2"],
                "mae_sd_across_seeds": current_metrics["mae_sd_across_seeds"],
                "rmse_sd_across_seeds": current_metrics["rmse_sd_across_seeds"],
                "r2_sd_across_seeds": current_metrics["r2_sd_across_seeds"],
                "utility": current_metrics["utility"],
                "improvement": improvement,
                "degradation": degradation,
            }
        )

    candidate_df = pd.DataFrame(candidate_rows)
    path_df = pd.DataFrame(path_rows)

    candidate_df.to_csv(
        args.output_dir / "backward_candidate_evaluations.csv",
        index=False,
    )
    path_df.to_csv(
        args.output_dir / "backward_elimination_path.csv",
        index=False,
    )

    (args.output_dir / "selected_features.txt").write_text(
        "\n".join(current) + "\n",
        encoding="utf-8",
    )

    removed_order = [
        str(x)
        for x in path_df.loc[
            path_df["action"].astype(str).str.startswith("remove"), "feature"
        ].tolist()
    ]

    summary = {
        "method": "greedy_backward_random_forest_wrapper_elimination",
        "data": str(args.data),
        "target": args.target,
        "metric": args.metric,
        "max_degradation": args.max_degradation,
        "force_to_min": bool(args.force_to_min),
        "starting_feature_count": len(features),
        "selected_feature_count": len(current),
        "selected_features": current,
        "removed_features_in_order": removed_order,
        "protected_features": sorted(protected),
        "categorical_features": sorted(categorical & set(features)),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "quarantined_rows": quarantined,
        "dropped_rows_missing_target": dropped_target_missing,
        "rf": {
            "n_estimators": args.n_estimators,
            "criterion": "squared_error",
            "max_depth": args.max_depth,
            "min_samples_leaf": args.min_samples_leaf,
            "max_features": args.max_features_rf,
            "max_samples": args.max_samples,
            "bootstrap": True,
            "seeds": seeds,
        },
        "final_validation_metrics": {
            "mae": current_metrics["mae"],
            "rmse": current_metrics["rmse"],
            "r2": current_metrics["r2"],
        },
        "test_set_used_for_elimination": False,
    }

    (args.output_dir / "backward_elimination_summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    print()
    print("=" * 78)
    print("PASS — BACKWARD FEATURE ELIMINATION COMPLETE")
    print("=" * 78)
    print(f"Selected raw predictors: {len(current)}")
    for i, feature in enumerate(current, start=1):
        print(f"  {i:>3}. {feature}")
    print(
        f"Final validation: MAE={current_metrics['mae']:.6f} "
        f"RMSE={current_metrics['rmse']:.6f} "
        f"R2={current_metrics['r2']:.6f}"
    )
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

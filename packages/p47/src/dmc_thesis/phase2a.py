from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .phase1c import INNER_TEMPORAL_FOLDS, PRIMARY_GAP_CLASSES

PHASE2A_V01_VERSION = "baseline_model_training_inner_temporal_validation_v0.1"
PHASE2A_V01_EXPECTED_ROWS = 13_180
PHASE2A_V01_EXPECTED_TRAIN_ROWS = 9_002
PHASE2A_V01_CORE_FEATURE_COUNT = 37
PHASE2A_V01_RANDOM_SEED = 750
MULTICLASS_LOG_LOSS_LABELS = tuple(sorted(PRIMARY_GAP_CLASSES))

TASK_SPECS: dict[str, dict[str, object]] = {
    "primary_gap_direction_t10": {
        "target": "gap_direction_class",
        "problem_type": "multiclass_classification",
        "primary_metric": "macro_f1",
        "primary_metric_direction": "maximize",
    },
    "secondary_score_gap_regression": {
        "target": "score_gap",
        "problem_type": "regression",
        "primary_metric": "mae",
        "primary_metric_direction": "minimize",
    },
    "secondary_polarization_binary": {
        "target": "is_polarized",
        "problem_type": "binary_classification",
        "primary_metric": "balanced_accuracy",
        "primary_metric_direction": "maximize",
    },
}

# Exact grids are frozen here before Phase 2A sees any model performance.
LOGISTIC_C_VALUES = (0.01, 0.1, 1.0, 10.0)
RIDGE_ALPHA_VALUES = (0.1, 1.0, 10.0, 100.0)
HGB_LEARNING_RATES = (0.05, 0.1)
HGB_MAX_LEAF_NODES = (15, 31)
HGB_L2_VALUES = (0.0, 1.0)
HGB_MAX_ITER = 150

CORE_CATEGORICAL_FEATURES = (
    "release_day_of_week_us",
    "mpa_rating_group",
    "tmdb_release_pattern",
)
CORE_EXPLICIT_BINARY_FEATURES = (
    "language_english",
    "language_missing",
)


@dataclass(frozen=True)
class ModelConfig:
    task_id: str
    model_id: str
    config_id: str
    params: dict[str, object]


def _json_params(params: dict[str, object]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def model_config_registry_v01() -> pd.DataFrame:
    configs = list(iter_model_configs_v01())
    rows = [
        {
            "task_id": c.task_id,
            "model_id": c.model_id,
            "config_id": c.config_id,
            "params_json": _json_params(c.params),
            "predeclared_before_fitting": True,
        }
        for c in configs
    ]
    return pd.DataFrame(rows).sort_values(
        ["task_id", "model_id", "config_id"], kind="stable"
    ).reset_index(drop=True)


def iter_model_configs_v01() -> Iterable[ModelConfig]:
    yield ModelConfig("primary_gap_direction_t10", "dummy_prior", "dummy_prior_default", {})
    for c in LOGISTIC_C_VALUES:
        yield ModelConfig(
            "primary_gap_direction_t10",
            "multinomial_logistic_l2",
            f"logistic_C_{c:g}",
            {"C": float(c)},
        )
    for lr in HGB_LEARNING_RATES:
        for leaves in HGB_MAX_LEAF_NODES:
            for l2 in HGB_L2_VALUES:
                yield ModelConfig(
                    "primary_gap_direction_t10",
                    "hist_gradient_boosting",
                    f"hgb_lr_{lr:g}_leaves_{leaves}_l2_{l2:g}",
                    {
                        "learning_rate": float(lr),
                        "max_leaf_nodes": int(leaves),
                        "l2_regularization": float(l2),
                        "max_iter": HGB_MAX_ITER,
                    },
                )

    yield ModelConfig("secondary_score_gap_regression", "dummy_median", "dummy_median_default", {})
    for alpha in RIDGE_ALPHA_VALUES:
        yield ModelConfig(
            "secondary_score_gap_regression",
            "ridge",
            f"ridge_alpha_{alpha:g}",
            {"alpha": float(alpha)},
        )
    for lr in HGB_LEARNING_RATES:
        for leaves in HGB_MAX_LEAF_NODES:
            for l2 in HGB_L2_VALUES:
                yield ModelConfig(
                    "secondary_score_gap_regression",
                    "hist_gradient_boosting",
                    f"hgb_lr_{lr:g}_leaves_{leaves}_l2_{l2:g}",
                    {
                        "learning_rate": float(lr),
                        "max_leaf_nodes": int(leaves),
                        "l2_regularization": float(l2),
                        "max_iter": HGB_MAX_ITER,
                    },
                )

    yield ModelConfig("secondary_polarization_binary", "dummy_prior", "dummy_prior_default", {})
    for c in LOGISTIC_C_VALUES:
        yield ModelConfig(
            "secondary_polarization_binary",
            "logistic_l2",
            f"logistic_C_{c:g}",
            {"C": float(c)},
        )
    for lr in HGB_LEARNING_RATES:
        for leaves in HGB_MAX_LEAF_NODES:
            for l2 in HGB_L2_VALUES:
                yield ModelConfig(
                    "secondary_polarization_binary",
                    "hist_gradient_boosting",
                    f"hgb_lr_{lr:g}_leaves_{leaves}_l2_{l2:g}",
                    {
                        "learning_rate": float(lr),
                        "max_leaf_nodes": int(leaves),
                        "l2_regularization": float(l2),
                        "max_iter": HGB_MAX_ITER,
                    },
                )


def _require_unique_film_ids(frame: pd.DataFrame, label: str) -> None:
    if "film_id" not in frame.columns:
        raise ValueError(f"{label} missing film_id")
    if frame["film_id"].isna().any() or not frame["film_id"].is_unique:
        raise ValueError(f"{label} requires unique, non-null film_id")


def build_phase2a_training_frame_v01(
    core: pd.DataFrame,
    assignments: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> pd.DataFrame:
    """Join frozen inputs and return *only* the 1970-2014 training era.

    Validation/test rows are deliberately discarded before any estimator/preprocessor is fit.
    """
    for frame, label in [
        (core, "Phase 1B core matrix"),
        (assignments, "Phase 1C split assignments"),
        (outcomes, "Phase 1C outcomes"),
    ]:
        _require_unique_film_ids(frame, label)

    required_assignment = {"film_id", "split", "release_year_us", "release_date_us"}
    missing_assignment = required_assignment - set(assignments.columns)
    if missing_assignment:
        raise ValueError(f"Phase 2A assignments missing columns: {sorted(missing_assignment)}")

    required_outcomes = {"film_id", "gap_direction_class", "score_gap", "is_polarized"}
    missing_outcomes = required_outcomes - set(outcomes.columns)
    if missing_outcomes:
        raise ValueError(f"Phase 2A outcomes missing columns: {sorted(missing_outcomes)}")

    if "imdb_id" not in core.columns:
        raise ValueError("Phase 2A core matrix missing imdb_id")

    split_info = assignments[["film_id", "split", "release_year_us", "release_date_us"]].copy()
    split_info = split_info.rename(columns={"release_year_us": "phase1c_release_year_us"})
    target_info = outcomes[["film_id", "gap_direction_class", "score_gap", "is_polarized"]].copy()
    merged = core.merge(split_info, on="film_id", how="inner", validate="one_to_one")
    merged = merged.merge(target_info, on="film_id", how="inner", validate="one_to_one")
    if len(merged) != len(core):
        raise ValueError("Phase 2A join did not preserve all core-matrix film IDs")
    core_year = pd.to_numeric(merged["release_year_us"], errors="coerce")
    split_year = pd.to_numeric(merged["phase1c_release_year_us"], errors="coerce")
    if core_year.isna().any() or split_year.isna().any() or not core_year.eq(split_year).all():
        raise ValueError("Phase 2A core release years disagree with frozen Phase 1C split chronology")
    merged = merged.drop(columns=["phase1c_release_year_us"])

    train = merged.loc[merged["split"].eq("train")].copy()
    if train.empty:
        raise ValueError("Phase 2A found no frozen training rows")
    years = pd.to_numeric(train["release_year_us"], errors="coerce")
    if years.isna().any() or not years.between(1970, 2014, inclusive="both").all():
        raise ValueError("Phase 2A training frame contains rows outside frozen 1970-2014 era")
    if set(merged.loc[~merged["split"].eq("train"), "split"].unique()) - {"validation", "test"}:
        raise ValueError("Phase 2A found unexpected Phase 1C split labels")

    # Primary-class and binary labels must be complete before training.
    if train[["gap_direction_class", "score_gap", "is_polarized"]].isna().any().any():
        raise ValueError("Phase 2A training outcomes contain missing values")
    if set(train["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
        raise ValueError("Phase 2A training era must contain all three primary classes")

    return train.sort_values(["release_date_us", "film_id"], kind="stable").reset_index(drop=True)


def core_feature_roles_v01(core_columns: Iterable[str]) -> dict[str, list[str]]:
    columns = list(core_columns)
    predictors = [c for c in columns if c not in {"film_id", "imdb_id"}]
    categorical = [c for c in CORE_CATEGORICAL_FEATURES if c in predictors]
    binary = [c for c in predictors if c.startswith("genre_") and c != "genre_count"]
    binary += [c for c in CORE_EXPLICIT_BINARY_FEATURES if c in predictors]
    # Stable de-duplication in case future names overlap.
    binary = list(dict.fromkeys(binary))
    numeric = [c for c in predictors if c not in set(categorical) | set(binary)]

    assigned = categorical + binary + numeric
    if set(assigned) != set(predictors) or len(assigned) != len(predictors):
        raise AssertionError("Phase 2A core feature role assignment is incomplete or duplicated")
    return {
        "numeric": sorted(numeric),
        "binary": sorted(binary),
        "categorical": sorted(categorical),
    }


def _coerce_predictors(frame: pd.DataFrame, roles: dict[str, list[str]]) -> pd.DataFrame:
    cols = roles["numeric"] + roles["binary"] + roles["categorical"]
    out = frame.loc[:, cols].copy()
    for c in roles["numeric"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    for c in roles["binary"]:
        # Binary indicators are deterministic 0/1 conversions; no statistics are learned.
        if pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].fillna(False).astype(float)
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).astype(float)
    for c in roles["categorical"]:
        out[c] = out[c].astype("string").fillna("<missing>").replace("", "<missing>").astype(str)
    return out


def build_preprocessor_v01(
    roles: dict[str, list[str]],
    *,
    linear_model: bool,
) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if linear_model:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)

    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="<missing>")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)),
    ])

    transformers: list[tuple[str, object, list[str]]] = []
    if roles["numeric"]:
        transformers.append(("numeric", numeric_pipe, roles["numeric"]))
    if roles["binary"]:
        transformers.append(("binary", "passthrough", roles["binary"]))
    if roles["categorical"]:
        transformers.append(("categorical", categorical_pipe, roles["categorical"]))
    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)


def _build_estimator(config: ModelConfig):
    p = config.params
    if config.model_id == "dummy_prior":
        return DummyClassifier(strategy="prior")
    if config.model_id == "dummy_median":
        return DummyRegressor(strategy="median")
    if config.model_id in {"multinomial_logistic_l2", "logistic_l2"}:
        return LogisticRegression(
            C=float(p["C"]),
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=PHASE2A_V01_RANDOM_SEED,
        )
    if config.model_id == "ridge":
        return Ridge(alpha=float(p["alpha"]))
    if config.model_id == "hist_gradient_boosting":
        common = dict(
            learning_rate=float(p["learning_rate"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]),
            l2_regularization=float(p["l2_regularization"]),
            max_iter=int(p["max_iter"]),
            early_stopping=False,
            random_state=PHASE2A_V01_RANDOM_SEED,
        )
        if TASK_SPECS[config.task_id]["problem_type"] == "regression":
            return HistGradientBoostingRegressor(**common)
        return HistGradientBoostingClassifier(**common)
    raise KeyError(f"Unknown Phase 2A model_id: {config.model_id}")


def _pipeline_for_config(config: ModelConfig, roles: dict[str, list[str]]) -> Pipeline | object:
    estimator = _build_estimator(config)
    if config.model_id.startswith("dummy_"):
        return estimator
    linear = config.model_id in {"multinomial_logistic_l2", "logistic_l2", "ridge"}
    return Pipeline([
        ("preprocess", build_preprocessor_v01(roles, linear_model=linear)),
        ("model", estimator),
    ])


def _multiclass_probability_matrix(model, x: pd.DataFrame) -> np.ndarray:
    proba = np.asarray(model.predict_proba(x), dtype=float)
    classes = list(model.classes_)
    wanted = list(MULTICLASS_LOG_LOSS_LABELS)
    missing = [c for c in wanted if c not in classes]
    if missing:
        raise ValueError(f"Phase 2A fitted multiclass model missing classes: {missing}")
    return np.column_stack([proba[:, classes.index(c)] for c in wanted])


def _binary_positive_probability(model, x: pd.DataFrame) -> np.ndarray:
    proba = np.asarray(model.predict_proba(x), dtype=float)
    classes = list(model.classes_)
    # bool labels may arrive as numpy.bool_; equality to True is intentional.
    if True not in classes:
        raise ValueError("Phase 2A binary classifier has no positive class")
    return proba[:, classes.index(True)]


def _evaluate_predictions(
    task_id: str,
    y_true: pd.Series,
    predictions: np.ndarray,
    probabilities: np.ndarray | None,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    spec = TASK_SPECS[task_id]
    problem = spec["problem_type"]
    per_class: list[dict[str, object]] = []

    if problem == "regression":
        yt = pd.to_numeric(y_true, errors="raise").to_numpy(dtype=float)
        yp = np.asarray(predictions, dtype=float)
        metrics = {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)),
        }
        return metrics, per_class

    if problem == "multiclass_classification":
        yt = y_true.astype(str).to_numpy()
        yp = np.asarray(predictions).astype(str)
        if probabilities is None:
            raise ValueError("Multiclass probabilities required")
        metrics = {
            "macro_f1": float(f1_score(yt, yp, labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
            "accuracy": float(accuracy_score(yt, yp)),
            "multiclass_log_loss": float(log_loss(yt, probabilities, labels=list(MULTICLASS_LOG_LOSS_LABELS))),
        }
        precision, recall, f1, support = precision_recall_fscore_support(
            yt,
            yp,
            labels=list(PRIMARY_GAP_CLASSES),
            zero_division=0,
        )
        for label, p, r, f, n in zip(PRIMARY_GAP_CLASSES, precision, recall, f1, support):
            per_class.append({
                "class_label": label,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(n),
            })
        return metrics, per_class

    yt = y_true.astype(bool).to_numpy()
    yp = np.asarray(predictions).astype(bool)
    if probabilities is None:
        raise ValueError("Binary probabilities required")
    prob = np.asarray(probabilities, dtype=float)
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(yt, prob)),
        "average_precision": float(average_precision_score(yt, prob)),
        "log_loss": float(log_loss(yt, np.column_stack([1.0 - prob, prob]), labels=[False, True])),
        "brier_score": float(brier_score_loss(yt, prob)),
    }
    precision, recall, f1, support = precision_recall_fscore_support(
        yt,
        yp,
        labels=[False, True],
        zero_division=0,
    )
    for label, p, r, f, n in zip([False, True], precision, recall, f1, support):
        per_class.append({
            "class_label": str(bool(label)).lower(),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": int(n),
        })
    return metrics, per_class


def _transformed_feature_count(model) -> int | None:
    if not isinstance(model, Pipeline) or "preprocess" not in model.named_steps:
        return None
    pre = model.named_steps["preprocess"]
    try:
        return int(len(pre.get_feature_names_out()))
    except Exception:
        return None


def run_inner_temporal_validation_v01(
    training_frame: pd.DataFrame,
    core_columns: Iterable[str],
    *,
    configs: Iterable[ModelConfig] | None = None,
    folds: Iterable[dict[str, object]] = INNER_TEMPORAL_FOLDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit/evaluate only inside the 1970-2014 training pool.

    Returns fold-level metrics, long per-class metrics, and captured warnings.
    """
    core_columns = list(core_columns)
    roles = core_feature_roles_v01(core_columns)
    x_all = _coerce_predictors(training_frame, roles)
    configs = list(configs if configs is not None else iter_model_configs_v01())
    folds = list(folds)

    score_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []

    years = pd.to_numeric(training_frame["release_year_us"], errors="raise")
    for fold in folds:
        fit_mask = years.between(int(fold["train_start_year"]), int(fold["train_end_year"]), inclusive="both")
        eval_mask = years.between(int(fold["validation_start_year"]), int(fold["validation_end_year"]), inclusive="both")
        if (fit_mask & eval_mask).any():
            raise AssertionError("Phase 2A inner fold fit/evaluation overlap")
        if not fit_mask.any() or not eval_mask.any():
            raise ValueError(f"Phase 2A empty fit/evaluation segment in {fold['fold_id']}")
        if years.loc[fit_mask].max() >= years.loc[eval_mask].min():
            raise ValueError(f"Phase 2A non-forward inner fold chronology in {fold['fold_id']}")

        x_fit = x_all.loc[fit_mask]
        x_eval = x_all.loc[eval_mask]
        fit_rows = int(fit_mask.sum())
        eval_rows = int(eval_mask.sum())

        for config in configs:
            spec = TASK_SPECS[config.task_id]
            target = str(spec["target"])
            y_fit = training_frame.loc[fit_mask, target]
            y_eval = training_frame.loc[eval_mask, target]
            if spec["problem_type"] == "binary_classification":
                y_fit = y_fit.astype(bool)
                y_eval = y_eval.astype(bool)
            elif spec["problem_type"] == "multiclass_classification":
                y_fit = y_fit.astype(str)
                y_eval = y_eval.astype(str)

            model = _pipeline_for_config(config, roles)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x_fit, y_fit)
            for w in caught:
                warning_rows.append({
                    "task_id": config.task_id,
                    "model_id": config.model_id,
                    "config_id": config.config_id,
                    "fold_id": str(fold["fold_id"]),
                    "warning_category": w.category.__name__,
                    "warning_message": str(w.message),
                    "is_convergence_warning": issubclass(w.category, ConvergenceWarning),
                })

            pred = model.predict(x_eval)
            probability = None
            if spec["problem_type"] == "multiclass_classification":
                probability = _multiclass_probability_matrix(model, x_eval)
            elif spec["problem_type"] == "binary_classification":
                probability = _binary_positive_probability(model, x_eval)

            metrics, per_class = _evaluate_predictions(config.task_id, y_eval, pred, probability)
            primary_name = str(spec["primary_metric"])
            rec: dict[str, object] = {
                "task_id": config.task_id,
                "model_id": config.model_id,
                "config_id": config.config_id,
                "params_json": _json_params(config.params),
                "fold_id": str(fold["fold_id"]),
                "fit_years": f"{fold['train_start_year']}-{fold['train_end_year']}",
                "evaluation_years": f"{fold['validation_start_year']}-{fold['validation_end_year']}",
                "fit_rows": fit_rows,
                "evaluation_rows": eval_rows,
                "primary_metric_name": primary_name,
                "primary_metric_value": float(metrics[primary_name]),
                "transformed_feature_count": _transformed_feature_count(model),
            }
            rec.update(metrics)
            score_rows.append(rec)
            for row in per_class:
                class_rows.append({
                    "task_id": config.task_id,
                    "model_id": config.model_id,
                    "config_id": config.config_id,
                    "fold_id": str(fold["fold_id"]),
                    **row,
                })

    scores = pd.DataFrame(score_rows)
    classes = pd.DataFrame(class_rows)
    warn = pd.DataFrame(warning_rows)
    if warn.empty:
        warn = pd.DataFrame(columns=[
            "task_id", "model_id", "config_id", "fold_id",
            "warning_category", "warning_message", "is_convergence_warning",
        ])
    return scores, classes, warn


def aggregate_inner_validation_v01(fold_scores: pd.DataFrame) -> pd.DataFrame:
    required = {
        "task_id", "model_id", "config_id", "params_json", "fold_id",
        "primary_metric_name", "primary_metric_value",
    }
    missing = required - set(fold_scores.columns)
    if missing:
        raise ValueError(f"Phase 2A fold-score table missing: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    group_cols = ["task_id", "model_id", "config_id", "params_json", "primary_metric_name"]
    for keys, group in fold_scores.groupby(group_cols, sort=True, dropna=False):
        vals = pd.to_numeric(group["primary_metric_value"], errors="raise")
        rows.append({
            "task_id": keys[0],
            "model_id": keys[1],
            "config_id": keys[2],
            "params_json": keys[3],
            "primary_metric_name": keys[4],
            "folds_completed": int(group["fold_id"].nunique()),
            "primary_metric_mean": float(vals.mean()),
            "primary_metric_sd": float(vals.std(ddof=1)),
            "primary_metric_min": float(vals.min()),
            "primary_metric_max": float(vals.max()),
        })
    return pd.DataFrame(rows).sort_values(
        ["task_id", "model_id", "config_id"], kind="stable"
    ).reset_index(drop=True)


def select_hyperparameters_within_family_v01(aggregate: pd.DataFrame) -> pd.DataFrame:
    """Select one config per frozen model family; never select between families."""
    rows: list[dict[str, object]] = []
    for (task_id, model_id), group in aggregate.groupby(["task_id", "model_id"], sort=True):
        spec = TASK_SPECS[str(task_id)]
        direction = str(spec["primary_metric_direction"])
        work = group.copy()
        if int(work["folds_completed"].min()) != len(INNER_TEMPORAL_FOLDS):
            raise ValueError(f"Phase 2A incomplete inner folds for {task_id}/{model_id}")
        ascending_metric = direction == "minimize"
        work = work.sort_values(
            ["primary_metric_mean", "primary_metric_sd", "config_id"],
            ascending=[ascending_metric, True, True],
            kind="stable",
        )
        winner = work.iloc[0]
        rows.append({
            "task_id": task_id,
            "model_id": model_id,
            "selected_config_id": winner["config_id"],
            "selected_params_json": winner["params_json"],
            "primary_metric_name": winner["primary_metric_name"],
            "inner_validation_primary_metric_mean": float(winner["primary_metric_mean"]),
            "inner_validation_primary_metric_sd": float(winner["primary_metric_sd"]),
            "selection_direction": direction,
            "selection_scope": "within_model_family_only",
            "model_family_selected_as_final": False,
            "validation_2015_2018_used": False,
            "test_2019_2023_used": False,
        })
    return pd.DataFrame(rows).sort_values(["task_id", "model_id"], kind="stable").reset_index(drop=True)


def selected_family_summary_v01(selected: pd.DataFrame) -> pd.DataFrame:
    """Add development-era delta versus the corresponding dummy baseline for context only."""
    baseline_model = {
        "primary_gap_direction_t10": "dummy_prior",
        "secondary_score_gap_regression": "dummy_median",
        "secondary_polarization_binary": "dummy_prior",
    }
    rows: list[dict[str, object]] = []
    for task_id, group in selected.groupby("task_id", sort=True):
        base_id = baseline_model[str(task_id)]
        base = group.loc[group["model_id"].eq(base_id)]
        if len(base) != 1:
            raise ValueError(f"Phase 2A missing unique baseline for {task_id}")
        base_val = float(base.iloc[0]["inner_validation_primary_metric_mean"])
        direction = str(TASK_SPECS[str(task_id)]["primary_metric_direction"])
        for _, row in group.iterrows():
            val = float(row["inner_validation_primary_metric_mean"])
            improvement = (base_val - val) if direction == "minimize" else (val - base_val)
            rows.append({
                **row.to_dict(),
                "dummy_baseline_primary_metric_mean": base_val,
                "improvement_over_dummy_positive_is_better": float(improvement),
                "interpretation_scope": "inner_training_era_only_not_model_family_selection",
            })
    return pd.DataFrame(rows).sort_values(["task_id", "model_id"], kind="stable").reset_index(drop=True)


def phase2a_design_compliance_v01(
    *,
    training_rows: int,
    core_feature_count: int,
    fold_scores: pd.DataFrame,
) -> dict[str, object]:
    eval_years = fold_scores["evaluation_years"].astype(str).tolist() if not fold_scores.empty else []
    max_eval_year = max(int(v.split("-")[-1]) for v in eval_years) if eval_years else None
    return {
        "phase": PHASE2A_V01_VERSION,
        "experimental_design_source": "Phase_1C_v0.1.1_frozen_design",
        "training_rows": int(training_rows),
        "core_predictor_features": int(core_feature_count),
        "training_era": "1970-2014",
        "inner_expanding_temporal_folds": list(INNER_TEMPORAL_FOLDS),
        "maximum_inner_evaluation_year": max_eval_year,
        "validation_2015_2018_model_performance_computed": False,
        "test_2019_2023_model_performance_computed": False,
        "model_family_selected_as_final": False,
        "hyperparameters_selected_within_family": True,
        "core_predictor_set_only": True,
        "secondary_predictor_set_used": False,
        "target_aware_encoding_used": False,
        "random_cross_validation_used": False,
        "class_weighting_used": False,
        "probability_calibration_performed": False,
        "phase0b_scope_rows_reclassified": 0,
    }

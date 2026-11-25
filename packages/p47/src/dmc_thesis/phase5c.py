from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error

from .phase1c import PRIMARY_GAP_CLASSES
from .phase2a import (
    HGB_L2_VALUES,
    HGB_LEARNING_RATES,
    HGB_MAX_ITER,
    HGB_MAX_LEAF_NODES,
    TASK_SPECS,
    ModelConfig,
    _binary_positive_probability,
    _coerce_predictors,
    _evaluate_predictions,
    _multiclass_probability_matrix,
    _pipeline_for_config,
    core_feature_roles_v01,
)
from .phase5a import PHASE5A_EXPECTED_DEVELOPMENT_ROWS, V2_TEMPORAL_FOLDS
from .phase5b import (
    association_between_v01,
    build_development_frame_v01,
    feature_lists_v01,
    feature_type_map_v01,
    predictor_association_table_v01,
    redundancy_clusters_v01,
)

PHASE5C_V01_VERSION = "frozen_temporal_candidate_model_competition_v0.1"
PHASE5C_RANDOM_SEED = 750
PHASE5C_RARE_CATEGORY_MIN_TRAINING_ROWS = 20
PHASE5C_REDUNDANCY_THRESHOLD = 0.90
PHASE5C_BOOTSTRAP_REPLICATES = 1000
PHASE5C_EXPERT_MIN_TRAINING_ROWS = 500
PHASE5C_EXPERT_MIN_ROWS_PER_CLASS = 50
PHASE5C_TIE_PRECISION_DECIMALS = 12

SELECTION_CANDIDATES = (
    "M1_expanded_hgb",
    "M2_interaction_hgb",
    "M3_redundancy_controlled_hgb",
    "M4_release_regime_experts_hgb",
)
CANDIDATE_TIE_ORDER = {
    "M1_expanded_hgb": 0,
    "M3_redundancy_controlled_hgb": 1,
    "M2_interaction_hgb": 2,
    "M4_release_regime_experts_hgb": 3,
}
PREDICTOR_SET_BY_CANDIDATE = {
    "M0_v1_exact_reference": "P0_core37",
    "M1_expanded_hgb": "P1_expanded64",
    "M2_interaction_hgb": "P2_expanded64_interactions",
    "M3_redundancy_controlled_hgb": "P3_redundancy_controlled",
    "M4_release_regime_experts_hgb": "P1_expanded64",
}
HIGH_CARDINALITY_CATEGORICALS = ("distributor", "language_base")


@dataclass(frozen=True)
class PreparedFrames:
    x_fit: pd.DataFrame
    x_eval: pd.DataFrame
    roles: dict[str, list[str]]
    retained_features: tuple[str, ...]
    dropped_features: tuple[str, ...]
    interaction_features: tuple[str, ...]
    rare_level_records: tuple[dict[str, object], ...]


def _json_params(params: dict[str, object]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def validate_phase5c_handoff_v01(
    *,
    phase5a_summary: dict,
    phase5a_compliance: dict,
    phase5b_summary: dict,
    phase5b_compliance: dict,
    predictor_registry: pd.DataFrame,
) -> None:
    if not bool(phase5a_summary.get("design_frozen")):
        raise ValueError("Phase 5C requires the frozen Phase 5A design")
    if int(phase5a_summary.get("selection_data_end_year", -1)) != 2018:
        raise ValueError("Phase 5C selection must stop at 2018")
    if bool(phase5a_summary.get("historical_benchmark_eligible_for_v2_selection")):
        raise ValueError("Phase 5C cannot use the exposed 2019-2023 benchmark for selection")
    if bool(phase5a_compliance.get("v2_candidate_selection_may_access_2019_2023")):
        raise ValueError("Phase 5C handoff permits forbidden 2019-2023 selection access")
    if int(phase5b_summary.get("development_year_end", -1)) != 2018:
        raise ValueError("Phase 5C requires Phase 5B to remain development-only through 2018")
    if int(phase5b_summary.get("historical_benchmark_2019_2023_rows_materialized", -1)) != 0:
        raise ValueError("Phase 5B materialized exposed benchmark rows")
    if bool(phase5b_summary.get("model_v2_candidate_selection_performed")):
        raise ValueError("Phase 5B improperly performed Model V2 selection")
    if int(phase5b_summary.get("model_v2_selection_eligible_candidate_fits", -1)) != 0:
        raise ValueError("Phase 5B improperly fit selection-eligible V2 candidates")
    if bool(phase5b_compliance.get("reception_atlas_executed")):
        raise ValueError("Reception Atlas must remain post-freeze")
    core, secondary, expanded = feature_lists_v01(predictor_registry)
    if (len(core), len(secondary), len(expanded)) != (37, 27, 64):
        raise ValueError("Phase 5C requires exactly 37 core + 27 secondary predictors")


def phase5c_candidate_grid_v01() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for task_id in TASK_SPECS:
        for candidate_id in SELECTION_CANDIDATES:
            for lr in HGB_LEARNING_RATES:
                for leaves in HGB_MAX_LEAF_NODES:
                    for l2 in HGB_L2_VALUES:
                        config_id = f"{candidate_id}__hgb_lr_{lr:g}_leaves_{leaves}_l2_{l2:g}"
                        params = {
                            "learning_rate": float(lr),
                            "max_leaf_nodes": int(leaves),
                            "l2_regularization": float(l2),
                            "max_iter": int(HGB_MAX_ITER),
                        }
                        rows.append({
                            "task_id": task_id,
                            "candidate_id": candidate_id,
                            "predictor_set_id": PREDICTOR_SET_BY_CANDIDATE[candidate_id],
                            "config_id": config_id,
                            "params_json": _json_params(params),
                            "selection_eligible": True,
                            "predeclared_grid": True,
                        })
    return pd.DataFrame(rows).sort_values(
        ["task_id", "candidate_id", "config_id"], kind="stable"
    ).reset_index(drop=True)


def iter_candidate_configs_v01(task_id: str, candidate_id: str) -> list[ModelConfig]:
    if candidate_id not in SELECTION_CANDIDATES:
        raise KeyError(candidate_id)
    rows = phase5c_candidate_grid_v01()
    rows = rows.loc[rows["task_id"].eq(task_id) & rows["candidate_id"].eq(candidate_id)]
    return [
        ModelConfig(task_id, "hist_gradient_boosting", str(r.config_id), json.loads(str(r.params_json)))
        for r in rows.itertuples(index=False)
    ]


def frozen_m0_configs_v01(final_specs: dict) -> dict[str, ModelConfig]:
    selected = final_specs.get("selected_specifications", {})
    out: dict[str, ModelConfig] = {}
    for task_id in TASK_SPECS:
        spec = selected.get(task_id)
        if not isinstance(spec, dict) or spec.get("model_id") != "hist_gradient_boosting":
            raise ValueError(f"Phase 5C expected frozen HGB V1 specification for {task_id}")
        out[task_id] = ModelConfig(
            task_id,
            "hist_gradient_boosting",
            str(spec["config_id"]),
            dict(spec["params"]),
        )
    return out


def _slug(value: object) -> str:
    text = str(value).strip().casefold()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text or "missing"


def _clean_category(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("<missing>").replace("", "<missing>").astype(str)


def _fold_local_rare_map(
    fit: pd.Series,
    evaluate: pd.Series,
    *,
    min_count: int = PHASE5C_RARE_CATEGORY_MIN_TRAINING_ROWS,
) -> tuple[pd.Series, pd.Series, dict[str, object]]:
    tr = _clean_category(fit)
    ev = _clean_category(evaluate)
    counts = tr.value_counts(dropna=False)
    kept = set(counts.loc[counts.ge(min_count)].index.astype(str))
    token = "<rare_or_unseen>"
    tr_mapped = tr.where(tr.isin(kept), token)
    ev_mapped = ev.where(ev.isin(kept), token)
    return tr_mapped, ev_mapped, {
        "training_rows": int(len(tr)),
        "raw_training_levels": int(tr.nunique(dropna=False)),
        "retained_training_levels": int(len(kept)),
        "grouped_training_levels": int(max(tr.nunique(dropna=False) - len(kept), 0)),
        "evaluation_unseen_or_rare_rows": int((~ev.isin(kept)).sum()),
        "min_training_count": int(min_count),
    }


def _map_base_features_v01(
    fit: pd.DataFrame,
    evaluate: pd.DataFrame,
    features: Sequence[str],
    types: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    tr = fit.loc[:, list(features)].copy()
    ev = evaluate.loc[:, list(features)].copy()
    records: list[dict[str, object]] = []
    for feature in features:
        typ = types[feature]
        if typ == "categorical":
            if feature in HIGH_CARDINALITY_CATEGORICALS:
                tr[feature], ev[feature], record = _fold_local_rare_map(tr[feature], ev[feature])
                record = {"feature": feature, **record}
                records.append(record)
            else:
                tr[feature] = _clean_category(tr[feature])
                ev[feature] = _clean_category(ev[feature])
        elif typ == "binary":
            tr[feature] = pd.to_numeric(tr[feature], errors="coerce").fillna(0.0).astype(float)
            ev[feature] = pd.to_numeric(ev[feature], errors="coerce").fillna(0.0).astype(float)
        else:
            tr[feature] = pd.to_numeric(tr[feature], errors="coerce").astype(float)
            ev[feature] = pd.to_numeric(ev[feature], errors="coerce").astype(float)
    return tr, ev, records


def _interaction_columns_v01(
    fit: pd.DataFrame,
    evaluate: pd.DataFrame,
    core_features: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    tr_cols: dict[str, pd.Series] = {}
    ev_cols: dict[str, pd.Series] = {}
    names: list[str] = []
    genres = sorted([g for g in core_features if g.startswith("genre_") and g != "genre_count"])

    # I01/I02: categorical x genre indicators. Vocabularies are training-fold-only.
    for cat, prefix in [("mpa_rating_group", "mpa_x_genre"), ("tmdb_release_pattern", "release_pattern_x_genre")]:
        fit_cat = _clean_category(fit[cat]); ev_cat = _clean_category(evaluate[cat])
        for level in sorted(fit_cat.unique().tolist()):
            left_tr = fit_cat.eq(level).astype(float); left_ev = ev_cat.eq(level).astype(float)
            for genre in genres:
                name = f"int__{prefix}__{_slug(level)}__x__{genre}"
                tr_cols[name] = left_tr * pd.to_numeric(fit[genre], errors="coerce").fillna(0.0)
                ev_cols[name] = left_ev * pd.to_numeric(evaluate[genre], errors="coerce").fillna(0.0)
                names.append(name)

    # I03/I04: observed training-fold categorical pairs only.
    for left_name, right_name, prefix in [
        ("tmdb_release_pattern", "language_base", "release_pattern_x_language"),
        ("mpa_rating_group", "tmdb_release_pattern", "mpa_x_release_pattern"),
    ]:
        left_tr = _clean_category(fit[left_name]); left_ev = _clean_category(evaluate[left_name])
        right_tr = _clean_category(fit[right_name]); right_ev = _clean_category(evaluate[right_name])
        observed = sorted(set(zip(left_tr.tolist(), right_tr.tolist())))
        for left_level, right_level in observed:
            name = f"int__{prefix}__{_slug(left_level)}__x__{_slug(right_level)}"
            tr_cols[name] = (left_tr.eq(left_level) & right_tr.eq(right_level)).astype(float)
            ev_cols[name] = (left_ev.eq(left_level) & right_ev.eq(right_level)).astype(float)
            names.append(name)

    # I05: runtime x genre. Median centering is fit-fold-only.
    runtime_tr = pd.to_numeric(fit["runtime_minutes"], errors="coerce")
    runtime_ev = pd.to_numeric(evaluate["runtime_minutes"], errors="coerce")
    runtime_center = float(runtime_tr.median()) if runtime_tr.notna().any() else 0.0
    for genre in genres:
        name = f"int__runtime_x_genre__{genre}"
        tr_cols[name] = (runtime_tr - runtime_center) * pd.to_numeric(fit[genre], errors="coerce").fillna(0.0)
        ev_cols[name] = (runtime_ev - runtime_center) * pd.to_numeric(evaluate[genre], errors="coerce").fillna(0.0)
        names.append(name)

    # I06: release year x release pattern. Training-fold levels only.
    year_tr = pd.to_numeric(fit["release_year_us"], errors="coerce")
    year_ev = pd.to_numeric(evaluate["release_year_us"], errors="coerce")
    year_center = float(year_tr.mean())
    rp_tr = _clean_category(fit["tmdb_release_pattern"]); rp_ev = _clean_category(evaluate["tmdb_release_pattern"])
    for level in sorted(rp_tr.unique().tolist()):
        name = f"int__release_year_x_release_pattern__{_slug(level)}"
        tr_cols[name] = (year_tr - year_center) * rp_tr.eq(level).astype(float)
        ev_cols[name] = (year_ev - year_center) * rp_ev.eq(level).astype(float)
        names.append(name)

    # I07: documentary x language, training-fold language levels only.
    lang_tr = _clean_category(fit["language_base"]); lang_ev = _clean_category(evaluate["language_base"])
    doc_tr = pd.to_numeric(fit["genre_documentary"], errors="coerce").fillna(0.0)
    doc_ev = pd.to_numeric(evaluate["genre_documentary"], errors="coerce").fillna(0.0)
    for level in sorted(lang_tr.unique().tolist()):
        name = f"int__documentary_x_language__{_slug(level)}"
        tr_cols[name] = doc_tr * lang_tr.eq(level).astype(float)
        ev_cols[name] = doc_ev * lang_ev.eq(level).astype(float)
        names.append(name)

    return pd.DataFrame(tr_cols, index=fit.index), pd.DataFrame(ev_cols, index=evaluate.index), names

def _roles_for_features(features: Sequence[str], types: dict[str, str]) -> dict[str, list[str]]:
    roles = {"numeric": [], "binary": [], "categorical": []}
    for feature in features:
        typ = types.get(feature, "numeric")
        if typ not in roles:
            typ = "numeric"
        roles[typ].append(feature)
    return {key: sorted(value) for key, value in roles.items()}


def _p3_prune_v01(
    fit: pd.DataFrame,
    registry: pd.DataFrame,
    base_features: Sequence[str],
    base_types: dict[str, str],
    interaction_features: Sequence[str],
    *,
    precomputed_base_retained: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    # Phase 5B already computed this exact target-blind base-feature rule in each
    # temporal training fold. The canonical Phase 5C builder reuses that frozen
    # fold-local result. A direct recomputation path remains for tests/reuse.
    if precomputed_base_retained is None:
        assoc = predictor_association_table_v01(fit[list(base_features)], registry)
        _, selection = redundancy_clusters_v01(
            fit[list(base_features)], registry, assoc, threshold=PHASE5C_REDUNDANCY_THRESHOLD
        )
        retained_base = selection.loc[selection["selected"].astype(bool), "feature"].astype(str).tolist()
    else:
        retained_base = [str(x) for x in precomputed_base_retained]
        unknown = set(retained_base) - set(base_features)
        if unknown:
            raise ValueError(f"P3 precomputed base selection contains unknown features: {sorted(unknown)}")
    dropped = [f for f in base_features if f not in set(retained_base)]

    # All engineered interaction terms are numeric. Use one vectorized Spearman
    # matrix for numeric/binary retained base terms plus interactions, and apply
    # correlation-ratio checks only against the small retained categorical set.
    numeric_base = [f for f in retained_base if base_types.get(f) != "categorical"]
    categorical_base = [f for f in retained_base if base_types.get(f) == "categorical"]
    numeric_cols = numeric_base + list(interaction_features)
    numeric = fit[numeric_cols].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.fillna(numeric.median(numeric_only=True)).fillna(0.0)
    corr = numeric.corr(method="spearman").abs()

    ordered_interactions = sorted(
        interaction_features, key=lambda c: (float(fit[c].isna().mean()), c)
    )
    retained_interactions: list[str] = []
    for feature in ordered_interactions:
        redundant = False
        already_numeric = numeric_base + retained_interactions
        if already_numeric:
            vals = corr.loc[feature, already_numeric].dropna()
            if len(vals) and float(vals.max()) >= PHASE5C_REDUNDANCY_THRESHOLD:
                redundant = True
        if not redundant:
            for kept in categorical_base:
                _, absolute_value, _, _ = association_between_v01(
                    fit[feature], fit[kept], "numeric", "categorical"
                )
                if float(absolute_value) >= PHASE5C_REDUNDANCY_THRESHOLD:
                    redundant = True
                    break
        if redundant:
            dropped.append(feature)
        else:
            retained_interactions.append(feature)
    return retained_base + retained_interactions, dropped

def prepare_candidate_frames_v01(
    fit: pd.DataFrame,
    evaluate: pd.DataFrame,
    registry: pd.DataFrame,
    candidate_id: str,
    *,
    p3_base_retained: Sequence[str] | None = None,
) -> PreparedFrames:
    core, secondary, expanded = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    if candidate_id == "M0_v1_exact_reference":
        cols = core
        roles = core_feature_roles_v01(["film_id", "imdb_id", *cols])
        return PreparedFrames(
            _coerce_predictors(fit, roles),
            _coerce_predictors(evaluate, roles),
            roles,
            tuple(cols),
            tuple(),
            tuple(),
            tuple(),
        )
    if candidate_id not in SELECTION_CANDIDATES:
        raise KeyError(candidate_id)

    tr, ev, rare_records = _map_base_features_v01(fit, evaluate, expanded, types)
    interaction_names: list[str] = []
    if candidate_id in {"M2_interaction_hgb", "M3_redundancy_controlled_hgb"}:
        int_tr, int_ev, interaction_names = _interaction_columns_v01(tr, ev, core)
        tr = pd.concat([tr, int_tr], axis=1)
        ev = pd.concat([ev, int_ev], axis=1)

    retained = list(tr.columns)
    dropped: list[str] = []
    if candidate_id == "M3_redundancy_controlled_hgb":
        retained, dropped = _p3_prune_v01(
            tr, registry, expanded, types, interaction_names,
            precomputed_base_retained=p3_base_retained,
        )
        tr = tr[retained].copy(); ev = ev[retained].copy()

    all_types = dict(types)
    all_types.update({c: "numeric" for c in interaction_names})
    roles = _roles_for_features(retained, all_types)
    x_fit = _coerce_predictors(tr, roles)
    x_eval = _coerce_predictors(ev, roles)
    return PreparedFrames(
        x_fit=x_fit,
        x_eval=x_eval,
        roles=roles,
        retained_features=tuple(retained),
        dropped_features=tuple(dropped),
        interaction_features=tuple(interaction_names),
        rare_level_records=tuple(rare_records),
    )


def _task_targets(frame: pd.DataFrame, task_id: str) -> pd.Series:
    spec = TASK_SPECS[task_id]
    target = str(spec["target"])
    y = frame[target]
    if spec["problem_type"] == "multiclass_classification":
        return y.astype(str)
    if spec["problem_type"] == "binary_classification":
        return y.astype(bool)
    return pd.to_numeric(y, errors="raise")


def _predict_and_score(model, task_id: str, x_eval: pd.DataFrame, y_eval: pd.Series):
    problem = str(TASK_SPECS[task_id]["problem_type"])
    pred = model.predict(x_eval)
    probability = None
    if problem == "multiclass_classification":
        probability = _multiclass_probability_matrix(model, x_eval)
    elif problem == "binary_classification":
        probability = _binary_positive_probability(model, x_eval)
    metrics, _ = _evaluate_predictions(task_id, y_eval, pred, probability)
    return pred, probability, metrics


def _prediction_records(
    eval_frame: pd.DataFrame,
    eval_index: pd.Index,
    *,
    task_id: str,
    candidate_id: str,
    config_id: str,
    fold_id: str,
    y_eval: pd.Series,
    pred: Sequence,
    probability: np.ndarray | None,
) -> list[dict[str, object]]:
    problem = str(TASK_SPECS[task_id]["problem_type"])
    rows: list[dict[str, object]] = []
    for pos, idx in enumerate(eval_index):
        actual = y_eval.loc[idx]
        predicted = pred[pos]
        row: dict[str, object] = {
            "film_id": str(eval_frame.loc[idx, "film_id"]),
            "imdb_id": str(eval_frame.loc[idx, "imdb_id"]),
            "release_year_us": int(eval_frame.loc[idx, "release_year_us"]),
            "fold_id": fold_id,
            "task_id": task_id,
            "candidate_id": candidate_id,
            "config_id": config_id,
            "actual": float(actual) if problem == "regression" else str(actual),
            "predicted": float(predicted) if problem == "regression" else str(predicted),
        }
        if problem == "regression":
            row["signed_error"] = float(predicted - actual)
            row["absolute_error"] = float(abs(predicted - actual))
        else:
            row["correct"] = bool(predicted == actual)
        if problem == "binary_classification" and probability is not None:
            row["positive_probability"] = float(probability[pos])
        elif problem == "multiclass_classification" and probability is not None:
            for j, label in enumerate(sorted(PRIMARY_GAP_CLASSES)):
                row[f"prob_{label}"] = float(probability[pos, j])
        rows.append(row)
    return rows


def _eligible_release_experts(
    fit: pd.DataFrame,
    task_id: str,
) -> dict[str, bool]:
    release = _clean_category(fit["tmdb_release_pattern"])
    y = _task_targets(fit, task_id)
    out: dict[str, bool] = {}
    for regime in sorted(release.unique().tolist()):
        mask = release.eq(regime)
        eligible = int(mask.sum()) >= PHASE5C_EXPERT_MIN_TRAINING_ROWS
        problem = str(TASK_SPECS[task_id]["problem_type"])
        if eligible and problem != "regression":
            counts = y.loc[mask].value_counts(dropna=False)
            required_levels = list(PRIMARY_GAP_CLASSES) if problem == "multiclass_classification" else [False, True]
            eligible = all(int(counts.get(level, 0)) >= PHASE5C_EXPERT_MIN_ROWS_PER_CLASS for level in required_levels)
        out[regime] = bool(eligible)
    return out


def run_phase5c_competition_v01(
    development: pd.DataFrame,
    registry: pd.DataFrame,
    final_specs: dict,
    *,
    candidate_ids: Sequence[str] = SELECTION_CANDIDATES,
    grid_overrides: dict[str, Sequence[ModelConfig]] | None = None,
    folds: Sequence = V2_TEMPORAL_FOLDS,
    p3_base_selection_by_fold: dict[str, Sequence[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    years = pd.to_numeric(development["release_year_us"], errors="raise")
    if years.max() > 2018 or years.min() < 1970:
        raise ValueError("Phase 5C competition accepts development rows 1970-2018 only")
    if len(development) == PHASE5A_EXPECTED_DEVELOPMENT_ROWS and years.max() != 2018:
        raise ValueError("Phase 5C canonical development population must end in 2018")
    candidate_ids = tuple(candidate_ids)
    if any(c not in SELECTION_CANDIDATES for c in candidate_ids):
        raise ValueError("Unknown or selection-ineligible Phase 5C candidate")

    m0_configs = frozen_m0_configs_v01(final_specs)
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []
    support_rows: list[dict[str, object]] = []
    counts = {"m0_reference_fits": 0, "selection_eligible_pooled_fits": 0, "m4_expert_fits": 0}

    for fold in folds:
        fit_mask = years.between(fold.fit_start_year, fold.fit_end_year, inclusive="both")
        eval_mask = years.between(fold.evaluation_start_year, fold.evaluation_end_year, inclusive="both")
        if (fit_mask & eval_mask).any() or not fit_mask.any() or not eval_mask.any():
            raise ValueError(f"Invalid Phase 5C fold: {fold.fold_id}")
        fit_raw = development.loc[fit_mask].copy()
        eval_raw = development.loc[eval_mask].copy()
        if int(pd.to_numeric(eval_raw["release_year_us"]).max()) > 2018:
            raise AssertionError("Phase 5C evaluation escaped 2018")

        # Exact M0/V1 reference.
        prepared_m0 = prepare_candidate_frames_v01(fit_raw, eval_raw, registry, "M0_v1_exact_reference")
        for task_id, config in m0_configs.items():
            y_fit = _task_targets(fit_raw, task_id); y_eval = _task_targets(eval_raw, task_id)
            model = _pipeline_for_config(config, prepared_m0.roles)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(prepared_m0.x_fit, y_fit)
            counts["m0_reference_fits"] += 1
            for w in caught:
                warning_rows.append({"candidate_id": "M0_v1_exact_reference", "task_id": task_id, "config_id": config.config_id, "fold_id": fold.fold_id, "warning_category": w.category.__name__, "warning_message": str(w.message)})
            pred, probability, metrics = _predict_and_score(model, task_id, prepared_m0.x_eval, y_eval)
            primary = str(TASK_SPECS[task_id]["primary_metric"])
            metric_rows.append({
                "task_id": task_id, "candidate_id": "M0_v1_exact_reference", "predictor_set_id": "P0_core37",
                "config_id": config.config_id, "params_json": _json_params(config.params), "fold_id": fold.fold_id,
                "fit_years": f"{fold.fit_start_year}-{fold.fit_end_year}", "evaluation_years": f"{fold.evaluation_start_year}-{fold.evaluation_end_year}",
                "fit_rows": int(fit_mask.sum()), "evaluation_rows": int(eval_mask.sum()), "primary_metric_name": primary,
                "primary_metric_value": float(metrics[primary]), **{k: float(v) for k, v in metrics.items()},
                "selection_eligible": False, "pooled_fit": True, "expert_fits_used": 0,
                "retained_feature_count": len(prepared_m0.retained_features), "interaction_feature_count": 0,
            })
            prediction_rows.extend(_prediction_records(eval_raw, eval_raw.index, task_id=task_id, candidate_id="M0_v1_exact_reference", config_id=config.config_id, fold_id=fold.fold_id, y_eval=y_eval, pred=pred, probability=probability))

        prepared_cache: dict[str, PreparedFrames] = {}
        for candidate_id in candidate_ids:
            if candidate_id != "M4_release_regime_experts_hgb":
                prepared_cache[candidate_id] = prepare_candidate_frames_v01(
                    fit_raw, eval_raw, registry, candidate_id,
                    p3_base_retained=(p3_base_selection_by_fold or {}).get(fold.fold_id) if candidate_id == "M3_redundancy_controlled_hgb" else None,
                )
            for task_id in TASK_SPECS:
                configs = list((grid_overrides or {}).get(candidate_id, iter_candidate_configs_v01(task_id, candidate_id)))
                # Allow test overrides shared across tasks; normalize task_id while retaining params/config label.
                configs = [ModelConfig(task_id, "hist_gradient_boosting", c.config_id, dict(c.params)) for c in configs]
                y_fit = _task_targets(fit_raw, task_id); y_eval = _task_targets(eval_raw, task_id)
                for config in configs:
                    expert_fit_count = 0
                    if candidate_id != "M4_release_regime_experts_hgb":
                        prepared = prepared_cache[candidate_id]
                        model = _pipeline_for_config(config, prepared.roles)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            model.fit(prepared.x_fit, y_fit)
                        counts["selection_eligible_pooled_fits"] += 1
                        for w in caught:
                            warning_rows.append({"candidate_id": candidate_id, "task_id": task_id, "config_id": config.config_id, "fold_id": fold.fold_id, "warning_category": w.category.__name__, "warning_message": str(w.message)})
                        pred, probability, metrics = _predict_and_score(model, task_id, prepared.x_eval, y_eval)
                        retained_count = len(prepared.retained_features)
                        interaction_count = len(prepared.interaction_features)
                    else:
                        pooled = prepare_candidate_frames_v01(fit_raw, eval_raw, registry, candidate_id)
                        pooled_model = _pipeline_for_config(config, pooled.roles)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            pooled_model.fit(pooled.x_fit, y_fit)
                        counts["selection_eligible_pooled_fits"] += 1
                        for w in caught:
                            warning_rows.append({"candidate_id": candidate_id, "task_id": task_id, "config_id": config.config_id, "fold_id": fold.fold_id, "warning_category": w.category.__name__, "warning_message": str(w.message)})
                        pred, probability, _ = _predict_and_score(pooled_model, task_id, pooled.x_eval, y_eval)
                        pred = np.asarray(pred).copy()
                        if probability is not None:
                            probability = np.asarray(probability).copy()
                        eligibility = _eligible_release_experts(fit_raw, task_id)
                        fit_regime = _clean_category(fit_raw["tmdb_release_pattern"])
                        eval_regime = _clean_category(eval_raw["tmdb_release_pattern"])
                        for regime, eligible in eligibility.items():
                            train_rows = int(fit_regime.eq(regime).sum())
                            eval_rows = int(eval_regime.eq(regime).sum())
                            support_rows.append({
                                "task_id": task_id, "candidate_id": candidate_id, "config_id": config.config_id, "fold_id": fold.fold_id,
                                "release_regime": regime, "training_rows": train_rows, "evaluation_rows": eval_rows,
                                "expert_eligible": bool(eligible), "expert_fit_performed": bool(eligible and eval_rows > 0),
                            })
                            if not eligible or eval_rows == 0:
                                continue
                            tr_sub = fit_raw.loc[fit_regime.eq(regime)].copy()
                            ev_sub = eval_raw.loc[eval_regime.eq(regime)].copy()
                            expert_prepared = prepare_candidate_frames_v01(tr_sub, ev_sub, registry, candidate_id)
                            expert_model = _pipeline_for_config(config, expert_prepared.roles)
                            y_tr_sub = _task_targets(tr_sub, task_id); y_ev_sub = _task_targets(ev_sub, task_id)
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always")
                                expert_model.fit(expert_prepared.x_fit, y_tr_sub)
                            counts["m4_expert_fits"] += 1; expert_fit_count += 1
                            for w in caught:
                                warning_rows.append({"candidate_id": candidate_id, "task_id": task_id, "config_id": config.config_id, "fold_id": fold.fold_id, "warning_category": w.category.__name__, "warning_message": str(w.message)})
                            ex_pred, ex_prob, _ = _predict_and_score(expert_model, task_id, expert_prepared.x_eval, y_ev_sub)
                            positions = np.flatnonzero(eval_regime.eq(regime).to_numpy())
                            pred[positions] = ex_pred
                            if probability is not None and ex_prob is not None:
                                probability[positions] = ex_prob
                        metrics, _ = _evaluate_predictions(task_id, y_eval, pred, probability)
                        retained_count = len(pooled.retained_features)
                        interaction_count = 0

                    primary = str(TASK_SPECS[task_id]["primary_metric"])
                    metric_rows.append({
                        "task_id": task_id, "candidate_id": candidate_id, "predictor_set_id": PREDICTOR_SET_BY_CANDIDATE[candidate_id],
                        "config_id": config.config_id, "params_json": _json_params(config.params), "fold_id": fold.fold_id,
                        "fit_years": f"{fold.fit_start_year}-{fold.fit_end_year}", "evaluation_years": f"{fold.evaluation_start_year}-{fold.evaluation_end_year}",
                        "fit_rows": int(fit_mask.sum()), "evaluation_rows": int(eval_mask.sum()), "primary_metric_name": primary,
                        "primary_metric_value": float(metrics[primary]), **{k: float(v) for k, v in metrics.items()},
                        "selection_eligible": True, "pooled_fit": True, "expert_fits_used": int(expert_fit_count),
                        "retained_feature_count": int(retained_count), "interaction_feature_count": int(interaction_count),
                    })
                    prediction_rows.extend(_prediction_records(eval_raw, eval_raw.index, task_id=task_id, candidate_id=candidate_id, config_id=config.config_id, fold_id=fold.fold_id, y_eval=y_eval, pred=pred, probability=probability))

    metrics = pd.DataFrame(metric_rows).sort_values(["task_id", "candidate_id", "config_id", "fold_id"], kind="stable").reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows).sort_values(["task_id", "candidate_id", "config_id", "fold_id", "film_id"], kind="stable").reset_index(drop=True)
    warnings_df = pd.DataFrame(warning_rows, columns=["candidate_id", "task_id", "config_id", "fold_id", "warning_category", "warning_message"])
    support_df = pd.DataFrame(support_rows, columns=["task_id", "candidate_id", "config_id", "fold_id", "release_regime", "training_rows", "evaluation_rows", "expert_eligible", "expert_fit_performed"])
    return metrics, predictions, warnings_df, support_df, counts


def aggregate_candidate_metrics_v01(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    required = {"task_id", "candidate_id", "config_id", "primary_metric_name", "primary_metric_value", "fold_id", "params_json", "predictor_set_id", "selection_eligible"}
    missing = required - set(fold_metrics.columns)
    if missing:
        raise ValueError(f"Phase 5C fold metrics missing: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for keys, group in fold_metrics.groupby(["task_id", "candidate_id", "config_id"], sort=True):
        task_id, candidate_id, config_id = keys
        vals = pd.to_numeric(group["primary_metric_value"], errors="raise")
        rows.append({
            "task_id": task_id,
            "candidate_id": candidate_id,
            "predictor_set_id": str(group["predictor_set_id"].iloc[0]),
            "config_id": config_id,
            "params_json": str(group["params_json"].iloc[0]),
            "primary_metric_name": str(group["primary_metric_name"].iloc[0]),
            "temporal_folds": int(group["fold_id"].nunique()),
            "mean_primary_metric": float(vals.mean()),
            "sd_primary_metric": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min_primary_metric": float(vals.min()),
            "max_primary_metric": float(vals.max()),
            "selection_eligible": bool(group["selection_eligible"].astype(bool).iloc[0]),
        })
    return pd.DataFrame(rows).sort_values(["task_id", "candidate_id", "config_id"], kind="stable").reset_index(drop=True)


def select_phase5c_winners_v01(aggregate: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    config_winners: list[pd.Series] = []
    task_winners: list[pd.Series] = []
    for task_id in TASK_SPECS:
        task = aggregate.loc[aggregate["task_id"].eq(task_id)].copy()
        if task.empty:
            raise ValueError(f"No Phase 5C aggregate rows for {task_id}")
        direction = str(TASK_SPECS[task_id]["primary_metric_direction"])
        for candidate_id in SELECTION_CANDIDATES:
            cand = task.loc[task["candidate_id"].eq(candidate_id) & task["selection_eligible"].astype(bool)].copy()
            if cand.empty:
                raise ValueError(f"Missing Phase 5C selection rows for {task_id}/{candidate_id}")
            cand["rounded_metric"] = cand["mean_primary_metric"].round(PHASE5C_TIE_PRECISION_DECIMALS)
            ascending_metric = direction == "minimize"
            cand = cand.sort_values(["rounded_metric", "sd_primary_metric", "config_id"], ascending=[ascending_metric, True, True], kind="stable")
            config_winners.append(cand.iloc[0])
        candidate_table = pd.DataFrame(config_winners)
        candidate_table = candidate_table.loc[candidate_table["task_id"].eq(task_id)].copy()
        candidate_table["rounded_metric"] = candidate_table["mean_primary_metric"].round(PHASE5C_TIE_PRECISION_DECIMALS)
        candidate_table["candidate_tie_rank"] = candidate_table["candidate_id"].map(CANDIDATE_TIE_ORDER).astype(int)
        candidate_table = candidate_table.sort_values(
            ["rounded_metric", "sd_primary_metric", "candidate_tie_rank", "config_id"],
            ascending=[direction == "minimize", True, True, True],
            kind="stable",
        )
        task_winners.append(candidate_table.iloc[0])
    config_df = pd.DataFrame(config_winners).drop(columns=[c for c in ["rounded_metric", "candidate_tie_rank"] if c in pd.DataFrame(config_winners).columns], errors="ignore")
    task_df = pd.DataFrame(task_winners).drop(columns=["rounded_metric", "candidate_tie_rank"], errors="ignore")
    config_df["selected_within_candidate"] = True
    task_df["selected_as_model_v2"] = True
    return (
        config_df.sort_values(["task_id", "candidate_id"], kind="stable").reset_index(drop=True),
        task_df.sort_values("task_id", kind="stable").reset_index(drop=True),
    )


def selected_prediction_subset_v01(
    predictions: pd.DataFrame,
    task_winners: pd.DataFrame,
) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    for row in task_winners.itertuples(index=False):
        selected = predictions.loc[
            predictions["task_id"].eq(row.task_id)
            & predictions["candidate_id"].eq(row.candidate_id)
            & predictions["config_id"].eq(row.config_id)
        ].copy()
        if selected.empty:
            raise ValueError(f"Missing selected predictions for {row.task_id}")
        pieces.append(selected)
        pieces.append(predictions.loc[
            predictions["task_id"].eq(row.task_id)
            & predictions["candidate_id"].eq("M0_v1_exact_reference")
        ].copy())
    out = pd.concat(pieces, ignore_index=True)
    return out.drop_duplicates(["task_id", "candidate_id", "config_id", "fold_id", "film_id"]).sort_values(
        ["task_id", "candidate_id", "fold_id", "film_id"], kind="stable"
    ).reset_index(drop=True)


def _primary_metric_from_predictions(task_id: str, frame: pd.DataFrame) -> float:
    if task_id == "secondary_score_gap_regression":
        return float(mean_absolute_error(pd.to_numeric(frame["actual"]), pd.to_numeric(frame["predicted"])))
    if task_id == "primary_gap_direction_t10":
        return float(f1_score(frame["actual"].astype(str), frame["predicted"].astype(str), labels=list(PRIMARY_GAP_CLASSES), average="macro", zero_division=0))
    actual = frame["actual"].astype(str).str.casefold().map({"true": True, "false": False}).astype(bool)
    predicted = frame["predicted"].astype(str).str.casefold().map({"true": True, "false": False}).astype(bool)
    return float(balanced_accuracy_score(actual, predicted))


def paired_development_comparison_v01(
    selected_predictions: pd.DataFrame,
    task_winners: pd.DataFrame,
    *,
    bootstrap_replicates: int = PHASE5C_BOOTSTRAP_REPLICATES,
    seed: int = PHASE5C_RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    comparison_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for winner in task_winners.itertuples(index=False):
        task_id = str(winner.task_id)
        m0 = selected_predictions.loc[selected_predictions["task_id"].eq(task_id) & selected_predictions["candidate_id"].eq("M0_v1_exact_reference")].copy()
        v2 = selected_predictions.loc[selected_predictions["task_id"].eq(task_id) & selected_predictions["candidate_id"].eq(winner.candidate_id) & selected_predictions["config_id"].eq(winner.config_id)].copy()
        key = ["film_id", "fold_id"]
        merged = m0.merge(v2, on=key, suffixes=("_m0", "_v2"), validate="one_to_one")
        if len(merged) != len(m0) or len(merged) != len(v2):
            raise ValueError(f"Paired Phase 5C prediction mismatch for {task_id}")
        # Reconstruct compact metric frames.
        def metric_for(suffix: str, rows: pd.DataFrame) -> float:
            f = pd.DataFrame({"actual": rows[f"actual_{suffix}"], "predicted": rows[f"predicted_{suffix}"]})
            return _primary_metric_from_predictions(task_id, f)
        m0_metric = metric_for("m0", merged)
        v2_metric = metric_for("v2", merged)
        raw_delta = v2_metric - m0_metric
        improvement = (m0_metric - v2_metric) if task_id == "secondary_score_gap_regression" else raw_delta
        boot: list[float] = []
        n = len(merged)
        for _ in range(int(bootstrap_replicates)):
            idx = rng.integers(0, n, size=n)
            sample = merged.iloc[idx]
            b0 = metric_for("m0", sample); b2 = metric_for("v2", sample)
            boot.append((b0 - b2) if task_id == "secondary_score_gap_regression" else (b2 - b0))
        low, high = np.quantile(np.asarray(boot, dtype=float), [0.025, 0.975]) if boot else (np.nan, np.nan)
        comparison_rows.append({
            "task_id": task_id,
            "primary_metric_name": str(TASK_SPECS[task_id]["primary_metric"]),
            "selected_candidate_id": str(winner.candidate_id),
            "selected_config_id": str(winner.config_id),
            "paired_rows": int(n),
            "m0_primary_metric": float(m0_metric),
            "v2_primary_metric": float(v2_metric),
            "raw_v2_minus_m0_metric": float(raw_delta),
            "improvement_positive_delta": float(improvement),
            "bootstrap_replicates": int(bootstrap_replicates),
            "improvement_ci95_low": float(low),
            "improvement_ci95_high": float(high),
        })
        for fold_id, group in merged.groupby("fold_id", sort=True):
            b0 = metric_for("m0", group); b2 = metric_for("v2", group)
            imp = (b0 - b2) if task_id == "secondary_score_gap_regression" else (b2 - b0)
            fold_rows.append({
                "task_id": task_id, "fold_id": fold_id, "m0_primary_metric": float(b0), "v2_primary_metric": float(b2),
                "improvement_positive_delta": float(imp), "evaluation_rows": int(len(group)),
            })
    return pd.DataFrame(comparison_rows), pd.DataFrame(fold_rows)


def frozen_v2_specifications_v01(task_winners: pd.DataFrame, comparisons: pd.DataFrame) -> dict:
    comp = comparisons.set_index("task_id")
    specs: dict[str, dict[str, object]] = {}
    for row in task_winners.itertuples(index=False):
        specs[str(row.task_id)] = {
            "candidate_id": str(row.candidate_id),
            "predictor_set_id": str(row.predictor_set_id),
            "model_id": "hist_gradient_boosting",
            "config_id": str(row.config_id),
            "params": json.loads(str(row.params_json)),
            "selection_metric": str(row.primary_metric_name),
            "mean_temporal_selection_metric": float(row.mean_primary_metric),
            "temporal_selection_metric_sd": float(row.sd_primary_metric),
            "development_paired_improvement_vs_m0": float(comp.loc[row.task_id, "improvement_positive_delta"]),
            "historical_2019_2023_benchmark_viewed": False,
        }
    return {
        "phase": PHASE5C_V01_VERSION,
        "status": "model_v2_task_specific_specifications_frozen_before_historical_benchmark",
        "selection_period": "1970-2018",
        "selection_protocol": "five_expanding_temporal_folds",
        "historical_benchmark_period": "2019-2023",
        "historical_benchmark_status": "previously_exposed_post_primary_historical_benchmark",
        "historical_benchmark_viewed_for_phase5c_selection": False,
        "retuning_after_phase5d_historical_benchmark_allowed": False,
        "selected_specifications": specs,
    }


def phase5c_protocol_v01() -> dict:
    return {
        "phase": PHASE5C_V01_VERSION,
        "development_years": "1970-2018",
        "historical_benchmark_2019_2023_access_for_selection": False,
        "temporal_folds": 5,
        "selection_candidates": list(SELECTION_CANDIDATES),
        "candidate_grid_configs_per_task_per_candidate": 8,
        "m0_reference_configs_per_task": 1,
        "base_selection_eligible_pooled_fits_expected": 4 * 3 * 5 * 8,
        "m4_expert_support_rule_rows": PHASE5C_EXPERT_MIN_TRAINING_ROWS,
        "m4_classification_min_rows_per_class": PHASE5C_EXPERT_MIN_ROWS_PER_CLASS,
        "rare_category_min_training_rows": PHASE5C_RARE_CATEGORY_MIN_TRAINING_ROWS,
        "redundancy_threshold": PHASE5C_REDUNDANCY_THRESHOLD,
        "paired_bootstrap_replicates": PHASE5C_BOOTSTRAP_REPLICATES,
        "selection_tie_precision_decimals": PHASE5C_TIE_PRECISION_DECIMALS,
        "candidate_tie_order": ["M1", "M3", "M2", "M4"],
        "reception_atlas_executed": False,
        "candidate_selection_performed": True,
        "next_stage": "Phase_5D_previously_exposed_2019_2023_historical_benchmark_after_v2_freeze",
    }

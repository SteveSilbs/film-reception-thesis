from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .phase1c import PRIMARY_GAP_CLASSES
from .phase2a import (
    TASK_SPECS,
    ModelConfig,
    _binary_positive_probability,
    _coerce_predictors,
    _evaluate_predictions,
    _multiclass_probability_matrix,
    _pipeline_for_config,
    core_feature_roles_v01,
)
from .phase5a import (
    PHASE5A_EXPECTED_DEVELOPMENT_ROWS,
    PHASE5A_EXPANDED_FEATURES,
    V2_TEMPORAL_FOLDS,
)

PHASE5B_V01_VERSION = "development_only_statistical_structural_diagnostics_v0.1"
PHASE5B_RANDOM_SEED = 750
PHASE5B_BOOTSTRAP_REPLICATES = 1000
PHASE5B_RARITY_NEIGHBORS = 5
PHASE5B_MIN_RARE_CATEGORY_COUNT = 20
PHASE5B_REDUNDANCY_THRESHOLD = 0.90
PHASE5B_SUBGROUP_MIN_ROWS = 50
PHASE5B_LANGUAGE_MIN_ROWS = 100
PHASE5B_MIXED_MIN_GROUP_ROWS = 5
PHASE5B_MIXED_MIN_GROUPS = 20
PHASE5B_MIXED_MIN_ROWS = 500

CORE_STATUS = "core_predictor"
SECONDARY_STATUS = "secondary_predictor"
ALLOWED_STATUSES = {CORE_STATUS, SECONDARY_STATUS}


@dataclass(frozen=True)
class OLSFit:
    coefficients: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    rss: float
    rank: int
    nobs: int
    ncols: int
    leverage: np.ndarray
    sigma2: float
    covariance_hc3: np.ndarray


def validate_phase5b_handoff_v01(
    *,
    phase5a_compliance: dict,
    phase5a_summary: dict,
    phase5a_design_freeze: dict,
    predictor_registry: pd.DataFrame,
) -> None:
    if not bool(phase5a_design_freeze.get("design_frozen")):
        raise ValueError("Phase 5B requires the Phase 5A Model V2 design freeze")
    if int(phase5a_summary.get("selection_data_end_year", -1)) != 2018:
        raise ValueError("Phase 5B requires Model V2 selection chronology to stop at 2018")
    if bool(phase5a_compliance.get("v2_candidate_selection_may_access_2019_2023")):
        raise ValueError("Phase 5B handoff improperly permits 2019-2023 candidate selection")
    if bool(phase5a_compliance.get("historical_2019_2023_benchmark_is_independent_test")):
        raise ValueError("Phase 5B handoff improperly labels 2019-2023 as an independent V2 test")
    if int(phase5a_compliance.get("phase5a_estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 5B requires Phase 5A to have performed zero estimator fits")
    required = {"feature", "modeling_status", "recommended_encoding", "feature_family"}
    missing = required - set(predictor_registry.columns)
    if missing:
        raise ValueError(f"Phase 5B predictor registry missing columns: {sorted(missing)}")
    eligible = predictor_registry.loc[predictor_registry["modeling_status"].isin(ALLOWED_STATUSES)]
    counts = eligible["modeling_status"].value_counts().to_dict()
    if int(counts.get(CORE_STATUS, 0)) != 37 or int(counts.get(SECONDARY_STATUS, 0)) != 27:
        raise ValueError("Phase 5B requires exactly 37 core and 27 secondary predictors")
    if len(eligible) != PHASE5A_EXPANDED_FEATURES:
        raise ValueError("Phase 5B requires exactly 64 Phase 1B eligible base predictors")


def eligible_predictor_registry_v01(registry: pd.DataFrame) -> pd.DataFrame:
    work = registry.loc[registry["modeling_status"].isin(ALLOWED_STATUSES)].copy()
    if work["feature"].duplicated().any():
        raise ValueError("Phase 5B eligible predictor registry contains duplicates")
    return work.sort_values(
        ["modeling_status", "feature"],
        key=lambda s: s.map({CORE_STATUS: 0, SECONDARY_STATUS: 1}) if s.name == "modeling_status" else s,
        kind="stable",
    ).reset_index(drop=True)


def feature_lists_v01(registry: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    eligible = eligible_predictor_registry_v01(registry)
    core = eligible.loc[eligible["modeling_status"].eq(CORE_STATUS), "feature"].astype(str).tolist()
    secondary = eligible.loc[eligible["modeling_status"].eq(SECONDARY_STATUS), "feature"].astype(str).tolist()
    return core, secondary, core + secondary


def build_development_frame_v01(
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    core, secondary, expanded = feature_lists_v01(registry)
    required_features = {"film_id", "imdb_id", "release_year_us", *expanded}
    missing = required_features - set(features.columns)
    if missing:
        raise ValueError(f"Phase 5B feature candidates missing columns: {sorted(missing)}")
    required_outcomes = {
        "film_id", "critic_score", "audience_score", "score_gap",
        "gap_direction_class", "is_polarized",
    }
    missing_outcomes = required_outcomes - set(outcomes.columns)
    if missing_outcomes:
        raise ValueError(f"Phase 5B outcomes missing columns: {sorted(missing_outcomes)}")
    if features["film_id"].duplicated().any() or outcomes["film_id"].duplicated().any():
        raise ValueError("Phase 5B requires unique film_id rows in feature/outcome handoffs")
    years = pd.to_numeric(features["release_year_us"], errors="coerce")
    if years.isna().any() or not years.between(1970, 2018, inclusive="both").all():
        raise ValueError("Phase 5B feature input must contain development-era rows 1970-2018 only")
    if len(features) != PHASE5A_EXPECTED_DEVELOPMENT_ROWS:
        raise ValueError(
            f"Phase 5B expected {PHASE5A_EXPECTED_DEVELOPMENT_ROWS:,} development rows; observed {len(features):,}"
        )
    merged = features.merge(
        outcomes[list(required_outcomes)], on="film_id", how="inner", validate="one_to_one"
    )
    if len(merged) != len(features):
        raise ValueError("Phase 5B development join did not preserve all feature rows")
    if merged[["critic_score", "audience_score", "score_gap", "gap_direction_class", "is_polarized"]].isna().any().any():
        raise ValueError("Phase 5B development outcomes contain missing values")
    if set(merged["gap_direction_class"].astype(str).unique()) != set(PRIMARY_GAP_CLASSES):
        raise ValueError("Phase 5B development population must contain all three gap-direction classes")
    return merged.sort_values(["release_year_us", "film_id"], kind="stable").reset_index(drop=True)


def feature_type_map_v01(registry: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in eligible_predictor_registry_v01(registry).itertuples(index=False):
        feature = str(row.feature)
        encoding = str(row.recommended_encoding).casefold()
        if "one-hot" in encoding or "categorical" in encoding or feature in {"distributor", "language_base"}:
            out[feature] = "categorical"
        elif "binary" in encoding:
            out[feature] = "binary"
        else:
            out[feature] = "numeric"
    return out


def _clean_categorical(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("<missing>").replace("", "<missing>").astype(str)


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype(float)


def _is_binary_numeric(series: pd.Series) -> bool:
    vals = set(pd.to_numeric(series.dropna(), errors="coerce").dropna().unique().tolist())
    return bool(vals) and vals.issubset({0.0, 1.0})


def cramers_v_bias_corrected_v01(a: pd.Series, b: pd.Series) -> float:
    aa = _clean_categorical(a)
    bb = _clean_categorical(b)
    table = pd.crosstab(aa, bb, dropna=False)
    if table.empty or table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    n = float(table.to_numpy().sum())
    if n <= 1:
        return 0.0
    chi2 = float(stats.chi2_contingency(table, correction=False)[0])
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(n - 1.0, 1.0))
    rcorr = r - ((r - 1) ** 2) / max(n - 1.0, 1.0)
    kcorr = k - ((k - 1) ** 2) / max(n - 1.0, 1.0)
    denom = min(kcorr - 1.0, rcorr - 1.0)
    return float(math.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def correlation_ratio_v01(categories: pd.Series, values: pd.Series) -> float:
    cat = _clean_categorical(categories)
    val = _numeric(values)
    mask = val.notna()
    cat = cat.loc[mask]
    val = val.loc[mask]
    if len(val) < 2 or val.nunique() < 2 or cat.nunique() < 2:
        return 0.0
    grand = float(val.mean())
    denominator = float(((val - grand) ** 2).sum())
    if denominator <= 0:
        return 0.0
    numerator = 0.0
    for _, group_idx in cat.groupby(cat, sort=False).groups.items():
        group = val.loc[group_idx]
        if len(group):
            numerator += float(len(group)) * (float(group.mean()) - grand) ** 2
    return float(math.sqrt(max(0.0, numerator / denominator)))


def association_between_v01(
    a: pd.Series,
    b: pd.Series,
    type_a: str,
    type_b: str,
) -> tuple[str, float, float | None, int]:
    if type_a == "categorical" and type_b == "categorical":
        val = cramers_v_bias_corrected_v01(a, b)
        return "cramers_v_bias_corrected", val, None, int(len(a))
    if type_a == "categorical" or type_b == "categorical":
        cat, num = (a, b) if type_a == "categorical" else (b, a)
        val = correlation_ratio_v01(cat, num)
        mask = _numeric(num).notna()
        return "correlation_ratio_eta", val, None, int(mask.sum())

    aa = _numeric(a)
    bb = _numeric(b)
    mask = aa.notna() & bb.notna()
    aa = aa.loc[mask]
    bb = bb.loc[mask]
    if len(aa) < 3 or aa.nunique() < 2 or bb.nunique() < 2:
        return "spearman", 0.0, 0.0, int(len(aa))
    if _is_binary_numeric(aa) and _is_binary_numeric(bb):
        signed = float(np.corrcoef(aa.to_numpy(), bb.to_numpy())[0, 1])
        if not np.isfinite(signed):
            signed = 0.0
        return "phi", abs(signed), signed, int(len(aa))
    signed = float(stats.spearmanr(aa, bb, nan_policy="omit").statistic)
    if not np.isfinite(signed):
        signed = 0.0
    return "spearman", abs(signed), signed, int(len(aa))


def predictor_association_table_v01(
    frame: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    _, _, features = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    missing = set(features) - set(frame.columns)
    if missing:
        raise ValueError(f"Phase 5B association frame missing predictors: {sorted(missing)}")
    rows: list[dict[str, object]] = []
    for left, right in combinations(features, 2):
        measure, absolute_value, signed_value, n = association_between_v01(
            frame[left], frame[right], types[left], types[right]
        )
        rows.append({
            "feature_left": left,
            "feature_right": right,
            "type_left": types[left],
            "type_right": types[right],
            "association_measure": measure,
            "absolute_association": float(absolute_value),
            "signed_association": np.nan if signed_value is None else float(signed_value),
            "pairwise_rows": int(n),
            "at_or_above_redundancy_threshold": bool(absolute_value >= PHASE5B_REDUNDANCY_THRESHOLD),
        })
    return pd.DataFrame(rows).sort_values(
        ["absolute_association", "feature_left", "feature_right"],
        ascending=[False, True, True], kind="stable"
    ).reset_index(drop=True)


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {str(x): str(x) for x in items}

    def find(self, x: str) -> str:
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def redundancy_clusters_v01(
    frame: pd.DataFrame,
    registry: pd.DataFrame,
    associations: pd.DataFrame | None = None,
    *,
    threshold: float = PHASE5B_REDUNDANCY_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = eligible_predictor_registry_v01(registry)
    features = eligible["feature"].astype(str).tolist()
    associations = predictor_association_table_v01(frame, registry) if associations is None else associations.copy()
    uf = _UnionFind(features)
    for row in associations.loc[associations["absolute_association"].ge(float(threshold))].itertuples(index=False):
        uf.union(str(row.feature_left), str(row.feature_right))

    status_map = eligible.set_index("feature")["modeling_status"].astype(str).to_dict()
    miss = frame[features].isna().mean().to_dict()
    components: dict[str, list[str]] = {}
    for feature in features:
        components.setdefault(uf.find(feature), []).append(feature)

    cluster_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    for cluster_number, (_, members) in enumerate(sorted(components.items(), key=lambda kv: min(kv[1])), start=1):
        members = sorted(members)
        priority = sorted(
            members,
            key=lambda f: (
                0 if status_map[f] == CORE_STATUS else 1,
                float(miss.get(f, 0.0)),
                f,
            ),
        )
        representative = priority[0]
        cluster_id = f"RC{cluster_number:03d}"
        cluster_rows.append({
            "cluster_id": cluster_id,
            "cluster_size": len(members),
            "representative_feature": representative,
            "member_features": "|".join(members),
            "contains_threshold_edge": len(members) > 1,
        })
        for f in members:
            selection_rows.append({
                "feature": f,
                "cluster_id": cluster_id,
                "modeling_status": status_map[f],
                "missing_rate": float(miss.get(f, 0.0)),
                "representative_feature": representative,
                "selected": f == representative,
                "selection_priority": "core_over_secondary_then_lower_missingness_then_lexicographic",
            })
    return (
        pd.DataFrame(cluster_rows).sort_values("cluster_id", kind="stable").reset_index(drop=True),
        pd.DataFrame(selection_rows).sort_values(["cluster_id", "feature"], kind="stable").reset_index(drop=True),
    )


def fold_local_redundancy_stability_v01(
    development: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    detailed: list[pd.DataFrame] = []
    years = pd.to_numeric(development["release_year_us"], errors="raise")
    for fold in V2_TEMPORAL_FOLDS:
        fit = development.loc[years.between(fold.fit_start_year, fold.fit_end_year, inclusive="both")]
        assoc = predictor_association_table_v01(fit, registry)
        _, selection = redundancy_clusters_v01(fit, registry, assoc)
        selection.insert(0, "fold_id", fold.fold_id)
        selection.insert(1, "fit_years", f"{fold.fit_start_year}-{fold.fit_end_year}")
        selection.insert(2, "fit_rows", int(len(fit)))
        detailed.append(selection)
    detail = pd.concat(detailed, ignore_index=True)
    rows = []
    for feature, group in detail.groupby("feature", sort=True):
        reps = group.loc[group["selected"], "representative_feature"].astype(str).tolist()
        rows.append({
            "feature": feature,
            "modeling_status": str(group["modeling_status"].iloc[0]),
            "folds_evaluated": int(group["fold_id"].nunique()),
            "folds_selected": int(group["selected"].sum()),
            "selection_rate": float(group["selected"].mean()),
            "representative_when_selected": "|".join(sorted(set(reps))) if reps else "",
            "cluster_assignments": "|".join(group["cluster_id"].astype(str).tolist()),
        })
    return detail, pd.DataFrame(rows).sort_values(["selection_rate", "feature"], ascending=[True, True], kind="stable").reset_index(drop=True)


def benjamini_hochberg_v01(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    finite = np.isfinite(p)
    idx = np.where(finite)[0]
    if len(idx) == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    m = len(order)
    adjusted = np.empty(m, dtype=float)
    running = 1.0
    for j in range(m - 1, -1, -1):
        rank = j + 1
        value = min(running, p[order[j]] * m / rank)
        running = value
        adjusted[j] = min(1.0, value)
    for j, original_idx in enumerate(order):
        out[original_idx] = adjusted[j]
    return out


def holm_adjust_v01(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    finite = np.isfinite(p)
    idx = np.where(finite)[0]
    if len(idx) == 0:
        return out
    order = idx[np.argsort(p[idx], kind="stable")]
    m = len(order)
    running = 0.0
    for j, original_idx in enumerate(order):
        value = min(1.0, (m - j) * p[original_idx])
        running = max(running, value)
        out[original_idx] = running
    return out


def _training_level_map(series: pd.Series, min_count: int = PHASE5B_MIN_RARE_CATEGORY_COUNT) -> set[str]:
    clean = _clean_categorical(series)
    counts = clean.value_counts(dropna=False)
    return set(counts.loc[counts.ge(int(min_count))].index.astype(str).tolist())


def _apply_level_map(series: pd.Series, kept: set[str]) -> pd.Series:
    clean = _clean_categorical(series)
    return clean.where(clean.isin(kept), "<rare_or_unseen>")


def _onehot_train_eval(
    train: pd.Series,
    evaluate: pd.Series,
    prefix: str,
    *,
    min_count: int = PHASE5B_MIN_RARE_CATEGORY_COUNT,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    kept = _training_level_map(train, min_count=min_count)
    tr = _apply_level_map(train, kept).to_frame(name=prefix)
    ev = _apply_level_map(evaluate, kept).to_frame(name=prefix)
    enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False, dtype=np.float64)
    xtr = enc.fit_transform(tr)
    xev = enc.transform(ev)
    names = [str(x) for x in enc.get_feature_names_out([prefix])]
    return xtr, xev, names


def _standardized_numeric_train_eval(
    train: pd.Series,
    evaluate: pd.Series,
    name: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    tr = _numeric(train).to_frame(name=name)
    ev = _numeric(evaluate).to_frame(name=name)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    tr2 = scaler.fit_transform(imputer.fit_transform(tr))
    ev2 = scaler.transform(imputer.transform(ev))
    return tr2.astype(float), ev2.astype(float), [f"{name}__z"]


def _binary_train_eval(train: pd.Series, evaluate: pd.Series, name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    tr = pd.to_numeric(train, errors="coerce").fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)
    ev = pd.to_numeric(evaluate, errors="coerce").fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)
    return tr, ev, [name]


def _core_design_train_eval_v01(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    core, _, _ = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    tr_parts: list[np.ndarray] = [np.ones((len(train), 1), dtype=float)]
    ev_parts: list[np.ndarray] = [np.ones((len(evaluate), 1), dtype=float)]
    names = ["intercept"]
    for feature in core:
        typ = types[feature]
        if typ == "categorical":
            tr, ev, nms = _onehot_train_eval(train[feature], evaluate[feature], feature)
        elif typ == "binary":
            tr, ev, nms = _binary_train_eval(train[feature], evaluate[feature], feature)
        else:
            tr, ev, nms = _standardized_numeric_train_eval(train[feature], evaluate[feature], feature)
        tr_parts.append(tr); ev_parts.append(ev); names.extend(nms)
    return np.column_stack(tr_parts), np.column_stack(ev_parts), names


def interaction_design_v01(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    interaction_family: str,
    genre_features: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
    genre_features = list(genre_features)
    main_train: list[np.ndarray] = []
    main_eval: list[np.ndarray] = []
    main_names: list[str] = []
    interaction_train: list[np.ndarray] = []
    interaction_eval: list[np.ndarray] = []
    interaction_names: list[str] = []

    def add_main(a: np.ndarray, b: np.ndarray, names: list[str]) -> None:
        main_train.append(a); main_eval.append(b); main_names.extend(names)

    def categorical(name: str):
        return _onehot_train_eval(train[name], evaluate[name], name)

    def numeric(name: str):
        return _standardized_numeric_train_eval(train[name], evaluate[name], name)

    def binary(name: str):
        return _binary_train_eval(train[name], evaluate[name], name)

    if interaction_family in {"mpa_x_genre", "release_pattern_x_genre"}:
        cat_name = "mpa_rating_group" if interaction_family == "mpa_x_genre" else "tmdb_release_pattern"
        c_tr, c_ev, c_names = categorical(cat_name)
        add_main(c_tr, c_ev, c_names)
        g_tr = train[genre_features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        g_ev = evaluate[genre_features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        add_main(g_tr, g_ev, list(genre_features))
        for i, cn in enumerate(c_names):
            for j, gn in enumerate(genre_features):
                interaction_train.append((c_tr[:, [i]] * g_tr[:, [j]]))
                interaction_eval.append((c_ev[:, [i]] * g_ev[:, [j]]))
                interaction_names.append(f"{cn}__x__{gn}")

    elif interaction_family in {"release_pattern_x_language", "mpa_x_release_pattern"}:
        left_name, right_name = (
            ("tmdb_release_pattern", "language_base")
            if interaction_family == "release_pattern_x_language"
            else ("mpa_rating_group", "tmdb_release_pattern")
        )
        ltr, lev, lnames = categorical(left_name)
        rtr, rev, rnames = categorical(right_name)
        add_main(ltr, lev, lnames); add_main(rtr, rev, rnames)
        for i, ln in enumerate(lnames):
            for j, rn in enumerate(rnames):
                interaction_train.append(ltr[:, [i]] * rtr[:, [j]])
                interaction_eval.append(lev[:, [i]] * rev[:, [j]])
                interaction_names.append(f"{ln}__x__{rn}")

    elif interaction_family == "runtime_x_genre":
        ntr, nev, nnames = numeric("runtime_minutes")
        add_main(ntr, nev, nnames)
        g_tr = train[genre_features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        g_ev = evaluate[genre_features].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        add_main(g_tr, g_ev, list(genre_features))
        for j, gn in enumerate(genre_features):
            interaction_train.append(ntr * g_tr[:, [j]])
            interaction_eval.append(nev * g_ev[:, [j]])
            interaction_names.append(f"runtime_minutes__z__x__{gn}")

    elif interaction_family == "release_year_x_release_pattern":
        ntr, nev, nnames = numeric("release_year_us")
        ctr, cev, cnames = categorical("tmdb_release_pattern")
        add_main(ntr, nev, nnames); add_main(ctr, cev, cnames)
        for j, cn in enumerate(cnames):
            interaction_train.append(ntr * ctr[:, [j]])
            interaction_eval.append(nev * cev[:, [j]])
            interaction_names.append(f"release_year_us__z__x__{cn}")

    elif interaction_family == "documentary_x_language":
        btr, bev, bnames = binary("genre_documentary")
        ctr, cev, cnames = categorical("language_base")
        add_main(btr, bev, bnames); add_main(ctr, cev, cnames)
        for j, cn in enumerate(cnames):
            interaction_train.append(btr * ctr[:, [j]])
            interaction_eval.append(bev * cev[:, [j]])
            interaction_names.append(f"genre_documentary__x__{cn}")
    else:
        raise KeyError(f"Unknown Phase 5B interaction family: {interaction_family}")

    ntr = len(train); nev = len(evaluate)
    main_tr = np.column_stack([np.ones(ntr), *main_train]) if main_train else np.ones((ntr, 1))
    main_ev = np.column_stack([np.ones(nev), *main_eval]) if main_eval else np.ones((nev, 1))
    full_tr = np.column_stack([main_tr, *interaction_train]) if interaction_train else main_tr.copy()
    full_ev = np.column_stack([main_ev, *interaction_eval]) if interaction_eval else main_ev.copy()
    return main_tr, main_ev, full_tr, full_ev, ["intercept", *main_names], ["intercept", *main_names, *interaction_names]


def _ols_simple(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    coef, _, rank, _ = np.linalg.lstsq(np.asarray(x, float), np.asarray(y, float), rcond=None)
    pred = np.asarray(x, float) @ coef
    resid = np.asarray(y, float) - pred
    rss = float(np.dot(resid, resid))
    return coef, pred, rss, int(rank)


def nested_ols_f_test_v01(x_reduced: np.ndarray, x_full: np.ndarray, y: np.ndarray) -> dict[str, float]:
    _, _, rss_r, rank_r = _ols_simple(x_reduced, y)
    _, _, rss_f, rank_f = _ols_simple(x_full, y)
    df_num = max(rank_f - rank_r, 0)
    df_den = len(y) - rank_f
    if df_num <= 0 or df_den <= 0 or rss_f <= 0:
        return {"f_statistic": float("nan"), "p_value": float("nan"), "df_num": float(df_num), "df_den": float(df_den)}
    num = max(rss_r - rss_f, 0.0) / df_num
    den = rss_f / df_den
    f = num / den if den > 0 else float("nan")
    p = float(stats.f.sf(f, df_num, df_den)) if np.isfinite(f) else float("nan")
    return {"f_statistic": float(f), "p_value": p, "df_num": float(df_num), "df_den": float(df_den)}


def interaction_analysis_v01(
    development: pd.DataFrame,
    interaction_registry: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    genre_features = eligible_predictor_registry_v01(registry)
    genre_features = genre_features.loc[
        genre_features["feature"].astype(str).str.startswith("genre_")
        & ~genre_features["feature"].eq("genre_count"), "feature"
    ].astype(str).tolist()
    y_all = pd.to_numeric(development["score_gap"], errors="raise").to_numpy(dtype=float)
    years = pd.to_numeric(development["release_year_us"], errors="raise")
    rows: list[dict[str, object]] = []

    # Full-development formal tests are descriptive only and receive Holm adjustment.
    for rec in interaction_registry.itertuples(index=False):
        family = str(rec.interaction_family)
        probe = development.iloc[:1].copy()
        base_tr, _, base_names = _core_design_train_eval_v01(development, probe, registry)
        family_main_tr, _, family_full_tr, _, family_main_names, family_full_names = interaction_design_v01(
            development, probe, family, genre_features
        )
        interaction_only_tr = family_full_tr[:, family_main_tr.shape[1]:]
        reduced_tr = np.column_stack([base_tr, family_main_tr[:, 1:]])
        full_tr = np.column_stack([reduced_tr, interaction_only_tr])
        reduced_names = [*base_names, *family_main_names[1:]]
        full_names = [*reduced_names, *family_full_names[family_main_tr.shape[1]:]]
        test = nested_ols_f_test_v01(reduced_tr, full_tr, y_all)
        rows.append({
            "analysis_scope": "development_1970_2018_formal_test",
            "fold_id": "development_all",
            "fit_years": "1970-2018",
            "evaluation_years": "",
            "interaction_id": str(rec.interaction_id),
            "interaction_family": family,
            "fit_rows": int(len(development)),
            "evaluation_rows": 0,
            "main_effect_columns": len(reduced_names),
            "full_columns": len(full_names),
            "interaction_rank_df": int(test["df_num"]),
            "f_statistic": test["f_statistic"],
            "p_value": test["p_value"],
            "reduced_eval_mae": np.nan,
            "full_eval_mae": np.nan,
            "delta_mae_reduced_minus_full": np.nan,
            "interaction_improved_temporal_mae": False,
        })

    # Fold-local train formal tests plus held-out temporal MAE deltas.
    for fold in V2_TEMPORAL_FOLDS:
        fit_mask = years.between(fold.fit_start_year, fold.fit_end_year, inclusive="both")
        eval_mask = years.between(fold.evaluation_start_year, fold.evaluation_end_year, inclusive="both")
        fit = development.loc[fit_mask].copy()
        evaluate = development.loc[eval_mask].copy()
        y_fit = pd.to_numeric(fit["score_gap"], errors="raise").to_numpy(dtype=float)
        y_eval = pd.to_numeric(evaluate["score_gap"], errors="raise").to_numpy(dtype=float)
        for rec in interaction_registry.itertuples(index=False):
            family = str(rec.interaction_family)
            base_tr, base_ev, base_names = _core_design_train_eval_v01(fit, evaluate, registry)
            family_main_tr, family_main_ev, family_full_tr, family_full_ev, family_main_names, family_full_names = interaction_design_v01(
                fit, evaluate, family, genre_features
            )
            interaction_only_tr = family_full_tr[:, family_main_tr.shape[1]:]
            interaction_only_ev = family_full_ev[:, family_main_ev.shape[1]:]
            reduced_tr = np.column_stack([base_tr, family_main_tr[:, 1:]])
            reduced_ev = np.column_stack([base_ev, family_main_ev[:, 1:]])
            full_tr = np.column_stack([reduced_tr, interaction_only_tr])
            full_ev = np.column_stack([reduced_ev, interaction_only_ev])
            reduced_names = [*base_names, *family_main_names[1:]]
            full_names = [*reduced_names, *family_full_names[family_main_tr.shape[1]:]]
            test = nested_ols_f_test_v01(reduced_tr, full_tr, y_fit)
            coef_r, _, _, _ = _ols_simple(reduced_tr, y_fit)
            coef_f, _, _, _ = _ols_simple(full_tr, y_fit)
            pred_r = reduced_ev @ coef_r
            pred_f = full_ev @ coef_f
            mae_r = float(mean_absolute_error(y_eval, pred_r))
            mae_f = float(mean_absolute_error(y_eval, pred_f))
            delta = mae_r - mae_f
            rows.append({
                "analysis_scope": "fold_local_formal_test_and_temporal_block_evaluation",
                "fold_id": fold.fold_id,
                "fit_years": f"{fold.fit_start_year}-{fold.fit_end_year}",
                "evaluation_years": f"{fold.evaluation_start_year}-{fold.evaluation_end_year}",
                "interaction_id": str(rec.interaction_id),
                "interaction_family": family,
                "fit_rows": int(len(fit)),
                "evaluation_rows": int(len(evaluate)),
                "main_effect_columns": len(reduced_names),
                "full_columns": len(full_names),
                "interaction_rank_df": int(test["df_num"]),
                "f_statistic": test["f_statistic"],
                "p_value": test["p_value"],
                "reduced_eval_mae": mae_r,
                "full_eval_mae": mae_f,
                "delta_mae_reduced_minus_full": float(delta),
                "interaction_improved_temporal_mae": bool(delta > 0),
            })

    out = pd.DataFrame(rows)
    fold_mask = out["analysis_scope"].eq("fold_local_formal_test_and_temporal_block_evaluation")
    out.loc[fold_mask, "p_fdr_bh"] = benjamini_hochberg_v01(out.loc[fold_mask, "p_value"].to_numpy())
    full_mask = out["analysis_scope"].eq("development_1970_2018_formal_test")
    out.loc[full_mask, "p_holm"] = holm_adjust_v01(out.loc[full_mask, "p_value"].to_numpy())

    stability_rows = []
    fold_rows = out.loc[fold_mask]
    full_rows = out.loc[full_mask].set_index("interaction_family")
    for family, group in fold_rows.groupby("interaction_family", sort=True):
        vals = pd.to_numeric(group["delta_mae_reduced_minus_full"], errors="coerce")
        full = full_rows.loc[family]
        stability_rows.append({
            "interaction_family": family,
            "temporal_folds": int(group["fold_id"].nunique()),
            "folds_improved_mae": int(group["interaction_improved_temporal_mae"].sum()),
            "mean_delta_mae_reduced_minus_full": float(vals.mean()),
            "sd_delta_mae": float(vals.std(ddof=1)),
            "min_delta_mae": float(vals.min()),
            "max_delta_mae": float(vals.max()),
            "full_development_f_statistic": float(full["f_statistic"]),
            "full_development_p_value": float(full["p_value"]),
            "full_development_p_holm": float(full["p_holm"]),
            "minimum_fold_fdr_bh": float(pd.to_numeric(group["p_fdr_bh"], errors="coerce").min()),
            "interpretation": "diagnostic_only_not_a_model_v2_selection_rule",
        })
    return out.sort_values(["analysis_scope", "fold_id", "interaction_id"], kind="stable").reset_index(drop=True), pd.DataFrame(stability_rows)


def _frozen_v1_configs(final_specs: dict) -> list[ModelConfig]:
    selected = final_specs.get("selected_specifications", {})
    configs: list[ModelConfig] = []
    for task_id in ["primary_gap_direction_t10", "secondary_score_gap_regression", "secondary_polarization_binary"]:
        spec = selected.get(task_id)
        if not isinstance(spec, dict):
            raise ValueError(f"Phase 5B missing frozen Phase 2B spec for {task_id}")
        if spec.get("model_id") != "hist_gradient_boosting":
            raise ValueError(f"Phase 5B expected frozen V1 HGB reference for {task_id}")
        configs.append(ModelConfig(task_id, str(spec["model_id"]), str(spec["config_id"]), dict(spec["params"])))
    return configs


def crossfit_v1_reference_v01(
    development: pd.DataFrame,
    registry: pd.DataFrame,
    final_specs: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    core, _, _ = feature_lists_v01(registry)
    core_cols = ["film_id", "imdb_id", *core]
    roles = core_feature_roles_v01(core_cols)
    x_all = _coerce_predictors(development, roles)
    years = pd.to_numeric(development["release_year_us"], errors="raise")
    configs = _frozen_v1_configs(final_specs)

    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []
    for fold in V2_TEMPORAL_FOLDS:
        fit_mask = years.between(fold.fit_start_year, fold.fit_end_year, inclusive="both")
        eval_mask = years.between(fold.evaluation_start_year, fold.evaluation_end_year, inclusive="both")
        if (fit_mask & eval_mask).any() or not fit_mask.any() or not eval_mask.any():
            raise ValueError(f"Invalid Phase 5B temporal fold: {fold.fold_id}")
        x_fit = x_all.loc[fit_mask]
        x_eval = x_all.loc[eval_mask]
        for config in configs:
            target = str(TASK_SPECS[config.task_id]["target"])
            y_fit = development.loc[fit_mask, target]
            y_eval = development.loc[eval_mask, target]
            problem = str(TASK_SPECS[config.task_id]["problem_type"])
            if problem == "multiclass_classification":
                y_fit = y_fit.astype(str); y_eval = y_eval.astype(str)
            elif problem == "binary_classification":
                y_fit = y_fit.astype(bool); y_eval = y_eval.astype(bool)
            else:
                y_fit = pd.to_numeric(y_fit, errors="raise"); y_eval = pd.to_numeric(y_eval, errors="raise")

            model = _pipeline_for_config(config, roles)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(x_fit, y_fit)
            for w in caught:
                warning_rows.append({
                    "analysis": "M0_v1_crossfit_diagnostic_reference",
                    "task_id": config.task_id,
                    "fold_id": fold.fold_id,
                    "warning_category": w.category.__name__,
                    "warning_message": str(w.message),
                })
            pred = model.predict(x_eval)
            probability = None
            if problem == "multiclass_classification":
                probability = _multiclass_probability_matrix(model, x_eval)
            elif problem == "binary_classification":
                probability = _binary_positive_probability(model, x_eval)
            metrics, _ = _evaluate_predictions(config.task_id, y_eval, pred, probability)
            primary = str(TASK_SPECS[config.task_id]["primary_metric"])
            metric_rows.append({
                "task_id": config.task_id,
                "reference_candidate_id": "M0_v1_exact_reference",
                "model_id": config.model_id,
                "config_id": config.config_id,
                "fold_id": fold.fold_id,
                "fit_years": f"{fold.fit_start_year}-{fold.fit_end_year}",
                "evaluation_years": f"{fold.evaluation_start_year}-{fold.evaluation_end_year}",
                "fit_rows": int(fit_mask.sum()),
                "evaluation_rows": int(eval_mask.sum()),
                "primary_metric_name": primary,
                "primary_metric_value": float(metrics[primary]),
                **{k: float(v) for k, v in metrics.items()},
                "selection_eligible": False,
                "diagnostic_only": True,
            })
            eval_index = development.index[eval_mask]
            for i, idx in enumerate(eval_index):
                true_value = y_eval.loc[idx]
                predicted_value = pred[i]
                rec: dict[str, object] = {
                    "film_id": str(development.loc[idx, "film_id"]),
                    "imdb_id": str(development.loc[idx, "imdb_id"]),
                    "release_year_us": int(development.loc[idx, "release_year_us"]),
                    "fold_id": fold.fold_id,
                    "task_id": config.task_id,
                    "actual": str(true_value) if problem != "regression" else float(true_value),
                    "predicted": str(predicted_value) if problem != "regression" else float(predicted_value),
                    "correct": bool(predicted_value == true_value) if problem != "regression" else np.nan,
                    "signed_error": float(predicted_value - true_value) if problem == "regression" else np.nan,
                    "absolute_error": float(abs(predicted_value - true_value)) if problem == "regression" else np.nan,
                    "diagnostic_only": True,
                }
                if problem == "binary_classification" and probability is not None:
                    rec["positive_probability"] = float(probability[i])
                elif problem == "multiclass_classification" and probability is not None:
                    for j, label in enumerate(sorted(PRIMARY_GAP_CLASSES)):
                        rec[f"prob_{label}"] = float(probability[i, j])
                prediction_rows.append(rec)
    warn = pd.DataFrame(warning_rows, columns=["analysis", "task_id", "fold_id", "warning_category", "warning_message"])
    return (
        pd.DataFrame(prediction_rows).sort_values(["fold_id", "task_id", "film_id"], kind="stable").reset_index(drop=True),
        pd.DataFrame(metric_rows).sort_values(["task_id", "fold_id"], kind="stable").reset_index(drop=True),
        warn,
    )


def _rarity_transform_train_eval(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    _, _, features = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    tr_cols: list[np.ndarray] = []
    ev_cols: list[np.ndarray] = []
    for feature in features:
        typ = types[feature]
        if typ == "categorical":
            clean_tr = _clean_categorical(train[feature])
            clean_ev = _clean_categorical(evaluate[feature])
            counts = clean_tr.value_counts(dropna=False)
            kept = set(counts.loc[counts.ge(PHASE5B_MIN_RARE_CATEGORY_COUNT)].index.astype(str))
            mapped_tr = clean_tr.where(clean_tr.isin(kept), "<rare_or_unseen>")
            mapped_ev = clean_ev.where(clean_ev.isin(kept), "<rare_or_unseen>")
            freq = mapped_tr.value_counts(normalize=True).to_dict()
            tr_val = mapped_tr.map(freq).fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)
            ev_val = mapped_ev.map(freq).fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)
            # Rarity rather than popularity; log transform keeps unseen levels finite.
            eps = 1.0 / (len(train) + 1.0)
            tr_val = -np.log(np.maximum(tr_val, eps))
            ev_val = -np.log(np.maximum(ev_val, eps))
        else:
            tr_val = _numeric(train[feature]).to_numpy(dtype=float).reshape(-1, 1)
            ev_val = _numeric(evaluate[feature]).to_numpy(dtype=float).reshape(-1, 1)
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        tr_scaled = scaler.fit_transform(imputer.fit_transform(tr_val))
        ev_scaled = scaler.transform(imputer.transform(ev_val))
        tr_cols.append(tr_scaled)
        ev_cols.append(ev_scaled)
    return np.column_stack(tr_cols), np.column_stack(ev_cols)


def _spearman_safe_v01(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    xx = np.asarray(x, dtype=float)
    yy = np.asarray(y, dtype=float)
    mask = np.isfinite(xx) & np.isfinite(yy)
    xx = xx[mask]; yy = yy[mask]
    if len(xx) < 3 or np.unique(xx).size < 2 or np.unique(yy).size < 2:
        return float("nan"), float("nan")
    result = stats.spearmanr(xx, yy)
    return float(result.statistic), float(result.pvalue)


def feature_space_rarity_v01(
    development: pd.DataFrame,
    registry: pd.DataFrame,
    crossfit_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = pd.to_numeric(development["release_year_us"], errors="raise")
    rarity_rows: list[dict[str, object]] = []
    for fold in V2_TEMPORAL_FOLDS:
        fit_mask = years.between(fold.fit_start_year, fold.fit_end_year, inclusive="both")
        eval_mask = years.between(fold.evaluation_start_year, fold.evaluation_end_year, inclusive="both")
        fit = development.loc[fit_mask]
        evaluate = development.loc[eval_mask]
        xfit, xeval = _rarity_transform_train_eval(fit, evaluate, registry)
        k = min(PHASE5B_RARITY_NEIGHBORS, len(fit))
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(xfit)
        distances, _ = nn.kneighbors(xeval, return_distance=True)
        score = distances.mean(axis=1)
        pct = pd.Series(score).rank(method="average", pct=True).to_numpy(dtype=float)
        for i, (_, row) in enumerate(evaluate.iterrows()):
            rarity_rows.append({
                "film_id": str(row["film_id"]),
                "fold_id": fold.fold_id,
                "release_year_us": int(row["release_year_us"]),
                "fit_rows": int(len(fit)),
                "neighbors": int(k),
                "rarity_knn_mean_distance": float(score[i]),
                "rarity_percentile_within_fold": float(pct[i]),
                "rarity_representation": "target_free_fold_local_frequency_encoded_categorical_plus_standardized_numeric",
            })
    rarity = pd.DataFrame(rarity_rows)

    pred = crossfit_predictions.copy()
    pivot_rows = []
    for film_id, group in pred.groupby("film_id", sort=True):
        base = {
            "film_id": str(film_id),
            "fold_id": str(group["fold_id"].iloc[0]),
        }
        for task_id, task_group in group.groupby("task_id", sort=False):
            r = task_group.iloc[0]
            if task_id == "secondary_score_gap_regression":
                base["regression_absolute_error"] = float(r["absolute_error"])
                base["regression_signed_error"] = float(r["signed_error"])
            elif task_id == "primary_gap_direction_t10":
                base["primary_error_indicator"] = float(not bool(r["correct"]))
            elif task_id == "secondary_polarization_binary":
                base["polarization_error_indicator"] = float(not bool(r["correct"]))
        pivot_rows.append(base)
    errors = pd.DataFrame(pivot_rows)
    merged = rarity.merge(errors, on=["film_id", "fold_id"], how="left", validate="one_to_one")

    summary_rows: list[dict[str, object]] = []
    for metric in ["regression_absolute_error", "primary_error_indicator", "polarization_error_indicator"]:
        work = merged[["rarity_knn_mean_distance", metric]].dropna()
        rho, p = _spearman_safe_v01(work["rarity_knn_mean_distance"], work[metric])
        rng = np.random.default_rng(PHASE5B_RANDOM_SEED + sum(ord(c) for c in metric))
        boots = []
        if len(work) > 10:
            x = work["rarity_knn_mean_distance"].to_numpy(dtype=float)
            y = work[metric].to_numpy(dtype=float)
            for _ in range(PHASE5B_BOOTSTRAP_REPLICATES):
                idx = rng.integers(0, len(work), size=len(work))
                stat, _ = _spearman_safe_v01(x[idx], y[idx])
                if np.isfinite(stat):
                    boots.append(float(stat))
        lo, hi = (np.quantile(boots, [0.025, 0.975]).tolist() if boots else [np.nan, np.nan])
        summary_rows.append({
            "error_metric": metric,
            "rows": int(len(work)),
            "spearman_rho": rho,
            "p_value": p,
            "bootstrap_replicates": int(len(boots)),
            "rho_ci_low": float(lo),
            "rho_ci_high": float(hi),
            "interpretation": "diagnostic_association_not_causal_and_not_model_selection",
        })

    deciles = pd.qcut(merged["rarity_percentile_within_fold"], q=10, labels=False, duplicates="drop")
    merged["rarity_decile"] = pd.to_numeric(deciles, errors="coerce").astype("Int64") + 1
    for metric in ["regression_absolute_error", "primary_error_indicator", "polarization_error_indicator"]:
        for decile, group in merged.groupby("rarity_decile", dropna=True, sort=True):
            vals = pd.to_numeric(group[metric], errors="coerce").dropna()
            if len(vals):
                summary_rows.append({
                    "error_metric": f"{metric}__decile_summary",
                    "rows": int(len(vals)),
                    "spearman_rho": np.nan,
                    "p_value": np.nan,
                    "bootstrap_replicates": 0,
                    "rho_ci_low": np.nan,
                    "rho_ci_high": np.nan,
                    "rarity_decile": int(decile),
                    "mean_error": float(vals.mean()),
                    "median_error": float(vals.median()),
                    "interpretation": "rarity_decile_descriptive",
                })
    return merged.sort_values(["fold_id", "film_id"], kind="stable").reset_index(drop=True), pd.DataFrame(summary_rows)


def _core_design_matrix_v01(
    frame: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[np.ndarray, list[str]]:
    core, _, _ = feature_lists_v01(registry)
    types = feature_type_map_v01(registry)
    matrices: list[np.ndarray] = [np.ones((len(frame), 1), dtype=float)]
    names = ["intercept"]
    for feature in core:
        typ = types[feature]
        if typ == "categorical":
            clean = _clean_categorical(frame[feature]).to_frame(name=feature)
            enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False, dtype=np.float64)
            mat = enc.fit_transform(clean)
            matrices.append(mat)
            names.extend([str(x) for x in enc.get_feature_names_out([feature])])
        elif typ == "binary":
            mat = pd.to_numeric(frame[feature], errors="coerce").fillna(0.0).to_numpy(dtype=float).reshape(-1, 1)
            matrices.append(mat); names.append(feature)
        else:
            vals = _numeric(frame[feature]).to_numpy(dtype=float).reshape(-1, 1)
            imp = SimpleImputer(strategy="median")
            sc = StandardScaler()
            mat = sc.fit_transform(imp.fit_transform(vals))
            matrices.append(mat); names.append(f"{feature}__z")
    return np.column_stack(matrices), names


def ols_hc3_fit_v01(x: np.ndarray, y: np.ndarray) -> OLSFit:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ coef
    resid = y - fitted
    rss = float(resid @ resid)
    n = len(y)
    u, _, _ = np.linalg.svd(x, full_matrices=False)
    leverage = np.sum(u[:, :rank] ** 2, axis=1)
    df = max(n - rank, 1)
    sigma2 = rss / df
    xtx_inv = np.linalg.pinv(x.T @ x)
    denom = np.maximum(1.0 - leverage, 1e-8)
    omega = (resid / denom) ** 2
    meat = x.T @ (x * omega[:, None])
    cov = xtx_inv @ meat @ xtx_inv
    return OLSFit(coef, fitted, resid, rss, int(rank), int(n), int(x.shape[1]), leverage, float(sigma2), cov)


def parametric_influence_and_adjusted_v01(
    development: pd.DataFrame,
    registry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    x, names = _core_design_matrix_v01(development, registry)
    y = pd.to_numeric(development["score_gap"], errors="raise").to_numpy(dtype=float)
    fit = ols_hc3_fit_v01(x, y)
    denom = np.maximum(1.0 - fit.leverage, 1e-8)
    std_resid = fit.residuals / np.sqrt(np.maximum(fit.sigma2 * denom, 1e-12))
    p_eff = max(fit.rank, 1)
    cooks = (fit.residuals ** 2 / (p_eff * max(fit.sigma2, 1e-12))) * (fit.leverage / denom ** 2)
    cook_threshold = 4.0 / fit.nobs
    leverage_threshold = 2.0 * fit.rank / fit.nobs
    influence = pd.DataFrame({
        "film_id": development["film_id"].astype(str).to_numpy(),
        "imdb_id": development["imdb_id"].astype(str).to_numpy(),
        "release_year_us": pd.to_numeric(development["release_year_us"], errors="raise").astype(int).to_numpy(),
        "actual_score_gap": y,
        "fitted_score_gap": fit.fitted,
        "residual": fit.residuals,
        "standardized_residual": std_resid,
        "leverage": fit.leverage,
        "cooks_d": cooks,
        "cooks_d_threshold_4_over_n": cook_threshold,
        "leverage_threshold_2p_over_n": leverage_threshold,
        "high_cooks_d": cooks > cook_threshold,
        "high_leverage": fit.leverage > leverage_threshold,
        "diagnostic_scope": "classical_OLS_core37_companion_not_HGB_influence",
    }).sort_values(["cooks_d", "film_id"], ascending=[False, True], kind="stable").reset_index(drop=True)

    se = np.sqrt(np.maximum(np.diag(fit.covariance_hc3), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = fit.coefficients / se
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    coef_rows = []
    for i, name in enumerate(names):
        focal = (
            name.startswith("genre_")
            or name.startswith("mpa_rating_group_")
            or name.startswith("tmdb_release_pattern_")
            or name == "language_english"
        )
        coef_rows.append({
            "term": name,
            "coefficient": float(fit.coefficients[i]),
            "hc3_se": float(se[i]),
            "z_statistic": float(z[i]) if np.isfinite(z[i]) else np.nan,
            "p_value": float(pvals[i]) if np.isfinite(pvals[i]) else np.nan,
            "ci_low_95": float(fit.coefficients[i] - 1.96 * se[i]),
            "ci_high_95": float(fit.coefficients[i] + 1.96 * se[i]),
            "focal_predeclared_interpretive_term": bool(focal),
            "numeric_scale": "one_training_development_SD_for_terms_ending___z_otherwise_indicator_or_category_contrast",
            "claim_scope": "associational_noncausal_covariate_adjusted_companion",
        })
    coefficients = pd.DataFrame(coef_rows)
    coefficients["p_holm_focal"] = np.nan
    focal_mask = coefficients["focal_predeclared_interpretive_term"]
    coefficients.loc[focal_mask, "p_holm_focal"] = holm_adjust_v01(coefficients.loc[focal_mask, "p_value"].to_numpy())

    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - fit.rss / tss if tss > 0 else np.nan
    sigma2_mle = max(fit.rss / fit.nobs, 1e-12)
    loglik = -0.5 * fit.nobs * (math.log(2.0 * math.pi * sigma2_mle) + 1.0)
    k = fit.rank + 1  # coefficients/rank plus residual variance parameter
    summary = {
        "model": "OLS_core37_main_effects_with_HC3_inference",
        "rows": fit.nobs,
        "design_columns": fit.ncols,
        "effective_rank": fit.rank,
        "r2": float(r2),
        "rmse": float(math.sqrt(np.mean(fit.residuals ** 2))),
        "mae": float(np.mean(np.abs(fit.residuals))),
        "aic": float(2 * k - 2 * loglik),
        "bic": float(math.log(fit.nobs) * k - 2 * loglik),
        "high_cooks_d_rows": int((cooks > cook_threshold).sum()),
        "high_leverage_rows": int((fit.leverage > leverage_threshold).sum()),
        "influence_definition": "classical_OLS_companion_only_not_tree_model_influence",
        "causal_claim_allowed": False,
    }
    return influence, coefficients, summary


def _chi_square_safe_v01(table: Sequence[Sequence[int | float]]) -> tuple[float, float]:
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return float("nan"), float("nan")
    if np.any(arr.sum(axis=0) <= 0) or np.any(arr.sum(axis=1) <= 0):
        return float("nan"), float("nan")
    try:
        stat, p, _, expected = stats.chi2_contingency(arr, correction=False)
    except ValueError:
        return float("nan"), float("nan")
    if np.any(expected <= 0):
        return float("nan"), float("nan")
    return float(stat), float(p)


def subgroup_error_analysis_v01(
    development: pd.DataFrame,
    crossfit_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred = crossfit_predictions.copy()
    features = development[["film_id", "tmdb_release_pattern", "mpa_rating_group", "language_base"]].copy()
    features["film_id"] = features["film_id"].astype(str)
    joined = pred.merge(features, on="film_id", how="left", validate="many_to_one")
    joined["language_base"] = _clean_categorical(joined["language_base"])
    language_counts = joined.loc[joined["task_id"].eq("secondary_score_gap_regression"), "language_base"].value_counts()
    keep_language = set(language_counts.loc[language_counts.ge(PHASE5B_LANGUAGE_MIN_ROWS)].index.astype(str))
    joined["language_base_grouped"] = joined["language_base"].where(joined["language_base"].isin(keep_language), "<other_low_support>")

    dimensions = ["tmdb_release_pattern", "mpa_rating_group", "language_base_grouped", "fold_id"]
    summary_rows: list[dict[str, object]] = []
    omnibus_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    for task_id, task in joined.groupby("task_id", sort=True):
        regression = task_id == "secondary_score_gap_regression"
        task = task.copy()
        task["error"] = pd.to_numeric(task["absolute_error"], errors="coerce") if regression else (~task["correct"].astype(bool)).astype(float)
        for dim in dimensions:
            levels = []
            for level, group in task.groupby(dim, dropna=False, sort=True):
                vals = pd.to_numeric(group["error"], errors="coerce").dropna()
                if len(vals) < PHASE5B_SUBGROUP_MIN_ROWS:
                    continue
                levels.append((str(level), vals))
                summary_rows.append({
                    "task_id": task_id,
                    "subgroup_dimension": dim,
                    "subgroup_level": str(level),
                    "rows": int(len(vals)),
                    "mean_error": float(vals.mean()),
                    "median_error": float(vals.median()),
                    "error_metric": "absolute_error" if regression else "incorrect_prediction_rate",
                })
            if len(levels) < 2:
                continue
            if regression:
                stat, p = stats.kruskal(*[vals.to_numpy() for _, vals in levels])
                test_name = "kruskal_wallis"
                effect = np.nan
            else:
                table = []
                for _, vals in levels:
                    err = int(vals.sum()); ok = int(len(vals) - err)
                    table.append([ok, err])
                stat, p = _chi_square_safe_v01(table)
                test_name = "chi_square_correct_vs_incorrect"
                n = sum(len(vals) for _, vals in levels)
                effect = math.sqrt(float(stat) / max(n * (min(len(levels), 2) - 1), 1)) if np.isfinite(stat) else np.nan
            omnibus_rows.append({
                "task_id": task_id,
                "subgroup_dimension": dim,
                "qualifying_levels": len(levels),
                "qualifying_rows": int(sum(len(vals) for _, vals in levels)),
                "test": test_name,
                "statistic": float(stat),
                "p_value": float(p),
                "effect_size": float(effect) if np.isfinite(effect) else np.nan,
                "multiplicity_policy": "holm_pairwise_followups_within_task_and_dimension",
            })

            local_pairs = []
            for (name_a, vals_a), (name_b, vals_b) in combinations(levels, 2):
                if regression:
                    stat2, p2 = stats.mannwhitneyu(vals_a, vals_b, alternative="two-sided")
                    effect2 = float(vals_a.mean() - vals_b.mean())
                    test2 = "mann_whitney_u"
                else:
                    a_err = int(vals_a.sum()); a_ok = int(len(vals_a) - a_err)
                    b_err = int(vals_b.sum()); b_ok = int(len(vals_b) - b_err)
                    stat2, p2 = _chi_square_safe_v01([[a_ok, a_err], [b_ok, b_err]])
                    effect2 = float(vals_a.mean() - vals_b.mean())
                    test2 = "two_by_two_chi_square"
                local_pairs.append({
                    "task_id": task_id,
                    "subgroup_dimension": dim,
                    "level_a": name_a,
                    "level_b": name_b,
                    "rows_a": int(len(vals_a)),
                    "rows_b": int(len(vals_b)),
                    "mean_error_a": float(vals_a.mean()),
                    "mean_error_b": float(vals_b.mean()),
                    "mean_error_difference_a_minus_b": effect2,
                    "test": test2,
                    "statistic": float(stat2),
                    "p_value": float(p2),
                })
            adj = holm_adjust_v01([row["p_value"] for row in local_pairs])
            for row, p_adj in zip(local_pairs, adj):
                row["p_holm"] = float(p_adj)
                pair_rows.append(row)

    omnibus = pd.DataFrame(omnibus_rows)
    if len(omnibus):
        omnibus["p_fdr_bh_across_omnibus_tests"] = benjamini_hochberg_v01(omnibus["p_value"].to_numpy())
    return (
        pd.DataFrame(summary_rows).sort_values(["task_id", "subgroup_dimension", "mean_error", "subgroup_level"], kind="stable").reset_index(drop=True),
        omnibus.sort_values(["task_id", "subgroup_dimension"], kind="stable").reset_index(drop=True) if len(omnibus) else omnibus,
        pd.DataFrame(pair_rows).sort_values(["task_id", "subgroup_dimension", "p_holm", "level_a", "level_b"], kind="stable").reset_index(drop=True) if pair_rows else pd.DataFrame(columns=["task_id","subgroup_dimension","level_a","level_b","rows_a","rows_b","mean_error_a","mean_error_b","mean_error_difference_a_minus_b","test","statistic","p_value","p_holm"]),
    )


def _bootstrap_interval(values: np.ndarray, statistic, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    stats_out = np.empty(PHASE5B_BOOTSTRAP_REPLICATES, dtype=float)
    for i in range(PHASE5B_BOOTSTRAP_REPLICATES):
        sample = values[rng.integers(0, len(values), size=len(values))]
        stats_out[i] = float(statistic(sample))
    lo, hi = np.quantile(stats_out, [0.025, 0.975])
    return float(lo), float(hi)


def robust_regression_error_analysis_v01(crossfit_predictions: pd.DataFrame) -> pd.DataFrame:
    reg = crossfit_predictions.loc[crossfit_predictions["task_id"].eq("secondary_score_gap_regression")].copy()
    reg["absolute_error"] = pd.to_numeric(reg["absolute_error"], errors="raise")
    reg["signed_error"] = pd.to_numeric(reg["signed_error"], errors="raise")
    rows = []
    scopes = [("all_crossfit_evaluation_rows", reg)] + [(str(fold), g) for fold, g in reg.groupby("fold_id", sort=True)]
    for j, (scope, group) in enumerate(scopes):
        ae = group["absolute_error"].to_numpy(dtype=float)
        se = group["signed_error"].to_numpy(dtype=float)
        mae_lo, mae_hi = _bootstrap_interval(ae, np.mean, PHASE5B_RANDOM_SEED + 100 + j)
        med_lo, med_hi = _bootstrap_interval(ae, np.median, PHASE5B_RANDOM_SEED + 200 + j)
        trim = float(stats.trim_mean(ae, 0.10))
        try:
            wil = stats.wilcoxon(se, alternative="two-sided", zero_method="wilcox")
            wil_stat, wil_p = float(wil.statistic), float(wil.pvalue)
        except ValueError:
            wil_stat, wil_p = np.nan, np.nan
        rows.append({
            "scope": scope,
            "rows": int(len(group)),
            "mae": float(ae.mean()),
            "mae_ci_low": mae_lo,
            "mae_ci_high": mae_hi,
            "median_absolute_error": float(np.median(ae)),
            "median_absolute_error_ci_low": med_lo,
            "median_absolute_error_ci_high": med_hi,
            "trimmed_mean_absolute_error_10pct_each_tail": trim,
            "rmse": float(math.sqrt(np.mean(se ** 2))),
            "mean_signed_error": float(se.mean()),
            "median_signed_error": float(np.median(se)),
            "absolute_error_q90": float(np.quantile(ae, 0.90)),
            "absolute_error_q95": float(np.quantile(ae, 0.95)),
            "wilcoxon_signed_residual_statistic": wil_stat,
            "wilcoxon_signed_residual_p_value": wil_p,
            "bootstrap_replicates": PHASE5B_BOOTSTRAP_REPLICATES,
        })
    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = holm_adjust_v01(out["wilcoxon_signed_residual_p_value"].to_numpy())
    return out


def one_way_random_intercept_variance_v01(values: pd.Series, groups: pd.Series) -> dict[str, float | int]:
    data = pd.DataFrame({"y": pd.to_numeric(values, errors="coerce"), "g": _clean_categorical(groups)}).dropna(subset=["y"])
    counts = data["g"].value_counts()
    keep = set(counts.loc[counts.ge(PHASE5B_MIXED_MIN_GROUP_ROWS)].index.astype(str))
    data = data.loc[data["g"].isin(keep)].copy()
    k = int(data["g"].nunique()); n = int(len(data))
    if k < 2 or n <= k:
        return {"rows": n, "groups": k, "sigma_group": np.nan, "sigma_residual": np.nan, "icc": np.nan, "n0": np.nan}
    grand = float(data["y"].mean())
    group_stats = data.groupby("g", sort=False)["y"].agg(["count", "mean"])
    ss_between = float(((group_stats["mean"] - grand) ** 2 * group_stats["count"]).sum())
    data = data.join(group_stats["mean"].rename("group_mean"), on="g")
    ss_within = float(((data["y"] - data["group_mean"]) ** 2).sum())
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n - k)
    counts_arr = group_stats["count"].to_numpy(dtype=float)
    n0 = (n - float(np.sum(counts_arr ** 2)) / n) / (k - 1)
    sigma_group = max((ms_between - ms_within) / max(n0, 1e-12), 0.0)
    sigma_resid = max(ms_within, 0.0)
    icc = sigma_group / (sigma_group + sigma_resid) if sigma_group + sigma_resid > 0 else np.nan
    return {
        "rows": n, "groups": k, "sigma_group": float(sigma_group), "sigma_residual": float(sigma_resid),
        "icc": float(icc), "n0": float(n0), "ms_between": float(ms_between), "ms_within": float(ms_within),
    }


def mixed_effects_eligibility_v01(
    development: pd.DataFrame,
    influence: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    distributor = _clean_categorical(development["distributor"])
    counts = distributor.value_counts(dropna=False).sort_values(ascending=False)
    group_table = counts.rename("film_count").rename_axis("distributor").reset_index()
    for threshold in [2, 5, 10, 20, 50]:
        group_table[f"eligible_ge_{threshold}"] = group_table["film_count"].ge(threshold)

    eligible_groups = int((counts >= PHASE5B_MIXED_MIN_GROUP_ROWS).sum())
    eligible_rows = int(counts.loc[counts >= PHASE5B_MIXED_MIN_GROUP_ROWS].sum())
    status = "eligible" if eligible_groups >= PHASE5B_MIXED_MIN_GROUPS and eligible_rows >= PHASE5B_MIXED_MIN_ROWS else "insufficient_support"
    raw = one_way_random_intercept_variance_v01(development["score_gap"], distributor)

    residual_map = influence.set_index("film_id")["residual"]
    adjusted_residual = development["film_id"].astype(str).map(residual_map)
    adjusted = one_way_random_intercept_variance_v01(adjusted_residual, distributor)
    rows = []
    for outcome_label, values in [("raw_score_gap", raw), ("core37_OLS_residual_score_gap", adjusted)]:
        rows.append({
            "grouping_factor": "distributor",
            "outcome": outcome_label,
            "support_status": status,
            "minimum_group_rows": PHASE5B_MIXED_MIN_GROUP_ROWS,
            "eligible_groups_from_full_development": eligible_groups,
            "eligible_rows_from_full_development": eligible_rows,
            **values,
            "model_form": "one_way_random_intercept_method_of_moments_exploratory",
            "predictive_primary_claim": False,
            "causal_claim": False,
        })
    return group_table, pd.DataFrame(rows)


def association_matrix_v01(associations: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    features = list(features)
    matrix = pd.DataFrame(np.eye(len(features)), index=features, columns=features, dtype=float)
    for row in associations.itertuples(index=False):
        matrix.loc[str(row.feature_left), str(row.feature_right)] = float(row.absolute_association)
        matrix.loc[str(row.feature_right), str(row.feature_left)] = float(row.absolute_association)
    return matrix


def clustered_feature_order_v01(matrix: pd.DataFrame) -> list[str]:
    if len(matrix) <= 2:
        return list(matrix.index)
    distance = 1.0 - np.clip(matrix.to_numpy(dtype=float), 0.0, 1.0)
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    linkage = hierarchy.linkage(condensed, method="average")
    order = hierarchy.leaves_list(linkage)
    return [str(matrix.index[i]) for i in order]


def phase5b_analysis_protocol_v01() -> dict:
    return {
        "phase": PHASE5B_V01_VERSION,
        "analysis_status": "development_only_diagnostics_before_model_v2_candidate_competition",
        "development_years": "1970-2018",
        "historical_benchmark_2019_2023_access_for_analysis": False,
        "model_v2_candidate_selection_performed": False,
        "crossfit_reference": "M0 exact frozen Phase 2B V1 HGB specifications only",
        "crossfit_temporal_folds": 5,
        "crossfit_predictive_estimator_fits": 15,
        "bootstrap_replicates": PHASE5B_BOOTSTRAP_REPLICATES,
        "random_seed": PHASE5B_RANDOM_SEED,
        "rarity_neighbors": PHASE5B_RARITY_NEIGHBORS,
        "rarity_encoding": "fold_local_target_free_category_frequency_rarity_plus_standardized_numeric",
        "rare_category_min_training_rows": PHASE5B_MIN_RARE_CATEGORY_COUNT,
        "redundancy_absolute_association_threshold": PHASE5B_REDUNDANCY_THRESHOLD,
        "subgroup_min_rows": PHASE5B_SUBGROUP_MIN_ROWS,
        "language_subgroup_min_rows": PHASE5B_LANGUAGE_MIN_ROWS,
        "mixed_effects_grouping_factor": "distributor",
        "mixed_effects_min_group_rows": PHASE5B_MIXED_MIN_GROUP_ROWS,
        "mixed_effects_min_groups": PHASE5B_MIXED_MIN_GROUPS,
        "mixed_effects_min_total_eligible_rows": PHASE5B_MIXED_MIN_ROWS,
        "interaction_formal_outcome": "continuous audience-minus-critic score_gap",
        "interaction_temporal_utility_metric": "held-out MAE delta reduced-main-effects minus full-interaction",
        "interaction_screen_multiplicity": "Benjamini-Hochberg FDR across fold-local interaction tests",
        "interaction_full_development_followup_multiplicity": "Holm across seven predeclared families",
        "subgroup_omnibus_multiplicity": "Benjamini-Hochberg FDR",
        "subgroup_pairwise_multiplicity": "Holm within task and subgroup dimension",
        "influence_scope": "classical OLS core37 companion only; never labeled HGB influence",
        "covariate_adjusted_claim_scope": "associational noncausal",
        "reception_atlas_executed": False,
        "next_stage": "Phase_5C_candidate_model_competition_under_frozen_Phase5A_design_and_Phase5B_diagnostics",
    }

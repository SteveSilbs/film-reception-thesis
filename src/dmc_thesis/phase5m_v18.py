from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hash_manifest(root: Path, manifest_path: Path) -> None:
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = obj.get("files", {})
    if not files:
        raise RuntimeError(f"Hash manifest has no files mapping: {manifest_path}")
    for rel, meta in files.items():
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"Upstream file missing: {rel}")
        expected = meta["sha256"] if isinstance(meta, dict) else meta
        if sha256_file(p) != expected:
            raise AssertionError(f"Upstream hash mismatch: {rel}")


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.casefold().eq("true")


def bh_adjust(pvalues: Iterable[float]) -> np.ndarray:
    p = np.asarray(list(pvalues), dtype=float)
    out = np.full(len(p), np.nan)
    idx = np.where(np.isfinite(p))[0]
    if not len(idx):
        return out
    pv = p[idx]
    order = np.argsort(pv)
    ranked = pv[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.minimum(q, 1.0)
    restored = np.empty_like(q)
    restored[order] = q
    out[idx] = restored
    return out


def categorical_dummies(
    s: pd.Series,
    *,
    levels: list[str],
    reference: str,
    prefix: str,
    missing_level: str | None = None,
) -> pd.DataFrame:
    vals = s.astype("string")
    if missing_level is not None:
        vals = vals.fillna(missing_level)
        levels = list(levels)
        if missing_level not in levels:
            levels = levels + [missing_level]
    observed = set(vals.dropna().astype(str).unique())
    unexpected = sorted(observed - set(levels))
    if unexpected:
        raise ValueError(
            f"Unexpected {prefix} levels not frozen upstream: {unexpected[:20]}"
        )
    if reference not in levels:
        raise ValueError(f"Reference level {reference!r} not in frozen levels.")
    out = {}
    for lev in levels:
        if lev == reference:
            continue
        out[f"{prefix}{lev}"] = vals.eq(lev).astype(float)
    return pd.DataFrame(out, index=s.index)


def experience_age_design(
    df: pd.DataFrame,
    *,
    experience_categories: list[str],
    experience_reference: str,
    age_bands: list[str],
    age_reference: str,
) -> pd.DataFrame:
    exp = categorical_dummies(
        df["experience_stage"],
        levels=experience_categories,
        reference=experience_reference,
        prefix="experience__",
    )
    age = categorical_dummies(
        df["age_band"],
        levels=age_bands,
        reference=age_reference,
        prefix="ageband__",
    )
    exp = exp.rename(columns={
        "experience__novice": "novice",
        "experience__veteran": "veteran",
    })
    return pd.concat([exp, age], axis=1)


def core_project_mix_design(
    df: pd.DataFrame,
    *,
    frozen_spec: dict,
) -> pd.DataFrame:
    raw_core = list(frozen_spec["core_columns"])
    genre_cols = [c for c in raw_core if c.startswith("genre_")]
    runtime_cols = ["project_runtime_z", "project_runtime_z_sq"]
    language_cols = ["language_english", "language_missing"]
    team_cols = ["director_count", "writer_count", "principal_cast_count"]

    out = pd.DataFrame(index=df.index)
    for c in genre_cols + runtime_cols + language_cols + team_cols:
        if c not in df.columns:
            raise KeyError(f"Frozen core feature missing from v1.7 bridge: {c}")
        out[f"pmix__{c}"] = pd.to_numeric(df[c], errors="raise").astype(float)

    if "mpa_rating_group" not in df.columns:
        raise KeyError("mpa_rating_group missing from v1.7 bridge.")
    mpa_levels = [str(v) for v in frozen_spec["mpa_rating_levels"]]
    if not mpa_levels:
        raise RuntimeError("No frozen MPA rating levels.")
    mpa_reference = mpa_levels[0]
    mpa = categorical_dummies(
        df["mpa_rating_group"],
        levels=mpa_levels,
        reference=mpa_reference,
        prefix="pmix__mpa__",
        missing_level="__MISSING__",
    )
    out = pd.concat([out, mpa], axis=1)
    return out


def extended_project_mix_design(
    df: pd.DataFrame,
    *,
    frozen_spec: dict,
) -> pd.DataFrame:
    core = core_project_mix_design(df, frozen_spec=frozen_spec)

    dist_levels = [str(v) for v in frozen_spec["top_distributors"]]
    other = str(frozen_spec["distributor_other_level"])
    missing = str(frozen_spec["distributor_missing_level"])
    dist_levels = dist_levels + [other, missing]
    reference = other

    dist = categorical_dummies(
        df["project_distributor_group"],
        levels=dist_levels,
        reference=reference,
        prefix="pmix__distributor__",
    )

    extra = pd.DataFrame(index=df.index)
    extra["pmix__project_company_count_log1p"] = pd.to_numeric(
        df["project_company_count_log1p"], errors="raise"
    ).astype(float)
    extra["pmix__project_company_count_missing"] = pd.to_numeric(
        df["project_company_count_missing"], errors="raise"
    ).astype(float)
    return pd.concat([core, dist, extra], axis=1)


def _demean_once(arr: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    out = arr.copy()
    counts = np.bincount(codes, minlength=n_groups).astype(float)
    counts[counts == 0] = np.nan
    for j in range(arr.shape[1]):
        sums = np.bincount(codes, weights=arr[:, j], minlength=n_groups)
        out[:, j] -= (sums / counts)[codes]
    return out


def two_way_demean(
    arr,
    group1,
    group2,
    *,
    tol: float = 1e-10,
    max_iter: int = 10000,
):
    x = np.asarray(arr, dtype=float).copy()
    if x.ndim == 1:
        x = x[:, None]
    g1, _ = pd.factorize(group1, sort=True)
    g2, _ = pd.factorize(group2, sort=True)
    if (g1 < 0).any() or (g2 < 0).any():
        raise ValueError("Fixed-effect grouping contains missing values.")

    last = np.inf
    for it in range(1, max_iter + 1):
        old = x.copy()
        x = _demean_once(x, g1, int(g1.max()) + 1)
        x = _demean_once(x, g2, int(g2.max()) + 1)
        last = float(np.max(np.abs(x - old))) if x.size else 0.0
        if last < tol:
            return x, it, last
    raise RuntimeError(
        f"Two-way demeaning failed after {max_iter} iterations; last={last:.3e}"
    )


def fit_fe_model(
    df: pd.DataFrame,
    *,
    outcome: str,
    design: pd.DataFrame,
    focal_term: str,
    tol: float,
    max_iter: int,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    import statsmodels.api as sm

    required = [outcome, "person_id", "release_year", "film_key"]
    use = df[required].copy().join(design)
    if use.isna().any().any():
        bad = use.columns[use.isna().any()].tolist()
        raise RuntimeError(
            f"{outcome}: frozen same-sample design contains missing values: {bad}"
        )

    y = pd.to_numeric(use[outcome], errors="raise").to_numpy(float)
    X = use[list(design.columns)].astype(float).to_numpy()
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(X)):
        raise RuntimeError("Non-finite outcome/design value.")

    residualized, iters, delta = two_way_demean(
        np.column_stack([y, X]),
        use["person_id"].astype(str).to_numpy(),
        use["release_year"].astype(str).to_numpy(),
        tol=tol,
        max_iter=max_iter,
    )
    yr = residualized[:, 0]
    Xr = residualized[:, 1:]
    cols = list(design.columns)

    # Drop only columns fully absorbed by creator/year FE.
    var = np.var(Xr, axis=0)
    keep = var > 1e-14
    kept = [c for c, k in zip(cols, keep) if k]
    dropped_absorbed = [c for c, k in zip(cols, keep) if not k]
    if focal_term in dropped_absorbed:
        raise RuntimeError(f"Focal term {focal_term} was fully absorbed.")
    Xr = Xr[:, keep]

    rank = int(np.linalg.matrix_rank(Xr))
    if rank != Xr.shape[1]:
        raise RuntimeError(
            f"Residualized design rank deficient: rank={rank}, columns={Xr.shape[1]}"
        )

    creator_codes, creators = pd.factorize(use["person_id"].astype(str), sort=True)
    film_codes, films = pd.factorize(use["film_key"].astype(str), sort=True)
    groups = np.column_stack([creator_codes, film_codes])

    fit = sm.OLS(yr, Xr, hasconst=False).fit(
        cov_type="cluster",
        cov_kwds={
            "groups": groups,
            "use_correction": True,
            "df_correction": True,
        },
    )
    ci = np.asarray(fit.conf_int(alpha=0.05))
    ysd = float(np.std(y, ddof=1))

    rows = []
    for i, term in enumerate(kept):
        rows.append({
            "term": term,
            "estimate": float(fit.params[i]),
            "std_error": float(fit.bse[i]),
            "t_value": float(fit.tvalues[i]),
            "p_value": float(fit.pvalues[i]),
            "ci95_low": float(ci[i, 0]),
            "ci95_high": float(ci[i, 1]),
            "effect_sd_units": (
                float(fit.params[i] / ysd) if ysd > 0 else np.nan
            ),
        })

    diag = {
        "n_rows": int(len(use)),
        "n_creators": int(len(creators)),
        "n_films": int(len(films)),
        "n_release_years": int(use["release_year"].nunique()),
        "outcome_mean": float(np.mean(y)),
        "outcome_sd": ysd,
        "design_columns_before_absorption": int(len(cols)),
        "design_columns_retained": int(len(kept)),
        "design_rank": rank,
        "dropped_fully_absorbed_terms": "|".join(dropped_absorbed),
        "demean_iterations": int(iters),
        "demean_last_max_change": float(delta),
    }

    audit = pd.DataFrame({
        "term": cols,
        "fully_absorbed": [not bool(k) for k in keep],
        "retained": [bool(k) for k in keep],
        "is_focal": [c == focal_term for c in cols],
    })
    return pd.DataFrame(rows), diag, audit


def attenuation_percent(base: float, adjusted: float) -> float:
    if not np.isfinite(base) or not np.isfinite(adjusted) or abs(base) < 1e-12:
        return np.nan
    return 100.0 * (base - adjusted) / abs(base)

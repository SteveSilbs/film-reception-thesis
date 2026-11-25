from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

PHASE5I_V01_VERSION = "tier4_director_career_case_studies_v0.1"
EXPECTED_FILM_ROWS = 13_180
MIN_STAGE_FILMS = 3
ROLLING_WINDOW = 5

CASE_REGISTRY = (
    ("Steven Spielberg", ("nm0000229",)),
    ("Martin Scorsese", ("nm0000217",)),
    ("Christopher Nolan", ("nm0634240",)),
    ("Coen Brothers", ("nm0001054", "nm0001053")),
    ("Woody Allen", ("nm0000095",)),
    ("Ridley Scott", ("nm0000631",)),
    ("Tony Scott", ("nm0001716",)),
    ("Kevin Smith", ("nm0003620",)),
    ("Wes Anderson", ("nm0027572",)),
    ("Paul Thomas Anderson", ("nm0000759",)),
    ("Paul W.S. Anderson", ("nm0027271",)),
    ("Paul Verhoeven", ("nm0000682",)),
    ("David Fincher", ("nm0000399",)),
    ("Kathryn Bigelow", ("nm0000941",)),
    ("James Cameron", ("nm0000116",)),
    ("Sam Raimi", ("nm0000600",)),
    ("John Carpenter", ("nm0000118",)),
    ("Wes Craven", ("nm0000127",)),
    ("Mel Brooks", ("nm0000316",)),
    ("David Cronenberg", ("nm0000343",)),
    ("M. Night Shyamalan", ("nm0796117",)),
)
CASE_ORDER = {name: i + 1 for i, (name, _) in enumerate(CASE_REGISTRY)}
ID_TO_CASE = {pid: case for case, ids in CASE_REGISTRY for pid in ids}

BRIDGE_REQUIRED = {"film_id", "entity_type", "entity_id", "entity_name"}
META_REQUIRED = {"film_id", "title", "release_year"}
OUTCOME_REQUIRED = {"film_id", "critic_score", "audience_score", "score_gap"}


@dataclass(frozen=True)
class DirectorAudit:
    case_studies: int
    underlying_identities: int
    resolved_identities: int
    trajectory_rows: int


def frozen_identity_registry_v01() -> pd.DataFrame:
    rows = []
    for case, ids in CASE_REGISTRY:
        for pid in ids:
            rows.append({
                "case_order": CASE_ORDER[case],
                "case_study": case,
                "entity_id": pid,
                "combined_case": bool(len(ids) > 1),
            })
    return pd.DataFrame(rows)


def _require_columns(df: pd.DataFrame, req: set[str], label: str) -> None:
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Phase 5I {label} missing columns: {sorted(missing)}")


def _rho(x: pd.Series, y: pd.Series) -> float:
    z = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(z) < 3 or z["x"].nunique() < 2 or z["y"].nunique() < 2:
        return np.nan
    return float(z["x"].corr(z["y"], method="spearman"))


def _stage_labels(n: int) -> list[str]:
    if n <= 0:
        return []
    # array_split-equivalent sizes, putting any remainder in earlier stages.
    base, rem = divmod(n, 3)
    sizes = [base + (1 if i < rem else 0) for i in range(3)]
    labels = []
    for label, size in zip(("early", "middle", "late"), sizes):
        labels.extend([label] * size)
    return labels


def build_director_trajectory_v01(
    bridge: pd.DataFrame,
    metadata: pd.DataFrame,
    outcomes: pd.DataFrame,
    *,
    expected_film_rows: int = EXPECTED_FILM_ROWS,
) -> tuple[pd.DataFrame, pd.DataFrame, DirectorAudit]:
    _require_columns(bridge, BRIDGE_REQUIRED, "bridge")
    _require_columns(metadata, META_REQUIRED, "metadata")
    _require_columns(outcomes, OUTCOME_REQUIRED, "outcomes")

    for label, df in (("metadata", metadata), ("outcomes", outcomes)):
        if df["film_id"].isna().any() or df["film_id"].astype(str).duplicated().any():
            raise ValueError(f"Phase 5I {label} requires unique non-null film_id values")
        if len(df) != expected_film_rows:
            raise ValueError(f"Phase 5I {label} requires exactly {expected_film_rows:,} frozen film rows")

    b = bridge.loc[bridge["entity_type"].astype(str).eq("director")].copy()
    b["film_id"] = b["film_id"].astype(str)
    b["entity_id"] = b["entity_id"].astype(str)
    present = set(b["entity_id"])
    expected_ids = set(ID_TO_CASE)
    missing_ids = sorted(expected_ids - present)
    if missing_ids:
        raise ValueError(f"Phase 5I frozen director identities unresolved in bridge: {missing_ids}")

    id_audit = frozen_identity_registry_v01()
    counts = b.loc[b["entity_id"].isin(expected_ids)].groupby("entity_id")["film_id"].nunique()
    id_audit["bridge_unique_film_count"] = id_audit["entity_id"].map(counts).fillna(0).astype(int)
    names = b.loc[b["entity_id"].isin(expected_ids)].drop_duplicates("entity_id").set_index("entity_id")["entity_name"]
    id_audit["stored_entity_name"] = id_audit["entity_id"].map(names).fillna("")
    id_audit["identity_resolved"] = id_audit["bridge_unique_film_count"].gt(0)

    selected = b.loc[b["entity_id"].isin(expected_ids), ["film_id", "entity_id"]].copy()
    selected["case_study"] = selected["entity_id"].map(ID_TO_CASE)
    # This is the critical Coen guardrail: case-film membership is deduplicated after unioning identities.
    selected = selected.drop_duplicates(["case_study", "film_id"], keep="first")

    m = metadata[list(META_REQUIRED)].copy()
    o = outcomes[list(OUTCOME_REQUIRED)].copy()
    m["film_id"] = m["film_id"].astype(str)
    o["film_id"] = o["film_id"].astype(str)
    if set(m["film_id"]) != set(o["film_id"]):
        raise ValueError("Phase 5I metadata/outcome film universes differ")
    f = m.merge(o, on="film_id", validate="one_to_one")
    for c in ["release_year", "critic_score", "audience_score", "score_gap"]:
        f[c] = pd.to_numeric(f[c], errors="coerce")
    if f[["release_year", "critic_score", "audience_score", "score_gap"]].isna().any().any():
        raise ValueError("Phase 5I requires complete release year and reception outcomes")
    if not np.allclose(f["audience_score"] - f["critic_score"], f["score_gap"], atol=1e-9):
        raise ValueError("Phase 5I score_gap is inconsistent with audience minus critic score")

    t = selected.merge(f, on="film_id", how="left", validate="many_to_one")
    if t["release_year"].isna().any():
        raise ValueError("Phase 5I director bridge includes film IDs absent from frozen film universe")
    t["case_order"] = t["case_study"].map(CASE_ORDER).astype(int)
    t["absolute_gap"] = t["score_gap"].abs()
    t["gap_direction"] = np.where(t["score_gap"] > 0, "audience_higher", np.where(t["score_gap"] < 0, "critic_higher", "aligned"))
    t = t.sort_values(["case_order", "release_year", "film_id"], kind="stable").reset_index(drop=True)

    out = []
    for case, g0 in t.groupby("case_study", sort=False):
        g = g0.copy().sort_values(["release_year", "film_id"], kind="stable").reset_index(drop=True)
        n = len(g)
        g["career_film_index"] = np.arange(1, n + 1)
        g["relative_career_position"] = 0.5 if n == 1 else (g["career_film_index"] - 1) / (n - 1)
        g["career_stage"] = _stage_labels(n)
        stage_counts = g["career_stage"].value_counts()
        supported = all(int(stage_counts.get(s, 0)) >= MIN_STAGE_FILMS for s in ("early", "middle", "late"))
        g["three_stage_comparison_supported"] = bool(supported)
        for col in ("critic_score", "audience_score", "score_gap", "absolute_gap"):
            g[f"rolling5_{col}_median"] = g[col].rolling(ROLLING_WINDOW, center=True, min_periods=3).median()
        out.append(g)
    traj = pd.concat(out, ignore_index=True).sort_values(["case_order", "career_film_index"], kind="stable").reset_index(drop=True)
    audit = DirectorAudit(len(CASE_REGISTRY), len(ID_TO_CASE), int(id_audit["identity_resolved"].sum()), len(traj))
    return traj, id_audit.sort_values(["case_order", "entity_id"], kind="stable").reset_index(drop=True), audit


def career_stage_summary_v01(trajectory: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, stage), g in trajectory.groupby(["case_study", "career_stage"], sort=False):
        rows.append({
            "case_order": CASE_ORDER[case], "case_study": case, "career_stage": stage,
            "film_count": int(len(g)), "three_stage_comparison_supported": bool(g["three_stage_comparison_supported"].iloc[0]),
            "critic_mean": float(g["critic_score"].mean()), "critic_median": float(g["critic_score"].median()),
            "audience_mean": float(g["audience_score"].mean()), "audience_median": float(g["audience_score"].median()),
            "gap_mean": float(g["score_gap"].mean()), "gap_median": float(g["score_gap"].median()),
            "absolute_gap_mean": float(g["absolute_gap"].mean()), "absolute_gap_median": float(g["absolute_gap"].median()),
        })
    return pd.DataFrame(rows).sort_values(["case_order", "career_stage"], key=lambda s: s.map({"early":0,"middle":1,"late":2}) if s.name=="career_stage" else s, kind="stable").reset_index(drop=True)


def director_career_summary_v01(trajectory: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case, g in trajectory.groupby("case_study", sort=False):
        g = g.sort_values("career_film_index")
        supported = bool(g["three_stage_comparison_supported"].iloc[0])
        early = g[g["career_stage"].eq("early")]
        late = g[g["career_stage"].eq("late")]
        def delta(col: str):
            return float(late[col].median() - early[col].median()) if supported else np.nan
        critic_delta = delta("critic_score")
        audience_delta = delta("audience_score")
        rows.append({
            "case_order": CASE_ORDER[case], "case_study": case, "film_count": int(len(g)),
            "first_release_year": int(g["release_year"].min()), "last_release_year": int(g["release_year"].max()),
            "three_stage_comparison_supported": supported,
            "critic_mean": float(g["critic_score"].mean()), "critic_median": float(g["critic_score"].median()),
            "audience_mean": float(g["audience_score"].mean()), "audience_median": float(g["audience_score"].median()),
            "gap_mean": float(g["score_gap"].mean()), "gap_median": float(g["score_gap"].median()),
            "absolute_gap_mean": float(g["absolute_gap"].mean()), "absolute_gap_median": float(g["absolute_gap"].median()),
            "critic_sd": float(g["critic_score"].std(ddof=1)) if len(g)>1 else np.nan,
            "audience_sd": float(g["audience_score"].std(ddof=1)) if len(g)>1 else np.nan,
            "gap_sd": float(g["score_gap"].std(ddof=1)) if len(g)>1 else np.nan,
            "audience_higher_share": float((g["score_gap"]>0).mean()), "critic_higher_share": float((g["score_gap"]<0).mean()),
            "rho_career_critic": _rho(g["relative_career_position"], g["critic_score"]),
            "rho_career_audience": _rho(g["relative_career_position"], g["audience_score"]),
            "rho_career_gap": _rho(g["relative_career_position"], g["score_gap"]),
            "rho_career_absolute_gap": _rho(g["relative_career_position"], g["absolute_gap"]),
            "early_to_late_critic_median_change": critic_delta,
            "early_to_late_audience_median_change": audience_delta,
            "early_to_late_gap_median_change": delta("score_gap"),
            "early_to_late_absolute_gap_median_change": delta("absolute_gap"),
            "trajectory_direction": _trajectory_direction(critic_delta, audience_delta, supported),
        })
    return pd.DataFrame(rows).sort_values("case_order", kind="stable").reset_index(drop=True)


def _trajectory_direction(critic_delta: float, audience_delta: float, supported: bool) -> str:
    if not supported or pd.isna(critic_delta) or pd.isna(audience_delta):
        return "three_stage_insufficient_support"
    eps = 2.0
    c = "up" if critic_delta > eps else "down" if critic_delta < -eps else "flat"
    a = "up" if audience_delta > eps else "down" if audience_delta < -eps else "flat"
    return f"critic_{c}__audience_{a}"

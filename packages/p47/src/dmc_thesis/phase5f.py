from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

PHASE5F_V01_VERSION = "tier1_entity_reception_synthesis_v0.1"
ENTITY_TYPES = ("actor", "writer", "director", "genre", "production_company")
RANKING_FAMILIES = ("divisiveness", "highest_joint_reception", "lowest_joint_reception")
TOP_N = 10

REQUIRED_COLUMNS = {
    "entity_type", "entity_id", "entity_name", "entity_source", "film_count",
    "mean_critic_score", "mean_audience_score", "mean_signed_gap", "mean_absolute_gap",
    "adjusted_mean_absolute_gap", "adjusted_joint_mean_score", "adjusted_joint_min_score",
    "divisiveness_rank", "highest_joint_rank", "lowest_joint_rank",
    "bootstrap_top10_divisiveness_probability", "bootstrap_top10_high_probability",
    "bootstrap_bottom10_probability", "principal_support_eligible",
}

@dataclass(frozen=True)
class Tier1Audit:
    entity_rows: int
    entity_types: int
    principal_support_eligible_rows: int


def validate_phase5f_input_v01(rankings: pd.DataFrame) -> Tier1Audit:
    missing = REQUIRED_COLUMNS - set(rankings.columns)
    if missing:
        raise ValueError(f"Phase 5F rankings missing columns: {sorted(missing)}")
    if rankings.empty:
        raise ValueError("Phase 5F rankings are empty")
    observed_types = set(rankings["entity_type"].astype(str))
    if observed_types != set(ENTITY_TYPES):
        raise ValueError(f"Phase 5F entity types differ from frozen Phase 5E-R types: {sorted(observed_types)}")
    if rankings.duplicated(["entity_type", "entity_id"]).any():
        raise ValueError("Phase 5F rankings contain duplicate entity_type/entity_id rows")
    if not rankings["principal_support_eligible"].astype(bool).all():
        raise ValueError("Phase 5F requires the Phase 5E-R principal-support-eligible ranking table")
    for col in ["mean_critic_score", "mean_audience_score"]:
        vals = pd.to_numeric(rankings[col], errors="coerce")
        if vals.isna().any() or not vals.between(0, 100, inclusive="both").all():
            raise ValueError(f"Phase 5F {col} contains invalid values")
    for et in ENTITY_TYPES:
        work = rankings.loc[rankings["entity_type"].eq(et)]
        if work.empty:
            raise ValueError(f"Phase 5F has no rows for {et}")
        for col in ["divisiveness_rank", "highest_joint_rank", "lowest_joint_rank"]:
            ranks = pd.to_numeric(work[col], errors="raise")
            if int(ranks.min()) != 1:
                raise ValueError(f"Phase 5F {et} {col} lacks rank 1")
    return Tier1Audit(
        entity_rows=int(len(rankings)),
        entity_types=len(observed_types),
        principal_support_eligible_rows=int(rankings["principal_support_eligible"].astype(bool).sum()),
    )


def reception_map_data_v01(rankings: pd.DataFrame) -> pd.DataFrame:
    validate_phase5f_input_v01(rankings)
    cols = [
        "entity_type", "entity_id", "entity_name", "entity_source", "film_count",
        "mean_critic_score", "mean_audience_score", "mean_signed_gap",
        "divisiveness_rank", "highest_joint_rank", "lowest_joint_rank",
    ]
    out = rankings[cols].copy()
    out["audience_minus_critic_mean"] = out["mean_audience_score"] - out["mean_critic_score"]
    if not np.allclose(out["audience_minus_critic_mean"], pd.to_numeric(out["mean_signed_gap"]), atol=1e-9):
        raise ValueError("Phase 5F raw mean score difference does not match Phase 5E-R mean_signed_gap")
    gap = out["audience_minus_critic_mean"]
    out["mean_reception_direction"] = np.select(
        [gap > 0, gap < 0], ["audience_higher", "critic_higher"], default="exact_parity"
    )
    out["headline_label"] = (
        pd.to_numeric(out["divisiveness_rank"]).le(5)
        | pd.to_numeric(out["highest_joint_rank"]).le(5)
        | pd.to_numeric(out["lowest_joint_rank"]).le(5)
    )
    return out.sort_values(["entity_type", "entity_name", "entity_id"], kind="stable").reset_index(drop=True)


def top10_rankings_v01(rankings: pd.DataFrame, top_n: int = TOP_N) -> pd.DataFrame:
    validate_phase5f_input_v01(rankings)
    specs = [
        ("divisiveness", "divisiveness_rank", "adjusted_mean_absolute_gap", "bootstrap_top10_divisiveness_probability"),
        ("highest_joint_reception", "highest_joint_rank", "adjusted_joint_min_score", "bootstrap_top10_high_probability"),
        ("lowest_joint_reception", "lowest_joint_rank", "adjusted_joint_mean_score", "bootstrap_bottom10_probability"),
    ]
    parts = []
    for et in ENTITY_TYPES:
        work = rankings.loc[rankings["entity_type"].eq(et)].copy()
        for family, rank_col, metric_col, prob_col in specs:
            temp = work.sort_values([rank_col, "entity_name", "entity_id"], kind="stable").head(top_n).copy()
            keep = temp[[
                "entity_type", "entity_id", "entity_name", "film_count",
                "mean_critic_score", "mean_audience_score", "mean_signed_gap",
                rank_col, metric_col, prob_col,
            ]].copy()
            keep.insert(1, "ranking_family", family)
            keep = keep.rename(columns={rank_col: "rank", metric_col: "ranking_metric_value", prob_col: "bootstrap_top10_probability"})
            parts.append(keep)
    out = pd.concat(parts, ignore_index=True)
    out["rank"] = pd.to_numeric(out["rank"], errors="raise").astype(int)
    return out


def rank1_champions_v01(top10: pd.DataFrame) -> pd.DataFrame:
    required = {"entity_type", "ranking_family", "rank"}
    if required - set(top10.columns):
        raise ValueError("Phase 5F top-10 table missing rank fields")
    out = top10.loc[pd.to_numeric(top10["rank"]).eq(1)].copy()
    expected = {(e, f) for e in ENTITY_TYPES for f in RANKING_FAMILIES}
    observed = set(zip(out["entity_type"].astype(str), out["ranking_family"].astype(str)))
    if observed != expected:
        raise ValueError("Phase 5F rank-1 champion coverage is incomplete")
    return out.sort_values(["ranking_family", "entity_type", "entity_name"], kind="stable").reset_index(drop=True)


def entity_type_summary_v01(rankings: pd.DataFrame) -> pd.DataFrame:
    validate_phase5f_input_v01(rankings)
    work = rankings.copy()
    work["audience_minus_critic_mean"] = pd.to_numeric(work["mean_audience_score"]) - pd.to_numeric(work["mean_critic_score"])
    rows = []
    for et in ENTITY_TYPES:
        d = work.loc[work["entity_type"].eq(et)]
        rows.append({
            "entity_type": et,
            "eligible_entities": int(len(d)),
            "median_film_count": float(pd.to_numeric(d["film_count"]).median()),
            "mean_entity_critic_score": float(pd.to_numeric(d["mean_critic_score"]).mean()),
            "mean_entity_audience_score": float(pd.to_numeric(d["mean_audience_score"]).mean()),
            "share_entities_audience_mean_higher": float((d["audience_minus_critic_mean"] > 0).mean()),
            "share_entities_critic_mean_higher": float((d["audience_minus_critic_mean"] < 0).mean()),
        })
    return pd.DataFrame(rows)

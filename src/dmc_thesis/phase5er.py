from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

PHASE5ER_V01_VERSION = "post_freeze_reception_divisiveness_atlas_v0.1"
PHASE5ER_EXPECTED_ROWS = 13_180
PHASE5ER_BOOTSTRAP_REPLICATES = 1000
PHASE5ER_RANDOM_SEED = 853
PHASE5ER_SHRINKAGE_PRIOR_STRENGTH = 10.0
PHASE5ER_TOP_N = 15

SUPPORT_THRESHOLDS = {
    "actor": 5,
    "genre": 25,
    "writer": 4,
    "director": 4,
    "production_company": 5,
}

SENSITIVITY_THRESHOLDS = {
    "actor": (3, 5, 10, 20),
    "genre": (10, 25, 50, 100),
    "writer": (3, 4, 8, 15),
    "director": (3, 4, 8, 15),
    "production_company": (3, 5, 10, 20),
}

ERA_BINS = (
    (1970, 1989, "1970-1989"),
    (1990, 1999, "1990-1999"),
    (2000, 2009, "2000-2009"),
    (2010, 2018, "2010-2018"),
    (2019, 2023, "2019-2023"),
)


@dataclass(frozen=True)
class AtlasInputAudit:
    corpus_rows: int
    person_link_rows: int
    person_link_unique_rows: int
    person_link_duplicate_rows_removed: int
    production_company_link_rows: int
    production_company_film_coverage: int


def _clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _split_pipe(value: object) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for token in text.split("|"):
        token = token.strip()
        key = token.casefold()
        if token and key not in seen:
            seen.add(key)
            out.append(token)
    return out


def era_label_v01(year: int | float) -> str:
    y = int(year)
    for lo, hi, label in ERA_BINS:
        if lo <= y <= hi:
            return label
    raise ValueError(f"Phase 5E-R release year outside frozen 1970-2023 corpus: {y}")



def normalize_person_links_v01(person_links: pd.DataFrame) -> pd.DataFrame:
    """Return the canonical one-row-per-film/person/role bridge used by Phase 5E-R.

    Phase 1A can legitimately contain repeated rows for the same person and role on a
    film (for example, repeated IMDb crew/principal credit records). Phase 1B already
    canonicalizes the same handoff with ``drop_duplicates([film_id, person_id,
    credit_role], keep="first")`` before person-level feature construction. The Atlas
    follows that established project convention rather than treating those source-level
    repetitions as independent films/credits or as a fatal data-quality error.
    """
    required = {"film_id", "person_id", "person_name", "credit_role"}
    missing = required - set(person_links.columns)
    if missing:
        raise ValueError(f"Phase 5E-R person links missing columns: {sorted(missing)}")
    links = person_links.copy()
    for col in ["film_id", "person_id", "credit_role"]:
        links[col] = links[col].astype(str).str.strip()
    if links[["film_id", "person_id", "credit_role"]].eq("").any().any():
        raise ValueError("Phase 5E-R person links contain blank film/person/role keys")
    # Keep the first row exactly as Phase 1B does. Phase 1A is already deterministically
    # sorted, so this is reproducible and preserves the canonical name metadata attached
    # to that person ID.
    return links.drop_duplicates(["film_id", "person_id", "credit_role"], keep="first").reset_index(drop=True)

def validate_phase5er_inputs_v01(
    metadata: pd.DataFrame,
    outcomes: pd.DataFrame,
    person_links: pd.DataFrame,
    production_company_links: pd.DataFrame,
) -> AtlasInputAudit:
    meta_required = {"film_id", "release_year", "genres_rt"}
    outcome_required = {"film_id", "critic_score", "audience_score", "score_gap"}
    person_required = {"film_id", "person_id", "person_name", "credit_role"}
    company_required = {"film_id", "tmdb_company_id", "production_company_name"}
    for frame, required, label in [
        (metadata, meta_required, "metadata"),
        (outcomes, outcome_required, "outcomes"),
        (person_links, person_required, "person links"),
        (production_company_links, company_required, "production-company links"),
    ]:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Phase 5E-R {label} missing columns: {sorted(missing)}")
    if len(metadata) != PHASE5ER_EXPECTED_ROWS or len(outcomes) != PHASE5ER_EXPECTED_ROWS:
        raise ValueError("Phase 5E-R requires the canonical 13,180-film metadata and outcome handoffs")
    if metadata["film_id"].duplicated().any() or outcomes["film_id"].duplicated().any():
        raise ValueError("Phase 5E-R metadata/outcomes must be unique by film_id")
    if set(metadata["film_id"].astype(str)) != set(outcomes["film_id"].astype(str)):
        raise ValueError("Phase 5E-R metadata/outcome film universes differ")
    for col in ["critic_score", "audience_score", "score_gap"]:
        vals = pd.to_numeric(outcomes[col], errors="coerce")
        if vals.isna().any():
            raise ValueError(f"Phase 5E-R outcomes contain missing/non-numeric {col}")
    years = pd.to_numeric(metadata["release_year"], errors="coerce")
    if years.isna().any() or not years.between(1970, 2023, inclusive="both").all():
        raise ValueError("Phase 5E-R metadata contains release years outside 1970-2023")
    normalized_person_links = normalize_person_links_v01(person_links)
    if production_company_links.duplicated(["film_id", "tmdb_company_id"]).any():
        raise ValueError("Phase 5E-R production-company links contain duplicate film/company rows")
    pc_coverage = int(production_company_links["film_id"].astype(str).nunique())
    if pc_coverage == 0:
        raise ValueError(
            "Phase 5E-R production-company enrichment has zero film coverage; distributor may not be substituted"
        )
    return AtlasInputAudit(
        corpus_rows=len(metadata),
        person_link_rows=len(person_links),
        person_link_unique_rows=len(normalized_person_links),
        person_link_duplicate_rows_removed=int(len(person_links) - len(normalized_person_links)),
        production_company_link_rows=len(production_company_links),
        production_company_film_coverage=pc_coverage,
    )


def film_outcome_frame_v01(metadata: pd.DataFrame, outcomes: pd.DataFrame) -> pd.DataFrame:
    meta = metadata[["film_id", "release_year", "genres_rt"]].copy()
    out = outcomes[["film_id", "critic_score", "audience_score", "score_gap"]].copy()
    df = meta.merge(out, on="film_id", how="inner", validate="one_to_one")
    df["film_id"] = df["film_id"].astype(str)
    df["release_year"] = pd.to_numeric(df["release_year"], errors="raise").astype(int)
    df["critic_score"] = pd.to_numeric(df["critic_score"], errors="raise").astype(float)
    df["audience_score"] = pd.to_numeric(df["audience_score"], errors="raise").astype(float)
    df["score_gap"] = pd.to_numeric(df["score_gap"], errors="raise").astype(float)
    derived = df["audience_score"] - df["critic_score"]
    if not np.allclose(derived, df["score_gap"], atol=1e-9):
        raise ValueError("Phase 5E-R stored score_gap differs from audience_score - critic_score")
    df["absolute_gap"] = df["score_gap"].abs()
    df["era"] = df["release_year"].map(era_label_v01)
    return df


def entity_film_bridge_v01(
    metadata: pd.DataFrame,
    person_links: pd.DataFrame,
    production_company_links: pd.DataFrame,
) -> pd.DataFrame:
    film_ids = set(metadata["film_id"].astype(str))
    rows: list[dict[str, object]] = []

    links = normalize_person_links_v01(person_links)
    links["film_id"] = links["film_id"].astype(str)
    links = links.loc[links["film_id"].isin(film_ids)]
    role_map = {"principal_cast": "actor", "writer": "writer", "director": "director"}
    for role, entity_type in role_map.items():
        work = links.loc[links["credit_role"].astype(str).eq(role)].copy()
        for rec in work[["film_id", "person_id", "person_name"]].itertuples(index=False):
            name = _clean_text(rec.person_name) or str(rec.person_id)
            rows.append({
                "film_id": str(rec.film_id),
                "entity_type": entity_type,
                "entity_id": str(rec.person_id),
                "entity_name": name,
                "entity_source": "IMDb_Phase1A_person_links",
            })

    for rec in metadata[["film_id", "genres_rt"]].itertuples(index=False):
        for genre in _split_pipe(rec.genres_rt):
            key = genre.casefold().replace(" ", "_")
            rows.append({
                "film_id": str(rec.film_id),
                "entity_type": "genre",
                "entity_id": f"genre::{key}",
                "entity_name": genre,
                "entity_source": "Rotten_Tomatoes_Phase1A_genres_rt",
            })

    companies = production_company_links.copy()
    companies["film_id"] = companies["film_id"].astype(str)
    companies = companies.loc[companies["film_id"].isin(film_ids)]
    for rec in companies[["film_id", "tmdb_company_id", "production_company_name"]].itertuples(index=False):
        name = _clean_text(rec.production_company_name)
        if not name:
            continue
        rows.append({
            "film_id": str(rec.film_id),
            "entity_type": "production_company",
            "entity_id": f"tmdb_company::{int(rec.tmdb_company_id)}",
            "entity_name": name,
            "entity_source": "TMDb_Phase5ER_post_freeze_enrichment",
        })

    bridge = pd.DataFrame(rows)
    if bridge.empty:
        raise ValueError("Phase 5E-R entity-film bridge is empty")
    bridge = bridge.drop_duplicates(["film_id", "entity_type", "entity_id"], keep="first")
    bridge = bridge.sort_values(["entity_type", "entity_name", "entity_id", "film_id"], kind="stable").reset_index(drop=True)
    expected_types = set(SUPPORT_THRESHOLDS)
    missing_types = expected_types - set(bridge["entity_type"])
    if missing_types:
        raise ValueError(f"Phase 5E-R entity-film bridge missing entity types: {sorted(missing_types)}")
    return bridge


def era_adjusted_film_scores_v01(films: pd.DataFrame) -> pd.DataFrame:
    df = films.copy()
    globals_ = {
        col: float(df[col].mean())
        for col in ["critic_score", "audience_score", "score_gap", "absolute_gap"]
    }
    era_means = df.groupby("era", observed=False)[list(globals_)].transform("mean")
    for col, global_mean in globals_.items():
        df[f"era_adjusted_{col}"] = df[col] - era_means[col] + global_mean
    return df


def _aggregate_base_v01(
    joined: pd.DataFrame,
    prior_strength: float,
    global_means: dict[str, float],
) -> pd.DataFrame:
    required_priors = {"critic_score", "audience_score", "absolute_gap"}
    if set(global_means) != required_priors:
        raise ValueError("Phase 5E-R shrinkage priors must contain complete-corpus critic, audience, and absolute-gap means")
    grouped = joined.groupby(["entity_type", "entity_id", "entity_name", "entity_source"], observed=False, sort=True)
    out = grouped.agg(
        film_count=("film_id", "nunique"),
        mean_critic_score=("critic_score", "mean"),
        mean_audience_score=("audience_score", "mean"),
        mean_signed_gap=("score_gap", "mean"),
        mean_absolute_gap=("absolute_gap", "mean"),
        median_absolute_gap=("absolute_gap", "median"),
        gap_sd=("score_gap", "std"),
        audience_higher_share=("score_gap", lambda x: float((x > 0).mean())),
        critic_higher_share=("score_gap", lambda x: float((x < 0).mean())),
        era_adjusted_mean_critic_score=("era_adjusted_critic_score", "mean"),
        era_adjusted_mean_audience_score=("era_adjusted_audience_score", "mean"),
        era_adjusted_mean_signed_gap=("era_adjusted_score_gap", "mean"),
        era_adjusted_mean_absolute_gap=("era_adjusted_absolute_gap", "mean"),
    ).reset_index()
    n = out["film_count"].astype(float)
    ps = float(prior_strength)
    out["adjusted_mean_critic_score"] = (n * out["mean_critic_score"] + ps * global_means["critic_score"]) / (n + ps)
    out["adjusted_mean_audience_score"] = (n * out["mean_audience_score"] + ps * global_means["audience_score"]) / (n + ps)
    out["adjusted_mean_absolute_gap"] = (n * out["mean_absolute_gap"] + ps * global_means["absolute_gap"]) / (n + ps)
    out["joint_mean_score"] = (out["mean_critic_score"] + out["mean_audience_score"]) / 2.0
    out["joint_min_score"] = out[["mean_critic_score", "mean_audience_score"]].min(axis=1)
    out["joint_max_score"] = out[["mean_critic_score", "mean_audience_score"]].max(axis=1)
    out["adjusted_joint_mean_score"] = (out["adjusted_mean_critic_score"] + out["adjusted_mean_audience_score"]) / 2.0
    out["adjusted_joint_min_score"] = out[["adjusted_mean_critic_score", "adjusted_mean_audience_score"]].min(axis=1)
    out["adjusted_joint_max_score"] = out[["adjusted_mean_critic_score", "adjusted_mean_audience_score"]].max(axis=1)
    out["era_adjusted_joint_mean_score"] = (out["era_adjusted_mean_critic_score"] + out["era_adjusted_mean_audience_score"]) / 2.0
    return out


def _bootstrap_entity_stats_v01(
    work: pd.DataFrame,
    entities: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
    prior_strength: float,
    global_means: dict[str, float],
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    entity_keys = list(zip(entities["entity_type"], entities["entity_id"]))
    lookup = {
        key: g[["critic_score", "audience_score", "absolute_gap"]].to_numpy(dtype=float)
        for key, g in work.groupby(["entity_type", "entity_id"], sort=False)
    }
    b_abs = np.empty((len(entity_keys), replicates), dtype=float)
    b_critic = np.empty_like(b_abs)
    b_audience = np.empty_like(b_abs)
    for i, key in enumerate(entity_keys):
        arr = lookup[key]
        n = len(arr)
        idx = rng.integers(0, n, size=(replicates, n))
        sampled = arr[idx]
        b_critic[i] = sampled[:, :, 0].mean(axis=1)
        b_audience[i] = sampled[:, :, 1].mean(axis=1)
        b_abs[i] = sampled[:, :, 2].mean(axis=1)

    film_counts = entities["film_count"].to_numpy(dtype=float)[:, None]
    ps = float(prior_strength)
    global_abs = float(global_means["absolute_gap"])
    global_critic = float(global_means["critic_score"])
    global_audience = float(global_means["audience_score"])
    adj_abs = (film_counts * b_abs + ps * global_abs) / (film_counts + ps)
    adj_c = (film_counts * b_critic + ps * global_critic) / (film_counts + ps)
    adj_a = (film_counts * b_audience + ps * global_audience) / (film_counts + ps)
    adj_joint_min = np.minimum(adj_c, adj_a)
    adj_joint_mean = (adj_c + adj_a) / 2.0

    top10_div = np.zeros(len(entity_keys), dtype=float)
    top10_high = np.zeros(len(entity_keys), dtype=float)
    bottom10_low = np.zeros(len(entity_keys), dtype=float)
    k = min(10, len(entity_keys))
    for j in range(replicates):
        top10_div[np.argpartition(-adj_abs[:, j], k - 1)[:k]] += 1
        top10_high[np.argpartition(-adj_joint_min[:, j], k - 1)[:k]] += 1
        bottom10_low[np.argpartition(adj_joint_mean[:, j], k - 1)[:k]] += 1

    return pd.DataFrame({
        "entity_type": entities["entity_type"].to_numpy(),
        "entity_id": entities["entity_id"].to_numpy(),
        "critic_score_ci_low": np.quantile(b_critic, 0.025, axis=1),
        "critic_score_ci_high": np.quantile(b_critic, 0.975, axis=1),
        "audience_score_ci_low": np.quantile(b_audience, 0.025, axis=1),
        "audience_score_ci_high": np.quantile(b_audience, 0.975, axis=1),
        "absolute_gap_ci_low": np.quantile(b_abs, 0.025, axis=1),
        "absolute_gap_ci_high": np.quantile(b_abs, 0.975, axis=1),
        "adjusted_absolute_gap_ci_low": np.quantile(adj_abs, 0.025, axis=1),
        "adjusted_absolute_gap_ci_high": np.quantile(adj_abs, 0.975, axis=1),
        "adjusted_joint_min_ci_low": np.quantile(adj_joint_min, 0.025, axis=1),
        "adjusted_joint_min_ci_high": np.quantile(adj_joint_min, 0.975, axis=1),
        "adjusted_joint_mean_ci_low": np.quantile(adj_joint_mean, 0.025, axis=1),
        "adjusted_joint_mean_ci_high": np.quantile(adj_joint_mean, 0.975, axis=1),
        "bootstrap_top10_divisiveness_probability": top10_div / replicates,
        "bootstrap_top10_high_probability": top10_high / replicates,
        "bootstrap_bottom10_probability": bottom10_low / replicates,
    })


def reception_rankings_v01(
    films: pd.DataFrame,
    bridge: pd.DataFrame,
    *,
    bootstrap_replicates: int = PHASE5ER_BOOTSTRAP_REPLICATES,
    seed: int = PHASE5ER_RANDOM_SEED,
    prior_strength: float = PHASE5ER_SHRINKAGE_PRIOR_STRENGTH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    films_adj = era_adjusted_film_scores_v01(films)
    joined = bridge.merge(films_adj, on="film_id", how="inner", validate="many_to_one")
    if joined.empty:
        raise ValueError("Phase 5E-R entity bridge did not join to film outcomes")
    global_means = {
        "critic_score": float(films_adj["critic_score"].mean()),
        "audience_score": float(films_adj["audience_score"].mean()),
        "absolute_gap": float(films_adj["absolute_gap"].mean()),
    }
    base = _aggregate_base_v01(joined, prior_strength, global_means)
    base["principal_support_threshold"] = base["entity_type"].map(SUPPORT_THRESHOLDS).astype(int)
    base["principal_support_eligible"] = base["film_count"] >= base["principal_support_threshold"]

    chunks: list[pd.DataFrame] = []
    for offset, entity_type in enumerate(SUPPORT_THRESHOLDS):
        elig = base.loc[(base["entity_type"].eq(entity_type)) & base["principal_support_eligible"]].copy()
        if elig.empty:
            raise ValueError(f"Phase 5E-R has no support-eligible {entity_type} entities")
        boot = _bootstrap_entity_stats_v01(
            joined.loc[joined["entity_type"].eq(entity_type)],
            elig,
            replicates=bootstrap_replicates,
            seed=seed + offset * 1009,
            prior_strength=prior_strength,
            global_means=global_means,
        )
        elig = elig.merge(boot, on=["entity_type", "entity_id"], how="left", validate="one_to_one")
        elig["divisiveness_rank"] = elig["adjusted_mean_absolute_gap"].rank(method="min", ascending=False).astype(int)
        elig["highest_joint_rank"] = elig["adjusted_joint_min_score"].rank(method="min", ascending=False).astype(int)
        elig["lowest_joint_rank"] = elig["adjusted_joint_mean_score"].rank(method="min", ascending=True).astype(int)
        chunks.append(elig)
    rankings = pd.concat(chunks, ignore_index=True).sort_values(
        ["entity_type", "divisiveness_rank", "entity_name", "entity_id"], kind="stable"
    ).reset_index(drop=True)

    sensitivity_rows: list[dict[str, object]] = []
    for entity_type, thresholds in SENSITIVITY_THRESHOLDS.items():
        work = base.loc[base["entity_type"].eq(entity_type)].copy()
        for threshold in thresholds:
            elig = work.loc[work["film_count"] >= threshold].copy()
            if elig.empty:
                continue
            for family, col, asc in [
                ("divisiveness", "adjusted_mean_absolute_gap", False),
                ("highest_joint_reception", "adjusted_joint_min_score", False),
                ("lowest_joint_reception", "adjusted_joint_mean_score", True),
            ]:
                top = elig.sort_values([col, "entity_name", "entity_id"], ascending=[asc, True, True], kind="stable").head(10)
                sensitivity_rows.append({
                    "entity_type": entity_type,
                    "ranking_family": family,
                    "support_threshold": threshold,
                    "eligible_entities": int(len(elig)),
                    "top10_entity_ids": "|".join(top["entity_id"].astype(str)),
                    "top10_entity_names": "|".join(top["entity_name"].astype(str)),
                })
    sensitivity = pd.DataFrame(sensitivity_rows)

    support_audit = base.groupby("entity_type", observed=False).agg(
        entities_total=("entity_id", "nunique"),
        entities_principal_support_eligible=("principal_support_eligible", "sum"),
        min_film_count=("film_count", "min"),
        median_film_count=("film_count", "median"),
        max_film_count=("film_count", "max"),
    ).reset_index()
    support_audit["principal_support_threshold"] = support_audit["entity_type"].map(SUPPORT_THRESHOLDS).astype(int)
    return rankings, sensitivity, support_audit


def atlas_top_tables_v01(rankings: pd.DataFrame, *, top_n: int = PHASE5ER_TOP_N) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for entity_type in SUPPORT_THRESHOLDS:
        work = rankings.loc[rankings["entity_type"].eq(entity_type)].copy()
        tables[f"{entity_type}_divisiveness"] = work.sort_values(
            ["divisiveness_rank", "entity_name"], kind="stable"
        ).head(top_n).reset_index(drop=True)
        tables[f"{entity_type}_highest"] = work.sort_values(
            ["highest_joint_rank", "entity_name"], kind="stable"
        ).head(top_n).reset_index(drop=True)
        tables[f"{entity_type}_lowest"] = work.sort_values(
            ["lowest_joint_rank", "entity_name"], kind="stable"
        ).head(top_n).reset_index(drop=True)
    return tables


def source_audit_table_v01(
    metadata: pd.DataFrame,
    person_links: pd.DataFrame,
    production_company_links: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    person_role = person_links.groupby("credit_role", observed=False)["film_id"].nunique().to_dict()
    genre_coverage = int(metadata["genres_rt"].map(lambda x: bool(_split_pipe(x))).sum())
    rows.extend([
        {"entity_type": "actor", "source": "IMDb Phase 1A principal_cast links", "film_coverage": int(person_role.get("principal_cast", 0)), "post_freeze_enrichment": False, "distributor_substitution": False},
        {"entity_type": "writer", "source": "IMDb Phase 1A writer links", "film_coverage": int(person_role.get("writer", 0)), "post_freeze_enrichment": False, "distributor_substitution": False},
        {"entity_type": "director", "source": "IMDb Phase 1A director links", "film_coverage": int(person_role.get("director", 0)), "post_freeze_enrichment": False, "distributor_substitution": False},
        {"entity_type": "genre", "source": "Rotten Tomatoes genres carried in Phase 1A metadata", "film_coverage": genre_coverage, "post_freeze_enrichment": False, "distributor_substitution": False},
        {"entity_type": "production_company", "source": "TMDb /3/movie/{movie_id} details captured after Model V2 freeze", "film_coverage": int(production_company_links["film_id"].nunique()), "post_freeze_enrichment": True, "distributor_substitution": False},
    ])
    return pd.DataFrame(rows)

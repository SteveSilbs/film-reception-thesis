from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from dmc_thesis.phase6ar import (
    PAIR_GROUPS,
    critic_score_bin_v01,
    release_era_v01,
    review_support_bin_v01,
    _normalize_stratum_value,
)

PHASE6B_V01_VERSION = "matched_structured_close_reading_design_freeze_v0.1"
ANALYSIS_STATUS = "post_outcome_qualitative_design_freeze_no_review_quotation_examination"
STRICT_KEYS = [
    "critic_score_bin",
    "release_era",
    "review_support_bin",
    "genre_primary_rt",
    "mpa_rating",
    "tmdb_us_theatrical_pattern",
]
ERA_ORDER = ["1970-1989", "1990-1999", "2000-2009", "2010-2018", "2019-2023"]


def validate_phase6b_handoff_v01(phase6ar_summary: dict, phase6ar_compliance: dict) -> None:
    if int(phase6ar_summary.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 6B requires a zero-estimator Phase 6A-R handoff")
    if bool(phase6ar_summary.get("phase6a_v01_results_replaced")):
        raise ValueError("Phase 6B cannot proceed from a Phase 6A-R handoff that replaced Phase 6A")
    forbidden = [
        "phase5_model_development_reopened",
        "model_v1_modified",
        "model_v2_modified",
        "outcome_dependent_text_cleaning_or_term_blacklist_used",
        "causal_interpretation_allowed",
        "2019_2023_claimed_as_new_independent_v2_test",
    ]
    for key in forbidden:
        if bool(phase6ar_compliance.get(key)):
            raise ValueError(f"Phase 6B handoff violates frozen Phase 6A-R guardrail: {key}")


def prepare_pair_universe_v01(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    critic_score_bin_width: int = 10,
    min_reviews_per_film: int = 10,
) -> pd.DataFrame:
    required_f = {
        "film_id", "title", "release_year", "critic_score", "audience_score", "score_gap",
        "gap_direction_class", "nonempty_review_text_count", "nonempty_top_critic_review_text_count",
    }
    required_m = {"film_id", "genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"}
    if missing := required_f - set(features.columns):
        raise ValueError(f"Phase 6B film-feature input is missing columns: {sorted(missing)}")
    if missing := required_m - set(metadata.columns):
        raise ValueError(f"Phase 6B metadata input is missing columns: {sorted(missing)}")
    if features["film_id"].duplicated().any() or metadata["film_id"].duplicated().any():
        raise ValueError("Phase 6B requires one-row-per-film inputs")

    base = features.loc[
        features["gap_direction_class"].astype(str).isin(PAIR_GROUPS)
        & (pd.to_numeric(features["nonempty_review_text_count"], errors="coerce") >= int(min_reviews_per_film))
    ].copy()
    meta = metadata[["film_id", "genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"]].copy()
    base = base.merge(meta, on="film_id", how="left", validate="one_to_one")
    base["critic_score_bin"] = pd.to_numeric(base["critic_score"], errors="raise").map(
        lambda x: critic_score_bin_v01(x, critic_score_bin_width)
    )
    base["release_era"] = pd.to_numeric(base["release_year"], errors="raise").map(release_era_v01)
    base["review_support_bin"] = pd.to_numeric(base["nonempty_review_text_count"], errors="raise").map(review_support_bin_v01)
    for col in ["genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"]:
        base[col] = base[col].map(_normalize_stratum_value)
    base["strict_stratum_id"] = base[STRICT_KEYS].astype(str).agg("||".join, axis=1)
    return base.sort_values(["release_year", "film_id"], kind="stable").reset_index(drop=True)


def _pair_cost(c: pd.Series, a: pd.Series) -> float:
    # Matching variables only. No review-language feature is permitted here.
    critic_component = abs(float(c["critic_score"]) - float(a["critic_score"]))
    year_component = 0.25 * abs(float(c["release_year"]) - float(a["release_year"]))
    rc = max(float(c["nonempty_review_text_count"]), 1.0)
    ra = max(float(a["nonempty_review_text_count"]), 1.0)
    support_component = 2.0 * abs(math.log2(rc / ra))
    return float(critic_component + year_component + support_component)


def strict_pair_candidates_v01(pair_universe: pd.DataFrame) -> pd.DataFrame:
    required = set(STRICT_KEYS) | {
        "strict_stratum_id", "film_id", "title", "release_year", "critic_score", "audience_score", "score_gap",
        "gap_direction_class", "nonempty_review_text_count", "nonempty_top_critic_review_text_count",
    }
    if missing := required - set(pair_universe.columns):
        raise ValueError(f"Phase 6B pair universe missing columns: {sorted(missing)}")
    rows: list[dict] = []
    for sid, cell in pair_universe.groupby("strict_stratum_id", sort=True):
        c = cell.loc[cell["gap_direction_class"].eq(PAIR_GROUPS[0])].copy()
        a = cell.loc[cell["gap_direction_class"].eq(PAIR_GROUPS[1])].copy()
        if c.empty or a.empty:
            continue
        options = []
        for _, cr in c.iterrows():
            for _, ar in a.iterrows():
                options.append((_pair_cost(cr, ar), str(cr["film_id"]), str(ar["film_id"]), cr, ar))
        options.sort(key=lambda x: (x[0], x[1], x[2]))
        cost, _, _, cr, ar = options[0]
        row = {
            "strict_stratum_id": sid,
            "release_era": str(cr["release_era"]),
            "critic_score_bin": str(cr["critic_score_bin"]),
            "review_support_bin": str(cr["review_support_bin"]),
            "genre_primary_rt": str(cr["genre_primary_rt"]),
            "mpa_rating": str(cr["mpa_rating"]),
            "tmdb_us_theatrical_pattern": str(cr["tmdb_us_theatrical_pattern"]),
            "stratum_critic_higher_n": int(len(c)),
            "stratum_audience_higher_n": int(len(a)),
            "pair_cost": float(cost),
            "pair_min_review_support": int(min(cr["nonempty_review_text_count"], ar["nonempty_review_text_count"])),
        }
        for prefix, r in [("critic_higher", cr), ("audience_higher", ar)]:
            for col in [
                "film_id", "title", "release_year", "critic_score", "audience_score", "score_gap",
                "nonempty_review_text_count", "nonempty_top_critic_review_text_count",
            ]:
                row[f"{prefix}_{col}"] = r[col]
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(
            ["release_era", "pair_cost", "pair_min_review_support", "strict_stratum_id"],
            ascending=[True, True, False, True], kind="stable"
        ).reset_index(drop=True)
    return out


def select_era_balanced_pairs_v01(
    candidates: pd.DataFrame,
    *,
    pairs_per_era: int = 2,
    max_pairs_per_genre: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Freeze an era-balanced close-reading sample without inspecting review wording.

    Selection is deterministic. Within each era, candidate strata are ordered by matching cost,
    then by minimum review support, then stratum id. A soft diversity constraint limits repeated
    primary genres. If the genre cap prevents an era quota, the cap is relaxed only for the
    minimum number of pairs needed to complete that era and the relaxation is audited.
    """
    if candidates.empty:
        raise ValueError("Phase 6B has no strict matched-pair candidates")
    selected: list[dict] = []
    audit: list[dict] = []
    genre_counts: dict[str, int] = {}
    used_strata: set[str] = set()

    for era in ERA_ORDER:
        pool = candidates.loc[candidates["release_era"].eq(era)].copy()
        if len(pool) < pairs_per_era:
            raise ValueError(f"Phase 6B cannot satisfy frozen era quota for {era}: {len(pool)} candidates")
        picked = []
        # Pass 1: respect global genre cap.
        for _, r in pool.iterrows():
            genre = str(r["genre_primary_rt"])
            if r["strict_stratum_id"] in used_strata:
                continue
            if genre_counts.get(genre, 0) >= max_pairs_per_genre:
                continue
            picked.append((r, False))
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
            used_strata.add(str(r["strict_stratum_id"]))
            if len(picked) == pairs_per_era:
                break
        # Pass 2: minimum relaxation if needed.
        if len(picked) < pairs_per_era:
            for _, r in pool.iterrows():
                if r["strict_stratum_id"] in used_strata:
                    continue
                genre = str(r["genre_primary_rt"])
                picked.append((r, True))
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
                used_strata.add(str(r["strict_stratum_id"]))
                if len(picked) == pairs_per_era:
                    break
        if len(picked) != pairs_per_era:
            raise ValueError(f"Phase 6B failed to satisfy frozen era quota for {era}")
        for r, relaxed in picked:
            d = r.to_dict()
            d["genre_cap_relaxed"] = bool(relaxed)
            selected.append(d)

    out = pd.DataFrame(selected).reset_index(drop=True)
    out.insert(0, "pair_id", [f"P6B_PAIR_{i:02d}" for i in range(1, len(out)+1)])
    # Make anonymous film labels for future blinded coding packets.
    out["critic_higher_blind_film_id"] = out["pair_id"] + "_A"
    out["audience_higher_blind_film_id"] = out["pair_id"] + "_B"
    # Blind-side assignment itself must not reveal reception group. Flip deterministically.
    for i, r in out.iterrows():
        h = hashlib.sha256(f"phase6b-blind-side|{r['strict_stratum_id']}".encode()).hexdigest()
        if int(h[:2], 16) % 2:
            out.at[i, "critic_higher_blind_film_id"] = r["pair_id"] + "_B"
            out.at[i, "audience_higher_blind_film_id"] = r["pair_id"] + "_A"
    for era in ERA_ORDER:
        audit.append({
            "release_era": era,
            "candidate_strata": int((candidates["release_era"] == era).sum()),
            "selected_pairs": int((out["release_era"] == era).sum()),
            "genre_cap_relaxations": int(out.loc[out["release_era"].eq(era), "genre_cap_relaxed"].astype(bool).sum()),
        })
    return out, pd.DataFrame(audit)


def _stable_hash(seed: int, *parts: object) -> str:
    payload = "|".join([str(seed), *map(str, parts)])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _prefer_distinct_publications(df: pd.DataFrame, n: int, used_publications: set[str], seed: int, film_id: str) -> list[int]:
    if n <= 0 or df.empty:
        return []
    d = df.copy()
    d["_hash"] = [
        _stable_hash(seed, film_id, rid, crit, pub)
        for rid, crit, pub in zip(d["reviewId"], d["criticName"], d["publicatioName"])
    ]
    d = d.sort_values(["_hash", "reviewId"], kind="stable")
    chosen: list[int] = []
    # First pass: distinct publications where possible.
    for idx, r in d.iterrows():
        pub = str(r["publicatioName"]).strip().casefold()
        if pub and pub not in used_publications:
            chosen.append(idx); used_publications.add(pub)
            if len(chosen) == n:
                return chosen
    for idx, r in d.iterrows():
        if idx in chosen:
            continue
        chosen.append(idx)
        pub = str(r["publicatioName"]).strip().casefold()
        if pub: used_publications.add(pub)
        if len(chosen) == n:
            break
    return chosen


def select_review_metadata_v01(
    review_metadata: pd.DataFrame,
    selected_pairs: pd.DataFrame,
    *,
    reviews_per_film: int = 6,
    target_top_critic_reviews: int = 3,
    random_seed: int = 6610,
) -> pd.DataFrame:
    """Freeze which review IDs may be examined later, without loading reviewText."""
    required = {"id", "reviewId", "criticName", "isTopCritic", "publicatioName"}
    if missing := required - set(review_metadata.columns):
        raise ValueError(f"Phase 6B review metadata missing: {sorted(missing)}")
    target_films: list[tuple[str, str, str]] = []
    for _, r in selected_pairs.iterrows():
        target_films.append((str(r["pair_id"]), str(r["critic_higher_film_id"]), str(r["critic_higher_blind_film_id"])))
        target_films.append((str(r["pair_id"]), str(r["audience_higher_film_id"]), str(r["audience_higher_blind_film_id"])))
    film_to_blind = {film: (pair, blind) for pair, film, blind in target_films}
    d = review_metadata.loc[review_metadata["id"].astype(str).isin(film_to_blind)].copy()
    d["reviewId"] = d["reviewId"].astype(str).str.strip()
    if d["reviewId"].eq("").any():
        raise ValueError("Phase 6B review metadata contains missing reviewId for a selected film")
    # Metadata-only conflict guard; Phase 6A already validated text-level duplicates.
    conflict_cols = ["id", "criticName", "isTopCritic", "publicatioName"]
    nunique = d.groupby("reviewId", observed=True)[conflict_cols].nunique(dropna=False)
    if (nunique > 1).any(axis=1).any():
        bad = list(nunique.index[(nunique > 1).any(axis=1)][:5])
        raise ValueError(f"Phase 6B found conflicting repeated reviewId metadata: {bad}")
    d = d.drop_duplicates("reviewId", keep="first").copy()
    # Normalize top critic conservatively.
    d["_top"] = d["isTopCritic"].astype(str).str.strip().str.casefold().isin({"true", "1", "yes", "y"})

    rows: list[dict] = []
    for film_id, (pair_id, blind_id) in sorted(film_to_blind.items()):
        cell = d.loc[d["id"].astype(str).eq(film_id)].copy()
        if len(cell) < reviews_per_film:
            raise ValueError(f"Phase 6B selected film {film_id} has only {len(cell)} review metadata rows; needs {reviews_per_film}")
        used_pubs: set[str] = set()
        top = cell.loc[cell["_top"]]
        non = cell.loc[~cell["_top"]]
        top_n = min(target_top_critic_reviews, len(top), reviews_per_film)
        chosen = _prefer_distinct_publications(top, top_n, used_pubs, random_seed, film_id)
        remaining = reviews_per_film - len(chosen)
        chosen += _prefer_distinct_publications(non, remaining, used_pubs, random_seed + 1, film_id)
        remaining = reviews_per_film - len(chosen)
        if remaining:
            extras = cell.drop(index=chosen, errors="ignore")
            chosen += _prefer_distinct_publications(extras, remaining, used_pubs, random_seed + 2, film_id)
        if len(chosen) != reviews_per_film:
            raise ValueError(f"Phase 6B could not freeze {reviews_per_film} reviews for film {film_id}")
        chosen_df = cell.loc[chosen].copy()
        chosen_df["_selection_hash"] = [
            _stable_hash(random_seed, film_id, rid) for rid in chosen_df["reviewId"]
        ]
        chosen_df = chosen_df.sort_values(["_top", "_selection_hash"], ascending=[False, True], kind="stable")
        for slot, (_, r) in enumerate(chosen_df.iterrows(), 1):
            rows.append({
                "pair_id": pair_id,
                "blind_film_id": blind_id,
                "film_id": film_id,
                "review_slot": int(slot),
                "review_id": str(r["reviewId"]),
                "is_top_critic": bool(r["_top"]),
                "critic_name": str(r["criticName"]) if not pd.isna(r["criticName"]) else "",
                "publication_name": str(r["publicatioName"]) if not pd.isna(r["publicatioName"]) else "",
                "selection_method": "metadata_only_stable_hash_with_publication_diversity",
            })
    return pd.DataFrame(rows).sort_values(["pair_id", "blind_film_id", "review_slot"], kind="stable").reset_index(drop=True)


def reliability_recode_subset_v01(selected_reviews: pd.DataFrame, *, fraction: float = 0.20, random_seed: int = 6611) -> pd.DataFrame:
    if not (0 < fraction < 1):
        raise ValueError("Phase 6B reliability fraction must lie between 0 and 1")
    d = selected_reviews.copy()
    d["_hash"] = [_stable_hash(random_seed, rid) for rid in d["review_id"]]
    n = max(1, int(round(len(d) * fraction)))
    out = d.sort_values(["_hash", "review_id"], kind="stable").head(n).copy()
    out.insert(0, "recode_id", [f"P6B_RECODE_{i:03d}" for i in range(1, len(out)+1)])
    return out.drop(columns=["_hash"], errors="ignore").reset_index(drop=True)


def coding_codebook_v01() -> pd.DataFrame:
    rows = [
        ("C01","acting_performance","primary_robust","Attention to acting, performance, casting, character embodiment, or performer execution.","critic_higher_more","0 absent; 1 present; 2 central"),
        ("C02","emotion_heart","primary_robust","Attention to emotional impact, heart, sentiment, empathy, poignancy, or affective connection.","audience_higher_more","0 absent; 1 present; 2 central"),
        ("C03","humor_fun","primary_robust","Attention to humor, comedy, fun, enjoyment, amusement, or entertainment-as-fun.","critic_higher_more","0 absent; 1 present; 2 central"),
        ("C04","fan_ip_nostalgia","primary_robust","Attention to fandom, franchise/IP continuity, adaptation, nostalgia, fan service, sequel/prequel identity, or source-material relationship.","audience_higher_more","0 absent; 1 present; 2 central"),
        ("C05","uncertainty_hedging","primary_robust","Hedging, qualification, ambivalence, uncertainty, or explicitly mixed evaluative language.","critic_higher_more","0 absent; 1 present; 2 central"),
        ("C06","audience_orientation","secondary_robust","Explicit framing around audiences, viewers, fans, crowds, accessibility, or who the film is for.","audience_higher_more","0 absent; 1 present; 2 central"),
        ("C07","family_accessibility","secondary_robust","Attention to family viewing, children, broad accessibility, or age/family suitability as an evaluative frame.","audience_higher_more","0 absent; 1 present; 2 central"),
        ("C08","writing_story","secondary_mixed","Attention to screenplay, writing, story, plot, narrative construction, dialogue, premise, or ending.","audience_higher_more_tentative","0 absent; 1 present; 2 central"),
        ("C09","blockbuster_spectacle","secondary_mixed","Attention to spectacle, scale, action construction, set pieces, blockbuster mechanics, effects, or event-film qualities.","audience_higher_more_tentative","0 absent; 1 present; 2 central"),
        ("C10","prestige_awards","contextual_inconsistent","Explicit prestige, awards, serious-art, acclaim, or awards-season framing. Retained because dictionary and broader prestige measure disagreed after conditioning.","no_directional_claim","0 absent; 1 present; 2 central"),
        ("C11","evaluative_valence","contextual_not_explanatory","Overall positive/negative evaluative stance. Used descriptively only because Phase 6A-R showed pooled valence was largely critic-score-dependent.","no_independent_disagreement_claim","-2 strongly negative; -1 negative; 0 mixed/neutral; 1 positive; 2 strongly positive"),
        ("C12","emergent_other","exploratory_memo_only","Substantively important discourse not captured by C01-C11. May motivate discussion but cannot become a confirmatory Phase 6B finding without separate labeling.","none","free-text memo plus 0/1 flag"),
    ]
    return pd.DataFrame(rows, columns=["code_id","code_name","status","definition","phase6ar_expected_direction","coding_scale"])


def coding_form_template_v01(selected_reviews: pd.DataFrame) -> pd.DataFrame:
    base = selected_reviews[["pair_id","blind_film_id","review_slot","review_id","is_top_critic"]].copy()
    for code in [f"C{i:02d}" for i in range(1,12)]:
        base[code] = ""
    base["C12_present"] = ""
    base["C12_memo"] = ""
    base["coder_confidence"] = ""
    base["analytic_memo"] = ""
    base["coding_status"] = "not_started"
    return base

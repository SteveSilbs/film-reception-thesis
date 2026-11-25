from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from dmc_thesis.phase6a import (
    GROUP_ORDER,
    LEGACY_THEME_KEYWORDS,
    bh_adjust,
    ngram_discovery_and_replication_v01,
    tfidf_distinctive_terms_v01,
)

PHASE6AR_V01_VERSION = "review_language_robustness_extension_v0.1"
ANALYSIS_STATUS = "post_outcome_descriptive_robustness_extension_no_model_reopening"
PAIR_GROUPS = ("critic_higher", "audience_higher")

# These are mechanical archive/markup normalizations. They are frozen independently of
# reception outcomes and must not be expanded because a cleaned result looks inconvenient.
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKETED_REVIEW_MARKER_RE = re.compile(
    r"[\[(]\s*(?:read\s+)?(?:full\s+)?review(?:\s+in\s+[a-z][a-z\- ]{1,30})?\s*[\])]",
    flags=re.IGNORECASE,
)
_FULL_REVIEW_MARKER_RE = re.compile(
    r"\b(?:read\s+)?full\s+review(?:\s+in\s+[a-z][a-z\- ]{1,30})?\b",
    flags=re.IGNORECASE,
)
_REVIEW_LANGUAGE_MARKER_RE = re.compile(
    r"\breview\s+in\s+(?:spanish|french|german|italian|portuguese|greek|russian|chinese|japanese|korean)\b",
    flags=re.IGNORECASE,
)
_CONTENT_REVIEW_HEADER_RE = re.compile(r"\bcontent\s+review\b\s*:?", flags=re.IGNORECASE)
_STANDALONE_NUMERIC_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])")
_WS_RE = re.compile(r"\s+")


def clean_review_text_for_term_sensitivity_v01(text: object) -> str:
    """Outcome-blind mechanical cleanup for Phase 6A-R lexical sensitivity.

    Preserves ordinary prose and alphanumeric semantic tokens (e.g., ``70s``), while:
    * decoding HTML entities (e.g., ``&#8217;`` -> apostrophe),
    * stripping URLs and HTML tags,
    * removing explicit full-review / review-language archive markers,
    * normalizing PG-13 to ``pg13`` before suppressing standalone numbers,
    * suppressing standalone numeric tokens that otherwise create uninterpretable n-grams.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = html.unescape(str(text))
    s = _URL_RE.sub(" ", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = re.sub(r"\bPG\s*[-–—]?\s*13\b", "pg13", s, flags=re.IGNORECASE)
    s = _BRACKETED_REVIEW_MARKER_RE.sub(" ", s)
    s = _FULL_REVIEW_MARKER_RE.sub(" ", s)
    s = _REVIEW_LANGUAGE_MARKER_RE.sub(" ", s)
    s = _CONTENT_REVIEW_HEADER_RE.sub(" ", s)
    s = _STANDALONE_NUMERIC_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def apply_cleaning_to_film_docs_v01(film_docs: pd.DataFrame, text_col: str = "all_review_text") -> tuple[pd.DataFrame, dict]:
    required = {"film_id", text_col}
    if missing := required - set(film_docs.columns):
        raise ValueError(f"Phase 6A-R cleaning input missing columns: {sorted(missing)}")
    out = film_docs.copy()
    original = out[text_col].fillna("").astype(str)
    cleaned = original.map(clean_review_text_for_term_sensitivity_v01)
    out[text_col] = cleaned
    audit = {
        "film_rows": int(len(out)),
        "films_text_changed_by_cleaning": int((original != cleaned).sum()),
        "films_nonempty_before_cleaning": int(original.str.strip().ne("").sum()),
        "films_nonempty_after_cleaning": int(cleaned.str.strip().ne("").sum()),
        "standalone_numeric_token_policy": "removed_after_html_entity_decoding",
        "pg13_policy": "normalized_to_pg13_before_standalone_number_suppression",
        "outcome_dependent_term_blacklist_used": False,
    }
    return out, audit


def cleaned_ngram_sensitivity_v01(
    film_docs: pd.DataFrame,
    *,
    discovery_end_year: int = 2014,
    replication_start_year: int = 2015,
    min_df: int = 25,
    max_df: float = 0.80,
    max_features: int = 25_000,
    discovery_q: float = 0.01,
    replication_q: float = 0.05,
    min_prevalence_diff: float = 0.03,
    tfidf_top_n: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    cleaned, clean_audit = apply_cleaning_to_film_docs_v01(film_docs)
    discovery, replication, audit = ngram_discovery_and_replication_v01(
        cleaned,
        discovery_end_year=discovery_end_year,
        replication_start_year=replication_start_year,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        discovery_q=discovery_q,
        replication_q=replication_q,
        min_prevalence_diff=min_prevalence_diff,
    )
    tfidf = tfidf_distinctive_terms_v01(
        cleaned,
        discovery_end_year=discovery_end_year,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        top_n=tfidf_top_n,
    )
    audit = {**clean_audit, **{f"cleaned_{k}": v for k, v in audit.items()}}
    return discovery, replication, tfidf, audit


def compare_original_and_cleaned_terms_v01(
    original_discovery: pd.DataFrame,
    original_replication: pd.DataFrame,
    cleaned_discovery: pd.DataFrame,
    cleaned_replication: pd.DataFrame,
) -> pd.DataFrame:
    """Term-level persistence audit without treating the cleaned pass as a replacement result."""
    orig_gate = set(original_discovery.loc[original_discovery["passes_discovery_gate"].astype(bool), "term"].astype(str))
    clean_gate = set(cleaned_discovery.loc[cleaned_discovery["passes_discovery_gate"].astype(bool), "term"].astype(str))

    def _replicated_terms(df: pd.DataFrame) -> set[str]:
        if len(df) == 0 or "temporally_replicated" not in df.columns or "term" not in df.columns:
            return set()
        return set(df.loc[df["temporally_replicated"].fillna(False).astype(bool), "term"].astype(str))

    orig_rep = _replicated_terms(original_replication)
    clean_rep = _replicated_terms(cleaned_replication)
    universe = sorted(orig_gate | clean_gate | orig_rep | clean_rep)
    rows = []
    for term in universe:
        rows.append({
            "term": term,
            "original_discovery_gate": term in orig_gate,
            "cleaned_discovery_gate": term in clean_gate,
            "original_temporally_replicated": term in orig_rep,
            "cleaned_temporally_replicated": term in clean_rep,
            "replication_status": (
                "replicated_both" if term in orig_rep and term in clean_rep else
                "cleaned_only" if term in clean_rep else
                "original_only" if term in orig_rep else
                "not_replicated"
            ),
        })
    return pd.DataFrame(rows)


def release_era_v01(year: int | float) -> str:
    y = int(year)
    if y <= 1989: return "1970-1989"
    if y <= 1999: return "1990-1999"
    if y <= 2009: return "2000-2009"
    if y <= 2018: return "2010-2018"
    return "2019-2023"


def review_support_bin_v01(n: int | float) -> str:
    n = int(n)
    if n < 10: return "05-09"
    if n < 20: return "10-19"
    if n < 40: return "20-39"
    if n < 80: return "40-79"
    return "80_plus"


def critic_score_bin_v01(score: float, width: int = 10) -> str:
    if width <= 0 or width > 100:
        raise ValueError("critic-score bin width must be between 1 and 100")
    s = min(max(float(score), 0.0), 100.0)
    if s >= 100 - width:
        lo, hi = 100 - width, 100
    else:
        lo = int(math.floor(s / width) * width)
        hi = lo + width - 1
    return f"{lo:02d}-{hi:02d}"


def _normalize_stratum_value(value: object) -> str:
    if value is None or pd.isna(value) or str(value).strip() == "":
        return "<missing>"
    return str(value).strip()


CONDITIONING_TIERS = {
    "critic_score_era_support": ["critic_score_bin", "release_era", "review_support_bin"],
    "plus_primary_genre": ["critic_score_bin", "release_era", "review_support_bin", "genre_primary_rt"],
    "plus_genre_mpa_release_pattern": [
        "critic_score_bin", "release_era", "review_support_bin", "genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"
    ],
}


def prepare_conditioning_frame_v01(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    critic_score_bin_width: int = 10,
    min_reviews: int = 5,
) -> pd.DataFrame:
    required_f = {
        "film_id", "critic_score", "gap_direction_class", "release_year", "nonempty_review_text_count"
    }
    required_m = {"film_id", "genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"}
    if missing := required_f - set(features.columns):
        raise ValueError(f"Phase 6A-R conditioned features missing: {sorted(missing)}")
    if missing := required_m - set(metadata.columns):
        raise ValueError(f"Phase 6A-R metadata conditioning fields missing: {sorted(missing)}")
    base = features.loc[
        features["gap_direction_class"].astype(str).isin(PAIR_GROUPS)
        & (pd.to_numeric(features["nonempty_review_text_count"], errors="coerce") >= min_reviews)
    ].copy()
    meta = metadata[["film_id", "genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"]].copy()
    base = base.merge(meta, on="film_id", how="left", validate="one_to_one")
    base["critic_score_bin"] = pd.to_numeric(base["critic_score"], errors="raise").map(lambda x: critic_score_bin_v01(x, critic_score_bin_width))
    base["release_era"] = pd.to_numeric(base["release_year"], errors="raise").map(release_era_v01)
    base["review_support_bin"] = pd.to_numeric(base["nonempty_review_text_count"], errors="raise").map(review_support_bin_v01)
    for col in ["genre_primary_rt", "mpa_rating", "tmdb_us_theatrical_pattern"]:
        base[col] = base[col].map(_normalize_stratum_value)
    return base


def _matched_stratum_ids(df: pd.DataFrame, keys: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    tmp = df.copy()
    tmp["_stratum"] = tmp[keys].astype(str).agg("||".join, axis=1)
    ct = tmp.groupby(["_stratum", "gap_direction_class"], observed=True).size().unstack(fill_value=0)
    for g in PAIR_GROUPS:
        if g not in ct.columns: ct[g] = 0
    matched = ct.loc[(ct[PAIR_GROUPS[0]] > 0) & (ct[PAIR_GROUPS[1]] > 0)].copy()
    return tmp["_stratum"], matched


def _weighted_stratum_difference(df: pd.DataFrame, feature: str, matched: pd.DataFrame) -> tuple[float, int, int, int, float]:
    work = df.loc[df["_stratum"].isin(matched.index), ["_stratum", "gap_direction_class", feature]].copy()
    work[feature] = pd.to_numeric(work[feature], errors="coerce")
    agg = work.groupby(["_stratum", "gap_direction_class"], observed=True)[feature].agg(["mean", "count"]).reset_index()
    means = agg.pivot(index="_stratum", columns="gap_direction_class", values="mean")
    counts = agg.pivot(index="_stratum", columns="gap_direction_class", values="count").fillna(0)
    valid = means[list(PAIR_GROUPS)].notna().all(axis=1) & (counts[list(PAIR_GROUPS)] > 0).all(axis=1)
    means = means.loc[valid]; counts = counts.loc[valid]
    if len(means) == 0:
        return np.nan, 0, 0, 0, 0.0
    weights = np.minimum(counts[PAIR_GROUPS[0]].to_numpy(), counts[PAIR_GROUPS[1]].to_numpy()).astype(float)
    diff = means[PAIR_GROUPS[1]].to_numpy() - means[PAIR_GROUPS[0]].to_numpy()  # audience minus critic higher
    estimate = float(np.average(diff, weights=weights))
    return estimate, int(len(means)), int(counts[PAIR_GROUPS[0]].sum()), int(counts[PAIR_GROUPS[1]].sum()), float(weights.sum())


def conditioned_feature_contrasts_v01(
    features: pd.DataFrame,
    metadata: pd.DataFrame,
    feature_cols: Iterable[str],
    *,
    critic_score_bin_width: int = 10,
    min_reviews: int = 5,
    bootstrap_replicates: int = 1000,
    random_seed: int = 6601,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coarsened-exact-matching-style film-level discourse contrasts.

    This is descriptive conditioning, not a causal estimate and not a predictive model. Each
    matched stratum must contain at least one critic-higher and one audience-higher film.
    Stratum weights are the smaller group count, limiting dominance by unbalanced strata.
    Bootstrap resamples complete films within matched stratum/group cells and computes every
    requested language feature simultaneously.
    """
    feature_cols = list(feature_cols)
    base = prepare_conditioning_frame_v01(
        features, metadata, critic_score_bin_width=critic_score_bin_width, min_reviews=min_reviews
    )
    rng = np.random.default_rng(random_seed)
    results = []
    coverage = []

    for tier, keys in CONDITIONING_TIERS.items():
        stratum_ids, matched = _matched_stratum_ids(base, keys)
        work = base.copy(); work["_stratum"] = stratum_ids.to_numpy()
        matched_work = work.loc[work["_stratum"].isin(matched.index)].copy()
        group_counts = matched_work["gap_direction_class"].value_counts()
        coverage.append({
            "conditioning_tier": tier,
            "critic_score_bin_width": critic_score_bin_width,
            "stratum_keys": "|".join(keys),
            "matched_strata": int(len(matched)),
            "critic_higher_films_in_matched_strata": int(group_counts.get(PAIR_GROUPS[0], 0)),
            "audience_higher_films_in_matched_strata": int(group_counts.get(PAIR_GROUPS[1], 0)),
            "balanced_stratum_weight_sum": float(np.minimum(matched.get(PAIR_GROUPS[0], 0), matched.get(PAIR_GROUPS[1], 0)).sum()) if len(matched) else 0.0,
            "total_pair_group_films_available": int(len(base)),
            "matched_film_fraction": float(len(matched_work) / len(base)) if len(base) else np.nan,
        })
        if len(matched) == 0:
            continue

        # Pre-build numeric cell matrices once; the same sampled films are used across features.
        cells = []
        for sid in matched.index:
            cell = matched_work.loc[matched_work["_stratum"].eq(sid)]
            c = cell.loc[cell["gap_direction_class"].eq(PAIR_GROUPS[0]), feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            a = cell.loc[cell["gap_direction_class"].eq(PAIR_GROUPS[1]), feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            if len(c) and len(a):
                cells.append((c, a, float(min(len(c), len(a)))))

        # Point estimates allow feature-specific missingness.
        num = np.zeros(len(feature_cols), dtype=float)
        den = np.zeros(len(feature_cols), dtype=float)
        obs_c = np.zeros(len(feature_cols), dtype=int)
        obs_a = np.zeros(len(feature_cols), dtype=int)
        strata_n = np.zeros(len(feature_cols), dtype=int)
        for c, a, weight in cells:
            with np.errstate(all="ignore"):
                cm = np.nanmean(c, axis=0); am = np.nanmean(a, axis=0)
            valid = np.isfinite(cm) & np.isfinite(am)
            num[valid] += weight * (am[valid] - cm[valid]); den[valid] += weight
            obs_c += np.isfinite(c).sum(axis=0); obs_a += np.isfinite(a).sum(axis=0); strata_n[valid] += 1
        point = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)

        boot = np.full((bootstrap_replicates, len(feature_cols)), np.nan, dtype=float)
        for b in range(bootstrap_replicates):
            bnum = np.zeros(len(feature_cols), dtype=float); bden = np.zeros(len(feature_cols), dtype=float)
            for c, a, weight in cells:
                cs = c[rng.integers(0, len(c), size=len(c))]
                ass = a[rng.integers(0, len(a), size=len(a))]
                with np.errstate(all="ignore"):
                    cm = np.nanmean(cs, axis=0); am = np.nanmean(ass, axis=0)
                valid = np.isfinite(cm) & np.isfinite(am)
                bnum[valid] += weight * (am[valid] - cm[valid]); bden[valid] += weight
            boot[b] = np.divide(bnum, bden, out=np.full(len(feature_cols), np.nan), where=bden > 0)

        for j, feature in enumerate(feature_cols):
            finite = boot[:, j][np.isfinite(boot[:, j])]
            lo, hi = np.quantile(finite, [0.025, 0.975]) if len(finite) else (np.nan, np.nan)
            results.append({
                "conditioning_tier": tier,
                "critic_score_bin_width": critic_score_bin_width,
                "feature": feature,
                "audience_higher_minus_critic_higher_conditioned_difference": float(point[j]) if np.isfinite(point[j]) else np.nan,
                "bootstrap_ci_low": float(lo) if np.isfinite(lo) else np.nan,
                "bootstrap_ci_high": float(hi) if np.isfinite(hi) else np.nan,
                "bootstrap_replicates": int(bootstrap_replicates),
                "matched_strata_with_feature": int(strata_n[j]),
                "critic_higher_feature_observations": int(obs_c[j]),
                "audience_higher_feature_observations": int(obs_a[j]),
                "balanced_stratum_weight_sum": float(den[j]),
                "ci_excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and ((lo > 0) or (hi < 0))),
                "interpretation_status": "conditioned_descriptive_association_not_causal_not_predictive",
            })
    result = pd.DataFrame(results)
    if len(result):
        result = result.sort_values(
            ["conditioning_tier", "ci_excludes_zero", "feature"], ascending=[True, False, True], kind="stable"
        ).reset_index(drop=True)
    return result, pd.DataFrame(coverage)


def unconditioned_pairwise_mean_differences_v01(features: pd.DataFrame, feature_cols: Iterable[str], min_reviews: int = 5) -> pd.DataFrame:
    d = features.loc[
        features["gap_direction_class"].astype(str).isin(PAIR_GROUPS)
        & (pd.to_numeric(features["nonempty_review_text_count"], errors="coerce") >= min_reviews)
    ].copy()
    rows=[]
    for f in feature_cols:
        c=pd.to_numeric(d.loc[d["gap_direction_class"].eq(PAIR_GROUPS[0]),f],errors="coerce").dropna()
        a=pd.to_numeric(d.loc[d["gap_direction_class"].eq(PAIR_GROUPS[1]),f],errors="coerce").dropna()
        rows.append({"feature":f,"unconditioned_audience_higher_minus_critic_higher_mean_difference":float(a.mean()-c.mean()) if len(a) and len(c) else np.nan})
    return pd.DataFrame(rows)


def conditioned_direction_persistence_v01(conditioned: pd.DataFrame, unconditioned: pd.DataFrame) -> pd.DataFrame:
    if not len(conditioned): return conditioned.copy()
    out=conditioned.merge(unconditioned,on="feature",how="left",validate="many_to_one")
    a=out["audience_higher_minus_critic_higher_conditioned_difference"]
    b=out["unconditioned_audience_higher_minus_critic_higher_mean_difference"]
    out["same_direction_as_unconditioned"]=(np.sign(a)==np.sign(b)) & a.notna() & b.notna()
    out["absolute_attenuation_ratio"]=(a.abs()/b.abs()).where(b.abs()>1e-12)
    return out


def validate_phase6ar_handoff_v01(phase6a_summary: dict, phase6a_compliance: dict) -> None:
    if int(phase6a_summary.get("estimator_model_fits_performed", -1)) != 0:
        raise ValueError("Phase 6A-R requires frozen Phase 6A with zero estimator fits")
    if bool(phase6a_summary.get("model_v2_specs_changed")):
        raise ValueError("Phase 6A-R cannot follow a Phase 6A that changed Model V2")
    forbidden = [
        "phase5_model_development_reopened", "model_v1_modified", "model_v2_modified",
        "post_outcome_review_language_used_as_predictor", "review_text_claimed_pre_release",
        "2019_2023_claimed_as_new_independent_v2_test",
    ]
    for key in forbidden:
        if bool(phase6a_compliance.get(key)):
            raise ValueError(f"Phase 6A-R found forbidden upstream action: {key}")

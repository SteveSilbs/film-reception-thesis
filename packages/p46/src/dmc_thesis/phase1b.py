from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .phase1a import assert_phase1a_v01_target_free_columns

PHASE1B_V01_VERSION = "feature_engineering_predictor_eligibility_review_v0.1.1"
PHASE1B_V01_EXPECTED_ROWS = 13_180

PHASE1B_V01_RATING_CONTENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "violence": ("violence", "violent", "blood", "bloody", "gore", "brutal", "fight", "fighting"),
    "language": ("language", "profanity", "swearing"),
    "sexual": ("sexual", "sex", "suggestive"),
    "nudity": ("nudity", "nude"),
    "substance": ("drug", "substance", "alcohol", "smoking", "tobacco"),
    "frightening": ("scary", "frightening", "terror", "disturbing"),
    "thematic": ("thematic", "theme"),
    "peril": ("peril", "danger"),
}

PHASE1B_V01_IDENTIFIER_COLUMNS = ("film_id", "imdb_id")

# Core features are deliberately parsimonious and target-free. Categorical encoding and
# standardization remain responsibilities of the model-training pipeline and must be fit on
# training data only.
PHASE1B_V01_CORE_STATIC_FEATURES = (
    "release_year_us",
    "release_month_sin",
    "release_month_cos",
    "release_day_of_week_us",
    "runtime_minutes",
    "genre_count",
    "language_english",
    "language_missing",
    "mpa_rating_group",
    "tmdb_release_pattern",
    "director_count",
    "writer_count",
    "principal_cast_count",
)

PHASE1B_V01_SECONDARY_STATIC_FEATURES = (
    "runtime_minutes_squared",
    "language_base",
    "distributor",
    "rating_contents_count",
    "director_prior_corpus_films_mean",
    "director_prior_corpus_films_max",
    "director_share_with_prior_corpus_film",
    "writer_prior_corpus_films_mean",
    "writer_prior_corpus_films_max",
    "writer_share_with_prior_corpus_film",
    "principal_cast_prior_corpus_films_mean",
    "principal_cast_prior_corpus_films_max",
    "principal_cast_share_with_prior_corpus_film",
    "director_age_mean_years",
    "director_age_known_share",
    "writer_age_mean_years",
    "writer_age_known_share",
    "principal_cast_age_mean_years",
    "principal_cast_age_known_share",
)


def _clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _pipe_tokens(value: object) -> list[str]:
    text = _clean_text(value)
    if not text or text == "<missing>":
        return []
    return [piece.strip() for piece in text.split("|") if piece.strip()]


def normalize_language_base(value: object) -> str:
    """Collapse regional qualifiers while preserving the reported language family.

    Examples: ``English (UK)`` -> ``English`` and ``French (France)`` -> ``French``.
    The transformation is deterministic and target-free; rare-category grouping is deferred
    to the modeling pipeline so it can be fit on training data only.
    """
    text = _clean_text(value)
    if not text or text == "<missing>":
        return "<missing>"
    base = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    return base or text


def normalize_mpa_group(value: object) -> str:
    text = _clean_text(value).upper().replace(" ", "")
    if text in {"", "<MISSING>", "NR", "NOTRATED", "UNRATED"}:
        return "unrated_or_missing"
    if text in {"G", "PG", "PG-13", "PG13", "R", "NC-17", "NC17"}:
        aliases = {"PG13": "PG-13", "NC17": "NC-17"}
        return aliases.get(text, text)
    return "other"


def _rating_content_flags(value: object) -> dict[str, bool]:
    text = " ".join(_pipe_tokens(value)).casefold()
    return {
        name: any(pattern in text for pattern in patterns)
        for name, patterns in PHASE1B_V01_RATING_CONTENT_PATTERNS.items()
    }


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug or "missing"


def genre_feature_map(backbone: pd.DataFrame) -> dict[str, str]:
    if "genres_rt" not in backbone.columns:
        raise ValueError("Phase 1B requires Phase 1A genres_rt")
    labels: set[str] = set()
    for value in backbone["genres_rt"]:
        labels.update(_pipe_tokens(value))
    mapping: dict[str, str] = {}
    used: dict[str, str] = {}
    for label in sorted(labels, key=lambda x: (x.casefold(), x)):
        column = f"genre_{_slug(label)}"
        if column in used and used[column] != label:
            raise ValueError(
                f"Phase 1B genre column collision: {used[column]!r} and {label!r} -> {column}"
            )
        used[column] = label
        mapping[column] = label
    return mapping


def _strict_prior_counts(credits: pd.DataFrame) -> pd.DataFrame:
    """Add role-specific corpus-relative prior-film counts without future leakage.

    A prior film counts only when its canonical analysis release date is *strictly earlier*
    than the focal film's date. Credits on the same date are tied and do not count as prior
    to one another. The measure is explicitly corpus-relative; it is not an industry-wide
    filmography count.
    """
    required = {"film_id", "person_id", "credit_role", "release_date_us"}
    missing = required - set(credits.columns)
    if missing:
        raise ValueError(f"Phase 1B prior-credit input missing columns: {sorted(missing)}")
    out = credits.copy()
    if out["release_date_us"].isna().any():
        raise ValueError("Phase 1B temporal career features require nonmissing analysis release dates")
    out = out.sort_values(
        ["credit_role", "person_id", "release_date_us", "film_id"], kind="stable"
    ).reset_index(drop=True)
    # rank(method='min') - 1 equals the number of observations at strictly earlier dates
    # because all same-date observations share the rank of the first row in that tie block.
    ranks = out.groupby(["credit_role", "person_id"], sort=False)["release_date_us"].rank(
        method="min", ascending=True
    )
    out["prior_corpus_films"] = (ranks - 1).astype("Int64")
    return out


def build_corpus_relative_person_features_v01(
    backbone: pd.DataFrame,
    person_links: pd.DataFrame,
) -> pd.DataFrame:
    required_backbone = {"film_id", "release_date_us_rt"}
    missing = required_backbone - set(backbone.columns)
    if missing:
        raise ValueError(f"Phase 1B backbone missing temporal columns: {sorted(missing)}")
    required_links = {"film_id", "person_id", "credit_role", "birth_year"}
    missing_links = required_links - set(person_links.columns)
    if missing_links:
        raise ValueError(f"Phase 1B person links missing columns: {sorted(missing_links)}")
    if backbone["film_id"].duplicated().any():
        raise ValueError("Phase 1B requires one Phase 1A backbone row per film_id")

    dates = backbone[["film_id", "release_date_us_rt"]].copy()
    dates["release_date_us"] = pd.to_datetime(dates["release_date_us_rt"], errors="coerce")
    if dates["release_date_us"].isna().any():
        ids = dates.loc[dates["release_date_us"].isna(), "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"Phase 1B missing canonical RT theatrical analysis dates: {ids}")
    dates["release_year_us"] = dates["release_date_us"].dt.year.astype("Int64")

    links = person_links.loc[:, ["film_id", "person_id", "credit_role", "birth_year"]].copy()
    links = links.loc[links["credit_role"].isin(["director", "writer", "principal_cast"])].copy()
    links = links.drop_duplicates(["film_id", "person_id", "credit_role"], keep="first")
    links = links.merge(dates[["film_id", "release_date_us", "release_year_us"]], on="film_id", how="inner", validate="many_to_one")
    links = _strict_prior_counts(links)

    birth = pd.to_numeric(links["birth_year"], errors="coerce")
    age = pd.to_numeric(links["release_year_us"], errors="coerce") - birth
    age = age.where(age.between(0, 120))
    links["age_years"] = age.astype("Float64")
    links["has_prior"] = links["prior_corpus_films"].fillna(0).gt(0)

    rows: list[dict[str, object]] = []
    role_prefix = {
        "director": "director",
        "writer": "writer",
        "principal_cast": "principal_cast",
    }
    for film_id, group in links.groupby("film_id", sort=True):
        rec: dict[str, object] = {"film_id": film_id}
        for role, prefix in role_prefix.items():
            part = group.loc[group["credit_role"].eq(role)]
            if part.empty:
                rec[f"{prefix}_prior_corpus_films_mean"] = np.nan
                rec[f"{prefix}_prior_corpus_films_max"] = np.nan
                rec[f"{prefix}_share_with_prior_corpus_film"] = np.nan
                rec[f"{prefix}_age_mean_years"] = np.nan
                rec[f"{prefix}_age_known_share"] = 0.0
                continue
            prior = pd.to_numeric(part["prior_corpus_films"], errors="coerce")
            rec[f"{prefix}_prior_corpus_films_mean"] = float(prior.mean())
            rec[f"{prefix}_prior_corpus_films_max"] = float(prior.max())
            rec[f"{prefix}_share_with_prior_corpus_film"] = float(part["has_prior"].mean())
            known_age = pd.to_numeric(part["age_years"], errors="coerce")
            rec[f"{prefix}_age_mean_years"] = (
                float(known_age.mean()) if known_age.notna().any() else np.nan
            )
            rec[f"{prefix}_age_known_share"] = float(known_age.notna().mean())
        rows.append(rec)

    out = pd.DataFrame(rows)
    all_films = backbone[["film_id"]].copy()
    out = all_films.merge(out, on="film_id", how="left", validate="one_to_one")
    # If a film has no links for a role, prior/age means remain missing and known-share is zero.
    for role in role_prefix.values():
        share_col = f"{role}_age_known_share"
        if share_col in out.columns:
            out[share_col] = pd.to_numeric(out[share_col], errors="coerce").fillna(0.0)
    return out.sort_values("film_id", kind="stable").reset_index(drop=True)


def build_phase1b_feature_candidates_v01(
    backbone: pd.DataFrame,
    person_links: pd.DataFrame,
) -> pd.DataFrame:
    assert_phase1a_v01_target_free_columns(backbone.columns)
    required = {
        "film_id",
        "imdb_id",
        "release_date_us_rt",
        "release_date_us_tmdb_first",
        "runtime_minutes_primary",
        "genres_rt",
        "genre_count_rt",
        "original_language",
        "mpa_rating",
        "rating_contents",
        "rating_contents_count",
        "distributor",
        "tmdb_us_theatrical_pattern",
        "imdb_director_count",
        "imdb_writer_count",
        "imdb_principal_cast_count",
    }
    missing = required - set(backbone.columns)
    if missing:
        raise ValueError(f"Phase 1B v0.1 Phase 1A backbone missing columns: {sorted(missing)}")
    if backbone["film_id"].isna().any() or not backbone["film_id"].is_unique:
        raise ValueError("Phase 1B requires unique, non-null film_id values")
    if backbone["imdb_id"].isna().any() or not backbone["imdb_id"].is_unique:
        raise ValueError("Phase 1B requires unique, non-null effective IMDb IDs")

    out = pd.DataFrame(index=backbone.index)
    out["film_id"] = backbone["film_id"].astype(str)
    out["imdb_id"] = backbone["imdb_id"].astype(str)

    # Canonical modeling chronology is the Rotten Tomatoes theatrical date used to construct
    # the Phase 0 cohort and bounded by the April 2023 source snapshot. TMDB remains
    # country-specific scope evidence only; later rereleases must not rewrite film chronology.
    release = pd.to_datetime(backbone["release_date_us_rt"], errors="coerce")
    if release.isna().any():
        ids = out.loc[release.isna(), "film_id"].head(10).tolist()
        raise ValueError(f"Phase 1B canonical RT analysis release date missing for: {ids}")
    out["release_date_us"] = release
    out["release_year_us"] = release.dt.year.astype("Int64")
    month = release.dt.month.astype(float)
    out["release_month_sin"] = np.sin(2.0 * math.pi * (month - 1.0) / 12.0)
    out["release_month_cos"] = np.cos(2.0 * math.pi * (month - 1.0) / 12.0)
    out["release_day_of_week_us"] = release.dt.day_name()

    runtime = pd.to_numeric(backbone["runtime_minutes_primary"], errors="coerce")
    out["runtime_minutes"] = runtime
    out["runtime_minutes_squared"] = runtime.pow(2)

    # Multi-label RT genre indicators.
    genre_sets = backbone["genres_rt"].map(lambda x: {token.casefold() for token in _pipe_tokens(x)})
    mapping = genre_feature_map(backbone)
    out["genre_count"] = pd.to_numeric(backbone["genre_count_rt"], errors="coerce").astype("Int64")
    for col, label in mapping.items():
        key = label.casefold()
        out[col] = genre_sets.map(lambda s, k=key: k in s).astype(bool)

    language = backbone["original_language"].map(lambda x: _clean_text(x) or "<missing>")
    out["language_base"] = language.map(normalize_language_base)
    out["language_missing"] = out["language_base"].eq("<missing>")
    out["language_english"] = out["language_base"].str.casefold().eq("english")

    out["mpa_rating_group"] = backbone["mpa_rating"].map(normalize_mpa_group)

    out["rating_contents_count"] = pd.to_numeric(
        backbone["rating_contents_count"], errors="coerce"
    ).fillna(0).astype("Int64")
    content_flags = backbone["rating_contents"].map(_rating_content_flags)
    for label in PHASE1B_V01_RATING_CONTENT_PATTERNS:
        out[f"rating_content_{label}"] = content_flags.map(lambda d, k=label: bool(d[k]))

    out["distributor"] = backbone["distributor"].map(lambda x: _clean_text(x) or "<missing>")
    out["tmdb_release_pattern"] = backbone["tmdb_us_theatrical_pattern"].astype(str)
    out["director_count"] = pd.to_numeric(backbone["imdb_director_count"], errors="coerce").fillna(0).astype("Int64")
    out["writer_count"] = pd.to_numeric(backbone["imdb_writer_count"], errors="coerce").fillna(0).astype("Int64")
    out["principal_cast_count"] = pd.to_numeric(backbone["imdb_principal_cast_count"], errors="coerce").fillna(0).astype("Int64")

    career = build_corpus_relative_person_features_v01(backbone, person_links)
    out = out.merge(career, on="film_id", how="left", validate="one_to_one")
    out["phase1b_feature_version"] = PHASE1B_V01_VERSION

    out = out.sort_values("film_id", kind="stable").reset_index(drop=True)
    assert_phase1a_v01_target_free_columns(out.columns)
    if out["film_id"].duplicated().any() or out["imdb_id"].duplicated().any():
        raise AssertionError("Phase 1B feature candidates lost one-row-per-film identity invariants")
    return out


def _registry_record(
    feature: str,
    family: str,
    status: str,
    source: str,
    definition: str,
    timing: str,
    encoding: str,
    missing_handling: str,
    leakage_risk: str,
    *,
    candidate_frame: bool,
    core_matrix: bool,
    preprocessing_fit_scope: str = "none",
) -> dict[str, object]:
    tier = {
        "core_predictor": "core",
        "secondary_predictor": "secondary",
        "sensitivity_only": "sensitivity",
        "diagnostic_only": "diagnostic",
        "not_direct_predictor": "none",
        "prohibited": "prohibited",
    }[status]
    return {
        "feature": feature,
        "feature_family": family,
        "modeling_status": status,
        "eligibility_tier": tier,
        "source": source,
        "definition": definition,
        "time_availability": timing,
        "recommended_encoding": encoding,
        "missing_handling": missing_handling,
        "leakage_risk": leakage_risk,
        "candidate_frame_column": bool(candidate_frame),
        "core_matrix_column": bool(core_matrix),
        "preprocessing_fit_scope": preprocessing_fit_scope,
    }


def build_predictor_eligibility_registry_v01(candidates: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    add = rows.append

    for col in PHASE1B_V01_IDENTIFIER_COLUMNS:
        add(_registry_record(
            col, "identifier", "not_direct_predictor", "Phase 0B/IMDb identity",
            "Stable film identity key; never a substantive predictor.", "preexisting identity",
            "none", "not applicable", "memorization/high-cardinality", candidate_frame=True,
            core_matrix=True,
        ))
    add(_registry_record(
        "release_date_us", "release_timing", "not_direct_predictor", "Rotten Tomatoes theatrical date via Phase 1A",
        "Canonical analysis chronology anchored to the RT theatrical date used in Phase 0 cohort construction.",
        "known at theatrical release", "context only", "must be nonmissing in current scope",
        "low", candidate_frame=True, core_matrix=False,
    ))
    add(_registry_record(
        "release_year_us", "release_timing", "core_predictor", "Rotten Tomatoes theatrical date via Phase 1A",
        "Calendar year of the canonical RT analysis release date.", "known at theatrical release",
        "continuous; scale inside training pipeline if needed", "none in current scope", "low",
        candidate_frame=True, core_matrix=True, preprocessing_fit_scope="training_fold_only_if_scaled",
    ))
    for col, trig in [("release_month_sin", "sine"), ("release_month_cos", "cosine")]:
        add(_registry_record(
            col, "release_timing", "core_predictor", "derived from canonical RT analysis release date",
            f"Cyclical month-of-year {trig} transform.", "known at theatrical release", "numeric",
            "none in current scope", "low", candidate_frame=True, core_matrix=True,
        ))
    add(_registry_record(
        "release_day_of_week_us", "release_timing", "core_predictor", "Rotten Tomatoes theatrical date via Phase 1A",
        "Day of week of the canonical RT analysis release date.", "known at theatrical release",
        "one-hot inside training pipeline", "none in current scope", "low",
        candidate_frame=True, core_matrix=True, preprocessing_fit_scope="training_fold_only",
    ))
    add(_registry_record(
        "runtime_minutes", "runtime", "core_predictor", "IMDb with RT fallback from Phase 1A",
        "Primary runtime in minutes.", "known before/at release", "continuous", "none", "low",
        candidate_frame=True, core_matrix=True,
    ))
    add(_registry_record(
        "runtime_minutes_squared", "runtime", "secondary_predictor", "derived from runtime_minutes",
        "Quadratic runtime term for nonlinear sensitivity/model specifications.", "known before/at release",
        "continuous; use only with compatible model specification", "none", "low",
        candidate_frame=True, core_matrix=False,
    ))
    add(_registry_record(
        "genre_count", "genre", "core_predictor", "Rotten Tomatoes genres_raw via Phase 1A",
        "Number of RT genre labels attached to the film.", "known at/near release", "count",
        "none", "low", candidate_frame=True, core_matrix=True,
    ))
    for col in sorted(c for c in candidates.columns if c.startswith("genre_") and c != "genre_count"):
        add(_registry_record(
            col, "genre", "core_predictor", "Rotten Tomatoes genres_raw via Phase 1A",
            "Multi-label genre membership indicator derived without target information.",
            "known at/near release", "binary", "false when genre absent", "low",
            candidate_frame=True, core_matrix=True,
        ))
    add(_registry_record(
        "language_english", "language", "core_predictor", "Rotten Tomatoes original_language",
        "Indicator that the normalized base language is English.", "known at/near release", "binary",
        "paired with language_missing", "low", candidate_frame=True, core_matrix=True,
    ))
    add(_registry_record(
        "language_missing", "language", "core_predictor", "Rotten Tomatoes original_language",
        "Indicator that original-language metadata is unavailable.", "database metadata at build time",
        "binary", "explicit missingness indicator", "database-coverage artifact possible",
        candidate_frame=True, core_matrix=True,
    ))
    add(_registry_record(
        "language_base", "language", "secondary_predictor", "Rotten Tomatoes original_language",
        "Regional qualifier stripped from language label; rare levels must be grouped inside training folds.",
        "known at/near release", "fold-aware categorical rare-level grouping/one-hot",
        "explicit <missing> level", "database-coverage and high-cardinality",
        candidate_frame=True, core_matrix=False, preprocessing_fit_scope="training_fold_only",
    ))
    add(_registry_record(
        "mpa_rating_group", "content_rating", "core_predictor", "Rotten Tomatoes mpa_rating",
        "G/PG/PG-13/R/NC-17 with non-MPA values as other and missing/unrated combined.",
        "known at/near release when rated", "one-hot inside training pipeline",
        "unrated_or_missing explicit level", "missingness varies by film type/era",
        candidate_frame=True, core_matrix=True, preprocessing_fit_scope="training_fold_only",
    ))
    add(_registry_record(
        "tmdb_release_pattern", "distribution", "core_predictor", "TMDB U.S. release evidence",
        "limited_only, theatrical_only, or limited_and_theatrical documentation pattern.",
        "distribution plan observable at/near release", "one-hot inside training pipeline", "none in scope",
        "TMDB documentation coverage may vary", candidate_frame=True, core_matrix=True,
        preprocessing_fit_scope="training_fold_only",
    ))
    for col in ["director_count", "writer_count", "principal_cast_count"]:
        add(_registry_record(
            col, "personnel_counts", "core_predictor", "IMDb structured credits via Phase 1A",
            f"Unique structured {col.replace('_count', '').replace('_', ' ')} count.",
            "credits known at/near release", "count", "zero retained as observed/metadata absence",
            "low", candidate_frame=True, core_matrix=True,
        ))
    add(_registry_record(
        "distributor", "distribution", "secondary_predictor", "Rotten Tomatoes distributor",
        "Raw normalized distributor label; no global top-N grouping is baked into the static matrix.",
        "known at/near release", "fold-aware rare-level grouping/one-hot or hashing",
        "explicit <missing> level", "high cardinality; future-frequency leakage if grouped globally",
        candidate_frame=True, core_matrix=False, preprocessing_fit_scope="training_fold_only",
    ))
    add(_registry_record(
        "rating_contents_count", "content_rating", "secondary_predictor", "Rotten Tomatoes rating contents",
        "Count of rating-content descriptor tokens.", "known at/near release when rated", "count",
        "zero includes missing/unrated; interpret with rating group", "historical wording practices vary",
        candidate_frame=True, core_matrix=False,
    ))
    for col in sorted(c for c in candidates.columns if c.startswith("rating_content_")):
        add(_registry_record(
            col, "content_rating", "secondary_predictor", "Rotten Tomatoes rating contents",
            "Transparent lexical indicator from MPA/RT rating-content descriptors.",
            "known at/near release when rated", "binary", "false if descriptor absent or field missing",
            "descriptor wording changed historically", candidate_frame=True, core_matrix=False,
        ))

    for role in ["director", "writer", "principal_cast"]:
        for suffix, definition in [
            ("prior_corpus_films_mean", "Mean number of strictly earlier same-role films in the provisional corpus among credited people."),
            ("prior_corpus_films_max", "Maximum number of strictly earlier same-role films in the provisional corpus among credited people."),
            ("share_with_prior_corpus_film", "Share of credited people with at least one strictly earlier same-role film in the provisional corpus."),
        ]:
            col = f"{role}_{suffix}"
            add(_registry_record(
                col, "corpus_relative_career_history", "secondary_predictor", "Phase 1A person links + canonical U.S. release dates",
                definition + " This is corpus-relative, not an industry-wide career count.",
                "strictly prior releases only", "continuous", "missing when no role links exist",
                "sample-dependent but temporally guarded", candidate_frame=True, core_matrix=False,
            ))
        for suffix, definition in [
            ("age_mean_years", "Mean approximate age (release year minus IMDb birth year) among credited people with known birth year."),
            ("age_known_share", "Share of credited people with a usable IMDb birth year."),
        ]:
            col = f"{role}_{suffix}"
            add(_registry_record(
                col, "person_age", "secondary_predictor", "IMDb name.basics birth year + U.S. release year",
                definition, "birth year preexisting; focal release year at release", "continuous",
                "retain missing means and known-share measure", "birth-year coverage is incomplete",
                candidate_frame=True, core_matrix=False,
            ))

    # Context/version column lives in candidate frame but is never a predictor.
    add(_registry_record(
        "phase1b_feature_version", "provenance", "not_direct_predictor", "Phase 1B",
        "Feature-build version label.", "build-time provenance", "none", "not applicable", "none",
        candidate_frame=True, core_matrix=False,
    ))

    # Phase 1A fields deliberately excluded from the predictor frame.
    excluded = [
        ("sound_mix", "sensitivity_only", "Sparse/high-cardinality technical metadata; not core baseline."),
        ("release_date_us_rt", "diagnostic_only", "Alternate release-date source retained for provenance."),
        ("release_date_rt_minus_tmdb_days", "diagnostic_only", "Cross-source date disagreement diagnostic."),
        ("runtime_primary_source", "diagnostic_only", "Source provenance, not substantive film characteristic."),
        ("runtime_abs_diff_minutes", "diagnostic_only", "Cross-source runtime consistency diagnostic."),
        ("release_year_abs_diff", "diagnostic_only", "Cross-source year consistency diagnostic."),
        ("genre_literal_set_match_rt_imdb", "diagnostic_only", "Cross-source genre consistency diagnostic."),
        ("phase1a_identity_source", "diagnostic_only", "Identity provenance only."),
        ("phase1a_feature_scope_status", "diagnostic_only", "Scope provenance only."),
    ]
    for feature, status, definition in excluded:
        add(_registry_record(
            feature, "phase1a_diagnostic_or_sensitivity", status, "Phase 1A metadata backbone",
            definition, "build/provenance", "not in primary predictor frame", "not applicable",
            "database/provenance artifact", candidate_frame=False, core_matrix=False,
        ))

    for feature, reason in [
        ("critic_score", "Primary reception target."),
        ("audience_score", "Primary reception target."),
        ("score_gap and reception labels", "Directly derived from target outcomes."),
        ("box_office_raw", "Accumulated gross can be downstream of reception/release success."),
        ("release_date_streaming", "Post-theatrical timing may respond to distribution outcomes."),
        ("critic review support/count fields", "Measurement-support diagnostic, not film predictor."),
        ("award outcomes", "Generally post-release/post-reception."),
    ]:
        add(_registry_record(
            feature, "quarantined", "prohibited", "Quarantined upstream/source family", reason,
            "outcome or post-release", "never include in Phase 1B predictors", "not applicable",
            "prohibited target/post-release leakage", candidate_frame=False, core_matrix=False,
        ))

    registry = pd.DataFrame(rows)
    if registry["feature"].duplicated().any():
        dups = registry.loc[registry["feature"].duplicated(keep=False), "feature"].tolist()
        raise AssertionError(f"Phase 1B predictor registry has duplicate feature rows: {dups}")
    return registry.sort_values(
        ["eligibility_tier", "feature_family", "feature"], kind="stable"
    ).reset_index(drop=True)


def build_phase1b_core_predictor_matrix_v01(
    candidates: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    core = registry.loc[registry["core_matrix_column"].astype(bool), "feature"].tolist()
    missing = set(core) - set(candidates.columns)
    if missing:
        raise ValueError(f"Phase 1B core matrix registry references missing columns: {sorted(missing)}")
    out = candidates.loc[:, core].copy()
    if out["film_id"].duplicated().any() or out["imdb_id"].duplicated().any():
        raise AssertionError("Phase 1B core matrix lost identity uniqueness")
    assert_phase1a_v01_target_free_columns(out.columns)
    return out


def feature_missingness_v01(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    n = len(frame)
    for col in frame.columns:
        series = frame[col]
        if pd.api.types.is_string_dtype(series) or series.dtype == object:
            missing = series.isna() | series.astype("string").fillna("").str.strip().isin(["", "<missing>"])
        else:
            missing = series.isna()
        rows.append({
            "feature": col,
            "rows": n,
            "missing_rows": int(missing.sum()),
            "missing_rate": float(missing.mean()) if n else 0.0,
            "nonmissing_rows": int((~missing).sum()),
            "unique_nonmissing": int(series.loc[~missing].nunique(dropna=True)),
        })
    return pd.DataFrame(rows).sort_values(["missing_rate", "feature"], ascending=[False, True], kind="stable").reset_index(drop=True)


def _level_table(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    values = frame[column].astype("string").fillna("<missing>").replace("", "<missing>")
    out = values.value_counts(dropna=False).rename_axis(column).reset_index(name="film_count")
    out["film_rate"] = out["film_count"] / len(frame) if len(frame) else 0.0
    return out.sort_values(["film_count", column], ascending=[False, True], kind="stable").reset_index(drop=True)


def build_phase1b_v01_reports(
    candidates: pd.DataFrame,
    core: pd.DataFrame,
    registry: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    genre_cols = sorted(c for c in candidates.columns if c.startswith("genre_") and c != "genre_count")
    genre_rows = [{
        "feature": col,
        "film_count": int(candidates[col].fillna(False).astype(bool).sum()),
        "film_rate": float(candidates[col].fillna(False).astype(bool).mean()),
    } for col in genre_cols]
    content_cols = sorted(c for c in candidates.columns if c.startswith("rating_content_"))
    content_rows = [{
        "feature": col,
        "film_count": int(candidates[col].fillna(False).astype(bool).sum()),
        "film_rate": float(candidates[col].fillna(False).astype(bool).mean()),
    } for col in content_cols]
    tier = (
        registry.groupby(["modeling_status", "eligibility_tier"], dropna=False)
        .size().reset_index(name="feature_count")
        .sort_values(["eligibility_tier", "modeling_status"], kind="stable")
        .reset_index(drop=True)
    )
    career_cols = [
        c for c in candidates.columns
        if "prior_corpus" in c or c.endswith("_age_mean_years") or c.endswith("_age_known_share")
    ]
    career = feature_missingness_v01(candidates[["film_id", *career_cols]])
    return {
        "predictor_eligibility_registry": registry,
        "feature_missingness": feature_missingness_v01(candidates),
        "core_feature_missingness": feature_missingness_v01(core),
        "feature_tier_summary": tier,
        "genre_feature_prevalence": pd.DataFrame(genre_rows).sort_values("film_count", ascending=False, kind="stable").reset_index(drop=True),
        "rating_content_feature_prevalence": pd.DataFrame(content_rows).sort_values("film_count", ascending=False, kind="stable").reset_index(drop=True),
        "language_base_levels": _level_table(candidates, "language_base"),
        "mpa_rating_group_levels": _level_table(candidates, "mpa_rating_group"),
        "release_pattern_levels": _level_table(candidates, "tmdb_release_pattern"),
        "career_history_coverage": career,
    }


def phase1b_v01_summary(
    candidates: pd.DataFrame,
    core: pd.DataFrame,
    registry: pd.DataFrame,
    reports: dict[str, pd.DataFrame],
) -> dict[str, object]:
    core_features = registry.loc[registry["modeling_status"].eq("core_predictor"), "feature"]
    secondary_features = registry.loc[registry["modeling_status"].eq("secondary_predictor"), "feature"]
    genre_features = [c for c in candidates.columns if c.startswith("genre_") and c != "genre_count"]
    rating_content_features = [c for c in candidates.columns if c.startswith("rating_content_")]
    return {
        "phase": "1B_feature_engineering_and_predictor_eligibility_review_v0.1.1",
        "phase1a_v01_status": "closed_validated_input",
        "film_rows": int(len(candidates)),
        "unique_film_ids": int(candidates["film_id"].nunique()),
        "unique_imdb_ids": int(candidates["imdb_id"].nunique()),
        "candidate_frame_columns": int(len(candidates.columns)),
        "core_matrix_columns_including_ids": int(len(core.columns)),
        "core_predictor_features": int(len(core_features)),
        "secondary_predictor_features": int(len(secondary_features)),
        "genre_indicator_features": int(len(genre_features)),
        "rating_content_indicator_features": int(len(rating_content_features)),
        "canonical_release_timing_source": "Rotten_Tomatoes_releaseDateTheaters_from_Phase0_cohort; TMDB_country_specific_dates_retained_for_scope_evidence_only",
        "career_history_semantics": "corpus_relative_same_role_prior_films_only; strictly earlier canonical RT analysis release dates; same-date ties are not prior; not industry-wide experience",
        "distributor_encoding_policy": "raw_label_retained_as_secondary; any rare-level grouping/encoding must be fit on training fold only",
        "language_encoding_policy": "English binary is core; base-language multicategory is secondary and fold-aware",
        "target_scores_used": False,
        "target_derived_labels_used": False,
        "box_office_used": False,
        "streaming_release_date_used": False,
        "award_outcomes_used": False,
        "sound_mix_in_primary_candidate_frame": False,
        "phase0b_scope_reclassified": False,
        "final_thesis_population_claimed": False,
        "next_stage": "Phase_1C_modeling_design_and_temporal_split_preflight_after_review_of_phase1b_v0.1_reports",
    }

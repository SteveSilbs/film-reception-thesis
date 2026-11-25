#!/usr/bin/env python3
"""
DMC Film Reception Thesis — Exploratory Plot/Report Package v0.1.3

Default input:
    data/processed/dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet

Run from repository root:
    python scripts/build_dmc_exploratory_plots_v013.py

Generates a full descriptive plot/report package with automatic column detection:
- Overall critic / audience / average score histograms
- Rating histograms by genre and critic-vs-audience overlays
- Runtime vs critic/audience/average scatterplots
- Runtime-binned mean/median rating plots
- Movies-per-director / actor / writer / production-company histograms
- Integrity-screened numeric-variable vs rating screens and top scatterplots
- Integrity-screened categorical-variable vs rating screens and top mean/box plots
- Explicit field taxonomy: metadata / outcome / outcome_derived / audit /
  identifier / post_release / unknown
- Quarantine of score-derived targets, reconstructed critic measures, and MPA
  audit/provenance fields from substantive variable screening
- Variable spread rankings relative to critic/audience/average ratings
- MPA/MPAA rating plots
- MPA/MPAA × genre score heatmaps
- Genre mean critic vs audience scatter
- Column inventory, detected-column audit, summary tables, plot manifest,
  hashes, and Markdown report

Uses matplotlib only. No seaborn dependency.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


VERSION = "0.1.3-mpa-representation-dedup"

DEFAULT_DATA = Path(
    "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet"
)
DEFAULT_OUT = Path("reports/dmc_exploratory_plots_v013")

DEFAULT_PERSON_LINKS = Path("data/processed/phase1a_imdb_person_links_v01.csv.gz")
DEFAULT_ENTITY_BRIDGE = Path("reports/phase5er/phase5er_v01_entity_film_bridge.csv.gz")


# ---------------------------------------------------------------------------
# Column autodetection
# ---------------------------------------------------------------------------

ROLE_CANDIDATES: dict[str, list[str]] = {
    "critic_score": [
        "critic_score", "critics_score", "criticScore", "tomatoMeter",
        "tomatometer", "tomato_meter", "tomatometer_score",
        "rt_critic_score", "criticscore",
    ],
    "audience_score": [
        "audience_score", "audienceScore", "audiencescore",
        "audience_rating", "audience_rating_score", "user_score",
        "rt_audience_score",
    ],
    "runtime_minutes": [
        "runtime_minutes", "runtimeMinutes", "runtime_min", "runtime",
        "duration_minutes", "duration_min", "movie_runtime",
    ],
    "release_year": [
        "release_year", "theatrical_release_year", "year",
        "master_release_year", "us_release_year",
    ],
    "release_date": [
        "release_date_theaters", "theatrical_release_date",
        "us_theatrical_release_date", "release_date", "releaseDateTheaters",
    ],
    "genre": [
        "genres", "genres_raw", "genre_list", "genre_names",
        "genre", "primary_genre",
    ],
    "director": [
        "directors", "director_names", "directors_list", "director_list",
        "director",
    ],
    "actor": [
        "actors", "actor_names", "actors_list", "cast",
        "principal_cast", "principal_cast_names", "cast_names",
    ],
    "writer": [
        "writers", "writer_names", "writers_list", "writer_list",
        "screenwriters", "writer",
    ],
    "production_company": [
        "production_companies", "production_company_names",
        "production_companies_list", "company_names",
        "production_company", "companies",
    ],
    "mpa_group": [
        "mpa_rating_group_enriched", "mpa_rating_group",
        "mpaa_rating_group", "mpa_group", "mpaa_group",
        "content_rating_group",
    ],
    "mpa_raw": [
        "mpa_rating_raw_enriched", "mpa_rating_raw",
        "mpaa_rating", "mpa_rating", "rating",
    ],
    "language": [
        "original_language_raw", "original_language", "language",
        "primary_language",
    ],
    "english_flag": [
        "english_language_flag", "is_english", "english_flag",
        "original_language_is_english",
    ],
    "release_pattern": [
        "release_pattern", "tmdb_release_pattern", "us_release_pattern",
        "theatrical_release_pattern",
    ],
    "documentary_flag": [
        "documentary_flag", "is_documentary", "documentary",
    ],
    "distributor": [
        "distributor", "distributor_name", "theatrical_distributor",
    ],
    "film_id": [
        "film_id", "canonical_film_id", "rt_film_id",
    ],
    "imdb_id": [
        "imdb_id", "effective_imdb_id", "working_imdb_id",
    ],
    "rt_id": [
        "rt_id", "rotten_tomatoes_id", "rottenTomatoesId", "movie_id",
    ],
    "title": [
        "master_title", "title", "movie_title", "name",
    ],
}

ROLE_TOKEN_RULES: dict[str, tuple[set[str], set[str]]] = {
    "critic_score": ({"critic", "score"}, {"count", "review", "pred", "prob"}),
    "audience_score": ({"audience", "score"}, {"count", "ratingcount", "pred", "prob"}),
    "runtime_minutes": ({"runtime"}, {"difference", "diff"}),
    "release_year": ({"release", "year"}, {"person", "birth", "death"}),
    "release_date": ({"release", "date"}, {"stream", "digital"}),
    "genre": ({"genre"}, {"count", "num", "n"}),
    "director": ({"director"}, {"count", "num", "n"}),
    "actor": ({"actor"}, {"count", "num", "n"}),
    "writer": ({"writer"}, {"count", "num", "n"}),
    "production_company": ({"production", "compan"}, {"count", "num", "n"}),
    "mpa_group": ({"mpa", "group"}, {"original", "pre"}),
    "mpa_raw": ({"mpa", "rating"}, {"group", "original", "pre"}),
    "language": ({"language"}, {"flag", "english"}),
    "english_flag": ({"english"}, {"name"}),
    "release_pattern": ({"release", "pattern"}, set()),
    "documentary_flag": ({"documentary"}, {"genre"}),
    "distributor": ({"distributor"}, {"count", "num"}),
    "film_id": ({"film", "id"}, set()),
    "imdb_id": ({"imdb", "id"}, set()),
    "rt_id": ({"rt", "id"}, set()),
    "title": ({"title"}, {"original"}),
}


def normalize_colname(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def tokenish(name: str) -> set[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", str(name))
    toks = re.split(r"[^A-Za-z0-9]+", s.lower())
    return {t for t in toks if t}


def detect_column(columns: Iterable[str], role: str) -> tuple[str | None, str]:
    cols = list(columns)
    norm_to_cols: dict[str, list[str]] = {}
    for c in cols:
        norm_to_cols.setdefault(normalize_colname(c), []).append(c)

    for candidate in ROLE_CANDIDATES.get(role, []):
        n = normalize_colname(candidate)
        if n in norm_to_cols:
            found = sorted(norm_to_cols[n], key=lambda x: (len(x), x))[0]
            return found, f"exact_alias:{candidate}"

    required, excluded = ROLE_TOKEN_RULES.get(role, (set(), set()))
    scored = []
    for c in cols:
        low = str(c).lower()
        toks = tokenish(c)
        norm = normalize_colname(c)
        req_hits = sum(
            1 for req in required
            if any(req in t for t in toks) or req in norm
        )
        if required and req_hits < len(required):
            continue
        exc_hits = sum(
            1 for exc in excluded
            if any(exc in t for t in toks) or exc in norm
        )
        # For personnel/company/genre roles, excluded count-like tokens indicate
        # a summary feature rather than a list/name column. Do not fuzzy-detect it.
        if role in {"actor", "director", "writer", "production_company", "genre"} and exc_hits:
            continue
        score = req_hits * 10 - exc_hits * 8
        if role in low:
            score += 3
        if low.endswith("_raw") and role not in {"mpa_raw", "language"}:
            score -= 1
        scored.append((score, len(c), c))

    if scored:
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        score, _, c = scored[0]
        if score > 0:
            return c, f"fuzzy_score:{score}"
    return None, "not_found"


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_text(v: Any) -> str:
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    return str(v).strip()


def safe_filename(text: Any) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")
    return s[:180] if len(s) > 180 else s


def pretty(name: str) -> str:
    return re.sub(r"\s+", " ", name.replace("_", " ").strip()).title()


def parse_multi_value(value: Any, allow_comma: bool = True) -> list[str]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [clean_text(x) for x in value.tolist() if clean_text(x)]
    if isinstance(value, (list, tuple, set)):
        return [clean_text(x) for x in value if clean_text(x)]
    if hasattr(value, "as_py"):
        try:
            py = value.as_py()
            if isinstance(py, (list, tuple)):
                return [clean_text(x) for x in py if clean_text(x)]
            value = py
        except Exception:
            pass
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    text = str(value).strip()
    if not text:
        return []

    if text[:1] in "[({" and text[-1:] in "])}":
        for loader in (json.loads, ast.literal_eval):
            try:
                result = loader(text)
                if isinstance(result, dict):
                    result = list(result.values())
                if isinstance(result, (list, tuple, set)):
                    return [clean_text(x) for x in result if clean_text(x)]
            except Exception:
                pass

    for sep in ("|", ";", " • ", " / "):
        if sep in text:
            return [x.strip() for x in text.split(sep) if x.strip()]
    if allow_comma and "," in text:
        return [x.strip() for x in text.split(",") if x.strip()]
    return [text]


def column_looks_multivalue(series: pd.Series, sample_n: int = 250) -> bool:
    sample = series.dropna().head(sample_n)
    if sample.empty:
        return False
    listlike = 0
    delimited = 0
    checked = 0
    for v in sample:
        checked += 1
        if isinstance(v, (list, tuple, set, np.ndarray)):
            listlike += 1
            continue
        if hasattr(v, "as_py"):
            try:
                if isinstance(v.as_py(), (list, tuple)):
                    listlike += 1
                    continue
            except Exception:
                pass
        s = str(v)
        if "|" in s or ";" in s or (s.strip().startswith("[") and s.strip().endswith("]")):
            delimited += 1
    if checked == 0:
        return False
    return (listlike / checked >= 0.05) or (delimited / checked >= 0.20)


def explode_multivalue(
    data: pd.DataFrame,
    column: str,
    value_name: str,
    allow_comma: bool = True,
) -> pd.DataFrame:
    temp = data.copy()
    temp[column] = temp[column].apply(
        lambda x: parse_multi_value(x, allow_comma=allow_comma)
    )
    temp = temp.explode(column)
    temp[column] = temp[column].map(clean_text)
    temp = temp[temp[column].ne("")].copy()
    return temp.rename(columns={column: value_name})


def score_bins() -> np.ndarray:
    return np.arange(0, 105, 5)


def is_identifier_like(name: str) -> bool:
    low = name.lower()
    norm = normalize_colname(name)
    patterns = [
        r"(^|_)id($|_)", r"imdb", r"tmdb", r"rotten.*tomato.*id",
        r"(^|_)index($|_)", r"rownum", r"hash", r"certificate",
        r"(^|_)key($|_)", r"url", r"uri",
    ]
    return any(re.search(p, low) for p in patterns) or norm in {"id", "movieid", "filmid"}


def is_target_derived_or_leaky_label(name: str, critic_col: str, audience_col: str) -> bool:
    """Legacy-compatible guard; the v0.1.1 taxonomy is the authoritative filter."""
    low = name.lower()
    if name in {critic_col, audience_col, "average_rating"}:
        return True
    blocked = [
        "score_gap", "gap_direction", "gap_class", "reception_class",
        "polarity_class", "polarization", "polarisation", "polarised", "polarized",
        "target", "label", "prediction", "predicted", "probability", "prob_",
        "residual", "error", "fold", "split_assignment",
        "tomatometer_reconstructed", "critic_score_reconstructed",
        "audience_score_reconstructed", "fresh_share", "rotten_share",
        "wilson95", "wilson_95", "wilson_lower", "wilson_upper",
    ]
    return any(x in low for x in blocked)


FIELD_CLASSES = (
    "metadata",
    "outcome",
    "outcome_derived",
    "audit",
    "identifier",
    "post_release",
    "unknown",
)


def is_raw_multilabel_genre_column(name: str, detected_genre: str | None = None) -> bool:
    """True for raw/list genre fields that must use the dedicated explode logic."""
    low = str(name).lower()
    exact = {
        "genres", "genres_raw", "genre_list", "genre_names", "genres_list",
        "genre_raw", "genre_raw_list", "all_genres",
    }
    if low in exact:
        return True
    if detected_genre and name == detected_genre:
        # The dedicated genre path owns the detected multi-label genre field.
        return True
    if low.startswith("genres_") and not low.startswith("genres_count"):
        return True
    return False


def is_mpa_rating_representation(name: str) -> bool:
    """
    True for substantive MPA/MPAA rating representations.

    Multiple columns can encode the same underlying MPA concept (for example
    raw, harmonized, grouped, or enriched forms). v0.1.3 treats them as one
    conceptual variable so alternate encodings cannot duplicate either the
    statistical spread ranking or the generic categorical plots.
    """
    low = str(name).lower()

    exact = {
        "mpa_rating_raw_enriched",
        "mpa_rating_harmonized",
        "mpa_rating_group_enriched",
        "mpa_rating_raw",
        "mpa_rating_group",
        "mpaa_rating_raw",
        "mpaa_rating_harmonized",
        "mpaa_rating_group",
        "mpaa_rating",
        "mpa_rating",
        "mpa_group",
        "mpaa_group",
        "content_rating",
        "content_rating_group",
    }
    if low in exact:
        return True

    has_mpa_prefix = low.startswith("mpa_") or low.startswith("mpaa_")
    has_rating_semantics = any(
        term in low
        for term in (
            "rating_raw",
            "rating_group",
            "rating_harmon",
            "content_rating",
        )
    )

    audit_terms = (
        "override", "audit", "source", "confidence", "status", "review",
        "resolution", "method", "evidence", "closeout", "manual",
        "original", "pre_manual", "candidate", "lookup", "conflict",
        "enrichment", "generated", "version", "needs_",
    )

    return (
        has_mpa_prefix
        and has_rating_semantics
        and not any(term in low for term in audit_terms)
    )


# Backward-compatible taxonomy helper.
def is_canonical_mpa_metadata(name: str) -> bool:
    return is_mpa_rating_representation(name)


def classify_field(
    name: str,
    series: pd.Series,
    detected: dict[str, str | None],
    critic_orig: str,
    audience_orig: str,
) -> tuple[str, str]:
    """
    Classify one source field into the seven requested analysis-integrity classes.

    Precedence is intentional: direct outcomes -> outcome-derived -> audit/provenance
    -> identifiers -> post-release -> substantive metadata -> unknown.
    """
    low = name.lower()
    norm = normalize_colname(name)

    # 1) Direct outcomes.
    if name in {critic_orig, audience_orig} or norm in {
        normalize_colname(critic_orig), normalize_colname(audience_orig)
    }:
        return "outcome", "direct critic/audience reception outcome"

    direct_outcome_aliases = {
        "critic_score", "critics_score", "tomatometer", "tomato_meter",
        "audience_score", "audiencescore", "audience_rating_score",
    }
    if low in direct_outcome_aliases:
        return "outcome", "direct reception score alias"

    # 2) Outcome-derived / reconstructed reception measures.
    outcome_derived_terms = [
        "score_gap", "gap_direction", "gap_class", "gap_t", "reception_class",
        "reception_label", "polarity_class", "polarization", "polarisation",
        "polarized", "polarised", "both_positive", "both_negative",
        "critic_higher", "audience_higher", "similar_reception",
        "tomatometer_reconstructed", "reconstructed_tomatometer",
        "critic_score_reconstructed", "reconstructed_critic_score",
        "audience_score_reconstructed", "reconstructed_audience_score",
        "fresh_share", "rotten_share", "freshness_share", "fresh_pct",
        "rotten_pct", "wilson95", "wilson_95", "wilson_lower", "wilson_upper",
        "target", "prediction", "predicted", "probability", "prob_",
        "residual", "model_error", "classification_label",
    ]
    if any(term in low for term in outcome_derived_terms):
        return "outcome_derived", "derived from reception outcomes or reconstructed critic measures"

    # 3) MPA audit/provenance quarantine. Canonical final rating fields are kept.
    if low.startswith("mpa_") or low.startswith("mpaa_"):
        if is_canonical_mpa_metadata(name):
            return "metadata", "canonical final MPA/MPAA film metadata"
        mpa_audit_terms = [
            "override", "audit", "source", "confidence", "status", "review",
            "resolution", "method", "evidence", "closeout", "manual",
            "original", "pre_manual", "generated", "version", "needs_",
            "candidate", "lookup", "conflict", "enrichment",
        ]
        if any(term in low for term in mpa_audit_terms):
            return "audit", "MPA enrichment/adjudication provenance or audit field"

    # Strong detected substantive metadata roles outrank generic source-name
    # identifier heuristics (for example tmdb_release_pattern is metadata even
    # though its name contains the token "tmdb").
    metadata_roles = {
        "runtime_minutes", "release_year", "release_date", "genre", "director",
        "actor", "writer", "production_company", "mpa_group", "mpa_raw",
        "language", "english_flag", "release_pattern", "documentary_flag",
        "distributor", "title",
    }
    reverse_roles = {v: k for k, v in detected.items() if v}
    role = reverse_roles.get(name)
    if role in metadata_roles:
        return "metadata", f"detected substantive metadata role: {role}"

    # 4) General pipeline/audit/provenance fields.
    audit_terms = [
        "manual_review", "audit_", "_audit", "provenance", "resolution_method",
        "override_", "_override", "closeout", "needs_manual_review",
        "confidence", "generated_at", "pipeline_version", "schema_version",
        "source_hash", "input_hash", "output_hash", "exclusion_reason",
        "match_method", "match_confidence", "scope_reason", "scope_evidence",
        "identity_resolution", "review_status",
    ]
    if any(term in low for term in audit_terms):
        return "audit", "pipeline provenance, adjudication, matching, or audit field"

    # 5) Identifiers / keys / URLs / hashes.
    if is_identifier_like(name):
        return "identifier", "identifier, key, URL, or hash"

    # 6) Post-release descriptive variables. These remain available in the report
    # but are excluded from the cleaned metadata screen by default.
    post_release_terms = [
        "box_office", "boxoffice", "gross", "revenue", "award", "oscar",
        "critic_review_count", "audience_rating_count", "audience_count",
        "review_count", "num_reviews", "number_of_reviews", "fresh_critic_review_count",
        "rotten_critic_review_count", "streaming_release", "release_date_streaming",
        "digital_release", "home_video", "dvd_release", "blu_ray",
        "rating_count", "vote_count", "popularity",
    ]
    if any(term in low for term in post_release_terms):
        return "post_release", "post-release reception/commercial/availability variable"

    # 7) General metadata patterns. These are deliberately conservative: unknown
    # fields remain unknown rather than being automatically admitted to screening.
    metadata_terms = [
        "runtime", "release_year", "release_date_theater", "theatrical_release",
        "genre", "language", "english", "documentary", "distributor",
        "production_company", "production_companies", "director", "writer",
        "actor", "actress", "principal_cast", "cast_", "country", "countries",
        "budget", "sound_mix", "soundmix", "release_pattern", "limited_only",
        "theatrical_only", "wide_release", "limited_release", "studio",
        "production_status", "original_title", "primary_title", "title",
    ]
    if is_canonical_mpa_metadata(name) or any(term in low for term in metadata_terms):
        return "metadata", "substantive film/release/personnel metadata"

    return "unknown", "not confidently classified; quarantined from automatic screening"


def build_field_taxonomy(
    df: pd.DataFrame,
    source_columns: list[str],
    detected: dict[str, str | None],
    critic_orig: str,
    audience_orig: str,
) -> pd.DataFrame:
    rows = []
    detected_genre = detected.get("genre")

    for c in source_columns:
        cls, reason = classify_field(c, df[c], detected, critic_orig, audience_orig)
        raw_genre = is_raw_multilabel_genre_column(c, detected_genre)
        multivalue = column_looks_multivalue(df[c])
        screen_eligible = cls == "metadata" and not raw_genre
        screen_reason = (
            "eligible substantive metadata"
            if screen_eligible
            else (
                "raw multi-label genre handled only by dedicated genre analysis"
                if raw_genre
                else f"quarantined class={cls}"
            )
        )
        rows.append({
            "field": c,
            "field_class": cls,
            "classification_reason": reason,
            "dtype": str(df[c].dtype),
            "nonmissing": int(df[c].notna().sum()),
            "unique_nonmissing": (
                np.nan if multivalue else int(df[c].nunique(dropna=True))
            ),
            "looks_multivalue": bool(multivalue),
            "raw_multilabel_genre": bool(raw_genre),
            "automatic_screen_eligible": bool(screen_eligible),
            "screen_reason": screen_reason,
        })

    out = pd.DataFrame(rows)
    # Defensive guarantee requested by the user: every source field gets exactly
    # one of the seven allowed classes.
    bad = ~out["field_class"].isin(FIELD_CLASSES)
    if bad.any():
        raise ValueError(
            "Unexpected field taxonomy classes:\n"
            + out.loc[bad, ["field", "field_class"]].to_string(index=False)
        )
    if len(out) != len(source_columns) or out["field"].nunique() != len(source_columns):
        raise ValueError("Field taxonomy does not cover every source column exactly once.")
    return out


def is_long_text(series: pd.Series, sample_n: int = 250) -> bool:
    sample = series.dropna().astype(str).head(sample_n)
    if sample.empty:
        return False
    lengths = sample.str.len()
    return bool(lengths.mean() > 80 or lengths.quantile(0.90) > 150)


def detect_all_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role in ROLE_CANDIDATES:
        col, method = detect_column(df.columns, role)
        if col:
            try:
                unique = (
                    np.nan if column_looks_multivalue(df[col])
                    else int(df[col].nunique(dropna=True))
                )
            except Exception:
                unique = np.nan
        else:
            unique = np.nan
        rows.append({
            "role": role,
            "detected_column": col or "",
            "detection_method": method,
            "dtype": str(df[col].dtype) if col else "",
            "nonmissing": int(df[col].notna().sum()) if col else 0,
            "unique_nonmissing": unique,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot manager
# ---------------------------------------------------------------------------

@dataclass
class PlotRecord:
    number: int
    family: str
    rating: str
    variable: str
    title: str
    filename: str
    status: str
    n: int | None = None
    note: str = ""


class PlotManager:
    def __init__(self, plot_dir: Path, dpi: int):
        self.plot_dir = plot_dir
        self.dpi = dpi
        self.records: list[PlotRecord] = []
        self.counter = 0

    def save(
        self,
        fig,
        family: str,
        title: str,
        stem: str,
        rating: str = "",
        variable: str = "",
        n: int | None = None,
        note: str = "",
    ) -> Path:
        self.counter += 1
        filename = f"{self.counter:03d}_{safe_filename(stem)}.png"
        path = self.plot_dir / filename
        fig.tight_layout()
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        self.records.append(PlotRecord(
            self.counter, family, rating, variable, title,
            str(path), "generated", n, note,
        ))
        print(f"[plot {self.counter:03d}] {path.name}")
        return path

    def skip(self, family: str, title: str, reason: str, rating: str = "", variable: str = ""):
        self.counter += 1
        self.records.append(PlotRecord(
            self.counter, family, rating, variable, title,
            "", "skipped", None, reason,
        ))
        print(f"[skip {self.counter:03d}] {title}: {reason}")

    def error(self, family: str, title: str, reason: str, rating: str = "", variable: str = ""):
        self.counter += 1
        self.records.append(PlotRecord(
            self.counter, family, rating, variable, title,
            "", "error", None, reason,
        ))
        print(f"[ERROR {self.counter:03d}] {title}: {reason}")

    def dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(x) for x in self.records])


def guarded_plot(pm: PlotManager, family: str, title: str, func, **meta):
    try:
        return func()
    except Exception as exc:
        pm.error(
            family, title, f"{type(exc).__name__}: {exc}",
            rating=meta.get("rating", ""),
            variable=meta.get("variable", ""),
        )
        return None


# ---------------------------------------------------------------------------
# Statistical screens
# ---------------------------------------------------------------------------

def eta_squared(data: pd.DataFrame, category: str, score: str, min_group_size: int):
    temp = data[[category, score]].dropna().copy()
    if temp.empty:
        return None
    counts = temp[category].value_counts()
    keep = counts[counts >= min_group_size].index
    temp = temp[temp[category].isin(keep)]
    if temp[category].nunique() < 2:
        return None

    grand = temp[score].mean()
    between = 0.0
    for _, g in temp.groupby(category, observed=True):
        between += len(g) * float(g[score].mean() - grand) ** 2
    total = float(((temp[score] - grand) ** 2).sum())
    eta2 = between / total if total > 0 else np.nan

    means = temp.groupby(category, observed=True)[score].agg(["count", "mean"])
    hi = means["mean"].idxmax()
    lo = means["mean"].idxmin()
    return {
        "variable": category,
        "variable_type": "categorical",
        "rating": score,
        "n": int(len(temp)),
        "eligible_groups": int(len(means)),
        "score_spread_points": float(means.loc[hi, "mean"] - means.loc[lo, "mean"]),
        "highest_group": str(hi),
        "highest_group_mean": float(means.loc[hi, "mean"]),
        "lowest_group": str(lo),
        "lowest_group_mean": float(means.loc[lo, "mean"]),
        "eta_squared": float(eta2) if pd.notna(eta2) else np.nan,
        "pearson_r": np.nan,
        "spearman_r": np.nan,
        "method": "max eligible category mean - min eligible category mean",
    }


def numeric_decile_spread(data: pd.DataFrame, variable: str, score: str, min_n: int):
    temp = pd.DataFrame({
        "x": pd.to_numeric(data[variable], errors="coerce"),
        "y": pd.to_numeric(data[score], errors="coerce"),
    }).dropna()
    if len(temp) < min_n or temp["x"].nunique() < 5:
        return None
    try:
        temp["bin"] = pd.qcut(temp["x"], q=10, duplicates="drop")
    except Exception:
        return None
    bins = temp.groupby("bin", observed=True)["y"].agg(["count", "mean"])
    if len(bins) < 3:
        return None
    hi = bins["mean"].idxmax()
    lo = bins["mean"].idxmin()
    pearson = temp["x"].corr(temp["y"], method="pearson")
    spearman = temp["x"].corr(temp["y"], method="spearman")
    return {
        "variable": variable,
        "variable_type": "numeric",
        "rating": score,
        "n": int(len(temp)),
        "eligible_groups": int(len(bins)),
        "score_spread_points": float(bins.loc[hi, "mean"] - bins.loc[lo, "mean"]),
        "highest_group": str(hi),
        "highest_group_mean": float(bins.loc[hi, "mean"]),
        "lowest_group": str(lo),
        "lowest_group_mean": float(bins.loc[lo, "mean"]),
        "eta_squared": np.nan,
        "pearson_r": float(pearson) if pd.notna(pearson) else np.nan,
        "spearman_r": float(spearman) if pd.notna(spearman) else np.nan,
        "method": "max decile-bin mean - min decile-bin mean",
    }


def detect_numeric_screen_columns(
    df,
    critic_col,
    audience_col,
    min_n,
    taxonomy_map,
    allowed_classes={"metadata"},
):
    out = []
    for c in df.columns:
        if taxonomy_map.get(c) not in allowed_classes:
            continue
        if is_identifier_like(c) or is_target_derived_or_leaky_label(c, critic_col, audience_col):
            continue
        if is_raw_multilabel_genre_column(c):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            x = pd.to_numeric(df[c], errors="coerce")
        else:
            sample = df[c].dropna().head(500)
            if sample.empty:
                continue
            x_sample = pd.to_numeric(sample, errors="coerce")
            if x_sample.notna().mean() < 0.90:
                continue
            x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().sum() < min_n or x.nunique(dropna=True) < 5:
            continue
        out.append(c)
    return out


def detect_categorical_screen_columns(
    df,
    critic_col,
    audience_col,
    excluded_multivalue,
    min_group_size,
    max_levels,
    taxonomy_map,
    allowed_classes={"metadata"},
    detected_genre=None,
):
    out = []
    for c in df.columns:
        if taxonomy_map.get(c) not in allowed_classes:
            continue
        if c in excluded_multivalue:
            continue
        if is_raw_multilabel_genre_column(c, detected_genre):
            continue
        if is_identifier_like(c) or is_target_derived_or_leaky_label(c, critic_col, audience_col):
            continue
        if column_looks_multivalue(df[c]) or is_long_text(df[c]):
            continue
        s = df[c].dropna()
        if len(s) < min_group_size * 2:
            continue
        try:
            nunique = int(s.nunique())
        except Exception:
            continue
        if nunique < 2 or nunique > max_levels:
            continue
        counts = s.value_counts()
        if (counts >= min_group_size).sum() < 2:
            continue
        out.append(c)
    return out


def assert_clean_generic_plot_pool(
    fields,
    taxonomy_map,
    detected_genre,
    mpa_col,
    mpa_representation_fields,
):
    """
    Hard stop if any field entering the generic automatic plotting stage is
    not substantive metadata, is a raw multi-label genre string, is the
    any MPA/MPAA rating representation (handled by dedicated plots 113-121), or is an
    outcome-derived/leaky field.
    """
    problems = []

    for field in sorted(set(fields)):
        cls = taxonomy_map.get(field)
        if cls != "metadata":
            problems.append(
                (field, f"field_class={cls!r}; generic plotting requires metadata")
            )
        if is_raw_multilabel_genre_column(field, detected_genre):
            problems.append(
                (field, "raw multi-label genre must use dedicated exploded-genre analysis")
            )
        if field in set(mpa_representation_fields):
            kind = "canonical" if (mpa_col and field == mpa_col) else "alternate"
            problems.append(
                (
                    field,
                    f"{kind} MPA/MPAA representation must use the dedicated "
                    "MPA analysis instead of generic automatic plotting",
                )
            )
        if is_target_derived_or_leaky_label(field, "critic_score", "audience_score"):
            problems.append(
                (field, "outcome-derived/leaky field is prohibited")
            )

    if problems:
        details = "\n".join(f"  - {f}: {why}" for f, why in problems)
        raise ValueError(
            "Generic automatic plot-pool integrity assertion failed:\n" + details
        )


def build_automatic_plot_field_audit(
    field_taxonomy,
    numeric_rank_vars,
    categorical_rank_vars,
    exploded_genre_var,
    numeric_plot_vars,
    categorical_plot_vars,
    mpa_col,
    mpa_representation_fields,
):
    """
    Produce one audit table that distinguishes:
      - eligibility for statistical spread ranking
      - eligibility for generic automatic plotting

    Raw multi-label genre can be ranking-eligible only through its dedicated
    exploded-genre calculation. Exactly one canonical MPA representation may
    be ranking-eligible; every MPA representation is excluded from the generic
    plotter because plots 113-121 are definitive.
    """
    out = field_taxonomy[
        ["field", "field_class", "raw_multilabel_genre", "classification_reason"]
    ].copy()

    numeric_rank_set = set(numeric_rank_vars)
    categorical_rank_set = set(categorical_rank_vars)
    numeric_plot_set = set(numeric_plot_vars)
    categorical_plot_set = set(categorical_plot_vars)

    out["ranking_eligible_numeric"] = out["field"].isin(numeric_rank_set)
    out["ranking_eligible_categorical"] = out["field"].isin(categorical_rank_set)
    out["ranking_eligible_exploded_genre"] = (
        out["field"].eq(exploded_genre_var) if exploded_genre_var else False
    )
    out["statistical_ranking_eligible"] = (
        out["ranking_eligible_numeric"]
        | out["ranking_eligible_categorical"]
        | out["ranking_eligible_exploded_genre"]
    )

    out["generic_plot_eligible"] = (
        out["field"].isin(numeric_plot_set | categorical_plot_set)
    )

    def reason(row):
        f = row["field"]
        if row["generic_plot_eligible"]:
            return "eligible substantive metadata for generic automatic plotting"
        if exploded_genre_var and f == exploded_genre_var:
            return "ranked only via dedicated exploded-genre analysis; generic plot prohibited"
        if f in set(mpa_representation_fields):
            if mpa_col and f == mpa_col:
                return "canonical MPA representation: ranking eligible; dedicated MPA plots only"
            return "alternate MPA representation suppressed to prevent duplication"
        if row["statistical_ranking_eligible"]:
            return "ranking eligible but not selected for generic plotting"
        if row["field_class"] != "metadata":
            return f"quarantined class={row['field_class']}"
        if row["raw_multilabel_genre"]:
            return "raw multi-label genre prohibited from generic plotting"
        return "metadata not eligible for current automatic screen"

    out["generic_plot_reason"] = out.apply(reason, axis=1)
    return out


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def plot_overall_score_histograms(df, rating_cols, pm):
    for rating in rating_cols:
        values = pd.to_numeric(df[rating], errors="coerce").dropna()
        if values.empty:
            continue
        title = f"{pretty(rating)} distribution"
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.hist(values, bins=score_bins(), edgecolor="black", alpha=0.8)
        ax.set_xlim(0, 100)
        ax.set_xlabel(pretty(rating))
        ax.set_ylabel("Number of films")
        ax.set_title(f"{title}\nN={len(values):,}")
        pm.save(fig, "overall_score_histogram", title,
                f"overall_{rating}_histogram", rating=rating, n=len(values))


def plot_genre_histograms(df, genre_col, rating_cols, pm, top_genres):
    g = explode_multivalue(df[[genre_col] + rating_cols], genre_col, "genre", allow_comma=True)
    counts = g["genre"].value_counts()
    selected = list(counts.head(top_genres).index)
    for genre in selected:
        subset = g[g["genre"].eq(genre)]
        for rating in rating_cols:
            values = pd.to_numeric(subset[rating], errors="coerce").dropna()
            if values.empty:
                continue
            title = f"{pretty(rating)} distribution — {genre}"
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.hist(values, bins=score_bins(), edgecolor="black", alpha=0.8)
            ax.set_xlim(0, 100)
            ax.set_xlabel(pretty(rating))
            ax.set_ylabel("Number of film-genre assignments")
            ax.set_title(f"{title}\nN={len(values):,}")
            pm.save(fig, "genre_rating_histogram", title,
                    f"genre_{genre}_{rating}_hist", rating=rating,
                    variable=genre_col, n=len(values), note=f"Genre={genre}")

        c = pd.to_numeric(subset["critic_score"], errors="coerce").dropna()
        a = pd.to_numeric(subset["audience_score"], errors="coerce").dropna()
        if len(c) and len(a):
            title = f"Critic vs audience score distribution — {genre}"
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.hist(c, bins=score_bins(), alpha=0.55, label="Critics")
            ax.hist(a, bins=score_bins(), alpha=0.55, label="Audience")
            ax.set_xlim(0, 100)
            ax.set_xlabel("Rotten Tomatoes score")
            ax.set_ylabel("Number of film-genre assignments")
            ax.set_title(title)
            ax.legend()
            pm.save(fig, "genre_critic_audience_overlay", title,
                    f"genre_{genre}_critic_audience_overlay",
                    variable=genre_col, n=len(subset), note=f"Genre={genre}")
    return g, counts


def plot_runtime_scatter(df, runtime_col, rating_cols, pm):
    for rating in rating_cols:
        temp = pd.DataFrame({
            "runtime": pd.to_numeric(df[runtime_col], errors="coerce"),
            "rating": pd.to_numeric(df[rating], errors="coerce"),
        }).dropna()
        if temp.empty:
            continue
        title = f"Runtime vs {pretty(rating)}"
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.scatter(temp["runtime"], temp["rating"], alpha=0.20, s=15)
        ax.set_xlabel("Runtime (minutes)")
        ax.set_ylabel(pretty(rating))
        ax.set_ylim(0, 100)
        ax.set_title(f"{title}\nN={len(temp):,}")
        lo = max(0, float(temp["runtime"].quantile(0.005)))
        hi = float(temp["runtime"].quantile(0.995))
        if hi > lo:
            ax.set_xlim(lo, hi)
        pm.save(fig, "runtime_scatter", title, f"runtime_vs_{rating}_scatter",
                rating=rating, variable=runtime_col, n=len(temp),
                note="X-axis clipped to 0.5th–99.5th runtime percentiles for readability.")


def plot_runtime_binned(df, runtime_col, rating_cols, pm, bin_width=10):
    runtime = pd.to_numeric(df[runtime_col], errors="coerce")
    valid = runtime.dropna()
    if valid.empty:
        return
    lower = max(0, math.floor(float(valid.quantile(0.01)) / bin_width) * bin_width)
    upper = math.ceil(float(valid.quantile(0.99)) / bin_width) * bin_width + bin_width
    edges = np.arange(lower, upper + bin_width, bin_width)
    for rating in rating_cols:
        temp = pd.DataFrame({
            "runtime": runtime,
            "rating": pd.to_numeric(df[rating], errors="coerce"),
        }).dropna()
        if len(temp) < 20:
            continue
        temp["runtime_bin"] = pd.cut(temp["runtime"], bins=edges)
        summary = temp.groupby("runtime_bin", observed=True)["rating"].agg(
            ["count", "mean", "median"]
        ).reset_index()
        summary = summary[summary["count"] >= 5].copy()
        if summary.empty:
            continue
        summary["midpoint"] = summary["runtime_bin"].apply(lambda x: float(x.mid))
        title = f"Mean {pretty(rating)} by runtime bin"
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(summary["midpoint"], summary["mean"], marker="o", label="Mean")
        ax.plot(summary["midpoint"], summary["median"], marker="o", label="Median")
        ax.set_xlabel(f"Runtime ({bin_width}-minute bins)")
        ax.set_ylabel(pretty(rating))
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.legend()
        pm.save(fig, "runtime_binned", title, f"runtime_binned_{rating}",
                rating=rating, variable=runtime_col, n=int(summary["count"].sum()))


def entity_counts(df, col):
    exploded = explode_multivalue(df[[col]], col, "entity", allow_comma=True)
    return exploded["entity"].value_counts()


def plot_entity_histograms(df, entity_roles, pm, table_dir, qcap):
    summary_rows = []
    for role, col in entity_roles.items():
        if not col:
            continue
        counts = entity_counts(df, col)
        if counts.empty:
            continue
        counts.rename_axis("entity").reset_index(name="film_count").to_csv(
            table_dir / f"{role}_film_counts.csv", index=False
        )
        summary_rows.append({
            "entity_type": role,
            "column": col,
            "unique_entities": int(len(counts)),
            "median_films": float(counts.median()),
            "mean_films": float(counts.mean()),
            "p90_films": float(counts.quantile(0.90)),
            "p99_films": float(counts.quantile(0.99)),
            "max_films": int(counts.max()),
        })
        cap = max(1, int(math.ceil(float(counts.quantile(qcap)))))
        plot_counts = counts[counts <= cap]
        if plot_counts.empty:
            plot_counts = counts

        title = f"Number of films per {role}"
        fig, ax = plt.subplots(figsize=(10, 7))
        max_val = int(plot_counts.max())
        bins = np.arange(0.5, max_val + 1.5, 1) if max_val <= 80 else min(60, max(15, int(np.sqrt(len(plot_counts)))))
        ax.hist(plot_counts, bins=bins, edgecolor="black")
        ax.set_xlabel(f"Films per {role}")
        ax.set_ylabel(f"Number of {role}s")
        ax.set_title(f"{title}\nEntities={len(counts):,}; displayed through q={qcap:.3f}")
        pm.save(fig, "entity_film_count_histogram", title,
                f"{role}_film_count_histogram", variable=col, n=len(counts),
                note=f"Right tail clipped at empirical q={qcap:.3f} for display only.")

        title2 = f"Number of films per {role} — log frequency"
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.hist(counts, bins=min(60, max(15, int(np.sqrt(len(counts))))), edgecolor="black")
        ax.set_yscale("log")
        ax.set_xlabel(f"Films per {role}")
        ax.set_ylabel(f"Number of {role}s (log scale)")
        ax.set_title(title2)
        pm.save(fig, "entity_film_count_histogram_log", title2,
                f"{role}_film_count_histogram_log", variable=col, n=len(counts))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(table_dir / "entity_count_summary.csv", index=False)
    return summary


def plot_entity_count_series(
    counts: pd.Series,
    role: str,
    source_label: str,
    pm: PlotManager,
    table_dir: Path,
    qcap: float,
):
    """Plot an externally sourced entity-film count series (used for actors)."""
    counts = counts.dropna().astype(int).sort_values(ascending=False)
    if counts.empty:
        return pd.DataFrame()

    counts.rename_axis("entity").reset_index(name="film_count").to_csv(
        table_dir / f"{role}_film_counts.csv", index=False
    )

    summary = pd.DataFrame([{
        "entity_type": role,
        "column": source_label,
        "unique_entities": int(len(counts)),
        "median_films": float(counts.median()),
        "mean_films": float(counts.mean()),
        "p90_films": float(counts.quantile(0.90)),
        "p99_films": float(counts.quantile(0.99)),
        "max_films": int(counts.max()),
    }])

    cap = max(1, int(math.ceil(float(counts.quantile(qcap)))))
    plot_counts = counts[counts <= cap]
    if plot_counts.empty:
        plot_counts = counts

    title = f"Number of films per {role}"
    fig, ax = plt.subplots(figsize=(10, 7))
    max_val = int(plot_counts.max())
    bins = (
        np.arange(0.5, max_val + 1.5, 1)
        if max_val <= 80
        else min(60, max(15, int(np.sqrt(len(plot_counts)))))
    )
    ax.hist(plot_counts, bins=bins, edgecolor="black")
    ax.set_xlabel(f"Films per {role}")
    ax.set_ylabel(f"Number of {role}s")
    ax.set_title(f"{title}\nEntities={len(counts):,}; source={source_label}")
    pm.save(
        fig, "entity_film_count_histogram", title,
        f"{role}_film_count_histogram",
        variable=source_label, n=len(counts),
        note=(
            f"Source={source_label}. Right tail clipped at empirical "
            f"q={qcap:.3f} for display only."
        ),
    )

    title2 = f"Number of films per {role} — log frequency"
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.hist(
        counts,
        bins=min(60, max(15, int(np.sqrt(len(counts))))),
        edgecolor="black",
    )
    ax.set_yscale("log")
    ax.set_xlabel(f"Films per {role}")
    ax.set_ylabel(f"Number of {role}s (log scale)")
    ax.set_title(f"{title2}\nsource={source_label}")
    pm.save(
        fig, "entity_film_count_histogram_log", title2,
        f"{role}_film_count_histogram_log",
        variable=source_label, n=len(counts),
    )
    return summary


def load_actor_counts_with_fallback(
    df: pd.DataFrame,
    detected: dict[str, str | None],
    person_links_path: Path,
    entity_bridge_path: Path,
) -> tuple[pd.Series, str, dict[str, Any]]:
    """
    Return actor -> unique film count.

    Priority:
      1. Actor/cast column inside v03, if actually present.
      2. Frozen Phase 1A IMDb person-link bridge.
      3. Phase 5E-R entity-film bridge.
    """
    diagnostics: dict[str, Any] = {
        "actor_column_in_v03": detected.get("actor"),
        "person_links_path": str(person_links_path),
        "entity_bridge_path": str(entity_bridge_path),
    }

    actor_col = detected.get("actor")
    if actor_col and actor_col in df.columns:
        actor_low = actor_col.lower()
        actor_looks_valid = (
            not pd.api.types.is_numeric_dtype(df[actor_col])
            and not any(tok in actor_low for tok in ["count", "num_actor", "n_actor"])
        )
        if actor_looks_valid:
            counts = entity_counts(df, actor_col)
            if not counts.empty:
                diagnostics["method"] = "v03_actor_column"
                diagnostics["unique_actors"] = int(len(counts))
                return counts, f"v03:{actor_col}", diagnostics
        else:
            diagnostics["ignored_v03_actor_candidate"] = actor_col

    # Phase 1A fallback — authoritative principal-cast person links.
    if person_links_path.exists():
        links = pd.read_csv(person_links_path, compression="infer", low_memory=False)
        diagnostics["phase1a_person_link_rows_raw"] = int(len(links))

        needed = {"person_name", "credit_role", "credit_category"}
        if needed.issubset(links.columns):
            acting = links[
                links["credit_role"].astype(str).eq("principal_cast")
                & links["credit_category"].astype(str).str.casefold().isin({"actor", "actress"})
            ].copy()

            # Restrict to the exact v03 film universe using the strongest common key.
            join_key = None
            v03_key = None
            for candidate in ["film_id", "imdb_id"]:
                dc = detected.get(candidate)
                if dc and dc in df.columns and candidate in acting.columns:
                    join_key = candidate
                    v03_key = dc
                    break

            if join_key and v03_key:
                universe = set(df[v03_key].dropna().astype(str))
                acting = acting[acting[join_key].astype(str).isin(universe)].copy()
                diagnostics["restricted_by"] = f"{v03_key}<->{join_key}"
            else:
                diagnostics["phase1a_skip_reason"] = "no common film_id/imdb_id key with v03"
                acting = acting.iloc[0:0].copy()

            if len(acting):
                acting["_film_key"] = acting[join_key].astype(str)
                if "person_id" in acting.columns:
                    acting["_person_key"] = acting["person_id"].fillna("").astype(str)
                    blank = acting["_person_key"].eq("")
                    acting.loc[blank, "_person_key"] = (
                        acting.loc[blank, "person_name"].fillna("").astype(str).str.casefold().str.strip()
                    )
                else:
                    acting["_person_key"] = (
                        acting["person_name"].fillna("").astype(str).str.casefold().str.strip()
                    )

                acting = acting[
                    acting["_person_key"].ne("") & acting["person_name"].notna()
                ].drop_duplicates(["_film_key", "_person_key"])

                # Count films by stable person key, retain a display name.
                names = (
                    acting.sort_values("person_name")
                    .groupby("_person_key", observed=True)["person_name"]
                    .first()
                )
                counts_by_key = acting.groupby("_person_key", observed=True)["_film_key"].nunique()
                counts = pd.Series(
                    counts_by_key.values,
                    index=[str(names.get(k, k)) for k in counts_by_key.index],
                    dtype="int64",
                ).sort_values(ascending=False)

                diagnostics["method"] = "phase1a_imdb_person_links_principal_cast"
                diagnostics["actor_links_after_filter"] = int(len(acting))
                diagnostics["unique_actors"] = int(len(counts))
                return counts, str(person_links_path), diagnostics

    # Phase 5E-R bridge fallback.
    if entity_bridge_path.exists():
        bridge = pd.read_csv(entity_bridge_path, compression="infer", low_memory=False)
        diagnostics["phase5er_bridge_rows_raw"] = int(len(bridge))
        type_col = next((c for c in ["entity_type", "entity_kind", "role"] if c in bridge.columns), None)
        name_col = next((c for c in ["entity_name", "person_name", "name"] if c in bridge.columns), None)
        film_col = next((c for c in ["film_id", "imdb_id"] if c in bridge.columns), None)
        if type_col and name_col and film_col:
            acting = bridge[bridge[type_col].astype(str).str.casefold().eq("actor")].copy()
            v03_key = detected.get(film_col)
            if v03_key and v03_key in df.columns:
                universe = set(df[v03_key].dropna().astype(str))
                acting = acting[acting[film_col].astype(str).isin(universe)]
                diagnostics["restricted_by"] = f"{v03_key}<->{film_col}"
            else:
                diagnostics["phase5er_skip_reason"] = f"no common {film_col} key with v03"
                acting = acting.iloc[0:0].copy()
            acting = acting.dropna(subset=[name_col, film_col]).drop_duplicates([name_col, film_col])
            if len(acting):
                counts = acting.groupby(name_col, observed=True)[film_col].nunique().sort_values(ascending=False)
                counts.index = counts.index.astype(str)
                diagnostics["method"] = "phase5er_entity_film_bridge_actor"
                diagnostics["actor_links_after_filter"] = int(len(acting))
                diagnostics["unique_actors"] = int(len(counts))
                return counts.astype(int), str(entity_bridge_path), diagnostics

    diagnostics["method"] = "not_available"
    return pd.Series(dtype="int64"), "<actor source unavailable>", diagnostics


def plot_generic_numeric(df, numeric_rank, rating_cols, pm, top_n):
    for rating in rating_cols:
        sub = numeric_rank[numeric_rank["rating"].eq(rating)].copy()
        if sub.empty:
            continue
        sub["abs_spearman"] = sub["spearman_r"].abs()
        vars_to_plot = list(sub.sort_values(
            ["abs_spearman", "score_spread_points"], ascending=[False, False]
        ).head(top_n)["variable"])
        for var in vars_to_plot:
            temp = pd.DataFrame({
                "x": pd.to_numeric(df[var], errors="coerce"),
                "y": pd.to_numeric(df[rating], errors="coerce"),
            }).dropna()
            if len(temp) < 20:
                continue
            title = f"{pretty(var)} vs {pretty(rating)}"
            fig, ax = plt.subplots(figsize=(10, 7))
            ax.scatter(temp["x"], temp["y"], alpha=0.20, s=15)
            ax.set_xlabel(pretty(var))
            ax.set_ylabel(pretty(rating))
            ax.set_ylim(0, 100)
            ax.set_title(f"{title}\nN={len(temp):,}")
            xlo = float(temp["x"].quantile(0.005))
            xhi = float(temp["x"].quantile(0.995))
            if np.isfinite(xlo) and np.isfinite(xhi) and xhi > xlo:
                ax.set_xlim(xlo, xhi)
            row = sub[sub["variable"].eq(var)].iloc[0]
            note = (
                f"Spearman r={row['spearman_r']:.4f}; "
                f"decile mean spread={row['score_spread_points']:.2f} points."
            )
            pm.save(fig, "auto_numeric_vs_rating", title,
                    f"auto_numeric_{var}_vs_{rating}", rating=rating,
                    variable=var, n=len(temp), note=note)


def plot_categorical_mean_and_box(
    df, cat_rank, rating_cols, pm, top_n_variables, min_group_size, max_groups
):
    for rating in rating_cols:
        rank = cat_rank[cat_rank["rating"].eq(rating)].copy()
        if rank.empty:
            continue
        vars_to_plot = list(rank.sort_values(
            ["eta_squared", "score_spread_points"], ascending=[False, False]
        ).head(top_n_variables)["variable"])
        for var in vars_to_plot:
            temp = df[[var, rating]].dropna().copy()
            temp[rating] = pd.to_numeric(temp[rating], errors="coerce")
            temp = temp.dropna(subset=[rating])
            counts = temp[var].value_counts()
            keep = list(counts[counts >= min_group_size].head(max_groups).index)
            temp = temp[temp[var].isin(keep)]
            if temp[var].nunique() < 2:
                continue
            summary = temp.groupby(var, observed=True)[rating].agg(
                ["count", "mean", "median"]
            ).sort_values("mean")

            title = f"{pretty(var)} vs mean {pretty(rating)}"
            fig, ax = plt.subplots(figsize=(11, max(6, 0.38 * len(summary))))
            ax.barh([str(x) for x in summary.index], summary["mean"].values)
            ax.set_xlim(0, 100)
            ax.set_xlabel(f"Mean {pretty(rating)}")
            ax.set_ylabel(pretty(var))
            ax.set_title(title)
            row = rank[rank["variable"].eq(var)].iloc[0]
            note = f"Eta-squared={row['eta_squared']:.4f}; eligible mean spread={row['score_spread_points']:.2f} points."
            pm.save(fig, "auto_categorical_mean", title,
                    f"auto_categorical_{var}_vs_{rating}_mean", rating=rating,
                    variable=var, n=len(temp), note=note)

            title2 = f"{pretty(rating)} by {pretty(var)}"
            groups, labels = [], []
            for group in summary.index:
                vals = temp.loc[temp[var].eq(group), rating].dropna().values
                groups.append(vals)
                labels.append(f"{group}\n(n={len(vals):,})")
            fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(groups)), 7))
            ax.boxplot(groups, tick_labels=labels, showfliers=False)
            ax.set_ylim(0, 100)
            ax.set_ylabel(pretty(rating))
            ax.set_xlabel(pretty(var))
            ax.set_title(title2)
            ax.tick_params(axis="x", rotation=45)
            for tick in ax.get_xticklabels():
                tick.set_ha("right")
            pm.save(fig, "auto_categorical_boxplot", title2,
                    f"auto_categorical_{rating}_by_{var}_boxplot",
                    rating=rating, variable=var, n=len(temp))


def plot_spread_rankings(spread, rating_cols, pm, top_n=15):
    for rating in rating_cols:
        sub = spread[spread["rating"].eq(rating)].copy()
        if sub.empty:
            continue
        sub = sub.sort_values("score_spread_points", ascending=False).head(top_n)
        sub = sub.sort_values("score_spread_points")
        title = f"Variables with largest score spread — {pretty(rating)}"
        fig, ax = plt.subplots(figsize=(11, max(6, 0.42 * len(sub))))
        labels = [f"{v} [{t}]" for v, t in zip(sub["variable"], sub["variable_type"])]
        ax.barh(labels, sub["score_spread_points"])
        ax.set_xlabel("Score spread (points)")
        ax.set_ylabel("Variable")
        ax.set_title(title)
        pm.save(fig, "variable_spread_ranking", title,
                f"variable_spread_ranking_{rating}", rating=rating, n=len(sub),
                note="Categorical: range of eligible group means. Numeric: range of decile-bin means.")


def plot_mpa_specific(df, mpa_col, rating_cols, pm, min_group_size):
    for rating in rating_cols:
        temp = df[[mpa_col, rating]].dropna().copy()
        temp[rating] = pd.to_numeric(temp[rating], errors="coerce")
        temp = temp.dropna(subset=[rating])
        counts = temp[mpa_col].value_counts()
        keep = counts[counts >= min_group_size].index
        temp = temp[temp[mpa_col].isin(keep)]
        if temp[mpa_col].nunique() < 2:
            continue
        summary = temp.groupby(mpa_col, observed=True)[rating].agg(
            ["count", "mean", "median"]
        ).sort_values("mean")

        title = f"MPA/MPAA rating vs mean {pretty(rating)}"
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh([str(x) for x in summary.index], summary["mean"].values)
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"Mean {pretty(rating)}")
        ax.set_ylabel("MPA/MPAA rating group")
        ax.set_title(title)
        pm.save(fig, "mpa_mean_rating", title, f"mpa_vs_{rating}_mean",
                rating=rating, variable=mpa_col, n=len(temp))

        groups, labels = [], []
        for group in summary.index:
            vals = temp.loc[temp[mpa_col].eq(group), rating].dropna().values
            groups.append(vals)
            labels.append(f"{group}\n(n={len(vals):,})")
        title2 = f"{pretty(rating)} by MPA/MPAA rating"
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.boxplot(groups, tick_labels=labels, showfliers=False)
        ax.set_ylim(0, 100)
        ax.set_ylabel(pretty(rating))
        ax.set_xlabel("MPA/MPAA rating group")
        ax.set_title(title2)
        ax.tick_params(axis="x", rotation=45)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")
        pm.save(fig, "mpa_rating_boxplot", title2, f"{rating}_by_mpa_boxplot",
                rating=rating, variable=mpa_col, n=len(temp))


def plot_mpa_genre_heatmaps(
    df, mpa_col, genre_col, rating_cols, pm, table_dir, top_genres, min_cell_size
):
    base = explode_multivalue(
        df[[mpa_col, genre_col] + rating_cols], genre_col, "genre", allow_comma=True
    )
    genre_order = list(base["genre"].value_counts().head(top_genres).index)
    base = base[base["genre"].isin(genre_order)]
    for rating in rating_cols:
        temp = base[[mpa_col, "genre", rating]].copy()
        temp[rating] = pd.to_numeric(temp[rating], errors="coerce")
        temp = temp.dropna(subset=[mpa_col, "genre", rating])
        if temp.empty:
            continue
        counts = pd.pivot_table(temp, index=mpa_col, columns="genre", values=rating, aggfunc="count")
        means = pd.pivot_table(temp, index=mpa_col, columns="genre", values=rating, aggfunc="mean")
        means = means.reindex(columns=genre_order)
        counts = counts.reindex(columns=genre_order)
        masked = means.where(counts >= min_cell_size)
        masked.to_csv(table_dir / f"mpa_genre_mean_{rating}.csv")
        counts.to_csv(table_dir / f"mpa_genre_count_{rating}.csv")

        title = f"MPA/MPAA rating × genre vs {pretty(rating)}"
        fig, ax = plt.subplots(figsize=(max(13, 1.05 * len(masked.columns)), 8))
        image = ax.imshow(masked.values, aspect="auto", vmin=0, vmax=100)
        fig.colorbar(image, ax=ax, label=f"Mean {pretty(rating)}")
        ax.set_xticks(range(len(masked.columns)))
        ax.set_xticklabels(masked.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(masked.index)))
        ax.set_yticklabels([str(x) for x in masked.index])
        ax.set_xlabel("Genre")
        ax.set_ylabel("MPA/MPAA rating group")
        ax.set_title(title)
        for i in range(len(masked.index)):
            for j in range(len(masked.columns)):
                value = masked.iloc[i, j]
                if pd.notna(value):
                    try:
                        n_int = int(counts.iloc[i, j])
                    except Exception:
                        n_int = 0
                    ax.text(j, i, f"{value:.1f}\nn={n_int}", ha="center", va="center", fontsize=7)
        pm.save(fig, "mpa_genre_heatmap", title, f"mpa_genre_heatmap_{rating}",
                rating=rating, variable=f"{mpa_col} × {genre_col}", n=len(temp),
                note=f"Cells with n<{min_cell_size} are suppressed.")


def plot_genre_critic_audience_scatter(
    df, genre_col, critic_col, audience_col, pm, table_dir, min_genre_n
):
    g = explode_multivalue(df[[genre_col, critic_col, audience_col]], genre_col, "genre", allow_comma=True)
    g[critic_col] = pd.to_numeric(g[critic_col], errors="coerce")
    g[audience_col] = pd.to_numeric(g[audience_col], errors="coerce")
    summary = g.groupby("genre", observed=True).agg(
        n=("genre", "size"),
        critic_mean=(critic_col, "mean"),
        audience_mean=(audience_col, "mean"),
    ).reset_index()
    summary = summary[summary["n"] >= min_genre_n].copy()
    summary["mean_gap"] = summary["audience_mean"] - summary["critic_mean"]
    summary.to_csv(table_dir / "genre_critic_audience_summary.csv", index=False)
    if summary.empty:
        return

    title = "Mean critic vs audience reception by genre"
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(summary["critic_mean"], summary["audience_mean"],
               s=np.sqrt(summary["n"]) * 12, alpha=0.7)
    ax.plot([0, 100], [0, 100], linestyle="--", linewidth=1)
    for _, row in summary.iterrows():
        ax.annotate(str(row["genre"]),
                    (row["critic_mean"], row["audience_mean"]),
                    xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Mean critic score")
    ax.set_ylabel("Mean audience score")
    ax.set_title(title)
    pm.save(fig, "genre_critic_audience_scatter", title,
            "genre_mean_critic_vs_audience", variable=genre_col,
            n=len(summary), note="Marker area scales with genre assignment count.")


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def build_column_inventory(df):
    rows = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        nonmissing = int(s.notna().sum())
        missing = n - nonmissing
        multivalue = column_looks_multivalue(s)
        try:
            unique = np.nan if multivalue else int(s.nunique(dropna=True))
        except Exception:
            unique = np.nan
        rows.append({
            "column": c,
            "dtype": str(s.dtype),
            "rows": n,
            "nonmissing": nonmissing,
            "missing": int(missing),
            "missing_pct": 100.0 * missing / n if n else np.nan,
            "unique_nonmissing": unique,
            "looks_multivalue": multivalue,
        })
    return pd.DataFrame(rows).sort_values(["missing_pct", "column"], ascending=[False, True])


def build_dataset_summary(df, detected, critic_col, audience_col):
    out = {
        "version": VERSION,
        "generated_at_utc": utc_now(),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "critic_column": critic_col,
        "audience_column": audience_col,
        "complete_critic_audience_rows": int(df[[critic_col, audience_col]].notna().all(axis=1).sum()),
    }
    for role in ["imdb_id", "rt_id", "title", "release_year", "release_date"]:
        c = detected.get(role)
        if c:
            out[f"{role}_column"] = c
    imdb = detected.get("imdb_id")
    if imdb:
        out["unique_imdb_ids"] = int(df[imdb].nunique(dropna=True))
        out["duplicate_imdb_ids"] = int(df[imdb].dropna().duplicated().sum())
    year_col = detected.get("release_year")
    if year_col:
        y = pd.to_numeric(df[year_col], errors="coerce").dropna()
        if len(y):
            out["release_year_min"] = int(y.min())
            out["release_year_max"] = int(y.max())
    return out


def markdown_table(df, cols, n=10):
    if df.empty:
        return "_No eligible rows._\n"
    d = df[cols].head(n).copy()
    d = d.fillna("")
    widths = {c: max([len(c)] + [len(str(x)) for x in d[c]]) for c in cols}
    head = "| " + " | ".join(c.ljust(widths[c]) for c in cols) + " |"
    sep = "| " + " | ".join("-" * widths[c] for c in cols) + " |"
    rows = [
        "| " + " | ".join(str(row[c]).ljust(widths[c]) for c in cols) + " |"
        for _, row in d.iterrows()
    ]
    return "\n".join([head, sep] + rows) + "\n"


def write_markdown_report(path, dataset_path, summary, detected_df, spread_df, manifest_df, entity_summary):
    lines = [
        "# DMC Exploratory Plot Package v0.1.3\n",
        f"- Generated: `{summary['generated_at_utc']}`",
        f"- Source: `{dataset_path}`",
        f"- Rows: **{summary['rows']:,}**",
        f"- Columns: **{summary['columns']:,}**",
        f"- Complete critic+audience rows: **{summary['complete_critic_audience_rows']:,}**",
        "",
        "## Detected columns\n",
    ]
    shown = detected_df[detected_df["detected_column"].ne("")].copy()
    lines.append(markdown_table(shown, ["role", "detected_column", "detection_method", "dtype"], n=len(shown)))
    lines.append(
        "The complete source-field classification is in `tables/field_taxonomy.csv`; "
        "automatic rating screens use only fields classified as `metadata` unless an "
        "explicit opt-in flag is supplied.\n"
    )

    lines.append("## Largest descriptive rating spreads\n")
    for rating in ["critic_score", "audience_score", "average_rating"]:
        sub = spread_df[spread_df["rating"].eq(rating)].copy() if not spread_df.empty else pd.DataFrame()
        if sub.empty:
            continue
        sub = sub.sort_values("score_spread_points", ascending=False)
        lines.append(f"### {pretty(rating)}\n")
        view = sub[["variable", "variable_type", "score_spread_points", "method"]].copy()
        view["score_spread_points"] = view["score_spread_points"].map(lambda x: f"{x:.2f}")
        lines.append(markdown_table(view, ["variable", "variable_type", "score_spread_points", "method"], n=min(15, len(view))))

    if not entity_summary.empty:
        lines.append("## Entity coverage\n")
        view = entity_summary.copy()
        for c in ["median_films", "mean_films", "p90_films", "p99_films"]:
            view[c] = view[c].map(lambda x: f"{x:.2f}")
        lines.append(markdown_table(
            view,
            ["entity_type", "unique_entities", "median_films", "mean_films", "p90_films", "p99_films", "max_films"],
            n=len(view),
        ))

    generated = manifest_df[manifest_df["status"].eq("generated")] if not manifest_df.empty else pd.DataFrame()
    skipped = manifest_df[manifest_df["status"].ne("generated")] if not manifest_df.empty else pd.DataFrame()
    lines.extend([
        "## Plot manifest\n",
        f"- Generated plots: **{len(generated):,}**",
        f"- Skipped/error entries: **{len(skipped):,}**",
        "",
    ])
    if not generated.empty:
        lines.append(markdown_table(
            generated,
            ["number", "family", "rating", "variable", "filename"],
            n=len(generated),
        ))

    lines.extend([
        "## Interpretation cautions\n",
        "- These outputs are descriptive exploratory analyses. Association does not imply causation.",
        "- Categorical spread = range of eligible category means; numeric spread = range of decile-bin means.",
        "- Minimum group/cell sizes suppress unstable tiny categories; inspect the supporting CSV tables before interpreting extremes.",
        "- Multi-label genre/person/company fields are exploded, so their counts are film-entity or film-genre assignments.",
        "- The v0.1.2 automatic substantive screens admit only fields classified as metadata.",
        "- Outcome-derived, reconstructed reception, MPA audit/provenance, identifiers, post-release, and unknown fields are quarantined from automatic ranking.",
        "- `tables/automatic_plot_fields.csv` distinguishes fields eligible for statistical ranking from fields eligible for the generic automatic plotter.",
        "- Raw multi-label genre remains eligible only through the dedicated exploded-genre ranking path; canonical MPA is plotted only in the dedicated MPA block.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Build DMC exploratory plot/report package from v03 parquet.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--top-genres", type=int, default=10)
    ap.add_argument("--top-numeric-plots", type=int, default=5)
    ap.add_argument("--top-categorical-plots", type=int, default=4)
    ap.add_argument("--max-categorical-levels", type=int, default=30)
    ap.add_argument("--max-groups-per-category-plot", type=int, default=15)
    ap.add_argument("--min-group-size", type=int, default=30)
    ap.add_argument("--min-numeric-n", type=int, default=100)
    ap.add_argument("--min-heatmap-cell", type=int, default=10)
    ap.add_argument("--min-genre-n", type=int, default=30)
    ap.add_argument("--entity-display-quantile", type=float, default=0.99)
    ap.add_argument("--person-links", type=Path, default=DEFAULT_PERSON_LINKS)
    ap.add_argument("--entity-bridge", type=Path, default=DEFAULT_ENTITY_BRIDGE)
    args = ap.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Input parquet not found: {args.data}\n"
            "Run from repository root or pass --data."
        )

    out = args.output_dir
    plot_dir = out / "plots"
    table_dir = out / "tables"
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"DMC exploratory plot/report package v{VERSION}")
    print("=" * 72)
    print(f"Input:  {args.data}")
    print(f"Output: {out}")
    print()

    df = pd.read_parquet(args.data)
    source_columns = list(df.columns)
    print(f"Loaded {len(df):,} rows × {len(df.columns):,} columns.")

    detection_df = detect_all_columns(df)
    detection_df.to_csv(table_dir / "detected_columns.csv", index=False)
    detected = {
        row["role"]: (row["detected_column"] or None)
        for _, row in detection_df.iterrows()
    }

    critic_orig = detected.get("critic_score")
    audience_orig = detected.get("audience_score")
    if critic_orig is None or audience_orig is None:
        print("\nDetected columns:")
        print(detection_df.to_string(index=False))
        raise ValueError(
            "Could not reliably detect both critic and audience score columns. "
            "See tables/detected_columns.csv."
        )

    df["critic_score"] = pd.to_numeric(df[critic_orig], errors="coerce")
    df["audience_score"] = pd.to_numeric(df[audience_orig], errors="coerce")
    df["average_rating"] = np.where(
        df["critic_score"].notna() & df["audience_score"].notna(),
        (df["critic_score"] + df["audience_score"]) / 2.0,
        np.nan,
    )
    rating_cols = ["critic_score", "audience_score", "average_rating"]

    # -------------------------------------------------------------------
    # v0.1.2 field taxonomy / quarantine audit. Every source field is
    # assigned exactly one of the seven requested classes.
    # -------------------------------------------------------------------
    field_taxonomy = build_field_taxonomy(
        df, source_columns, detected, critic_orig, audience_orig
    )
    field_taxonomy.to_csv(table_dir / "field_taxonomy.csv", index=False)

    taxonomy_summary = (
        field_taxonomy["field_class"]
        .value_counts()
        .reindex(FIELD_CLASSES, fill_value=0)
        .rename_axis("field_class")
        .reset_index(name="field_count")
    )
    taxonomy_summary.to_csv(table_dir / "field_taxonomy_summary.csv", index=False)

    quarantined = field_taxonomy[
        field_taxonomy["field_class"].isin(
            {"outcome", "outcome_derived", "audit", "identifier", "post_release", "unknown"}
        )
        | field_taxonomy["raw_multilabel_genre"]
    ].copy()
    quarantined.to_csv(table_dir / "quarantined_fields.csv", index=False)

    taxonomy_map = dict(zip(field_taxonomy["field"], field_taxonomy["field_class"]))

    # v0.1.2 integrity rule: the substantive automatic ranking/screening pool is
    # fixed to metadata. Post-release, unknown, outcome-derived, audit, and
    # identifier fields cannot be opted back in through this script.
    allowed_screen_classes = {"metadata"}

    if detected.get("release_year") is None and detected.get("release_date"):
        release_date = pd.to_datetime(df[detected["release_date"]], errors="coerce")
        df["_derived_release_year"] = release_date.dt.year
        detected["release_year"] = "_derived_release_year"
        detection_df.loc[len(detection_df)] = {
            "role": "release_year_derived",
            "detected_column": "_derived_release_year",
            "detection_method": f"derived_from:{detected['release_date']}",
            "dtype": str(df["_derived_release_year"].dtype),
            "nonmissing": int(df["_derived_release_year"].notna().sum()),
            "unique_nonmissing": int(df["_derived_release_year"].nunique(dropna=True)),
        }

    inventory = build_column_inventory(df)
    inventory.to_csv(table_dir / "column_inventory.csv", index=False)

    summary = build_dataset_summary(df, detected, "critic_score", "audience_score")
    summary["source_sha256"] = sha256_file(args.data)
    summary["field_taxonomy_counts"] = {
        str(r.field_class): int(r.field_count)
        for r in taxonomy_summary.itertuples(index=False)
    }
    summary["automatic_screen_allowed_classes"] = sorted(allowed_screen_classes)
    (out / "run_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )

    detection_map = {}
    for role in detected:
        row = detection_df[detection_df["role"].eq(role)]
        detection_map[role] = {
            "column": detected.get(role),
            "method": row["detection_method"].iloc[0] if len(row) else "",
        }
    (out / "detected_columns.json").write_text(
        json.dumps(detection_map, indent=2) + "\n", encoding="utf-8"
    )

    rating_summary = df[rating_cols].agg(
        ["count", "mean", "std", "min", "median", "max"]
    ).T.reset_index(names="rating")
    rating_summary.to_csv(table_dir / "rating_summary.csv", index=False)

    multivalue_roles = {
        x for x in [
            detected.get("genre"), detected.get("director"), detected.get("actor"),
            detected.get("writer"), detected.get("production_company")
        ] if x
    }

    numeric_vars = detect_numeric_screen_columns(
        df, "critic_score", "audience_score", args.min_numeric_n,
        taxonomy_map=taxonomy_map, allowed_classes=allowed_screen_classes,
    )
    categorical_vars = detect_categorical_screen_columns(
        df, "critic_score", "audience_score", multivalue_roles,
        args.min_group_size, args.max_categorical_levels,
        taxonomy_map=taxonomy_map, allowed_classes=allowed_screen_classes,
        detected_genre=detected.get("genre"),
    )

    mpa_col = detected.get("mpa_group") or detected.get("mpa_raw")

    # Discover every substantive MPA/MPAA representation in the v03 master.
    # Exactly one (mpa_col) may participate in statistical ranking; none may
    # enter the generic automatic categorical plotter.
    mpa_representation_fields = sorted(
        c for c in df.columns
        if taxonomy_map.get(c) == "metadata"
        and is_mpa_rating_representation(c)
    )

    mpa_representation_audit = pd.DataFrame({
        "field": mpa_representation_fields,
        "is_canonical_for_dedicated_plots": [
            bool(mpa_col and c == mpa_col) for c in mpa_representation_fields
        ],
        "ranking_policy": [
            "KEEP_CANONICAL_ONLY"
            if (mpa_col and c == mpa_col)
            else "SUPPRESS_ALTERNATE_REPRESENTATION"
            for c in mpa_representation_fields
        ],
        "generic_plot_policy": [
            "SUPPRESS_ALL_MPA_REPRESENTATIONS"
            for _ in mpa_representation_fields
        ],
    })
    mpa_representation_audit.to_csv(
        table_dir / "mpa_representation_fields.csv",
        index=False,
    )

    for role in ["mpa_group", "language", "english_flag", "release_pattern", "documentary_flag", "distributor"]:
        c = detected.get(role)
        if (
            c
            and taxonomy_map.get(c) in allowed_screen_classes
            and not is_raw_multilabel_genre_column(c, detected.get("genre"))
            and c not in categorical_vars
            and not column_looks_multivalue(df[c])
        ):
            try:
                n_unique = df[c].nunique(dropna=True)
                counts = df[c].value_counts()
                if (
                    2 <= n_unique <= max(args.max_categorical_levels, 100)
                    and (counts >= args.min_group_size).sum() >= 2
                ):
                    categorical_vars.append(c)
            except Exception:
                pass

    # MPA representation de-duplication:
    # keep the canonical MPA variable once for the statistical ranking and
    # suppress all alternate representations of the same concept.
    categorical_vars = [
        v for v in categorical_vars
        if not is_mpa_rating_representation(v)
        or (mpa_col and v == mpa_col)
    ]

    # If the canonical MPA field meets the categorical-screen support rules
    # but was not picked up above, add it explicitly.
    if (
        mpa_col
        and taxonomy_map.get(mpa_col) == "metadata"
        and mpa_col not in categorical_vars
        and not column_looks_multivalue(df[mpa_col])
    ):
        try:
            _mpa_counts = df[mpa_col].dropna().value_counts()
            _mpa_nunique = int(df[mpa_col].nunique(dropna=True))
            if (
                2 <= _mpa_nunique <= max(args.max_categorical_levels, 100)
                and (_mpa_counts >= args.min_group_size).sum() >= 2
            ):
                categorical_vars.append(mpa_col)
        except Exception:
            pass

    ranked_mpa_fields = [
        v for v in categorical_vars if is_mpa_rating_representation(v)
    ]
    if len(ranked_mpa_fields) > 1:
        raise ValueError(
            "MPA representation de-duplication failed before ranking: "
            + ", ".join(sorted(ranked_mpa_fields))
        )
    if ranked_mpa_fields and mpa_col and ranked_mpa_fields[0] != mpa_col:
        raise ValueError(
            "A non-canonical MPA representation survived the ranking filter: "
            + ranked_mpa_fields[0]
        )

    screen_eligible = field_taxonomy[
        field_taxonomy["field"].isin(set(numeric_vars) | set(categorical_vars))
    ].copy()
    screen_eligible.to_csv(table_dir / "automatic_screen_eligible_fields.csv", index=False)

    spread_rows = []
    for rating in rating_cols:
        for var in numeric_vars:
            result = numeric_decile_spread(df, var, rating, args.min_numeric_n)
            if result:
                spread_rows.append(result)
        for var in categorical_vars:
            result = eta_squared(df, var, rating, args.min_group_size)
            if result:
                spread_rows.append(result)

    genre_col = detected.get("genre")
    if genre_col:
        genre_base = explode_multivalue(
            df[[genre_col] + rating_cols], genre_col, "_genre_for_screen", allow_comma=True
        )
        for rating in rating_cols:
            result = eta_squared(genre_base, "_genre_for_screen", rating, args.min_group_size)
            if result:
                result["variable"] = genre_col
                result["method"] = "exploded genre: max eligible genre mean - min eligible genre mean"
                spread_rows.append(result)

    spread_df = pd.DataFrame(spread_rows)
    if not spread_df.empty:
        spread_df = spread_df.sort_values(["rating", "score_spread_points"], ascending=[True, False])
    spread_df.to_csv(table_dir / "variable_rating_spread_all.csv", index=False)

    numeric_rank = spread_df[spread_df["variable_type"].eq("numeric")].copy() if not spread_df.empty else pd.DataFrame()
    categorical_rank = spread_df[spread_df["variable_type"].eq("categorical")].copy() if not spread_df.empty else pd.DataFrame()
    numeric_rank.to_csv(table_dir / "numeric_variable_rating_associations.csv", index=False)
    categorical_rank.to_csv(table_dir / "categorical_variable_rating_associations.csv", index=False)

    # -------------------------------------------------------------------
    # v0.1.3 separates statistical-ranking eligibility from generic-plot
    # eligibility. The dedicated exploded-genre result stays in the ranking
    # tables / plots 110-112, but raw genre strings can never flow back into
    # the generic categorical plotter. Exactly one canonical MPA representation remains
    # rankable; all MPA representations are visualized only by plots 113-121.
    # -------------------------------------------------------------------
    numeric_plot_vars = list(numeric_vars)
    categorical_plot_vars = [
        v for v in categorical_vars
        if not is_raw_multilabel_genre_column(v, genre_col)
        and not is_mpa_rating_representation(v)
    ]

    assert_clean_generic_plot_pool(
        numeric_plot_vars + categorical_plot_vars,
        taxonomy_map=taxonomy_map,
        detected_genre=genre_col,
        mpa_col=mpa_col,
        mpa_representation_fields=mpa_representation_fields,
    )

    numeric_plot_rank = (
        numeric_rank[numeric_rank["variable"].isin(numeric_plot_vars)].copy()
        if not numeric_rank.empty
        else pd.DataFrame()
    )
    categorical_plot_rank = (
        categorical_rank[categorical_rank["variable"].isin(categorical_plot_vars)].copy()
        if not categorical_rank.empty
        else pd.DataFrame()
    )

    # Strong regression checks against the exact v0.1.1 failure mode.
    if genre_col and not categorical_plot_rank.empty:
        if categorical_plot_rank["variable"].eq(genre_col).any():
            raise ValueError(
                f"Raw multi-label genre field {genre_col!r} re-entered generic categorical plotting."
            )
    if not categorical_plot_rank.empty:
        bad_mpa_plot_rank = categorical_plot_rank[
            categorical_plot_rank["variable"].map(is_mpa_rating_representation)
        ]
        if len(bad_mpa_plot_rank):
            raise ValueError(
                "MPA/MPAA representation re-entered generic categorical plotting:\n"
                + bad_mpa_plot_rank[
                    ["variable", "rating"]
                ].drop_duplicates().to_string(index=False)
            )

    automatic_plot_fields = build_automatic_plot_field_audit(
        field_taxonomy=field_taxonomy,
        numeric_rank_vars=numeric_vars,
        categorical_rank_vars=categorical_vars,
        exploded_genre_var=genre_col,
        numeric_plot_vars=numeric_plot_vars,
        categorical_plot_vars=categorical_plot_vars,
        mpa_col=mpa_col,
        mpa_representation_fields=mpa_representation_fields,
    )
    automatic_plot_fields.to_csv(
        table_dir / "automatic_plot_fields.csv",
        index=False,
    )

    pm = PlotManager(plot_dir, args.dpi)

    guarded_plot(pm, "overall_score_histograms", "Overall score histograms",
                 lambda: plot_overall_score_histograms(df, rating_cols, pm))

    genre_counts = pd.Series(dtype="int64")
    if genre_col:
        def run_genre_plots():
            nonlocal genre_counts
            _, genre_counts = plot_genre_histograms(df, genre_col, rating_cols, pm, args.top_genres)
            genre_counts.rename_axis("genre").reset_index(name="film_genre_assignments").to_csv(
                table_dir / "genre_assignment_counts.csv", index=False
            )
        guarded_plot(pm, "genre_rating_histograms", "Rating histograms by genre",
                     run_genre_plots, variable=genre_col)
    else:
        pm.skip("genre_rating_histograms", "Rating histograms by genre", "No genre column detected.")

    runtime_col = detected.get("runtime_minutes")
    if runtime_col:
        guarded_plot(pm, "runtime_scatter", "Runtime scatter plots",
                     lambda: plot_runtime_scatter(df, runtime_col, rating_cols, pm), variable=runtime_col)
        guarded_plot(pm, "runtime_binned", "Runtime-binned score plots",
                     lambda: plot_runtime_binned(df, runtime_col, rating_cols, pm), variable=runtime_col)
    else:
        pm.skip("runtime_scatter", "Runtime vs ratings", "No runtime column detected.")

    # Preserve legacy plots 050–055: director, writer, production company.
    # Actor is intentionally handled immediately afterward so the missing actor
    # family becomes 056–057 without renumbering the validated 001–055 core.
    entity_roles = {
        "director": detected.get("director"),
        "writer": detected.get("writer"),
        "production_company": detected.get("production_company"),
    }
    entity_summary = pd.DataFrame()
    if any(entity_roles.values()):
        def run_entity_plots():
            nonlocal entity_summary
            entity_summary = plot_entity_histograms(
                df, {k: v for k, v in entity_roles.items() if v},
                pm, table_dir, args.entity_display_quantile
            )
        guarded_plot(
            pm, "entity_film_count_histograms",
            "Director/writer/production-company film counts",
            run_entity_plots,
        )
    else:
        pm.skip(
            "entity_film_count_histograms",
            "Director/writer/production-company film counts",
            "No matching entity-list columns detected in the v03 parquet.",
        )

    actor_counts, actor_source, actor_diag = load_actor_counts_with_fallback(
        df, detected, args.person_links, args.entity_bridge
    )
    (out / "actor_source_diagnostics.json").write_text(
        json.dumps(actor_diag, indent=2, default=str) + "\n", encoding="utf-8"
    )
    if len(actor_counts):
        actor_summary = plot_entity_count_series(
            actor_counts, "actor", actor_source, pm, table_dir,
            args.entity_display_quantile,
        )
        if not actor_summary.empty:
            entity_summary = pd.concat(
                [entity_summary, actor_summary], ignore_index=True
            )
        # Update the detected-role audit to make the external fallback visible.
        actor_mask = detection_df["role"].eq("actor")
        if actor_mask.any() and not detected.get("actor"):
            detection_df.loc[actor_mask, "detected_column"] = "<external actor bridge>"
            detection_df.loc[actor_mask, "detection_method"] = actor_diag.get("method", "external")
            detection_df.to_csv(table_dir / "detected_columns.csv", index=False)
    else:
        pm.skip(
            "actor_film_count_histograms",
            "Actor film-count histograms",
            "No actor column and no usable Phase 1A/Phase 5E-R actor bridge were found.",
        )

    if not numeric_plot_rank.empty:
        guarded_plot(pm, "auto_numeric_vs_rating", "Top numeric-variable vs rating scatterplots",
                     lambda: plot_generic_numeric(
                         df, numeric_plot_rank, rating_cols, pm, args.top_numeric_plots
                     ))

    if not categorical_plot_rank.empty:
        guarded_plot(pm, "auto_categorical_vs_rating", "Top categorical-variable vs rating plots",
                     lambda: plot_categorical_mean_and_box(
                         df, categorical_plot_rank, rating_cols, pm,
                         args.top_categorical_plots, args.min_group_size,
                         args.max_groups_per_category_plot
                     ))

    # Legacy numbering contract: cleaned automatic plots occupy 056–109.
    # The defaults (5 numeric + 4 categorical variables per rating) stay below
    # that ceiling. If the user requests a larger auto screen, fail loudly rather
    # than overwrite/duplicate the preserved 110–122 core plot numbers.
    if pm.counter > 109:
        raise ValueError(
            f"Automatic plot section reached plot {pm.counter}; this exceeds the "
            "reserved 056–109 range. Reduce --top-numeric-plots and/or "
            "--top-categorical-plots to preserve legacy numbering."
        )
    pm.counter = 109

    if not spread_df.empty:
        guarded_plot(pm, "variable_spread_ranking", "Largest rating-spread ranking plots",
                     lambda: plot_spread_rankings(spread_df, rating_cols, pm, 15))

    # mpa_col was resolved before the automatic plot-pool QA so it could be
    # explicitly excluded from the generic categorical plotter.
    if mpa_col:
        guarded_plot(pm, "mpa_rating_plots", "MPA/MPAA rating vs score plots",
                     lambda: plot_mpa_specific(
                         df, mpa_col, rating_cols, pm,
                         max(10, min(args.min_group_size, 30))
                     ), variable=mpa_col)
    else:
        pm.skip("mpa_rating_plots", "MPA/MPAA rating vs scores", "No MPA/MPAA column detected.")

    if mpa_col and genre_col:
        guarded_plot(pm, "mpa_genre_heatmaps", "MPA/MPAA × genre heatmaps",
                     lambda: plot_mpa_genre_heatmaps(
                         df, mpa_col, genre_col, rating_cols, pm, table_dir,
                         args.top_genres, args.min_heatmap_cell
                     ), variable=f"{mpa_col} × {genre_col}")
    else:
        pm.skip("mpa_genre_heatmaps", "MPA/MPAA × genre heatmaps",
                "Both MPA/MPAA and genre columns are required.")

    if genre_col:
        guarded_plot(pm, "genre_critic_audience_scatter", "Genre mean critic vs audience scatter",
                     lambda: plot_genre_critic_audience_scatter(
                         df, genre_col, "critic_score", "audience_score",
                         pm, table_dir, args.min_genre_n
                     ), variable=genre_col)

    manifest = pm.dataframe()

    # Final manifest-level integrity assertion: generic automatic plot records
    # may reference only the pre-approved generic plot pool.
    if not manifest.empty:
        auto_families = {
            "auto_numeric_vs_rating",
            "auto_categorical_mean",
            "auto_categorical_boxplot",
        }
        allowed_generic_fields = set(numeric_plot_vars) | set(categorical_plot_vars)
        auto_manifest = manifest[manifest["family"].isin(auto_families)].copy()
        bad_auto = auto_manifest[
            ~auto_manifest["variable"].isin(allowed_generic_fields)
        ]
        if len(bad_auto):
            raise ValueError(
                "Plot-manifest QA failed: prohibited field entered generic automatic plots:\n"
                + bad_auto[["number", "family", "variable", "filename"]].to_string(index=False)
            )

        if genre_col:
            bad_genre = auto_manifest[auto_manifest["variable"].eq(genre_col)]
            if len(bad_genre):
                raise ValueError(
                    f"Plot-manifest QA failed: raw genre field {genre_col!r} "
                    "entered generic automatic plotting."
                )

        bad_mpa = auto_manifest[
            auto_manifest["variable"].map(is_mpa_rating_representation)
        ]
        if len(bad_mpa):
            raise ValueError(
                "Plot-manifest QA failed: an MPA/MPAA representation entered "
                "generic automatic plotting instead of the dedicated MPA block:\n"
                + bad_mpa[
                    ["number", "family", "variable", "filename"]
                ].to_string(index=False)
            )

    manifest.to_csv(out / "plot_manifest.csv", index=False)

    write_markdown_report(
        out / "REPORT.md", args.data, summary, detection_df,
        spread_df, manifest, entity_summary
    )

    hash_rows = [{"file": str(args.data), "sha256": sha256_file(args.data)}]
    for path in [
        out / "run_summary.json",
        out / "detected_columns.json",
        out / "plot_manifest.csv",
        out / "REPORT.md",
        table_dir / "column_inventory.csv",
        table_dir / "field_taxonomy.csv",
        table_dir / "field_taxonomy_summary.csv",
        table_dir / "quarantined_fields.csv",
        table_dir / "automatic_screen_eligible_fields.csv",
        table_dir / "automatic_plot_fields.csv",
        table_dir / "mpa_representation_fields.csv",
        table_dir / "variable_rating_spread_all.csv",
        out / "actor_source_diagnostics.json",
    ]:
        if path.exists():
            hash_rows.append({"file": str(path), "sha256": sha256_file(path)})
    pd.DataFrame(hash_rows).to_csv(out / "output_hashes.csv", index=False)

    print()
    print("=" * 72)
    print("PASS — exploratory plot/report package complete.")
    print("=" * 72)
    print(f"Rows analyzed:       {len(df):,}")
    print(f"Plots generated:     {(manifest['status'] == 'generated').sum():,}")
    print(f"Skipped/errors:      {(manifest['status'] != 'generated').sum():,}")
    print(f"Detected critic:     {critic_orig}")
    print(f"Detected audience:   {audience_orig}")
    print(f"Detected runtime:    {runtime_col or '<none>'}")
    print(f"Detected genre:      {genre_col or '<none>'}")
    print(f"Detected MPA/MPAA:   {mpa_col or '<none>'}")
    print(f"MPA representations:{len(mpa_representation_fields):>6,}")
    for _mpa_field in mpa_representation_fields:
        _tag = (
            "CANONICAL"
            if (mpa_col and _mpa_field == mpa_col)
            else "suppressed alternate"
        )
        print(f"  - {_mpa_field}: {_tag}")
    print(f"Actor source:        {actor_source}")
    print("Field taxonomy:")
    for rec in taxonomy_summary.itertuples(index=False):
        print(f"  {rec.field_class:16s} {int(rec.field_count):4d}")
    print()
    print(f"Report:   {out / 'REPORT.md'}")
    print(f"Manifest: {out / 'plot_manifest.csv'}")
    print(f"Tables:   {table_dir}")
    print(f"Plots:    {plot_dir}")
    print()
    print("If an expected family was skipped, inspect tables/detected_columns.csv first.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print("\nFATAL ERROR", file=sys.stderr)
        print("=" * 72, file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print("\nTraceback:", file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)

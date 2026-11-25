from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


FILM_KEY_CANDIDATES = (
    "film_id", "rt_film_id", "imdb_id", "imdb_title_id", "tconst",
    "effective_imdb_id", "resolved_imdb_id", "canonical_imdb_id",
)
PERSON_ID_CANDIDATES = (
    "imdb_person_id", "person_id", "nconst", "imdb_name_id", "canonical_imdb_person_id",
)
ROLE_CANDIDATES = (
    "role", "role_type", "role_class", "category", "credit_category",
    "person_role", "principal_category", "job",
)
YEAR_CANDIDATES = (
    "release_year", "year", "start_year", "imdb_start_year", "releaseYear",
)
TITLE_CANDIDATES = (
    "title", "movie_title", "film_title", "primary_title", "primaryTitle", "rt_title",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_column(columns: Iterable[str], candidates: Iterable[str], *, label: str, required: bool = True) -> str | None:
    cols = list(columns)
    exact = {c.casefold(): c for c in cols}
    for cand in candidates:
        if cand.casefold() in exact:
            return exact[cand.casefold()]
    if required:
        raise KeyError(f"Could not resolve {label}. Candidates={list(candidates)}; available columns={cols}")
    return None


def _clean_id_series(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def choose_join_keys(person_links: pd.DataFrame, metadata: pd.DataFrame) -> tuple[str, str, dict]:
    p_candidates = [c for c in person_links.columns if c.casefold() in {x.casefold() for x in FILM_KEY_CANDIDATES}]
    m_candidates = [c for c in metadata.columns if c.casefold() in {x.casefold() for x in FILM_KEY_CANDIDATES}]
    if not p_candidates or not m_candidates:
        raise KeyError(
            "Could not identify candidate film keys in both inputs. "
            f"person candidates={p_candidates}; metadata candidates={m_candidates}"
        )

    scores = []
    for pc in p_candidates:
        pv = set(_clean_id_series(person_links[pc]))
        pv.discard("")
        if not pv:
            continue
        for mc in m_candidates:
            mv = set(_clean_id_series(metadata[mc]))
            mv.discard("")
            if not mv:
                continue
            inter = len(pv & mv)
            p_cov = inter / len(pv)
            m_cov = inter / len(mv)
            same_name = int(pc.casefold() == mc.casefold())
            imdbish = int(any(tok in pc.casefold() for tok in ("imdb", "tconst")))
            score = (p_cov, same_name, imdbish, inter, m_cov)
            scores.append((score, pc, mc, p_cov, m_cov, inter, len(pv), len(mv)))

    if not scores:
        raise RuntimeError("No usable film-key overlap could be computed.")
    scores.sort(reverse=True)
    best = scores[0]
    _, pc, mc, p_cov, m_cov, inter, npv, nmv = best
    if inter == 0 or p_cov < 0.25:
        raise RuntimeError(
            f"Film-key overlap is too weak to proceed safely: {pc}->{mc}, "
            f"person coverage={p_cov:.3f}, metadata coverage={m_cov:.3f}, intersection={inter}."
        )
    audit = {
        "person_film_key": pc,
        "metadata_film_key": mc,
        "person_unique_keys": npv,
        "metadata_unique_keys": nmv,
        "intersection_unique_keys": inter,
        "person_key_coverage": p_cov,
        "metadata_key_coverage": m_cov,
    }
    return pc, mc, audit


def normalize_role_classes(value: object, *, actor_tokens: Iterable[str], director_tokens: Iterable[str], writer_tokens: Iterable[str]) -> list[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    text = str(value).casefold().strip()
    if not text:
        return []
    tokens = set(re.findall(r"[a-z]+", text))

    out: list[str] = []
    if tokens.intersection({x.casefold() for x in actor_tokens}):
        out.append("actor")
    if tokens.intersection({x.casefold() for x in director_tokens}):
        out.append("director")
    if tokens.intersection({x.casefold() for x in writer_tokens}):
        out.append("writer")
    return out


def age_band_label(age: float | int | None) -> str | None:
    if age is None or pd.isna(age):
        return None
    a = int(age)
    if a < 0 or a > 100:
        return None
    if a < 25:
        return "<25"
    if a < 30:
        return "25-29"
    if a < 35:
        return "30-34"
    if a < 40:
        return "35-39"
    if a < 45:
        return "40-44"
    if a < 50:
        return "45-49"
    if a < 55:
        return "50-54"
    if a < 60:
        return "55-59"
    if a < 65:
        return "60-64"
    if a < 70:
        return "65-69"
    return "70+"


def assert_outcome_blind_columns(columns: Iterable[str], forbidden_fragments: Iterable[str]) -> None:
    bad = []
    for col in columns:
        low = str(col).casefold()
        if any(frag.casefold() in low for frag in forbidden_fragments):
            bad.append(str(col))
    if bad:
        raise AssertionError(f"Outcome-blind violation: forbidden columns present: {bad}")


def creator_support_table(
    bridge: pd.DataFrame,
    *,
    primary_min_films: int,
    primary_min_span_years: int,
    primary_min_age_bands: int,
    stayer_min_films: int,
    stayer_min_span_years: int,
    stayer_min_age_bands: int,
) -> pd.DataFrame:
    required = {"person_id", "role", "release_year", "age_at_release", "age_band", "film_key"}
    missing = required - set(bridge.columns)
    if missing:
        raise KeyError(f"creator_support_table missing columns: {sorted(missing)}")

    valid = bridge[bridge["age_at_release"].notna()].copy()
    rows = []
    for (pid, role), g in valid.groupby(["person_id", "role"], sort=True):
        years = pd.to_numeric(g["release_year"], errors="coerce").dropna()
        ages = pd.to_numeric(g["age_at_release"], errors="coerce").dropna()
        bands = g["age_band"].dropna().astype(str)
        n_films = int(g["film_key"].nunique())
        first_year = int(years.min()) if len(years) else None
        last_year = int(years.max()) if len(years) else None
        span = int(last_year - first_year) if first_year is not None else None
        n_bands = int(bands.nunique())
        rows.append({
            "person_id": pid,
            "role": role,
            "person_name": g["person_name"].dropna().astype(str).iloc[0] if "person_name" in g and g["person_name"].notna().any() else "",
            "birth_year": int(pd.to_numeric(g["birth_year"], errors="coerce").dropna().iloc[0]) if g["birth_year"].notna().any() else None,
            "n_films": n_films,
            "first_release_year": first_year,
            "last_release_year": last_year,
            "career_span_years": span,
            "min_age": int(ages.min()) if len(ages) else None,
            "max_age": int(ages.max()) if len(ages) else None,
            "age_span_years": int(ages.max() - ages.min()) if len(ages) else None,
            "n_age_bands": n_bands,
            "primary_support_eligible": bool(
                n_films >= primary_min_films
                and span is not None and span >= primary_min_span_years
                and n_bands >= primary_min_age_bands
            ),
            "stayer_support_eligible": bool(
                n_films >= stayer_min_films
                and span is not None and span >= stayer_min_span_years
                and n_bands >= stayer_min_age_bands
            ),
        })
    return pd.DataFrame(rows)

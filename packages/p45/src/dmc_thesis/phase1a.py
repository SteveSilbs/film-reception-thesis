from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PHASE1A_V01_VERSION = "provisional_metadata_enrichment_baseline_v0.1"
PHASE1A_V01_EXPECTED_ROWS = 13_180
PHASE1A_V01_CAST_CATEGORIES = {"actor", "actress", "self"}

# These fields/tokens are deliberately prohibited from the Phase 1A predictor backbone.
# Some are direct outcomes; others are post-release or measurement-support variables that
# could create target leakage or change the scientific question.
PHASE1A_V01_FORBIDDEN_COLUMN_TOKENS = (
    "critic_score",
    "audience_score",
    "score_gap",
    "reception_class",
    "gap_direction",
    "polarity",
    "polarization",
    "is_polarized",
    "box_office",
    "release_date_streaming",
    "archived_critic_review",
    "archived_tomatometer",
    "review_count",
    "award",
)

PHASE1A_V01_PHASE0_SAFE_COLUMNS = (
    "film_id",
    "title",
    "mpa_rating_raw",
    "rating_contents_raw",
    "release_date_theaters",
    "runtime_minutes",
    "genres_raw",
    "original_language_raw",
    "director_raw",
    "writer_raw",
    "distributor_raw",
    "sound_mix_raw",
)


def _clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _split_comma_tokens(value: object) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    return [piece.strip() for piece in text.split(",") if piece.strip()]


def _join_pipe_unique(values: Iterable[object]) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = _clean_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return "|".join(out)


def _rating_contents_tokens(value: object) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    # The pinned RT source serializes many rating-content values as a Python-like list.
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [_clean_text(v) for v in parsed if _clean_text(v)]
        except (ValueError, SyntaxError):
            pass
    # Conservative fallback for non-list serializations.
    return _split_comma_tokens(text)


def normalize_mpa_rating(value: object) -> str:
    text = _clean_text(value).upper().replace(" ", "")
    if not text:
        return "<missing>"
    aliases = {
        "PG13": "PG-13",
        "PG-13": "PG-13",
        "NC17": "NC-17",
        "NC-17": "NC-17",
        "NOTRATED": "NR",
        "UNRATED": "NR",
        "NR": "NR",
        "G": "G",
        "PG": "PG",
        "R": "R",
    }
    if text in aliases:
        return aliases[text]
    # Retain unexpected ratings rather than silently coerce them into a false standard.
    return _clean_text(value).upper()


def release_season(month: object) -> str:
    month_num = pd.to_numeric(month, errors="coerce")
    if pd.isna(month_num):
        return "<missing>"
    month_num = int(month_num)
    if month_num in (12, 1, 2):
        return "winter"
    if month_num in (3, 4, 5):
        return "spring"
    if month_num in (6, 7, 8):
        return "summer"
    if month_num in (9, 10, 11):
        return "fall"
    return "<missing>"


def assert_phase1a_v01_target_free_columns(columns: Iterable[str]) -> None:
    hits: list[str] = []
    for col in columns:
        lowered = str(col).casefold()
        if any(token in lowered for token in PHASE1A_V01_FORBIDDEN_COLUMN_TOKENS):
            hits.append(str(col))
    if hits:
        raise ValueError(
            "Phase 1A v0.1 predictor backbone contains prohibited target/post-release fields: "
            + repr(sorted(hits))
        )


def _series_equivalent(left: pd.Series, right: pd.Series, column: str) -> pd.Series:
    if column in {"release_date_theaters"}:
        l = pd.to_datetime(left, errors="coerce")
        r = pd.to_datetime(right, errors="coerce")
        return l.eq(r) | (l.isna() & r.isna())
    if column in {"runtime_minutes"}:
        l = pd.to_numeric(left, errors="coerce")
        r = pd.to_numeric(right, errors="coerce")
        return np.isclose(l, r, rtol=0, atol=1e-9, equal_nan=True)
    l = left.astype("string").fillna("").str.strip()
    r = right.astype("string").fillna("").str.strip()
    return l.eq(r)


def attach_phase0_safe_metadata_v01(scope: pd.DataFrame, phase0: pd.DataFrame) -> pd.DataFrame:
    """Attach target-free canonical RT metadata to the v0.8.2 in-scope handoff.

    Any fields already carried by Phase 0B are checked against the canonical Phase 0
    source before the canonical values are used. Direct targets, box office, and the
    streaming date are intentionally not attached.
    """
    required_scope = {
        "film_id",
        "phase0b_v082_effective_imdb_id",
        "phase0b_v082_provisional_in_scope",
    }
    missing_scope = required_scope - set(scope.columns)
    if missing_scope:
        raise ValueError(f"Phase 1A v0.1 scope input missing columns: {sorted(missing_scope)}")
    missing_phase0 = set(PHASE1A_V01_PHASE0_SAFE_COLUMNS) - set(phase0.columns)
    if missing_phase0:
        raise ValueError(f"Phase 1A v0.1 canonical Phase 0 input missing columns: {sorted(missing_phase0)}")
    if scope["film_id"].isna().any() or not scope["film_id"].is_unique:
        raise ValueError("Phase 1A v0.1 requires unique, non-null scope film_id values")
    if phase0["film_id"].isna().any() or not phase0["film_id"].is_unique:
        raise ValueError("Phase 1A v0.1 requires unique, non-null canonical Phase 0 film_id values")
    if not scope["phase0b_v082_provisional_in_scope"].fillna(False).astype(bool).all():
        raise ValueError("Phase 1A v0.1 handoff must contain only v0.8.2 provisional in-scope rows")

    canonical = phase0.loc[:, PHASE1A_V01_PHASE0_SAFE_COLUMNS].copy()
    out = scope.copy()
    # Validate overlapping source fields before replacing them with canonical values.
    overlaps = [c for c in PHASE1A_V01_PHASE0_SAFE_COLUMNS if c != "film_id" and c in out.columns]
    if overlaps:
        check = out[["film_id", *overlaps]].merge(
            canonical[["film_id", *overlaps]],
            on="film_id",
            how="left",
            validate="one_to_one",
            suffixes=("_scope", "_phase0"),
            indicator=True,
        )
        if not check["_merge"].eq("both").all():
            ids = check.loc[check["_merge"].ne("both"), "film_id"].astype(str).head(10).tolist()
            raise ValueError(f"Phase 1A scope film_id absent from canonical Phase 0: {ids}")
        for col in overlaps:
            same = _series_equivalent(check[f"{col}_scope"], check[f"{col}_phase0"], col)
            if not bool(np.asarray(same).all()):
                ids = check.loc[~pd.Series(same, index=check.index), "film_id"].astype(str).head(10).tolist()
                raise ValueError(f"Phase 1A pre-existing {col} disagrees with canonical Phase 0: {ids}")
        out = out.drop(columns=overlaps)

    out = out.merge(canonical, on="film_id", how="left", validate="one_to_one", indicator=True)
    if len(out) != len(scope):
        raise AssertionError("Phase 1A canonical metadata attachment changed row count")
    if not out["_merge"].eq("both").all():
        ids = out.loc[out["_merge"].ne("both"), "film_id"].astype(str).head(10).tolist()
        raise ValueError(f"Phase 1A scope film_id absent from canonical Phase 0 after merge: {ids}")
    return out.drop(columns=["_merge"])


def extract_title_crew_for_ids(
    path: str | Path,
    imdb_ids: set[str],
    *,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    usecols = ["tconst", "directors", "writers"]
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        sep="\t",
        compression="gzip",
        dtype=str,
        na_values="\\N",
        keep_default_na=True,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        got = chunk.loc[chunk["tconst"].astype(str).isin(imdb_ids)].copy()
        if not got.empty:
            chunks.append(got)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    out = pd.concat(chunks, ignore_index=True)
    if out["tconst"].duplicated().any():
        raise ValueError("IMDb title.crew returned duplicate tconst rows for Phase 1A IDs")
    return out.sort_values("tconst", kind="stable").reset_index(drop=True)


def title_crew_to_person_links(crew: pd.DataFrame) -> pd.DataFrame:
    required = {"tconst", "directors", "writers"}
    missing = required - set(crew.columns)
    if missing:
        raise ValueError(f"IMDb title.crew subset missing columns: {sorted(missing)}")
    rows: list[dict] = []
    for rec in crew.to_dict("records"):
        imdb_id = _clean_text(rec.get("tconst"))
        for role, field in (("director", "directors"), ("writer", "writers")):
            for order, person_id in enumerate(_split_comma_tokens(rec.get(field)), start=1):
                rows.append(
                    {
                        "imdb_id": imdb_id,
                        "person_id": person_id,
                        "credit_role": role,
                        "credit_category": role,
                        "credit_order": order,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=["imdb_id", "person_id", "credit_role", "credit_category", "credit_order"],
    )


def extract_principal_cast_for_ids(
    path: str | Path,
    imdb_ids: set[str],
    *,
    ordering_max: int = 10,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    usecols = ["tconst", "ordering", "nconst", "category"]
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        sep="\t",
        compression="gzip",
        dtype=str,
        na_values="\\N",
        keep_default_na=True,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        mask = chunk["tconst"].astype(str).isin(imdb_ids)
        category = chunk["category"].fillna("").astype(str).str.casefold()
        ordering = pd.to_numeric(chunk["ordering"], errors="coerce")
        mask &= category.isin(PHASE1A_V01_CAST_CATEGORIES) & ordering.le(ordering_max)
        got = chunk.loc[mask].copy()
        if not got.empty:
            got["ordering"] = pd.to_numeric(got["ordering"], errors="coerce").astype("Int64")
            chunks.append(got)
    if not chunks:
        return pd.DataFrame(columns=usecols)
    out = pd.concat(chunks, ignore_index=True)
    return out.sort_values(["tconst", "ordering", "nconst"], kind="stable").reset_index(drop=True)


def principal_cast_to_person_links(principals: pd.DataFrame) -> pd.DataFrame:
    required = {"tconst", "ordering", "nconst", "category"}
    missing = required - set(principals.columns)
    if missing:
        raise ValueError(f"IMDb title.principals subset missing columns: {sorted(missing)}")
    out = principals.loc[:, ["tconst", "nconst", "category", "ordering"]].copy()
    out = out.rename(
        columns={
            "tconst": "imdb_id",
            "nconst": "person_id",
            "category": "credit_category",
            "ordering": "credit_order",
        }
    )
    out["credit_role"] = "principal_cast"
    out["credit_order"] = pd.to_numeric(out["credit_order"], errors="coerce").astype("Int64")
    return out[["imdb_id", "person_id", "credit_role", "credit_category", "credit_order"]]


def extract_name_metadata_for_ids(
    path: str | Path,
    person_ids: set[str],
    *,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    usecols = ["nconst", "primaryName", "birthYear", "deathYear", "primaryProfession"]
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        sep="\t",
        compression="gzip",
        dtype=str,
        na_values="\\N",
        keep_default_na=True,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        got = chunk.loc[chunk["nconst"].astype(str).isin(person_ids)].copy()
        if not got.empty:
            chunks.append(got)
    if not chunks:
        return pd.DataFrame(
            columns=["person_id", "person_name", "birth_year", "death_year", "primary_professions"]
        )
    out = pd.concat(chunks, ignore_index=True)
    if out["nconst"].duplicated().any():
        raise ValueError("IMDb name.basics returned duplicate nconst rows for Phase 1A persons")
    out = out.rename(
        columns={
            "nconst": "person_id",
            "primaryName": "person_name",
            "birthYear": "birth_year",
            "deathYear": "death_year",
            "primaryProfession": "primary_professions",
        }
    )
    out["birth_year"] = pd.to_numeric(out["birth_year"], errors="coerce").astype("Int64")
    out["death_year"] = pd.to_numeric(out["death_year"], errors="coerce").astype("Int64")
    return out.sort_values("person_id", kind="stable").reset_index(drop=True)


def build_imdb_person_links_v01(
    scope: pd.DataFrame,
    crew_subset: pd.DataFrame,
    principals_subset: pd.DataFrame,
    name_metadata: pd.DataFrame,
) -> pd.DataFrame:
    required_scope = {"film_id", "phase0b_v082_effective_imdb_id"}
    missing = required_scope - set(scope.columns)
    if missing:
        raise ValueError(f"Phase 1A person-link build missing scope columns: {sorted(missing)}")
    id_map = scope[["film_id", "phase0b_v082_effective_imdb_id"]].copy().rename(
        columns={"phase0b_v082_effective_imdb_id": "imdb_id"}
    )
    if id_map["imdb_id"].isna().any() or id_map["imdb_id"].astype(str).str.strip().eq("").any():
        raise ValueError("Phase 1A in-scope rows must all have an effective IMDb ID")
    if id_map["imdb_id"].duplicated().any():
        raise ValueError("Phase 1A in-scope effective IMDb IDs must be unique")

    links = pd.concat(
        [title_crew_to_person_links(crew_subset), principal_cast_to_person_links(principals_subset)],
        ignore_index=True,
    )
    if links.empty:
        links = pd.DataFrame(
            columns=["imdb_id", "person_id", "credit_role", "credit_category", "credit_order"]
        )
    links = links.merge(id_map, on="imdb_id", how="inner", validate="many_to_one")
    if name_metadata.empty:
        for col in ["person_name", "birth_year", "death_year", "primary_professions"]:
            links[col] = pd.NA
    else:
        if name_metadata["person_id"].duplicated().any():
            raise ValueError("Phase 1A name metadata must be unique by person_id")
        links = links.merge(name_metadata, on="person_id", how="left", validate="many_to_one")
    links["phase1a_person_link_version"] = PHASE1A_V01_VERSION
    links = links[
        [
            "film_id",
            "imdb_id",
            "person_id",
            "person_name",
            "credit_role",
            "credit_category",
            "credit_order",
            "birth_year",
            "death_year",
            "primary_professions",
            "phase1a_person_link_version",
        ]
    ]
    return links.sort_values(
        ["film_id", "credit_role", "credit_order", "person_id"], kind="stable", na_position="last"
    ).reset_index(drop=True)


def aggregate_imdb_person_links_v01(person_links: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "film_id",
        "imdb_director_count",
        "imdb_director_ids",
        "imdb_director_names",
        "imdb_writer_count",
        "imdb_writer_ids",
        "imdb_writer_names",
        "imdb_principal_cast_count",
        "imdb_principal_cast_ids",
        "imdb_principal_cast_names",
        "imdb_principal_cast_birth_year_known_count",
    ]
    if person_links.empty:
        return pd.DataFrame(columns=columns)
    required = {"film_id", "person_id", "person_name", "credit_role", "credit_order", "birth_year"}
    missing = required - set(person_links.columns)
    if missing:
        raise ValueError(f"Phase 1A person links missing columns for aggregation: {sorted(missing)}")

    rows: list[dict] = []
    for film_id, group in person_links.groupby("film_id", sort=True, dropna=False):
        rec: dict[str, object] = {"film_id": film_id}
        for role, prefix in (
            ("director", "imdb_director"),
            ("writer", "imdb_writer"),
            ("principal_cast", "imdb_principal_cast"),
        ):
            part = group.loc[group["credit_role"].eq(role)].sort_values(
                ["credit_order", "person_id"], kind="stable", na_position="last"
            )
            unique_people = part.drop_duplicates("person_id", keep="first")
            rec[f"{prefix}_count"] = int(unique_people["person_id"].notna().sum())
            rec[f"{prefix}_ids"] = _join_pipe_unique(unique_people["person_id"])
            rec[f"{prefix}_names"] = _join_pipe_unique(unique_people["person_name"])
            if role == "principal_cast":
                rec["imdb_principal_cast_birth_year_known_count"] = int(
                    unique_people["birth_year"].notna().sum()
                )
        rows.append(rec)
    out = pd.DataFrame(rows)
    for col in columns:
        if col not in out.columns:
            out[col] = 0 if col.endswith("_count") else ""
    return out[columns].sort_values("film_id", kind="stable").reset_index(drop=True)


def _tmdb_release_pattern(row: pd.Series) -> str:
    limited = pd.to_numeric(row.get("phase0b_v082_tmdb_us_limited_theatrical_count"), errors="coerce")
    wide = pd.to_numeric(row.get("phase0b_v082_tmdb_us_wide_theatrical_count"), errors="coerce")
    limited = 0 if pd.isna(limited) else int(limited)
    wide = 0 if pd.isna(wide) else int(wide)
    if limited > 0 and wide > 0:
        return "limited_and_theatrical"
    if limited > 0:
        return "limited_only"
    if wide > 0:
        return "theatrical_only"
    return "<missing_or_inconsistent>"


def build_phase1a_metadata_backbone_v01(
    scope_with_rt: pd.DataFrame,
    person_links: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "film_id",
        "title",
        "phase0b_v082_effective_imdb_id",
        "phase0b_v082_provisional_in_scope",
        "phase0b_v082_identity_source",
        "phase0b_v082_identity_override_applied",
        "phase0b_v082_feature_status",
        "phase0b_v082_tmdb_release_status",
        "phase0b_v082_imdb_start_year",
        "phase0b_v082_imdb_runtime_minutes",
        "phase0b_v082_imdb_genres",
        "phase0b_v082_imdb_primary_title",
        "phase0b_v082_imdb_original_title",
        "phase0b_v082_tmdb_movie_id",
        "phase0b_v082_tmdb_first_us_theatrical_date",
        "phase0b_v082_tmdb_us_limited_theatrical_count",
        "phase0b_v082_tmdb_us_wide_theatrical_count",
        *PHASE1A_V01_PHASE0_SAFE_COLUMNS,
    }
    missing = required - set(scope_with_rt.columns)
    if missing:
        raise ValueError(f"Phase 1A v0.1 backbone input missing columns: {sorted(missing)}")
    if len(scope_with_rt) != scope_with_rt["film_id"].nunique(dropna=False):
        raise ValueError("Phase 1A v0.1 backbone requires one row per film_id")
    if scope_with_rt["phase0b_v082_effective_imdb_id"].isna().any():
        raise ValueError("Phase 1A v0.1 in-scope handoff contains missing effective IMDb IDs")
    if scope_with_rt["phase0b_v082_effective_imdb_id"].duplicated().any():
        raise ValueError("Phase 1A v0.1 in-scope effective IMDb IDs must be unique")
    if not scope_with_rt["phase0b_v082_provisional_in_scope"].astype(bool).all():
        raise ValueError("Phase 1A v0.1 received a row not provisionally in scope")

    out = pd.DataFrame(index=scope_with_rt.index)
    out["film_id"] = scope_with_rt["film_id"].astype(str)
    out["title"] = scope_with_rt["title"]
    out["imdb_id"] = scope_with_rt["phase0b_v082_effective_imdb_id"].astype(str)
    out["tmdb_movie_id"] = pd.to_numeric(scope_with_rt["phase0b_v082_tmdb_movie_id"], errors="coerce").astype("Int64")

    # Provenance / scope metadata. These are not intended as substantive model predictors.
    out["phase1a_scope_source"] = "phase0b_v0.8.2_provisional_in_scope"
    out["phase1a_identity_source"] = scope_with_rt["phase0b_v082_identity_source"].fillna("")
    out["phase1a_identity_override_applied"] = scope_with_rt[
        "phase0b_v082_identity_override_applied"
    ].fillna(False).astype(bool)
    out["phase1a_feature_scope_status"] = scope_with_rt["phase0b_v082_feature_status"].fillna("")
    out["phase1a_tmdb_release_evidence_status"] = scope_with_rt[
        "phase0b_v082_tmdb_release_status"
    ].fillna("")

    # Release timing.
    release_rt = pd.to_datetime(scope_with_rt["release_date_theaters"], errors="coerce")
    release_tmdb = pd.to_datetime(
        scope_with_rt["phase0b_v082_tmdb_first_us_theatrical_date"], errors="coerce"
    )
    out["release_date_us_rt"] = release_rt
    out["release_date_us_tmdb_first"] = release_tmdb
    out["release_year"] = release_rt.dt.year.astype("Int64")
    out["release_decade"] = ((out["release_year"] // 10) * 10).astype("Int64")
    out["release_month"] = release_rt.dt.month.astype("Int64")
    out["release_quarter"] = release_rt.dt.quarter.astype("Int64")
    out["release_day_of_week"] = release_rt.dt.day_name()
    out["release_season"] = out["release_month"].map(release_season)
    out["release_date_rt_minus_tmdb_days"] = (release_rt - release_tmdb).dt.days.astype("Int64")

    # Runtime and title/year cross-source diagnostics.
    rt_runtime = pd.to_numeric(scope_with_rt["runtime_minutes"], errors="coerce")
    imdb_runtime = pd.to_numeric(scope_with_rt["phase0b_v082_imdb_runtime_minutes"], errors="coerce")
    out["runtime_minutes_rt"] = rt_runtime
    out["runtime_minutes_imdb"] = imdb_runtime
    out["runtime_minutes_primary"] = imdb_runtime.where(imdb_runtime.notna(), rt_runtime)
    out["runtime_primary_source"] = np.where(imdb_runtime.notna(), "imdb", np.where(rt_runtime.notna(), "rt", "<missing>"))
    out["runtime_diff_imdb_minus_rt"] = imdb_runtime - rt_runtime
    out["runtime_abs_diff_minutes"] = (imdb_runtime - rt_runtime).abs()

    imdb_year = pd.to_numeric(scope_with_rt["phase0b_v082_imdb_start_year"], errors="coerce")
    out["imdb_start_year"] = imdb_year.astype("Int64")
    out["release_year_diff_imdb_minus_rt"] = (imdb_year - release_rt.dt.year).astype("Int64")
    out["release_year_abs_diff"] = out["release_year_diff_imdb_minus_rt"].abs().astype("Int64")
    out["imdb_primary_title"] = scope_with_rt["phase0b_v082_imdb_primary_title"]
    out["imdb_original_title"] = scope_with_rt["phase0b_v082_imdb_original_title"]

    # RT categorical metadata.
    out["mpa_rating_raw"] = scope_with_rt["mpa_rating_raw"]
    out["mpa_rating"] = scope_with_rt["mpa_rating_raw"].map(normalize_mpa_rating)
    rating_tokens = scope_with_rt["rating_contents_raw"].map(_rating_contents_tokens)
    out["rating_contents"] = rating_tokens.map(_join_pipe_unique)
    out["rating_contents_count"] = rating_tokens.map(len).astype("Int64")

    rt_genres = scope_with_rt["genres_raw"].map(_split_comma_tokens)
    imdb_genres = scope_with_rt["phase0b_v082_imdb_genres"].map(_split_comma_tokens)
    out["genres_rt"] = rt_genres.map(_join_pipe_unique)
    out["genre_primary_rt"] = rt_genres.map(lambda x: x[0] if x else "<missing>")
    out["genre_count_rt"] = rt_genres.map(len).astype("Int64")
    out["genres_imdb"] = imdb_genres.map(_join_pipe_unique)
    out["genre_primary_imdb"] = imdb_genres.map(lambda x: x[0] if x else "<missing>")
    out["genre_count_imdb"] = imdb_genres.map(len).astype("Int64")
    rt_sets = rt_genres.map(lambda xs: {x.casefold() for x in xs})
    imdb_sets = imdb_genres.map(lambda xs: {x.casefold() for x in xs})
    out["genre_literal_set_match_rt_imdb"] = [a == b for a, b in zip(rt_sets, imdb_sets)]

    out["original_language"] = scope_with_rt["original_language_raw"].map(lambda x: _clean_text(x) or "<missing>")
    out["distributor"] = scope_with_rt["distributor_raw"].map(lambda x: _clean_text(x) or "<missing>")
    out["sound_mix"] = scope_with_rt["sound_mix_raw"].map(lambda x: _clean_text(x) or "<missing>")
    out["rt_director_names"] = scope_with_rt["director_raw"].map(lambda x: _join_pipe_unique(_split_comma_tokens(x)))
    out["rt_director_count"] = scope_with_rt["director_raw"].map(lambda x: len(_split_comma_tokens(x))).astype("Int64")
    out["rt_writer_names"] = scope_with_rt["writer_raw"].map(lambda x: _join_pipe_unique(_split_comma_tokens(x)))
    out["rt_writer_count"] = scope_with_rt["writer_raw"].map(lambda x: len(_split_comma_tokens(x))).astype("Int64")

    # IMDb/TMDB categorical metadata.
    out["tmdb_us_theatrical_pattern"] = scope_with_rt.apply(_tmdb_release_pattern, axis=1)
    out["tmdb_us_limited_theatrical_count"] = pd.to_numeric(
        scope_with_rt["phase0b_v082_tmdb_us_limited_theatrical_count"], errors="coerce"
    ).fillna(0).astype("Int64")
    out["tmdb_us_theatrical_count"] = pd.to_numeric(
        scope_with_rt["phase0b_v082_tmdb_us_wide_theatrical_count"], errors="coerce"
    ).fillna(0).astype("Int64")

    # Aggregated person-link context. Detailed links remain in the normalized person table.
    agg = aggregate_imdb_person_links_v01(person_links)
    out = out.merge(agg, on="film_id", how="left", validate="one_to_one")
    for col in ["imdb_director_count", "imdb_writer_count", "imdb_principal_cast_count", "imdb_principal_cast_birth_year_known_count"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("Int64")
    for col in ["imdb_director_ids", "imdb_director_names", "imdb_writer_ids", "imdb_writer_names", "imdb_principal_cast_ids", "imdb_principal_cast_names"]:
        out[col] = out[col].fillna("")

    out["phase1a_metadata_version"] = PHASE1A_V01_VERSION
    out = out.sort_values("film_id", kind="stable").reset_index(drop=True)
    assert_phase1a_v01_target_free_columns(out.columns)
    if out["film_id"].duplicated().any() or out["imdb_id"].duplicated().any():
        raise AssertionError("Phase 1A v0.1 output lost one-row-per-film / one-effective-IMDb-ID invariant")
    return out


def phase1a_v01_missingness(backbone: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(backbone)
    for col in backbone.columns:
        series = backbone[col]
        if pd.api.types.is_string_dtype(series) or series.dtype == object:
            missing = series.isna() | series.astype("string").fillna("").str.strip().isin(["", "<missing>"])
        else:
            missing = series.isna()
        rows.append(
            {
                "column": col,
                "rows": n,
                "missing_rows": int(missing.sum()),
                "missing_rate": float(missing.mean()) if n else 0.0,
                "nonmissing_rows": int((~missing).sum()),
                "unique_nonmissing": int(series.loc[~missing].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows).sort_values(["missing_rate", "column"], ascending=[False, True], kind="stable")


def _distribution_table(backbone: pd.DataFrame, column: str) -> pd.DataFrame:
    values = backbone[column].astype("string").fillna("<missing>").replace("", "<missing>")
    counts = values.value_counts(dropna=False).rename_axis(column).reset_index(name="film_count")
    counts["film_rate"] = counts["film_count"] / len(backbone) if len(backbone) else 0.0
    return counts.sort_values(["film_count", column], ascending=[False, True], kind="stable").reset_index(drop=True)


def phase1a_v01_conflict_summary(backbone: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = [
        ("runtime_abs_diff_minutes", 5, 20),
        ("release_year_abs_diff", 0, 1),
        ("release_date_rt_minus_tmdb_days", 7, 365),
    ]
    rows = []
    queue_mask = pd.Series(False, index=backbone.index)
    for column, moderate_threshold, severe_threshold in specs:
        vals = pd.to_numeric(backbone[column], errors="coerce")
        abs_vals = vals.abs()
        present = abs_vals.notna()
        moderate = present & abs_vals.gt(moderate_threshold)
        severe = present & abs_vals.gt(severe_threshold)
        queue_mask |= severe
        rows.append(
            {
                "diagnostic": column,
                "nonmissing_rows": int(present.sum()),
                "median_absolute_difference": float(abs_vals.loc[present].median()) if present.any() else np.nan,
                "p90_absolute_difference": float(abs_vals.loc[present].quantile(0.9)) if present.any() else np.nan,
                "moderate_threshold": moderate_threshold,
                "rows_above_moderate_threshold": int(moderate.sum()),
                "severe_threshold": severe_threshold,
                "rows_above_severe_threshold": int(severe.sum()),
            }
        )
    queue_cols = [
        "film_id",
        "title",
        "imdb_id",
        "release_date_us_rt",
        "release_date_us_tmdb_first",
        "release_date_rt_minus_tmdb_days",
        "release_year",
        "imdb_start_year",
        "release_year_diff_imdb_minus_rt",
        "runtime_minutes_rt",
        "runtime_minutes_imdb",
        "runtime_diff_imdb_minus_rt",
        "genres_rt",
        "genres_imdb",
        "genre_literal_set_match_rt_imdb",
    ]
    queue = backbone.loc[queue_mask, queue_cols].copy().sort_values("film_id", kind="stable")
    return pd.DataFrame(rows), queue.reset_index(drop=True)


def phase1a_v01_person_role_counts(person_links: pd.DataFrame, total_films: int) -> pd.DataFrame:
    if person_links.empty:
        return pd.DataFrame(columns=["credit_role", "link_rows", "films_with_role", "film_coverage_rate", "link_rows_with_name", "link_rows_with_birth_year"])
    rows = []
    for role, group in person_links.groupby("credit_role", sort=True):
        rows.append(
            {
                "credit_role": role,
                "link_rows": int(len(group)),
                "films_with_role": int(group["film_id"].nunique()),
                "film_coverage_rate": float(group["film_id"].nunique() / total_films) if total_films else 0.0,
                "link_rows_with_name": int(group["person_name"].notna().sum()),
                "link_rows_with_birth_year": int(group["birth_year"].notna().sum()),
            }
        )
    return pd.DataFrame(rows)


def phase1a_v01_quarantined_fields() -> pd.DataFrame:
    rows = [
        ("critic_score", "target", "Primary reception outcome; never part of predictor metadata construction."),
        ("audience_score", "target", "Primary reception outcome; never part of predictor metadata construction."),
        ("score_gap and reception labels", "target_derived", "Derived directly from the outcomes; reserved for later EDA/modeling joins."),
        ("box_office_raw", "post_release_leakage_risk", "Final/accumulated gross may be downstream of reception and release success."),
        ("release_date_streaming", "post_theatrical_leakage_risk", "Streaming timing can occur after theatrical reception and may respond to distribution outcomes."),
        ("critic review support/count fields", "measurement_support_only", "Phase 0 explicitly classified critic-review support as a reliability diagnostic, not a predictor."),
        ("award outcomes", "post_release_leakage_risk", "Awards generally occur after release/reception and are excluded from baseline predictors."),
    ]
    return pd.DataFrame(rows, columns=["field_or_family", "quarantine_reason", "notes"])


def phase1a_v01_field_registry(backbone: pd.DataFrame) -> pd.DataFrame:
    identifier = {"film_id", "title", "imdb_id", "tmdb_movie_id", "imdb_primary_title", "imdb_original_title"}
    provenance = {
        "phase1a_scope_source", "phase1a_identity_source", "phase1a_identity_override_applied",
        "phase1a_feature_scope_status", "phase1a_tmdb_release_evidence_status", "phase1a_metadata_version",
    }
    diagnostic = {
        "release_date_us_rt", "release_date_us_tmdb_first", "release_date_rt_minus_tmdb_days",
        "runtime_minutes_rt", "runtime_minutes_imdb", "runtime_diff_imdb_minus_rt", "runtime_abs_diff_minutes",
        "imdb_start_year", "release_year_diff_imdb_minus_rt", "release_year_abs_diff",
        "genres_imdb", "genre_primary_imdb", "genre_count_imdb", "genre_literal_set_match_rt_imdb",
        "rt_director_names", "rt_writer_names", "imdb_director_ids", "imdb_director_names",
        "imdb_writer_ids", "imdb_writer_names", "imdb_principal_cast_ids", "imdb_principal_cast_names",
    }
    high_cardinality = {"distributor", "original_language", "sound_mix"}
    rows = []
    for col in backbone.columns:
        if col in identifier:
            role = "identifier_context"
            modeling = "not_direct_predictor"
        elif col in provenance:
            role = "provenance_scope"
            modeling = "diagnostic_only"
        elif col in diagnostic:
            role = "cross_source_or_identity_diagnostic"
            modeling = "diagnostic_only"
        elif col in high_cardinality:
            role = "source_or_derived_metadata"
            modeling = "candidate_requires_encoding_review"
        else:
            role = "source_or_derived_metadata"
            modeling = "candidate_predictor_for_phase1b_review"
        rows.append(
            {
                "column": col,
                "dtype": str(backbone[col].dtype),
                "semantic_role": role,
                "modeling_status": modeling,
                "target_or_post_release_leakage_prohibited": False,
            }
        )
    return pd.DataFrame(rows)


def build_phase1a_v01_reports(
    backbone: pd.DataFrame,
    person_links: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    conflict_summary, conflict_queue = phase1a_v01_conflict_summary(backbone)
    return {
        "missingness": phase1a_v01_missingness(backbone),
        "field_registry": phase1a_v01_field_registry(backbone),
        "quarantined_fields": phase1a_v01_quarantined_fields(),
        "conflict_summary": conflict_summary,
        "conflict_queue": conflict_queue,
        "mpa_rating_levels": _distribution_table(backbone, "mpa_rating"),
        "primary_genre_levels": _distribution_table(backbone, "genre_primary_rt"),
        "language_levels": _distribution_table(backbone, "original_language"),
        "distributor_levels": _distribution_table(backbone, "distributor"),
        "tmdb_release_pattern_levels": _distribution_table(backbone, "tmdb_us_theatrical_pattern"),
        "person_role_counts": phase1a_v01_person_role_counts(person_links, len(backbone)),
    }


def phase1a_v01_summary(
    backbone: pd.DataFrame,
    person_links: pd.DataFrame,
    reports: dict[str, pd.DataFrame],
) -> dict:
    assert_phase1a_v01_target_free_columns(backbone.columns)
    return {
        "phase": "1A_provisional_metadata_enrichment_baseline_v0.1",
        "scope_semantics": "uses_phase0b_v0.8.2_provisional_in_scope_corpus_as_is; later identity/scope corrections may be merged by rebuilding",
        "film_rows": int(len(backbone)),
        "unique_film_ids": int(backbone["film_id"].nunique()),
        "unique_effective_imdb_ids": int(backbone["imdb_id"].nunique()),
        "person_link_rows": int(len(person_links)),
        "unique_person_ids": int(person_links["person_id"].nunique()) if not person_links.empty else 0,
        "identity_overrides_present": int(backbone["phase1a_identity_override_applied"].sum()),
        "runtime_primary_missing_rows": int(backbone["runtime_minutes_primary"].isna().sum()),
        "primary_genre_missing_rows": int(backbone["genre_primary_rt"].eq("<missing>").sum()),
        "language_missing_rows": int(backbone["original_language"].eq("<missing>").sum()),
        "mpa_rating_missing_rows": int(backbone["mpa_rating"].eq("<missing>").sum()),
        "director_coverage_rows": int(backbone["imdb_director_count"].gt(0).sum()),
        "writer_coverage_rows": int(backbone["imdb_writer_count"].gt(0).sum()),
        "principal_cast_coverage_rows": int(backbone["imdb_principal_cast_count"].gt(0).sum()),
        "cross_source_severe_conflict_queue_rows": int(len(reports["conflict_queue"])),
        "target_scores_in_backbone": False,
        "box_office_in_backbone": False,
        "streaming_release_date_in_backbone": False,
        "final_thesis_population_claimed": False,
        "next_stage": "Phase_1B_feature_engineering_and_predictor_eligibility_review",
    }

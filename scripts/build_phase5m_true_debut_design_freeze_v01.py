from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5m_v01 import (
    assert_outcome_blind_columns,
    career_stage,
    debut_group,
    locate_unique_source,
    observed_career_stage,
    sha256_file,
    update_min_and_count,
    verify_hash_manifest,
)

CFG_PATH = ROOT / "config" / "phase5m_true_debut_v01.yaml"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")


def as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.casefold().eq("true")


def scan_movie_years(title_basics: Path, *, chunk_size: int, min_year: int, max_year: int) -> dict[str, int]:
    movie_years: dict[str, int] = {}
    reader = pd.read_csv(
        title_basics,
        sep="\t",
        dtype=str,
        na_values=["\\N"],
        keep_default_na=True,
        usecols=["tconst", "titleType", "startYear"],
        chunksize=chunk_size,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, start=1):
        x = chunk[chunk["titleType"].eq("movie")].copy()
        if len(x):
            x["startYear"] = pd.to_numeric(x["startYear"], errors="coerce")
            x = x[x["startYear"].between(min_year, max_year)]
            if len(x):
                movie_years.update(
                    zip(x["tconst"].astype(str), x["startYear"].astype(int))
                )
        if i % 10 == 0:
            print(f"  title.basics chunks scanned: {i}; qualifying movie titles retained: {len(movie_years):,}")
    return movie_years


def scan_actor_debuts(
    principals: Path,
    movie_years: dict[str, int],
    target_people: set[str],
    *,
    chunk_size: int,
    categories: set[str],
) -> tuple[dict[str, int], dict[str, int]]:
    mins: dict[str, int] = {}
    counts: dict[str, int] = {}
    reader = pd.read_csv(
        principals,
        sep="\t",
        dtype=str,
        na_values=["\\N"],
        keep_default_na=True,
        usecols=["tconst", "nconst", "category"],
        chunksize=chunk_size,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, start=1):
        x = chunk[
            chunk["category"].isin(categories)
            & chunk["nconst"].isin(target_people)
        ].copy()
        if len(x):
            x["movie_year"] = x["tconst"].map(movie_years)
            x = x.dropna(subset=["movie_year"])
            if len(x):
                x["movie_year"] = x["movie_year"].astype(int)
                update_min_and_count(mins, counts, x, person_col="nconst", year_col="movie_year")
        if i % 20 == 0:
            print(f"  title.principals chunks scanned: {i}; actor debuts recovered: {len(mins):,}")
    return mins, counts


def scan_crew_debuts(
    crew: Path,
    movie_years: dict[str, int],
    director_people: set[str],
    writer_people: set[str],
    *,
    chunk_size: int,
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    dmins: dict[str, int] = {}
    dcounts: dict[str, int] = {}
    wmins: dict[str, int] = {}
    wcounts: dict[str, int] = {}

    reader = pd.read_csv(
        crew,
        sep="\t",
        dtype=str,
        na_values=["\\N"],
        keep_default_na=True,
        usecols=["tconst", "directors", "writers"],
        chunksize=chunk_size,
        low_memory=False,
    )
    for i, chunk in enumerate(reader, start=1):
        for col, targets, mins, counts in [
            ("directors", director_people, dmins, dcounts),
            ("writers", writer_people, wmins, wcounts),
        ]:
            x = chunk[["tconst", col]].dropna(subset=[col]).copy()
            if len(x):
                x[col] = x[col].astype(str).str.split(",")
                x = x.explode(col)
                x[col] = x[col].astype(str).str.strip()
                x = x[x[col].isin(targets)]
                if len(x):
                    x["movie_year"] = x["tconst"].map(movie_years)
                    x = x.dropna(subset=["movie_year"])
                    if len(x):
                        x["movie_year"] = x["movie_year"].astype(int)
                        update_min_and_count(mins, counts, x, person_col=col, year_col="movie_year")
        if i % 20 == 0:
            print(
                f"  title.crew chunks scanned: {i}; "
                f"director debuts recovered: {len(dmins):,}; writer debuts recovered: {len(wmins):,}"
            )
    return dmins, dcounts, wmins, wcounts


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    out = cfg["outputs"]
    blind = cfg["outcome_blind"]
    rec = cfg["imdb_reconstruction"]
    debut_cfg = cfg["debut_age_groups"]
    fals = cfg["late_starter_falsification_freeze"]
    recon = cfg["source_year_reconciliation"]

    # Outcome-blind config guard.
    input_strings = [str(v) for v in inp.values() if isinstance(v, str)]
    bad_inputs = [
        s for s in input_strings
        if any(f.casefold() in s.casefold() for f in blind["forbidden_input_fragments"])
    ]
    if bad_inputs:
        raise AssertionError(f"Outcome-blind input violation: {bad_inputs}")

    verify_hash_manifest(ROOT, ROOT / inp["phase5l_v01_hashes"])

    bridge = pd.read_csv(ROOT / inp["phase5l_v01_bridge"], low_memory=False)
    support = pd.read_csv(ROOT / inp["phase5l_v01_creator_support"], low_memory=False)
    assert_outcome_blind_columns(bridge.columns, blind["forbidden_column_fragments"])

    required_bridge = {
        "person_id", "person_name", "birth_year", "role", "film_key",
        "release_year", "age_at_release", "age_band", "career_age_years",
    }
    missing = required_bridge - set(bridge.columns)
    if missing:
        raise KeyError(f"Phase 5L v0.1 bridge missing required columns: {sorted(missing)}")

    title_basics = locate_unique_source(ROOT, inp["title_basics_candidates"], "title.basics.tsv.gz")
    principals = locate_unique_source(ROOT, inp["title_principals_candidates"], "title.principals.tsv.gz")
    crew = locate_unique_source(ROOT, inp["title_crew_candidates"], "title.crew.tsv.gz")

    print("Phase 5M v0.1 source discovery:")
    print(f"  title.basics:     {title_basics.relative_to(ROOT)}")
    print(f"  title.principals: {principals.relative_to(ROOT)}")
    print(f"  title.crew:       {crew.relative_to(ROOT)}")

    print("Hashing frozen IMDb source files...")
    source_hashes = {
        "title_basics": {
            "path": str(title_basics.relative_to(ROOT)),
            "sha256": sha256_file(title_basics),
            "bytes": title_basics.stat().st_size,
        },
        "title_principals": {
            "path": str(principals.relative_to(ROOT)),
            "sha256": sha256_file(principals),
            "bytes": principals.stat().st_size,
        },
        "title_crew": {
            "path": str(crew.relative_to(ROOT)),
            "sha256": sha256_file(crew),
            "bytes": crew.stat().st_size,
        },
    }

    targets = {
        role: set(bridge.loc[bridge["role"].eq(role), "person_id"].dropna().astype(str))
        for role in ("actor", "director", "writer")
    }

    chunk_size = int(rec["pandas_chunk_size"])
    print("Scanning title.basics for qualifying feature-film years...")
    movie_years = scan_movie_years(
        title_basics,
        chunk_size=chunk_size,
        min_year=int(rec["minimum_year"]),
        max_year=int(rec["maximum_year"]),
    )
    if not movie_years:
        raise RuntimeError("No qualifying IMDb movie title years recovered.")

    print("Scanning title.principals for actor/actress principal-movie debut years...")
    actor_mins, actor_counts = scan_actor_debuts(
        principals,
        movie_years,
        targets["actor"],
        chunk_size=chunk_size,
        categories=set(rec["actor_categories"]),
    )

    print("Scanning title.crew for director/writer movie debut years...")
    dmins, dcounts, wmins, wcounts = scan_crew_debuts(
        crew,
        movie_years,
        targets["director"],
        targets["writer"],
        chunk_size=chunk_size,
    )

    role_maps = {
        "actor": (actor_mins, actor_counts, "imdb_title_principals_movie_actor_actress"),
        "director": (dmins, dcounts, "imdb_title_crew_movie_directors"),
        "writer": (wmins, wcounts, "imdb_title_crew_movie_writers"),
    }

    # One row per person-role in the DMC universe.
    base = (
        bridge.sort_values(["role", "person_id", "release_year"], kind="stable")
        .groupby(["person_id", "role"], as_index=False)
        .agg(
            person_name=("person_name", "first"),
            birth_year=("birth_year", "first"),
            dmc_first_observed_year=("release_year", "min"),
            dmc_last_observed_year=("release_year", "max"),
            dmc_film_count=("film_key", "nunique"),
        )
    )
    base = base.merge(
        support[
            ["person_id", "role", "primary_support_eligible", "stayer_support_eligible"]
        ].drop_duplicates(["person_id", "role"]),
        on=["person_id", "role"],
        how="left",
        validate="one_to_one",
    )

    debut_years = []
    imdb_counts = []
    source_labels = []
    for _, r in base.iterrows():
        mins, counts, src = role_maps[r["role"]]
        pid = str(r["person_id"])
        debut_years.append(mins.get(pid))
        imdb_counts.append(counts.get(pid, 0))
        source_labels.append(src)

    base["imdb_role_debut_year"] = debut_years
    base["imdb_qualifying_movie_credit_count"] = imdb_counts
    base["debut_source"] = source_labels
    base["birth_year"] = pd.to_numeric(base["birth_year"], errors="coerce")
    base["dmc_first_observed_year"] = pd.to_numeric(base["dmc_first_observed_year"], errors="coerce")
    base["imdb_role_debut_year"] = pd.to_numeric(base["imdb_role_debut_year"], errors="coerce")

    # Outcome-blind source-year reconciliation.
    # The frozen DMC bridge is itself independent evidence that the person had the
    # role on a film in dmc_first_observed_year. Preserve the raw IMDb scan, but
    # permit only a one-year positive IMDb-vs-DMC offset to reconcile automatically.
    max_auto_gap = int(recon["maximum_auto_reconciled_positive_gap_years"])
    base["raw_imdb_minus_dmc_first_year"] = (
        base["imdb_role_debut_year"] - base["dmc_first_observed_year"]
    )
    positive_conflict = (
        base["raw_imdb_minus_dmc_first_year"].notna()
        & (base["raw_imdb_minus_dmc_first_year"] > 0)
    )
    base["debut_year_conflict_flag"] = positive_conflict
    base["debut_year_auto_reconciled"] = (
        positive_conflict
        & (base["raw_imdb_minus_dmc_first_year"] <= max_auto_gap)
    )
    unresolved_conflict = (
        positive_conflict
        & (base["raw_imdb_minus_dmc_first_year"] > max_auto_gap)
    )

    conflict_cols = [
        "person_id", "person_name", "role", "birth_year",
        "dmc_first_observed_year", "imdb_role_debut_year",
        "raw_imdb_minus_dmc_first_year", "debut_year_auto_reconciled",
        "dmc_film_count", "imdb_qualifying_movie_credit_count",
    ]
    conflict_audit = base.loc[positive_conflict, conflict_cols].copy()
    conflict_audit["resolution"] = conflict_audit["debut_year_auto_reconciled"].map(
        {True: "AUTO_RECONCILED_DMC_EARLIER_BY_1_YEAR",
         False: "UNRESOLVED_POSITIVE_GAP_GT_1_YEAR"}
    )

    if unresolved_conflict.any():
        bad = base.loc[
            unresolved_conflict,
            ["person_id", "role", "dmc_first_observed_year",
             "imdb_role_debut_year", "raw_imdb_minus_dmc_first_year"],
        ]
        examples = bad.head(10).to_dict("records")
        raise RuntimeError(
            f"Phase 5M v0.1.1 found {len(bad)} debut-year conflicts exceeding the "
            f"predeclared {max_auto_gap}-year auto-reconciliation allowance. "
            f"Failing closed. Examples={examples}"
        )

    base["effective_role_debut_year"] = base["imdb_role_debut_year"]
    base.loc[
        base["debut_year_auto_reconciled"], "effective_role_debut_year"
    ] = base.loc[
        base["debut_year_auto_reconciled"], "dmc_first_observed_year"
    ]

    base["debut_year_resolution"] = "IMDB_SCAN"
    base.loc[base["imdb_role_debut_year"].isna(), "debut_year_resolution"] = "UNRECOVERED"
    base.loc[
        base["debut_year_auto_reconciled"], "debut_year_resolution"
    ] = "DMC_EARLIER_BY_1_YEAR_RECONCILIATION"

    base["debut_age_approx"] = base["effective_role_debut_year"] - base["birth_year"]
    base["debut_age_group"] = base["debut_age_approx"].map(
        lambda x: debut_group(
            x,
            early_max=int(debut_cfg["early_entrant_max_age"]),
            typical_min=int(debut_cfg["typical_entrant_min_age"]),
            typical_max=int(debut_cfg["typical_entrant_max_age"]),
            late_min=int(debut_cfg["late_starter_min_age"]),
        )
    )
    base["very_late_starter"] = base["debut_age_approx"] >= int(debut_cfg["very_late_starter_min_age"])
    base["left_truncation_years"] = (
        base["dmc_first_observed_year"] - base["effective_role_debut_year"]
    )
    base["debut_after_first_dmc_year_flag"] = base["left_truncation_years"] < 0
    base["debut_recovered"] = base["effective_role_debut_year"].notna()
    base["primary_support_eligible"] = as_bool(base["primary_support_eligible"])
    base["stayer_support_eligible"] = as_bool(base["stayer_support_eligible"])

    if base["debut_after_first_dmc_year_flag"].any():
        raise RuntimeError(
            "Negative effective left-truncation remains after permitted source-year reconciliation."
        )

    # Enrich the OUTCOME-BLIND Phase 5L v0.1 bridge.
    true_bridge = bridge.merge(
        base[
            [
                "person_id", "role", "imdb_role_debut_year", "effective_role_debut_year",
                "raw_imdb_minus_dmc_first_year", "debut_year_conflict_flag",
                "debut_year_auto_reconciled", "debut_year_resolution", "debut_age_approx",
                "debut_age_group", "very_late_starter", "left_truncation_years",
                "debut_source", "primary_support_eligible", "stayer_support_eligible",
            ]
        ],
        on=["person_id", "role"],
        how="left",
        validate="many_to_one",
    )
    true_bridge["true_career_age_years"] = (
        pd.to_numeric(true_bridge["release_year"], errors="coerce")
        - pd.to_numeric(true_bridge["effective_role_debut_year"], errors="coerce")
    )
    invalid_true_age = true_bridge["true_career_age_years"].notna() & (true_bridge["true_career_age_years"] < 0)
    if invalid_true_age.any():
        raise RuntimeError(f"Negative true career age on {int(invalid_true_age.sum())} person-film-role rows.")
    true_bridge["true_career_stage"] = true_bridge["true_career_age_years"].map(career_stage)
    true_bridge["observed_career_stage"] = true_bridge["career_age_years"].map(observed_career_stage)
    true_bridge["career_stage_reclassified"] = (
        true_bridge["true_career_stage"].notna()
        & true_bridge["observed_career_stage"].notna()
        & (true_bridge["true_career_stage"] != true_bridge["observed_career_stage"])
    )
    assert_outcome_blind_columns(true_bridge.columns, blind["forbidden_column_fragments"])

    # Debut coverage.
    coverage_rows = []
    for role in ("actor", "director", "writer"):
        g = base[base["role"] == role]
        gp = g[g["primary_support_eligible"]]
        coverage_rows.append({
            "role": role,
            "person_role_units": int(len(g)),
            "debut_recovered": int(g["debut_recovered"].sum()),
            "debut_recovery_rate": float(g["debut_recovered"].mean()) if len(g) else None,
            "primary_supported_units": int(len(gp)),
            "primary_supported_debut_recovered": int(gp["debut_recovered"].sum()),
            "primary_supported_debut_recovery_rate": float(gp["debut_recovered"].mean()) if len(gp) else None,
            "median_imdb_movie_credits_when_recovered": float(
                g.loc[g["debut_recovered"], "imdb_qualifying_movie_credit_count"].median()
            ) if g["debut_recovered"].any() else None,
        })
    debut_coverage = pd.DataFrame(coverage_rows)

    # Left truncation audit.
    trunc_rows = []
    for role in ("actor", "director", "writer"):
        g = base[(base["role"] == role) & base["debut_recovered"]].copy()
        gp = g[g["primary_support_eligible"]]
        for label, z in [("all_recovered", g), ("primary_supported", gp)]:
            trunc_rows.append({
                "role": role,
                "sample": label,
                "n_person_role_units": int(len(z)),
                "n_with_pre_dmc_career": int((z["left_truncation_years"] > 0).sum()),
                "share_with_pre_dmc_career": float((z["left_truncation_years"] > 0).mean()) if len(z) else None,
                "median_omitted_years": float(z["left_truncation_years"].median()) if len(z) else None,
                "mean_omitted_years": float(z["left_truncation_years"].mean()) if len(z) else None,
                "p90_omitted_years": float(z["left_truncation_years"].quantile(0.90)) if len(z) else None,
                "max_omitted_years": float(z["left_truncation_years"].max()) if len(z) else None,
            })
    trunc_audit = pd.DataFrame(trunc_rows)

    # Stage reclassification audit.
    reclass_rows = []
    for role in ("actor", "director", "writer"):
        g = true_bridge[
            (true_bridge["role"] == role)
            & true_bridge["true_career_stage"].notna()
            & true_bridge["observed_career_stage"].notna()
        ]
        reclass_rows.append({
            "role": role,
            "person_film_rows_compared": int(len(g)),
            "rows_reclassified": int(g["career_stage_reclassified"].sum()),
            "reclassification_rate": float(g["career_stage_reclassified"].mean()) if len(g) else None,
            "observed_early_true_middle_or_late": int(
                (
                    (g["observed_career_stage"] == "early")
                    & g["true_career_stage"].isin(["middle", "late"])
                ).sum()
            ),
            "observed_middle_true_late": int(
                ((g["observed_career_stage"] == "middle") & (g["true_career_stage"] == "late")).sum()
            ),
        })
    stage_reclass = pd.DataFrame(reclass_rows)

    # Outcome-blind late-starter falsification support.
    counts = (
        true_bridge[
            true_bridge["primary_support_eligible"].fillna(False)
            & true_bridge["debut_age_approx"].notna()
            & true_bridge["true_career_stage"].notna()
        ]
        .groupby(["person_id", "role", "debut_age_group", "very_late_starter", "true_career_stage"])
        .agg(n_films=("film_key", "nunique"))
        .reset_index()
    )
    pivot = counts.pivot_table(
        index=["person_id", "role", "debut_age_group", "very_late_starter"],
        columns="true_career_stage",
        values="n_films",
        aggfunc="sum",
        fill_value=0,
    ).reset_index()
    for c in ("early", "middle", "late"):
        if c not in pivot.columns:
            pivot[c] = 0

    min_each = int(fals["minimum_early_stage_films_per_creator"])
    strict_each = int(fals["strict_support_sensitivity_films_per_stage"])
    pivot["early_middle_eligible"] = (pivot["early"] >= min_each) & (pivot["middle"] >= min_each)
    pivot["early_middle_strict_eligible"] = (pivot["early"] >= strict_each) & (pivot["middle"] >= strict_each)

    support_rows = []
    min_clusters = int(fals["minimum_creator_clusters_for_role_specific_test"])
    for role in ("actor", "director", "writer"):
        g = pivot[pivot["role"] == role]
        late = g[g["debut_age_group"] == "late_starter"]
        very = g[g["very_late_starter"].astype(bool)]
        nonlate = g[g["debut_age_group"].isin(["early_entrant", "typical_entrant"])]
        n_late_elig = int(late["early_middle_eligible"].sum())
        n_very_elig = int(very["early_middle_eligible"].sum())
        n_nonlate_elig = int(nonlate["early_middle_eligible"].sum())
        support_rows.append({
            "role": role,
            "primary_supported_with_valid_debut_group": int(len(g)),
            "late_starters_ge35": int(len(late)),
            "late_starters_ge35_early_middle_eligible": n_late_elig,
            "late_starters_ge35_strict_2plus_each_stage": int(late["early_middle_strict_eligible"].sum()),
            "very_late_starters_ge40": int(len(very)),
            "very_late_ge40_early_middle_eligible": n_very_elig,
            "nonlate_early_middle_eligible_for_interaction": n_nonlate_elig,
            "role_specific_primary_falsification_ready": bool(n_late_elig >= min_clusters),
            "very_late_sensitivity_ready": bool(
                n_very_elig >= int(fals["very_late_starter_sensitivity_if_clusters_at_least"])
            ),
        })
    late_support = pd.DataFrame(support_rows)

    source_audit = {
        "version": cfg["version"],
        "sources": source_hashes,
        "qualifying_title_type": rec["title_type"],
        "qualifying_year_range": [int(rec["minimum_year"]), int(rec["maximum_year"])],
        "qualifying_movie_titles_loaded": int(len(movie_years)),
        "target_people": {k: len(v) for k, v in targets.items()},
        "actor_source_limitation": rec["actor_source_interpretation"],
        "director_source_interpretation": rec["director_source_interpretation"],
        "writer_source_interpretation": rec["writer_source_interpretation"],
        "source_year_reconciliation_policy": {
            "maximum_auto_reconciled_positive_gap_years": max_auto_gap,
            "raw_positive_conflicts": int(positive_conflict.sum()),
            "auto_reconciled_conflicts": int(base["debut_year_auto_reconciled"].sum()),
            "unresolved_conflicts": int(unresolved_conflict.sum()),
        },
    }

    protocol = {
        "version": cfg["version"],
        "phase": "Phase 5M v0.1.1",
        "status": "OUTCOME_BLIND_TRUE_DEBUT_RECONSTRUCTION_AND_FALSIFICATION_DESIGN_FREEZE",
        "purpose": (
            "Correct Phase 5L career-age left truncation using earliest qualifying IMDb movie credits "
            "and freeze a late-starter falsification before reception outcomes are reopened."
        ),
        "debut_definition_by_role": {
            "actor": rec["actor_source_interpretation"],
            "director": rec["director_source_interpretation"],
            "writer": rec["writer_source_interpretation"],
        },
        "career_age_definition": "release_year_minus_reconstructed_IMDb_role_specific_movie_debut_year",
        "career_stages": {"early": "0-9", "middle": "10-19", "late": "20+"},
        "debut_age_groups": {
            "early_entrant": "<=25",
            "typical_entrant": "26-34",
            "late_starter": ">=35",
            "very_late_sensitivity": ">=40",
        },
        "frozen_future_primary_test": (
            "Within late starters (debut age >=35), estimate early true-career stage (0-9 years) "
            "versus middle true-career stage (10-19 years), separately by role and critic/audience outcome, "
            "with creator and release-year fixed effects and two-way creator/film clustered standard errors."
        ),
        "frozen_secondary_test": (
            "In the broader eligible sample, test whether the early-versus-middle career-stage contrast "
            "differs for late starters using career-stage x late-starter interactions."
        ),
        "actor_interpretive_boundary": (
            "IMDb title.principals is a principal-credit table, not an exhaustive acting filmography. "
            "Therefore actor debut is earliest observed principal movie acting credit and must not be labeled "
            "a guaranteed first-ever acting job."
        ),
        "source_year_reconciliation": {
            "raw_IMDb_year_preserved": True,
            "maximum_auto_reconciled_positive_gap_years": max_auto_gap,
            "effective_debut_uses_DMC_year_only_for_permitted_positive_gap": True,
            "larger_positive_gap_fails_closed": True,
        },
        "outcomes_loaded_in_v01": False,
        "reception_comparisons_performed": 0,
    }

    ready_roles = late_support.loc[
        late_support["role_specific_primary_falsification_ready"], "role"
    ].tolist()
    compliance = {
        "version": cfg["version"],
        "phase5l_v01_hashes_verified": True,
        "reception_outcomes_loaded": False,
        "critic_scores_read": False,
        "audience_scores_read": False,
        "reception_comparisons_performed": 0,
        "late_starter_threshold_frozen_before_outcome_reopening": True,
        "career_stage_cutpoints_frozen_before_outcome_reopening": True,
        "late_starter_primary_contrast_frozen_before_outcome_reopening": True,
        "actor_principal_credit_limitation_explicit": True,
        "raw_positive_debut_year_conflicts": int(positive_conflict.sum()),
        "auto_reconciled_one_year_conflicts": int(base["debut_year_auto_reconciled"].sum()),
        "unresolved_debut_year_conflicts": int(unresolved_conflict.sum()),
        "larger_than_one_year_conflicts_fail_closed": True,
        "roles_ready_for_v02_primary_falsification": ready_roles,
        "ready_for_v02_if_at_least_one_role_ready": bool(ready_roles),
    }

    summary = {
        "version": cfg["version"],
        "qualifying_imdb_movie_titles": int(len(movie_years)),
        "debut_coverage": {
            row["role"]: {
                "person_role_units": int(row["person_role_units"]),
                "debut_recovered": int(row["debut_recovered"]),
                "debut_recovery_rate": row["debut_recovery_rate"],
                "primary_supported_debut_recovery_rate": row["primary_supported_debut_recovery_rate"],
            }
            for _, row in debut_coverage.iterrows()
        },
        "late_starter_falsification": {
            row["role"]: {
                "late_starters_ge35": int(row["late_starters_ge35"]),
                "late_early_middle_eligible": int(row["late_starters_ge35_early_middle_eligible"]),
                "late_strict_2plus_each_stage": int(row["late_starters_ge35_strict_2plus_each_stage"]),
                "very_late_early_middle_eligible": int(row["very_late_ge40_early_middle_eligible"]),
                "ready": bool(row["role_specific_primary_falsification_ready"]),
            }
            for _, row in late_support.iterrows()
        },
        "source_year_conflicts": {
            "raw_positive_conflicts": int(positive_conflict.sum()),
            "auto_reconciled_one_year_conflicts": int(base["debut_year_auto_reconciled"].sum()),
            "unresolved_conflicts": int(unresolved_conflict.sum()),
        },
        "outcomes_loaded": False,
        "roles_ready_for_v02": ready_roles,
    }

    paths = {k: ROOT / v for k, v in out.items() if k != "report_dir"}
    write_csv_gz(paths["person_role_debut"], base)
    write_csv_gz(paths["true_career_bridge"], true_bridge)
    write_csv(paths["debut_coverage"], debut_coverage)
    write_csv(paths["left_truncation_audit"], trunc_audit)
    write_csv(paths["stage_reclassification"], stage_reclass)
    write_csv(paths["late_starter_support"], late_support)
    write_csv(paths["debut_year_conflicts"], conflict_audit)
    write_json(paths["source_audit"], source_audit)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    complete = (
        "PASS — Phase 5M v0.1.1 outcome-blind IMDb feature-film debut reconstruction complete.\n"
        f"Qualifying IMDb movie titles: {len(movie_years):,}\n"
        "Reception outcomes loaded: NO\n"
        "Reception comparisons performed: 0\n"
        f"Roles ready for late-starter falsification: {', '.join(ready_roles) if ready_roles else 'NONE'}\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    targets_out = [
        paths["person_role_debut"], paths["true_career_bridge"], paths["debut_coverage"],
        paths["left_truncation_audit"], paths["stage_reclassification"], paths["late_starter_support"],
        paths["debut_year_conflicts"], paths["source_audit"], paths["protocol"], paths["compliance"], paths["summary"],
        paths["reports_complete"],
    ]
    write_json(paths["hashes"], {
        "version": cfg["version"],
        "files": {
            str(p.relative_to(ROOT)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in targets_out
        },
    })

    print("")
    print("PASS — Phase 5M v0.1.1 outcome-blind IMDb feature-film debut reconstruction complete.")
    print("Reception outcomes loaded: NO")
    print("Reception comparisons performed: 0")
    print(
        f"Raw IMDb>DMC debut-year conflicts: {int(positive_conflict.sum()):,}; "
        f"auto-reconciled +1-year conflicts: {int(base['debut_year_auto_reconciled'].sum()):,}; "
        f"unresolved >1-year conflicts: {int(unresolved_conflict.sum()):,}"
    )
    print("")
    for _, r in debut_coverage.iterrows():
        print(
            f"{r['role'].title()} debut recovery: {int(r['debut_recovered']):,}/"
            f"{int(r['person_role_units']):,} ({100*r['debut_recovery_rate']:.1f}%); "
            f"primary-supported recovery {100*r['primary_supported_debut_recovery_rate']:.1f}%"
        )
    print("")
    for _, r in trunc_audit[trunc_audit["sample"] == "primary_supported"].iterrows():
        print(
            f"{r['role'].title()} primary-support left truncation: "
            f"{100*r['share_with_pre_dmc_career']:.1f}% have pre-DMC career; "
            f"median omitted years={r['median_omitted_years']:.1f}; p90={r['p90_omitted_years']:.1f}"
        )
    print("")
    for _, r in stage_reclass.iterrows():
        print(
            f"{r['role'].title()} career-stage reclassification: "
            f"{int(r['rows_reclassified']):,}/{int(r['person_film_rows_compared']):,} "
            f"({100*r['reclassification_rate']:.1f}%)"
        )
    print("")
    for _, r in late_support.iterrows():
        print(
            f"{r['role'].title()} late starters >=35: {int(r['late_starters_ge35']):,}; "
            f"early+middle eligible={int(r['late_starters_ge35_early_middle_eligible']):,}; "
            f"strict 2+/stage={int(r['late_starters_ge35_strict_2plus_each_stage']):,}; "
            f"v0.2 ready={bool(r['role_specific_primary_falsification_ready'])}"
        )
    print("")
    print(f"Roles ready for v0.2: {', '.join(ready_roles) if ready_roles else 'NONE'}")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dmc_thesis.phase5l_v02 import (
    add_year_standardized_scores,
    choose_outcome_film_key,
    creator_age_band_means,
    resolve_column,
    sha256_file,
    summarize_creator_balanced,
    summarize_person_film_age_profile,
    validate_score_range,
)

CFG_PATH = ROOT / "config" / "phase5l_creator_age_v02.yaml"


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def write_csv_gz(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0}, lineterminator="\n")


def verify_upstream_hash_manifest(manifest_path: Path) -> None:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing upstream hash manifest: {manifest_path}")
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = obj.get("files", {})
    if not files:
        raise RuntimeError(f"Upstream hash manifest has no files mapping: {manifest_path}")
    for rel, meta in files.items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Upstream file named in hash manifest is missing: {rel}")
        expected = meta["sha256"] if isinstance(meta, dict) else meta
        if sha256_file(p) != expected:
            raise AssertionError(f"Upstream hash mismatch: {rel}")


def plot_profiles(profile: pd.DataFrame, figures_dir: Path, age_order: list[str]) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    specs = [
        ("critic_score", "Critic score", "raw"),
        ("audience_score", "Audience score", "raw"),
        ("critic_score_year_z", "Critic score (release-year z)", "year_z"),
        ("audience_score_year_z", "Audience score (release-year z)", "year_z"),
    ]
    for role in ("actor", "director", "writer"):
        for measure, ylabel, suffix in specs:
            p = profile[(profile["role"] == role) & (profile["measure"] == measure)].copy()
            p["age_band"] = pd.Categorical(p["age_band"], categories=age_order, ordered=True)
            p = p.sort_values("age_band")
            if p["mean_of_creator_means"].notna().sum() == 0:
                continue
            fig, ax = plt.subplots(figsize=(10, 5.5))
            ax.plot(p["age_band"].astype(str), p["mean_of_creator_means"], marker="o")
            lo = pd.to_numeric(p["ci95_low"], errors="coerce")
            hi = pd.to_numeric(p["ci95_high"], errors="coerce")
            if lo.notna().any() and hi.notna().any():
                ax.fill_between(range(len(p)), lo, hi, alpha=0.15)
            ax.set_title(f"{role.title()} reception by age band")
            ax.set_xlabel("Age at film release")
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            path = figures_dir / f"phase5l_v02_{role}_{measure}_{suffix}.png"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)
    return paths


def main() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    out = cfg["outputs"]
    age_order = cfg["analysis"]["age_band_order"]

    # Lock v0.2 to the frozen v0.1 artifacts and their hashes.
    verify_upstream_hash_manifest(ROOT / inp["v01_hashes"])

    bridge = pd.read_csv(ROOT / inp["v01_bridge"], low_memory=False)
    support = pd.read_csv(ROOT / inp["v01_creator_support"], low_memory=False)
    outcomes = pd.read_csv(ROOT / inp["phase1c_outcomes"], low_memory=False)

    # Resolve join and outcome columns without modifying upstream files.
    outcome_key, join_audit = choose_outcome_film_key(bridge, outcomes)
    critic_col = resolve_column(outcomes.columns, cfg["outcomes"]["critic_candidates"], label="critic score")
    audience_col = resolve_column(outcomes.columns, cfg["outcomes"]["audience_candidates"], label="audience score")

    score_min = float(cfg["outcomes"]["score_min"])
    score_max = float(cfg["outcomes"]["score_max"])
    o = outcomes[[outcome_key, critic_col, audience_col]].copy()
    o.columns = ["outcome_film_key", "critic_score", "audience_score"]
    o["outcome_film_key"] = o["outcome_film_key"].fillna("").astype(str).str.strip()
    o["critic_score"] = validate_score_range(o["critic_score"], score_min=score_min, score_max=score_max, label="critic_score")
    o["audience_score"] = validate_score_range(o["audience_score"], score_min=score_min, score_max=score_max, label="audience_score")

    # Outcome rows must be unique by chosen film key unless duplicated rows are exactly equivalent.
    dup_nunique = o.groupby("outcome_film_key")[["critic_score", "audience_score"]].nunique(dropna=False)
    contradictory = dup_nunique[(dup_nunique["critic_score"] > 1) | (dup_nunique["audience_score"] > 1)]
    contradictory = contradictory[contradictory.index != ""]
    if len(contradictory):
        raise RuntimeError(
            f"Contradictory Phase 1C outcomes for {len(contradictory)} film keys; "
            f"examples={contradictory.head(10).index.tolist()}"
        )
    o = o.sort_values("outcome_film_key", kind="stable").drop_duplicates("outcome_film_key")

    b = bridge.copy()
    b["film_key"] = b["film_key"].fillna("").astype(str).str.strip()
    analysis = b.merge(o, left_on="film_key", right_on="outcome_film_key", how="left", validate="many_to_one")
    analysis = analysis.drop(columns=["outcome_film_key"])
    analysis["score_gap"] = analysis["audience_score"] - analysis["critic_score"]
    analysis["absolute_score_gap"] = analysis["score_gap"].abs()

    # Standardize at the unique-film level, not the person-credit level.
    unique_films = (
        analysis[["film_key", "release_year", "critic_score", "audience_score"]]
        .sort_values(["film_key", "release_year"], kind="stable")
        .drop_duplicates("film_key")
    )
    unique_films = add_year_standardized_scores(
        unique_films,
        min_films_per_year=int(cfg["outcomes"]["year_standardization_min_films"]),
    )
    analysis = analysis.merge(
        unique_films[["film_key", "critic_score_year_z", "audience_score_year_z"]],
        on="film_key",
        how="left",
        validate="many_to_one",
    )

    measures = [
        "critic_score", "audience_score", "score_gap", "absolute_score_gap",
        "critic_score_year_z", "audience_score_year_z",
    ]

    pf_profile = summarize_person_film_age_profile(
        analysis, age_band_order=age_order, measures=measures
    )
    creator_band = creator_age_band_means(
        analysis,
        support,
        measures=measures,
        primary_support_only=bool(cfg["analysis"]["primary_support_only_for_creator_balanced"]),
    )
    creator_profile = summarize_creator_balanced(
        creator_band, age_band_order=age_order, measures=measures
    )

    # Outcome coverage by role and age band.
    coverage_rows = []
    for role in ("actor", "director", "writer"):
        rg = analysis[analysis["role"] == role]
        for band in age_order:
            g = rg[rg["age_band"] == band]
            coverage_rows.append({
                "role": role,
                "age_band": band,
                "person_film_rows": int(len(g)),
                "unique_creators": int(g["person_id"].nunique()),
                "critic_nonmissing_rows": int(g["critic_score"].notna().sum()),
                "audience_nonmissing_rows": int(g["audience_score"].notna().sum()),
                "both_scores_nonmissing_rows": int((g["critic_score"].notna() & g["audience_score"].notna()).sum()),
                "critic_coverage_rate": float(g["critic_score"].notna().mean()) if len(g) else None,
                "audience_coverage_rate": float(g["audience_score"].notna().mean()) if len(g) else None,
            })
    coverage = pd.DataFrame(coverage_rows)

    # Coverage by role and release decade.
    x = analysis.copy()
    x["release_decade"] = (pd.to_numeric(x["release_year"], errors="coerce") // 10 * 10).astype("Int64")
    era_rows = []
    for (role, decade), g in x.groupby(["role", "release_decade"], dropna=False, sort=True):
        era_rows.append({
            "role": role,
            "release_decade": None if pd.isna(decade) else int(decade),
            "person_film_rows": int(len(g)),
            "unique_creators": int(g["person_id"].nunique()),
            "critic_nonmissing_rows": int(g["critic_score"].notna().sum()),
            "audience_nonmissing_rows": int(g["audience_score"].notna().sum()),
            "critic_coverage_rate": float(g["critic_score"].notna().mean()) if len(g) else None,
            "audience_coverage_rate": float(g["audience_score"].notna().mean()) if len(g) else None,
        })
    era_coverage = pd.DataFrame(era_rows)

    join_audit.update({
        "critic_column": critic_col,
        "audience_column": audience_col,
        "analysis_person_film_role_rows": int(len(analysis)),
        "rows_with_critic_score": int(analysis["critic_score"].notna().sum()),
        "rows_with_audience_score": int(analysis["audience_score"].notna().sum()),
        "rows_with_both_scores": int((analysis["critic_score"].notna() & analysis["audience_score"].notna()).sum()),
        "unique_films_with_critic_score": int(analysis.loc[analysis["critic_score"].notna(), "film_key"].nunique()),
        "unique_films_with_audience_score": int(analysis.loc[analysis["audience_score"].notna(), "film_key"].nunique()),
    })

    protocol = {
        "version": cfg["version"],
        "phase": "Phase 5L v0.2",
        "status": "DESCRIPTIVE_RECEPTION_EXPOSURE_AFTER_V01_FREEZE",
        "roles": ["actor", "director", "writer"],
        "primary_descriptive_outcomes": ["critic_score", "audience_score"],
        "secondary_descriptive_outcomes": [
            "score_gap", "absolute_score_gap", "critic_score_year_z", "audience_score_year_z"
        ],
        "age_bands": age_order,
        "creator_balancing": "For each person-role-age-band, average that creator's films first; then average creators equally within role-age-band.",
        "year_standardization": (
            "Scores are standardized within release year at the unique-film level; years with fewer than "
            f"{int(cfg['outcomes']['year_standardization_min_films'])} nonmissing films for a score receive no z-score."
        ),
        "formal_null_hypothesis_tests": 0,
        "within_person_fixed_effect_models": 0,
        "causal_age_effect_claim_allowed": False,
        "actor_performance_quality_claim_allowed": False,
        "next_stage": "review_v02_curves_and_missingness_then_freeze_v03_within_person_age_stage_models",
    }

    compliance = {
        "version": cfg["version"],
        "v01_hash_manifest_verified_before_outcome_join": True,
        "reception_outcomes_loaded": True,
        "critic_scores_read": True,
        "audience_scores_read": True,
        "formal_null_hypothesis_tests": 0,
        "within_person_fixed_effect_models": 0,
        "causal_claims": 0,
        "v01_support_rule_modified": False,
        "v01_age_bands_modified": False,
        "creator_balanced_primary_profiles_use_primary_supported_creators": True,
        "ready_for_v03_design_review": True,
    }

    summary_roles = {}
    for role in ("actor", "director", "writer"):
        g = analysis[analysis["role"] == role]
        cp = creator_profile[
            (creator_profile["role"] == role)
            & (creator_profile["measure"].isin(["critic_score", "audience_score"]))
        ]
        summary_roles[role] = {
            "person_film_rows": int(len(g)),
            "unique_creators": int(g["person_id"].nunique()),
            "rows_with_critic": int(g["critic_score"].notna().sum()),
            "rows_with_audience": int(g["audience_score"].notna().sum()),
            "critic_coverage_rate": float(g["critic_score"].notna().mean()) if len(g) else None,
            "audience_coverage_rate": float(g["audience_score"].notna().mean()) if len(g) else None,
            "creator_balanced_profile_cells": int(cp["mean_of_creator_means"].notna().sum()),
        }

    summary = {
        "version": cfg["version"],
        "person_film_role_rows": int(len(analysis)),
        "unique_people": int(analysis["person_id"].nunique()),
        "unique_films": int(analysis["film_key"].nunique()),
        "roles": summary_roles,
        "formal_tests_run": 0,
        "causal_claims_made": 0,
        "ready_for_v03_design_review": True,
    }

    paths = {k: ROOT / v for k, v in out.items() if k not in {"report_dir", "figures_dir"}}
    figures_dir = ROOT / out["figures_dir"]

    write_csv_gz(paths["analysis_bridge"], analysis)
    write_json(paths["outcome_join_audit"], join_audit)
    write_csv(paths["outcome_coverage"], coverage)
    write_csv(paths["era_coverage"], era_coverage)
    write_csv(paths["person_film_age_profile"], pf_profile)
    write_csv(paths["creator_balanced_age_profile"], creator_profile)
    write_csv_gz(paths["creator_age_band_means"], creator_band)
    write_json(paths["protocol"], protocol)
    write_json(paths["compliance"], compliance)
    write_json(paths["summary"], summary)

    figure_paths = plot_profiles(creator_profile, figures_dir, age_order)

    complete = (
        "PASS — Phase 5L v0.2 descriptive creator-age/reception analysis complete.\n"
        f"Person-film-role rows: {len(analysis):,}\n"
        f"Unique films: {analysis['film_key'].nunique():,}\n"
        f"Rows with critic score: {analysis['critic_score'].notna().sum():,}\n"
        f"Rows with audience score: {analysis['audience_score'].notna().sum():,}\n"
        "Formal null-hypothesis tests run: 0\n"
        "Within-person fixed-effect models run: 0\n"
        "Causal claims made: 0\n"
    )
    paths["reports_complete"].parent.mkdir(parents=True, exist_ok=True)
    paths["reports_complete"].write_text(complete, encoding="utf-8")

    hash_targets = [
        paths["analysis_bridge"], paths["outcome_join_audit"], paths["outcome_coverage"],
        paths["era_coverage"], paths["person_film_age_profile"], paths["creator_balanced_age_profile"],
        paths["creator_age_band_means"], paths["protocol"], paths["compliance"],
        paths["summary"], paths["reports_complete"], *figure_paths,
    ]
    hashes = {
        "version": cfg["version"],
        "files": {
            str(p.relative_to(ROOT)): {
                "sha256": sha256_file(p),
                "bytes": p.stat().st_size,
            } for p in hash_targets
        },
    }
    write_json(paths["hashes"], hashes)

    print("PASS — Phase 5L v0.2 descriptive creator-age/reception analysis complete.")
    print(f"Person-film-role rows: {len(analysis):,}")
    print(f"Unique people: {analysis['person_id'].nunique():,}")
    print(f"Unique films: {analysis['film_key'].nunique():,}")
    for role in ("actor", "director", "writer"):
        r = summary_roles[role]
        print(
            f"{role.title()}: {r['unique_creators']:,} creators; "
            f"critic coverage {100*r['critic_coverage_rate']:.1f}%; "
            f"audience coverage {100*r['audience_coverage_rate']:.1f}%"
        )
    print(f"Figures written: {len(figure_paths)}")
    print("Formal null-hypothesis tests run: 0")
    print("Within-person fixed-effect models run: 0")
    print("Causal claims made: 0")
    print(f"Summary: {paths['summary'].relative_to(ROOT)}")


if __name__ == "__main__":
    main()

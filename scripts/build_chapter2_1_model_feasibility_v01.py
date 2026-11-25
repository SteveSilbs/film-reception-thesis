#!/usr/bin/env python3
"""DMC Thesis — Chapter 2.1 model-feasibility audit v0.1.

Reads the local v051 film-level master and optional Phase 5E-R entity-film
bridge. Does not train models or mutate input datasets. Produces a machine-
readable feature inventory, QA checks, target availability, entity-density
profiles, a provisional M01–M06 model registry and an audit report.

Usage from repository root, with the existing .venv activated:
 python scripts/build_chapter2_1_model_feasibility_v01.py
 python scripts/build_chapter2_1_model_feasibility_v01.py --master data/processed/example.csv

Requirements: pandas, numpy, and a Parquet engine such as pyarrow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "0.1"
DEFAULT_MASTER = Path("data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet")
DEFAULT_BRIDGE = Path("reports/phase5er/phase5er_v01_entity_film_bridge.csv.gz")
DEFAULT_OUT = Path("reports/chapter2/phase2_1_model_feasibility_v01")
FILM_ID = "film_id"
RAW_TARGETS = ["critic_score", "audience_score"]
CATEGORICAL = {"mpa_rating_group", "tmdb_release_pattern", "language_base"}

FEATURES = [
    "release_year", "runtime_minutes", "genre_count", "language_english", "language_missing",
    "director_count", "writer_count", "principal_cast_count", "release_month_sin",
    "release_month_cos", "genre_action", "genre_adventure", "genre_animation",
    "genre_anime", "genre_biography", "genre_comedy", "genre_crime",
    "genre_documentary", "genre_drama", "genre_fantasy", "genre_history",
    "genre_holiday", "genre_horror", "genre_kids_family", "genre_lgbtq",
    "genre_music", "genre_musical", "genre_mystery_thriller", "genre_romance",
    "genre_sci_fi", "genre_sports", "genre_sports_fitness", "genre_war",
    "genre_western", "rating_contents_count", "rating_content_violence",
    "rating_content_language", "rating_content_sexual", "rating_content_nudity",
    "rating_content_substance", "rating_content_frightening",
    "rating_content_thematic", "rating_content_peril",
    "director_prior_corpus_films_mean", "director_prior_corpus_films_max",
    "director_share_with_prior_corpus_film", "director_age_mean_years",
    "director_age_known_share", "writer_prior_corpus_films_mean",
    "writer_prior_corpus_films_max", "writer_share_with_prior_corpus_film",
    "writer_age_mean_years", "writer_age_known_share",
    "principal_cast_prior_corpus_films_mean", "principal_cast_prior_corpus_films_max",
    "principal_cast_share_with_prior_corpus_film", "principal_cast_age_mean_years",
    "principal_cast_age_known_share", "us_theatrical_release_day_of_year_sin",
    "us_theatrical_release_day_of_year_cos", "mpa_rating_group",
    "tmdb_release_pattern", "language_base",
]
assert len(FEATURES) == 63 and len(set(FEATURES)) == 63

MODELS = [
    ("M01", "OLS + year/genre/MPA controls", "inferential baseline",
     "HC3 errors initially; assess clustering and rank deficiency; overlapping genres are multi-label"),
    ("M02", "Elastic Net", "regularization and feature screening",
     "All imputation, scaling and tuning nested within resampling"),
    ("M03", "Penalized GAM", "interpretable nonlinear inference",
     "Restricted spline bases; check concurvity and smooth effective degrees of freedom"),
    ("M04", "Cross-classified / multiple-membership hierarchical model",
     "creator/company heterogeneity",
     "Requires role-aware entity-film bridge; film-level data alone are insufficient; multi-credit membership requires dedicated modeling"),
    ("M05", "Histogram gradient boosting", "flexible nonlinear discovery",
     "Tune only within discovery folds; interpret correlated features cautiously"),
    ("M06", "Random Forest", "existing-method nonlinear benchmark",
     "Compare 63-feature and existing target-specific RF-19 specifications; do not import prior performance as new results"),
]

SUPPORT_THRESHOLDS = {"actor": 5, "director": 4, "writer": 4, "production_company": 5, "genre": 25}
TARGET_NAMES = ["critic_score", "audience_score", "signed_gap_audience_minus_critic", "absolute_gap"]


def family(feature: str) -> str:
    if feature == "release_year": return "historical_era"
    if feature.startswith("genre_"): return "genre"
    if feature.startswith("rating_content") or feature.startswith("rating_contents"): return "rating_content"
    if feature in ("mpa_rating_group",): return "mpa_rating"
    if feature.startswith("language_"): return "language"
    if feature in ("director_count", "writer_count", "principal_cast_count"): return "credit_count"
    if feature.startswith(("director_", "writer_", "principal_cast_")): return "creator_history_or_age"
    if "release" in feature or "day_of_year" in feature: return "release_timing"
    return "film_metadata"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_table(path: Path, cols=None) -> pd.DataFrame:
    if path.name.lower().endswith(".parquet"):
        return pd.read_parquet(path, columns=cols)
    if path.name.lower().endswith(".csv.gz") or path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False, usecols=cols)
    raise ValueError(f"Unsupported format: {path}")


def clean_key(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().replace("", pd.NA).replace({"nan":pd.NA,"None":pd.NA,"<NA>":pd.NA})


def safe_fraction(n, d):
    return round(float(n) / float(d), 6) if d else None


def qa(checks, code, severity, observed, detail):
    checks.append({"check_code":code, "severity":severity, "observed":observed, "detail":detail})


def feature_inventory(df):
    out = []
    n = len(df)
    for f in FEATURES:
        row = {"feature":f,"feature_family":family(f),"declared_kind":"categorical" if f in CATEGORICAL else "numeric",
               "in_master":f in df.columns, "raw_dtype":None,"nonmissing_n":0,"missing_pct":100.0,
               "unique_nonmissing_n":0,"numeric_parse_failure_n":None,"numeric_min":None,
               "numeric_max":None,"dominant_category_share":None,"screening_status":"missing_column"}
        if f in df.columns:
            s = df[f]
            n_good = int(s.notna().sum())
            distinct = int(s.nunique(dropna=True))
            row.update(raw_dtype=str(s.dtype),nonmissing_n=n_good,missing_pct=round(100*(n-n_good)/n,3) if n else None,
                       unique_nonmissing_n=distinct)
            if f in CATEGORICAL:
                counts = s.dropna().astype(str).value_counts()
                row["dominant_category_share"] = safe_fraction(int(counts.iloc[0]),n_good) if len(counts) else None
            else:
                z = pd.to_numeric(s,errors="coerce")
                row["numeric_parse_failure_n"] = int((s.notna() & z.isna()).sum())
                row["numeric_min"] = float(z.min()) if z.notna().any() else None
                row["numeric_max"] = float(z.max()) if z.notna().any() else None
            row["screening_status"] = ("all_missing" if n_good==0 else
                                       "constant_or_single_category" if distinct<2 else
                                       "numeric_parse_errors" if row["numeric_parse_failure_n"] not in (None,0) else
                                       "high_missingness_80pct" if n and (n-n_good)/n>=0.8 else "candidate")
        out.append(row)
    return pd.DataFrame(out)


def target_coverage(df, checks):
    values = {}
    for t in RAW_TARGETS:
        if t not in df.columns:
            qa(checks,"MISSING_TARGET_"+t,"FAIL",True,f"Required target {t} absent")
            values[t] = pd.Series(np.nan,index=df.index,dtype=float)
            continue
        z = pd.to_numeric(df[t],errors="coerce")
        invalid = (z.notna() & ~z.between(0,100))
        non_numeric = (df[t].notna() & z.isna())
        qa(checks,"TARGET_RANGE_"+t,"WARN" if invalid.any() else "PASS",int(invalid.sum()),
           "Expected scores in [0,100]; invalid observations excluded from audited target coverage")
        qa(checks,"TARGET_PARSE_"+t,"WARN" if non_numeric.any() else "PASS",int(non_numeric.sum()),
           "Nonnumeric target entries after coercion")
        values[t] = z.where(z.between(0,100))
    values["signed_gap_audience_minus_critic"] = values["audience_score"] - values["critic_score"]
    values["absolute_gap"] = values["signed_gap_audience_minus_critic"].abs()
    rows=[]
    for t in TARGET_NAMES:
        z = values[t]
        rows.append({"target":t,"valid_n":int(z.notna().sum()),"valid_pct":round(100*z.notna().mean(),3) if len(z) else 0,
                     "min":float(z.min()) if z.notna().any() else None,
                     "mean":float(z.mean()) if z.notna().any() else None,
                     "std":float(z.std()) if z.notna().sum()>1 else None,
                     "max":float(z.max()) if z.notna().any() else None,
                     "unique_n":int(z.nunique(dropna=True))})
    return pd.DataFrame(rows)


def bridge_coverage(master:pd.DataFrame, bridge_path:Path, checks):
    empty = pd.DataFrame(columns=["entity_type", "id_source", "total_links_deduplicated", "films_covered_n", "film_coverage_pct",
                                  "unique_entities_n", "recurring_entities_ge2", "supported_entities_n",
                                  "supported_films_n", "median_films_per_entity", "p90_films_per_entity",
                                  "maximum_films_per_entity", "support_threshold"])
    if not bridge_path.is_file():
        qa(checks,"ENTITY_BRIDGE","WARN",False,f"Not found: {bridge_path}. M04 cannot be established")
        return empty, {"bridge_present":False,"bridge_path":str(bridge_path),"n_rows":None,"notes":["No entity bridge available"]}
    try:
        b=load_table(bridge_path)
    except Exception as exc:
        qa(checks,"ENTITY_BRIDGE_READ","FAIL",False,repr(exc))
        return empty, {"bridge_present":False,"bridge_path":str(bridge_path),"read_error":repr(exc)}
    missing = set((FILM_ID,"entity_type"))-set(b.columns)
    if missing:
        qa(checks,"ENTITY_BRIDGE_SCHEMA","FAIL",str(sorted(missing)),"Missing required bridge columns")
        return empty, {"bridge_present":True,"bridge_path":str(bridge_path),"missing_columns":sorted(missing)}
    if FILM_ID not in master.columns:
        qa(checks,"BRIDGE_FILM_MATCH","FAIL",None,"Master has no film_id")
        return empty, {"bridge_present":True,"bridge_path":str(bridge_path),"notes":["Cannot match bridge without film_id"]}
    b=b.copy()
    b[FILM_ID]=clean_key(b[FILM_ID])
    ids=set(clean_key(master[FILM_ID]).dropna())
    bridge_unique_ids = set(b[FILM_ID].dropna())
    unmatched_ids = bridge_unique_ids.difference(ids)
    qa(checks,"BRIDGE_UNMATCHED_FILMS", "WARN" if unmatched_ids else "PASS",
       len(unmatched_ids),"Entity bridge film IDs not found in current master; excluded from entity group audit")
    b=b[b[FILM_ID].isin(ids)].copy()
    b["entity_type"] = b["entity_type"].astype("string").str.strip().str.lower()
    identifier = "entity_id" if "entity_id" in b.columns else "entity_name" if "entity_name" in b.columns else None
    if identifier is None:
        qa(checks,"ENTITY_IDENTIFIER","FAIL",None,"Neither entity_id nor entity_name appears in bridge")
        return empty,{"bridge_present":True,"bridge_path":str(bridge_path),"notes":["No entity identifier"]}
    b["entity_key"] = clean_key(b[identifier])
    if identifier=="entity_id" and "entity_name" in b.columns:
        # ID column might be sparse; do NOT automatically conflate numeric ID and name namespaces.
        absent=int(b["entity_key"].isna().sum())
        if absent:
            qa(checks,"ENTITY_ID_NULL","WARN",absent,"Links with missing entity IDs excluded; no name fallback")
    elif identifier == "entity_name":
        qa(checks,"ENTITY_NAME_AS_ID","WARN",True,"Entity names used as keys; homonyms may be conflated")
    b=b.dropna(subset=[FILM_ID,"entity_type","entity_key"])
    n_before=len(b)
    b=b.drop_duplicates([FILM_ID,"entity_type","entity_key"])
    qa(checks,"BRIDGE_DUPLICATE_LINKS","WARN" if n_before>len(b) else "PASS",n_before-len(b),
       "Duplicate film/entity/type links removed for counting; input untouched")
    coverage=[]
    for typ,g in b.groupby("entity_type",dropna=False):
        size=g.groupby("entity_key")[FILM_ID].nunique()
        threshold=SUPPORT_THRESHOLDS.get(str(typ),5)
        supported=size[size>=threshold].index
        supported_films=g[g["entity_key"].isin(supported)][FILM_ID].nunique()
        coverage.append({"entity_type":str(typ),"id_source":identifier,
                         "total_links_deduplicated":len(g),"films_covered_n":g[FILM_ID].nunique(),
                         "film_coverage_pct":round(100*g[FILM_ID].nunique()/len(master),3) if len(master) else 0,
                         "unique_entities_n":len(size),"recurring_entities_ge2":int((size>=2).sum()),
                         "supported_entities_n":len(supported),"supported_films_n":int(supported_films),
                         "median_films_per_entity":float(size.median()),
                         "p90_films_per_entity":float(size.quantile(.9)),
                         "maximum_films_per_entity":int(size.max()),"support_threshold":threshold})
    meta={"bridge_present":True,"bridge_path":str(bridge_path),"bridge_sha256":digest(bridge_path),
          "n_rows_source":n_before,"n_matched_deduplicated_links":len(b),"identifier_source":identifier}
    return pd.DataFrame(coverage) if coverage else empty,meta


def readiness(model_id, target_n, eligible_feature_n, n_cont, entity_df, qa_fail):
    if qa_fail:
        return "BLOCKED_QA", "Film uniqueness or missing target/schema checks failed"
    if target_n < 100:
        return "BLOCKED_OUTCOME_COVERAGE", "Fewer than 100 observed outcomes; threshold is a feasibility screen, not a power calculation"
    if eligible_feature_n < 2:
        return "BLOCKED_FEATURE_COVERAGE", "Fewer than two nondegenerate candidate features"
    if model_id=="M04":
        e=entity_df.set_index("entity_type") if len(entity_df) else pd.DataFrame()
        qualified=[]
        for typ in ("director","writer","actor","production_company"):
            if len(e) and typ in e.index and e.loc[typ,"recurring_entities_ge2"]>=10:
                qualified.append(typ)
        if not qualified:
            return "BLOCKED_ENTITY_BRIDGE", "No tested creator/company role with >=10 recurring identifiable entities"
        return "CONDITIONAL_MULTI_MEMBERSHIP", "Groups: "+", ".join(qualified)+"; need model-specific role, membership and memory review"
    if model_id=="M03":
        return ("PRELIMINARY_READY" if n_cont>=1 else "BLOCKED_SMOOTHS",
                "At least one continuously varying predictor" if n_cont else "No suitable continuous term for smoothing")
    if target_n < 500:
        return "CONDITIONAL_SAMPLE_SIZE", "Below the pragmatic 500-row exploratory screening threshold; power/df review required"
    return "PRELIMINARY_READY", "Requires further feature-design and fit diagnostics in 2.2–2.4"


def make_registry(target_df, feature_df, entity_df, checks):
    good_features=feature_df[feature_df["screening_status"]=="candidate"]
    n_features=len(good_features)
    cont=int(((good_features["declared_kind"]=="numeric") & (good_features["unique_nonmissing_n"]>=10)).sum())
    fail=any(c["severity"]=="FAIL" and c["check_code"] in (
       "MASTER_FILM_ID", "MASTER_FILM_ID_NULL", "MASTER_FILM_UNIQUENESS", "MASTER_EMPTY") for c in checks)
    rows=[]
    for id,name,purpose,caveat in MODELS:
        for _,r in target_df.iterrows():
            target=r["target"]
            current_fail=fail or (any(c["check_code"]=="MISSING_TARGET_critic_score" for c in checks) and
               target in ("critic_score","signed_gap_audience_minus_critic","absolute_gap")) or (
               any(c["check_code"]=="MISSING_TARGET_audience_score" for c in checks) and
               target in ("audience_score","signed_gap_audience_minus_critic","absolute_gap"))
            status,reason=readiness(id,int(r["valid_n"]),n_features,cont,entity_df,current_fail)
            rows.append({"model_id":id,"model_family":name,"target":target,"purpose":purpose,
                         "eligible_target_rows":int(r["valid_n"]),"candidate_feature_count_screened":n_features,
                         "feasibility_status":status,"feasibility_reason":reason,
                         "validation_policy":"non-chronological repeated CV; group-aware sensitivity; nested preprocessing",
                         "estimation_status":"NOT_FITTED","model_specific_caveat":caveat,
                         "next_gate":"Chapter 2.2: feature definitions, leakage/circularity and inferential-design approval"})
    return pd.DataFrame(rows)


def write_report(out, master_path, df, features, outcomes, groups, reg, checks, meta, bridge_meta):
    text=["# DMC Film Reception Thesis — Chapter 2.1 Feasibility Audit v0.1", "",
          "**This is a structural/eligibility audit only. No models were fitted and no model has been declared statistically superior.**", "",
          f"Master: `{master_path}`",f"Film records: **{len(df):,}**",
          f"Columns: **{len(df.columns)}**",f"Features specified: **{len(FEATURES)}**",
          f"Features present: **{sum(features['in_master'])}**",
          f"Feasible screening candidates: **{sum(features['screening_status']=='candidate')}**", "",
          "## Outcome coverage", "",
          "| Outcome | Available valid films | Coverage |", "|---|---:|---:|"]
    text += [f"| {r.target} | {int(r.valid_n):,} | {float(r.valid_pct):.2f}% |" for r in outcomes.itertuples()]
    text += ["", "## Feasibility status by model and target", "",
             "| Model | Outcome | Status |", "|---|---|---|"]
    text += [f"| {r.model_id} | {r.target} | {r.feasibility_status} |" for r in reg.itertuples()]
    text += ["", "## Entity grouping audit", ""]
    if len(groups):
        text += ["| Entity role | Films covered | Unique entities | Recurring entities (>=2) |", "|---|---:|---:|---:|"]
        text += [f"| {r.entity_type} | {int(r.films_covered_n):,} | {int(r.unique_entities_n):,} | {int(r.recurring_entities_ge2):,} |" for r in groups.itertuples()]
    else:
        text += ["Entity bridge absent, unreadable, or unusable; hierarchical feasibility remains unresolved."]
    text += ["", "## Audit issues", ""]
    issues=[c for c in checks if c["severity"]!="PASS"]
    text += [f"- **{c['severity']} — {c['check_code']}:** {c['observed']}; {c['detail']}" for c in issues] or ["- No flagged structural issues"]
    text += ["", "## Interpretation and limitations", "",
             "- Score and disagreement analyses use only valid observed outcomes; this audit never imputes outcome labels.",
             "- Derived gaps use `audience_score - critic_score`; absolute gaps require both scores.",
             "- Film-level observations must remain unique; entity links cannot be directly treated as independent film rows.",
             "- Names are not equivalent to unique person/company identifiers; examine ID coverage before hierarchical fitting.",
             "- A director/actor/writer/company may appear alongside other entities on the same film; multi-membership matters.",
             "- Release year 2023 reflects the April 12 snapshot and is incomplete, even in a non-chronological analysis.",
             "- Discovery of hypotheses and confirmatory inference remain separate even though chronological forecasting is no longer required.",
             "- Predictor-circularity and target-derived features must be reviewed in Chapter 2.2.",
             "- `PRELIMINARY_READY` signifies a basic data screen, **not** permission to report valid coefficients or model adequacy.",
             "", "## Files", "",
             "`chapter2_1_feature_inventory.csv`, `chapter2_1_outcome_coverage.csv`,",
             "`chapter2_1_entity_group_coverage.csv`, `chapter2_model_registry_v01.csv`,",
             "`chapter2_1_qa_checks.csv`, `chapter2_1_audit_summary.json`", ""]
    (out/"chapter2_1_audit_report.md").write_text("\n".join(text),encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--master",type=Path,default=DEFAULT_MASTER)
    p.add_argument("--bridge",type=Path,default=DEFAULT_BRIDGE)
    p.add_argument("--out",type=Path,default=DEFAULT_OUT)
    args=p.parse_args()
    if not args.master.is_file():
        raise SystemExit(f"Missing master: {args.master}\nRun from repository root or pass --master /path/to/master.parquet")
    args.out.mkdir(parents=True,exist_ok=True)
    try: df=load_table(args.master)
    except Exception as exc: raise SystemExit(f"Cannot load master {args.master}: {exc}") from exc
    checks=[]
    qa(checks,"MASTER_EMPTY","FAIL" if len(df)==0 else "PASS",len(df),"Number of film rows")
    if FILM_ID not in df.columns:
        qa(checks,"MASTER_FILM_ID","FAIL",False,"No film_id column; unable to establish film-level uniqueness")
    else:
        ids=clean_key(df[FILM_ID])
        n_null=int(ids.isna().sum()); n_dup=int(ids.dropna().duplicated().sum())
        qa(checks,"MASTER_FILM_ID_NULL","FAIL" if n_null else "PASS",n_null,"Missing or empty film IDs")
        qa(checks,"MASTER_FILM_UNIQUENESS","FAIL" if n_dup else "PASS",n_dup,"Duplicate film IDs; no automatic row dropping")
    if "release_year" in df.columns:
        years=pd.to_numeric(df["release_year"],errors="coerce")
        out_year=int((years.notna() & ~years.between(1970,2023)).sum())
        qa(checks,"RELEASE_YEAR_RANGE","WARN" if out_year else "PASS",out_year,
           "Outside planned 1970–2023 range; 2023 is a partial observation year")
    else:
        qa(checks,"RELEASE_YEAR_MISSING","WARN",True,"No release_year variable")
    qa(checks,"FEATURE_SCHEMA","WARN" if any(f not in df.columns for f in FEATURES) else "PASS",
       sum(f not in df.columns for f in FEATURES),"Missing columns from frozen legacy 63-feature specification")
    feature_df=feature_inventory(df)
    outcome_df=target_coverage(df,checks)
    groups,bridge_meta=bridge_coverage(df,args.bridge,checks)
    registry=make_registry(outcome_df,feature_df,groups,checks)
    feature_df.to_csv(args.out/"chapter2_1_feature_inventory.csv",index=False)
    outcome_df.to_csv(args.out/"chapter2_1_outcome_coverage.csv",index=False)
    groups.to_csv(args.out/"chapter2_1_entity_group_coverage.csv",index=False)
    registry.to_csv(args.out/"chapter2_model_registry_v01.csv",index=False)
    pd.DataFrame(checks).to_csv(args.out/"chapter2_1_qa_checks.csv",index=False)
    meta={"audit_version":VERSION,"utc_generated_at":datetime.now(timezone.utc).isoformat(),
          "python":platform.python_version(),"pandas":pd.__version__,"numpy":np.__version__,
          "input_master":str(args.master),"master_sha256":digest(args.master),
          "master_rows":len(df),"master_columns":len(df.columns),
          "master_unique_film_ids":int(clean_key(df[FILM_ID]).nunique()) if FILM_ID in df else None,
          "legacy_feature_count":len(FEATURES),"available_features":int(feature_df["in_master"].sum()),
          "n_candidate_features":int((feature_df["screening_status"]=="candidate").sum()),
          "bridge":bridge_meta,"qa_fail_count":sum(c["severity"]=="FAIL" for c in checks),
          "target_counts":dict(zip(outcome_df["target"],outcome_df["valid_n"].astype(int)))}
    (args.out/"chapter2_1_audit_summary.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    write_report(args.out,args.master,df,feature_df,outcome_df,groups,registry,checks,meta,bridge_meta)
    print("="*72,"DMC CHAPTER 2.1 MODEL-FEASIBILITY AUDIT v0.1","="*72,sep="\n")
    print(f"Input: {args.master}\nRows: {len(df):,}\nFeatures: {meta['available_features']}/63 available")
    print("\nTarget coverage:")
    print(outcome_df[["target","valid_n","valid_pct"]].to_string(index=False))
    print("\nStatus counts:")
    print(registry["feasibility_status"].value_counts().to_string())
    print(f"\nQA failures: {meta['qa_fail_count']}")
    print(f"Output: {args.out}")
    if meta["qa_fail_count"]:
        print("CAUTION: QA failures; do not proceed to fitting without resolution.")
    print("PASS: Audit outputs generated (NOT a model-fit pass).")

if __name__ == "__main__":
    main()

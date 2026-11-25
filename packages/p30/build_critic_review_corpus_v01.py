#!/usr/bin/env python3
"""DMC v0.1.1: audited film-ID joins for professional critic excerpts only.

Default: Andrea/Clapper critic review archive already in the 13,180-film repo.
Optional: Stefano Leone 2020 archive; only identical RT movie slugs with
non-conflicting movie titles are auto-joined. Title-year matches are suggestions,
not auto joins. Never mutates input data or the original Phase 6S products.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

MASTER = "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
SPLITS = "data/processed/phase1c_temporal_split_assignments_v01.parquet"
ANDREA = "data/raw/rotten_tomatoes_movie_reviews.csv"
OUTPUT = "reports/critic_review_tfidf_v01"


def standard_text(v):
    if v is None or pd.isna(v):
        return ""
    s = unicodedata.normalize("NFKC", html.unescape(str(v)))
    return re.sub(r"\s+", " ", s).strip()


def standard_title(v):
    s = unicodedata.normalize("NFKD", standard_text(v)).casefold()
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def rt_slug(value):
    """Normalize source RT movie path; no loose title-based inference."""
    s = standard_text(value)
    if not s:
        return ""
    if s.startswith("http://") or s.startswith("https://"):
        u = urlparse(s)
        if u.hostname not in {"rottentomatoes.com", "www.rottentomatoes.com"}:
            return ""
        s = u.path
    s = unquote(s).split("?", 1)[0].split("#", 1)[0].strip("/")
    if s.lower().startswith("m/"):
        s = s[2:]
    if "/" in s or not s or not re.fullmatch(r"[\w.-]+", s, re.UNICODE):
        return ""
    return s.casefold()


def year_of(v):
    s = standard_text(v)
    if not s:
        return None
    if re.fullmatch(r"\d{4}(?:\.0+)?", s):
        return int(float(s))
    parsed = pd.to_datetime(s, errors="coerce")
    return None if pd.isna(parsed) else int(parsed.year)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_master_and_splits(root):
    master_path = root / MASTER
    split_path = root / SPLITS
    if not master_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("Canonical master or frozen Phase 1C split file is missing")
    fields = ["film_id", "title", "release_year", "critic_score", "audience_score"]
    master = pd.read_parquet(master_path, columns=fields)
    if len(master) != 13180:
        raise ValueError(f"Expected 13,180 canonical rows, found {len(master)}")
    if master.film_id.isna().any():
        raise ValueError("Null film_id")
    master.film_id = master.film_id.astype(str).str.strip()
    if master.film_id.duplicated().any() or (master.film_id == "").any():
        raise ValueError("Master has duplicate/blank RT film IDs")
    if master[["critic_score", "audience_score"]].isna().any().any():
        raise ValueError("Incomplete target scores")
    s_cols = pd.read_parquet(split_path).columns.tolist()
    preferred = [v for v in ["selected_split", "split", "temporal_split", "split_assignment", "phase1c_selected_split"] if v in s_cols]
    if len(preferred) == 1:
        s_col = preferred[0]
    elif len(preferred) == 0:
        others = [x for x in s_cols if "split" in x.lower() and not any(y in x.lower() for y in ("reason", "count", "flag", "candidate"))]
        if len(others) != 1:
            raise ValueError(f"Cannot identify single split column in {s_cols}")
        s_col = others[0]
    else:
        raise ValueError(f"Ambiguous split fields: {preferred}")
    splits = pd.read_parquet(split_path, columns=["film_id", s_col]).rename(columns={s_col:"split"})
    splits.film_id = splits.film_id.astype(str).str.strip()
    if splits.film_id.duplicated().any() or set(splits.film_id) != set(master.film_id):
        raise ValueError("Frozen split film IDs do not exactly equal canonical set")
    counts = splits["split"].value_counts().to_dict()
    if counts != {"train": 9002, "validation": 2297, "test": 1881}:
        raise ValueError(f"Unexpected frozen split counts: {counts}")
    master = master.merge(splits, on="film_id", validate="one_to_one")
    master["signed_gap_audience_minus_critic"] = master.audience_score - master.critic_score
    master["absolute_gap"] = master.signed_gap_audience_minus_critic.abs()
    return master, {"master_sha256": sha256(master_path), "splits_sha256": sha256(split_path)}


def prepare_stefano_movies(path, master):
    movies = pd.read_csv(path, dtype=str, low_memory=False)
    needed = {"rotten_tomatoes_link", "movie_title"}
    if not needed.issubset(movies.columns):
        raise ValueError(f"Stefano movie file lacks {needed - set(movies.columns)}")
    movies["slug"] = movies.rotten_tomatoes_link.map(rt_slug)
    movies["old_title_norm"] = movies.movie_title.map(standard_title)
    movies["old_year"] = movies.original_release_date.map(year_of) if "original_release_date" in movies else None
    canonical = master.set_index("film_id")
    canonical_slugs = {rt_slug(v):v for v in master.film_id}
    title_year_to_fid = defaultdict(list)
    for r in master.itertuples(index=False):
        y = year_of(r.release_year)
        if y and standard_title(r.title):
            title_year_to_fid[(standard_title(r.title),y)].append(r.film_id)
    nslug = movies[movies.slug.ne("")].groupby("slug").old_title_norm.nunique()
    bad_slugs = set(nslug[nslug > 1].index)
    # A movie URL is a strong identifier, but a conflicting title is held for review.
    records = []
    permitted = {}
    for row in movies.itertuples(index=False):
        # pandas converts a mixed integer/missing year Series to float and
        # represents missing years with NaN, which is NOT the same as None.
        # Normalize it back to an optional integer before arithmetic/lookups.
        old_year = year_of(row.old_year)
        slug = row.slug
        direct = canonical_slugs.get(slug)
        canonical_year = year_of(canonical.loc[direct, "release_year"]) if direct else None
        year_diff = (old_year - canonical_year) if old_year is not None and canonical_year is not None else None
        same_title = bool(direct) and standard_title(canonical.loc[direct,"title"]) == row.old_title_norm
        suggestion = ""
        if slug in bad_slugs:
            status = "HOLD_DUPLICATE_SLUG_CONFLICT"
        elif direct and not same_title:
            status = "HOLD_SLUG_TITLE_CONFLICT"
        elif direct:
            status = "AUTO_EXACT_RT_SLUG_AND_TITLE"
            permitted[slug] = direct
        else:
            opts = title_year_to_fid.get((row.old_title_norm, old_year), [])
            if len(opts) == 1:
                status = "MANUAL_REVIEW_EXACT_TITLE_YEAR"
                suggestion = opts[0]
            else:
                status = "UNMATCHED"
        records.append({"stefano_rt_link":str(row.rotten_tomatoes_link), "stefano_title":str(row.movie_title),
                        "stefano_year":old_year, "canonical_film_id":direct if status == "AUTO_EXACT_RT_SLUG_AND_TITLE" else "",
                        "suggested_film_id_NOT_AUTO_JOINED":suggestion,
                        "year_diff_old_minus_canonical":year_diff,
                        "match_status":status})
    audit = pd.DataFrame.from_records(records).drop_duplicates()
    return permitted, audit


def execute(args):
    root = Path(args.root).expanduser().resolve()
    output = root / args.output
    output.mkdir(parents=True, exist_ok=True)
    master, hash_info = read_master_and_splits(root)
    canonical = set(master.film_id)
    stefano_dir = Path(args.stefano_dir).expanduser().resolve() if args.stefano_dir else None
    if not args.audit_only:
        output_files = [output / "critic_review_film_corpus.parquet", output / "film_review_coverage.csv", output / "review_audit.json"]
        if any(p.exists() for p in output_files):
            raise FileExistsError("Output already exists. Pick a new --output directory; do not overwrite a completed experiment.")
    old_map, match_audit = {}, None
    paths = {"andrea_reviews":root / ANDREA}
    if stefano_dir:
        old_movies = stefano_dir / "rotten_tomatoes_movies.csv"
        old_reviews = stefano_dir / "rotten_tomatoes_critic_reviews.csv"
        if not old_movies.is_file() or not old_reviews.is_file():
            raise FileNotFoundError("Expected BOTH Stefano files: rotten_tomatoes_movies.csv and rotten_tomatoes_critic_reviews.csv")
        old_map, match_audit = prepare_stefano_movies(old_movies,master)
        match_audit.to_csv(output / "stefano_film_matching_audit.csv",index=False)
        paths.update(stefano_movies=old_movies, stefano_reviews=old_reviews)
    print(f"Master: {len(master):,} films; frozen train/validation/test splits confirmed")
    if match_audit is not None:
        print("Stefano film match statuses:",match_audit.match_status.value_counts().to_dict())
    if args.audit_only:
        print(f"Audit-only complete: {output}")
        return
    if not paths["andrea_reviews"].is_file():
        raise FileNotFoundError(f"Missing original Andrea review archive: {paths['andrea_reviews']}")
    texts = defaultdict(list)
    seen_hash = defaultdict(set)
    counts = Counter()
    accepted_source = Counter()
    films_per_source = defaultdict(set)
    def consume(source, path, id_col, txt_col, critic_col, convert):
        cols = pd.read_csv(path,nrows=0).columns.tolist()
        missing = {id_col, txt_col, critic_col} - set(cols)
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}; observed: {cols}")
        for batch in pd.read_csv(path, usecols=[id_col,txt_col,critic_col], dtype=str,
                                 keep_default_na=False, chunksize=args.chunksize, low_memory=False):
            for raw_id, raw_text, raw_critic in batch[[id_col,txt_col,critic_col]].itertuples(index=False, name=None):
                counts[f"{source}_rows_read"] += 1
                if not standard_text(raw_critic):
                    counts[f"{source}_no_critic_name"] += 1
                    continue
                fid = convert(raw_id)
                if not fid or fid not in canonical:
                    counts[f"{source}_outside_or_unmatched"] += 1
                    continue
                text = standard_text(raw_text)
                if len(text.split()) < args.min_words:
                    counts[f"{source}_short_or_empty"] += 1
                    continue
                text_hash = hashlib.sha256(text.casefold().encode("utf-8")).digest()
                if text_hash in seen_hash[fid]:
                    counts[f"{source}_duplicate_within_film"] += 1
                    continue
                seen_hash[fid].add(text_hash)
                texts[fid].append(text)
                accepted_source[(fid,source)] += 1
                films_per_source[source].add(fid)
                counts[f"{source}_accepted_unique"] += 1
        print(f"{source}: {counts[f'{source}_accepted_unique']:,} unique critic excerpts accepted")
    consume("andrea",paths["andrea_reviews"],"id","reviewText","criticName", lambda v: v.strip())
    if stefano_dir:
        consume("stefano_incremental",paths["stefano_reviews"],"rotten_tomatoes_link","review_content","critic_name",
                lambda v:old_map.get(rt_slug(v)))
    records = []
    for row in master.itertuples(index=False):
        fid = row.film_id
        records.append({"film_id":fid,"title":row.title,"release_year":row.release_year,"split":row.split,
                        "critic_score":float(row.critic_score),"audience_score":float(row.audience_score),
                        "signed_gap_audience_minus_critic":float(row.signed_gap_audience_minus_critic),
                        "absolute_gap":float(row.absolute_gap),
                        "critic_review_count":len(texts[fid]),
                        "andrea_unique_review_count":accepted_source[(fid,"andrea")],
                        "stefano_incremental_unique_review_count":accepted_source[(fid,"stefano_incremental")],
                        "critic_text":"\n".join(texts[fid])})
    df = pd.DataFrame.from_records(records)
    assert len(df) == 13180 and df.film_id.is_unique
    corpus_path = output / "critic_review_film_corpus.parquet"
    df.to_parquet(corpus_path,index=False)
    coverage = df.drop(columns=["critic_text"])
    coverage.to_csv(output / "film_review_coverage.csv", index=False)
    summary = {"purpose":"retrospective critic-written excerpt TF-IDF, not pre-release forecasting",
               "corpus_films":len(df),"min_words":args.min_words,
               "films_with_text":int((df.critic_review_count>0).sum()),
               "films_with_andrea_text":len(films_per_source["andrea"]),
               "films_with_incremental_stefano_text":len(films_per_source["stefano_incremental"]),
               "total_deduplicated_review_excerpts":int(df.critic_review_count.sum()),
               "counts":dict(counts),"hashes":hash_info,
               "source_sha256":{k:sha256(v) for k,v in paths.items()},
               "matching":match_audit.match_status.value_counts().to_dict() if match_audit is not None else {},
               "output":str(corpus_path),"utc_created":datetime.now(timezone.utc).isoformat()}
    (output/"review_audit.json").write_text(json.dumps(summary,indent=2,default=int)+"\n",encoding="utf-8")
    print("\nSummary:")
    for k in ["films_with_text","films_with_andrea_text","films_with_incremental_stefano_text","total_deduplicated_review_excerpts"]:
        print(f"  {k}: {summary[k]:,}")
    print("Counts:",dict(counts))
    print(f"Saved: {corpus_path}")
    print("WARNING: Full critic texts are in this Parquet; review licensing BEFORE sharing or Git adding it.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",required=True,help="curated DMC repository containing master, split and Andrea reviews")
    ap.add_argument("--stefano-dir",default=None,help="optional local folder with BOTH Stefano 2020 CSVs")
    ap.add_argument("--output",default=OUTPUT)
    ap.add_argument("--chunksize",type=int,default=50000)
    ap.add_argument("--min-words",type=int,default=5)
    ap.add_argument("--audit-only",action="store_true",help="audit Stefano movie mappings without parsing any review text")
    args=ap.parse_args()
    if args.chunksize<1 or args.min_words<1: ap.error("chunksize and min-words must be positive")
    execute(args)

if __name__=="__main__":main()

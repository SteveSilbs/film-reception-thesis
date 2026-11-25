#!/usr/bin/env python3
"""Read-only verification of Phase 6S v0.2 sentiment Parquets and report.

Checks hashes, schemas, score domains, class rules, row counts, duplicated review
keys, and review-to-film aggregation parity. No original review text is read.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def verify(root: Path) -> dict:
    import pandas as pd
    import pyarrow.parquet as pq
    report_path = root / "reports/phase6s/v02_dual_scoring/report.json"
    if not report_path.is_file():
        raise FileNotFoundError("Phase 6S v0.2 report.json missing")
    r = json.loads(report_path.read_text(encoding="utf-8"))
    if r["status"] != "PASS_V02_DUAL_SCORING":
        raise ValueError("v0.2 scoring report has not passed")
    review_path = root / r["outputs"]["review_parquet"]
    film_path = root / r["outputs"]["film_parquet"]
    for key, path in (("review_parquet", review_path), ("film_parquet", film_path)):
        if not path.is_file() or file_hash(path) != r["output_sha256"][key]:
            raise ValueError(f"Missing/modified Parquet: {key}")
    frozen_design = root / "config/phase6s_design_freeze_v01.json"
    v02_spec = root / "config/phase6s_v02_scoring_spec.json"
    pre = root / "reports/phase6s/v01_preflight/report.json"
    if file_hash(frozen_design) != r["design_v01_sha256"]:
        raise ValueError("v0.1 frozen design changed after scoring")
    if file_hash(v02_spec) != r["v02_spec_sha256"]:
        raise ValueError("v0.2 scoring spec changed after scoring")
    if file_hash(pre) != r["prior_preflight_sha256"]:
        raise ValueError("v0.1 preflight report changed after scoring")
    specs = json.loads(v02_spec.read_text(encoding="utf-8"))
    tb_bound = .05
    vader_bound = .05
    allowed = {"positive", "neutral", "negative"}
    pf = pq.ParquetFile(review_path)
    nontext = {"reviewText", "reviewId", "reviewUrl", "criticName", "publicatioName", "originalScore"}
    cols = set(pf.schema_arrow.names)
    if cols & nontext:
        raise ValueError("Review-level output contains prohibited raw/identity columns")
    required = {"film_id", "review_key_sha256", "reference_label", "is_top_critic",
                "textblob_polarity", "textblob_subjectivity", "textblob_class",
                "vader_compound", "vader_pos", "vader_neu", "vader_neg", "vader_class", "methods_same_class"}
    if not required <= cols:
        raise ValueError("Required scoring columns missing from review-level output")
    if pf.metadata.num_rows != r["counts"]["score_eligible_review_rows"]:
        raise ValueError("Review Parquet count differs from report")
    review_keys = set()
    n = 0
    per_film = Counter()
    top_counts = Counter()
    tb_sums = defaultdict(float)
    vd_sums = defaultdict(float)
    class_agreement = 0
    for batch in pf.iter_batches(batch_size=25000):
        tab = batch.to_pydict()
        for i in range(batch.num_rows):
            n += 1
            fid = tab["film_id"][i]
            key = tab["review_key_sha256"][i]
            if (not isinstance(key, str) or len(key) != 64 or
                    any(c not in "0123456789abcdef" for c in key) or key in review_keys):
                raise ValueError("Duplicate/invalid review ID hash")
            review_keys.add(key)
            label = tab["reference_label"][i]
            t = tab["textblob_polarity"][i]
            sub = tab["textblob_subjectivity"][i]
            v = tab["vader_compound"][i]
            parts = [tab[z][i] for z in ("vader_pos", "vader_neu", "vader_neg")]
            if (label not in ("positive", "negative") or
                not all(isinstance(x, (float, int)) and math.isfinite(x) for x in [t,sub,v,*parts]) or
                not (-1<=t<=1 and 0<=sub<=1 and -1<=v<=1 and all(0<=x<=1 for x in parts)) or
                not (abs(sum(parts)-1) <= .005 or (all(x==0 for x in parts) and v==0))):
                raise ValueError("Bad score or reference label")
            t_class = ("negative" if t < -tb_bound else "positive" if t > tb_bound else "neutral")
            v_class = ("negative" if v <= -vader_bound else "positive" if v >= vader_bound else "neutral")
            if (tab["textblob_class"][i] != t_class or tab["vader_class"][i] != v_class or
                    tab["methods_same_class"][i] != (t_class==v_class)):
                raise ValueError("Sentiment category/threshold discrepancy")
            class_agreement += int(t_class == v_class)
            per_film[fid] += 1
            top_counts[fid] += int(tab["is_top_critic"][i])
            tb_sums[fid] += t
            vd_sums[fid] += v
    if n != r["counts"]["score_eligible_review_rows"] or n != specs["expected_canonical_score_eligible_rows"]:
        raise ValueError("Review count mismatch")
    df = pd.read_parquet(film_path)
    if len(df) != specs["expected_unique_films"] or not df["film_id"].is_unique:
        raise ValueError("Film output is not a complete unique canonical spine")
    if df["film_id"].tolist() != sorted(df["film_id"].tolist()):
        raise ValueError("Film Parquet order is not deterministic")
    total_reviews = total_top = 0
    for film in df.itertuples(index=False):
        fid = film.film_id
        count = per_film[fid]
        if film.review_count != count or film.top_critic_review_count != top_counts[fid]:
            raise ValueError(f"Film review support mismatch: {fid}")
        total_reviews += film.review_count
        total_top += film.top_critic_review_count
        if count:
            if not math.isclose(film.mean_textblob_polarity, tb_sums[fid]/count, abs_tol=1e-10):
                raise ValueError(f"TextBlob film mean mismatch: {fid}")
            if not math.isclose(film.mean_vader_compound, vd_sums[fid]/count, abs_tol=1e-10):
                raise ValueError(f"VADER film mean mismatch: {fid}")
        elif not pd.isna(film.mean_textblob_polarity):
            raise ValueError(f"Film with zero text reviews has a sentiment score: {fid}")
    if total_reviews != n or total_top != specs["expected_canonical_top_critic_eligible_rows"]:
        raise ValueError("Final review/top-critic total mismatch")
    agreement = class_agreement / n
    if not math.isclose(agreement, r["agreement_proportion"], abs_tol=1e-12):
        raise ValueError("Agreement rate differs from Phase 6S v0.2 report")
    return {"status":"PASS_V02_VERIFY", "review_rows":n, "film_rows":len(df),
            "top_critic_reviews":total_top, "method_agreement":agreement,
            "prohibited_review_columns_absent":True,
            "all_review_keys_unique":True, "all_film_means_reconciled":True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    try:
        result = verify(args.root.resolve())
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0
    except Exception as exc:
        print(f"VERIFICATION FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""DMC Phase 6S v0.2: TextBlob + VADER on the frozen canonical critic-review corpus.

This is POST-OUTCOME MEASUREMENT. No model training, no original file modifications,
no release-time prediction. Does not import Phase 6A/6A-R cleaning code.

Reads the SHA-256-pinned raw review CSV and the 13,180-film canonical master,
verifies v0.1 go-gate/config and library versions, deduplicates review IDs,
then writes score-only review- and film-level Parquet plus aggregate QA reports.
No original review text, critic/publication names, URLs or raw review IDs exported.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

CSV_COLUMNS = (
    "id", "reviewId", "creationDate", "criticName", "isTopCritic",
    "originalScore", "reviewState", "publicatioName", "reviewText",
    "scoreSentiment", "reviewUrl",
)
FINGERPRINT_COLUMNS = tuple(x for x in CSV_COLUMNS if x != "reviewId")
SPACE_RE = re.compile(r"\s+")
PHASE = "PHASE6S_V02_DUAL_SCORING"


def json_read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def normalize(text: str) -> str:
    # Precisely the v0.1 cleaning contract: one HTML decode + whitespace fold.
    return SPACE_RE.sub(" ", html.unescape(text).replace("\xa0", " ")).strip()


def verdict(raw: str) -> str | None:
    s = raw.strip().casefold()
    if s in ("fresh", "certified fresh"):
        return "positive"
    if s == "rotten":
        return "negative"
    return None


def sentiment_label(raw: str) -> str | None:
    s = raw.strip().casefold()
    return s if s in {"positive", "negative"} else None


def top_critic(raw: str) -> bool:
    return raw.strip().casefold() in {"true", "1", "t", "yes", "y"}


def classify_textblob(score: float, bound: float) -> str:
    if score < -bound:
        return "negative"
    if score > bound:
        return "positive"
    return "neutral"


def classify_vader(score: float, bound: float) -> str:
    if score <= -bound:
        return "negative"
    if score >= bound:
        return "positive"
    return "neutral"


def version_checks(spec: dict) -> dict[str, str]:
    from sys import version_info
    actual = {"python_major_minor": f"{version_info.major}.{version_info.minor}"}
    for pkg in ("textblob", "vaderSentiment", "pandas", "pyarrow"):
        actual[pkg] = metadata.version(pkg)
    expected = spec["package_versions"]
    if actual != expected:
        raise ValueError(f"Package version mismatch: expected={expected} actual={actual}. "
                         "Use existing .venv_phase6s or create a reviewed v0.2 revision.")
    return actual


def read_master(path: Path, expected: int) -> list[str]:
    import pandas as pd
    df = pd.read_parquet(path, columns=["film_id"])
    values = df["film_id"].tolist()
    if len(values) != expected or any(pd.isna(v) for v in values):
        raise ValueError("Master row count or null film IDs differ from frozen preflight")
    ids = [str(v).strip() for v in values]
    if any(not v for v in ids) or len(set(ids)) != len(ids):
        raise ValueError("Master contains blank/duplicate film identifiers")
    return sorted(ids)


def review_schema(pa):
    return pa.schema([
        pa.field("film_id", pa.string()),
        pa.field("review_key_sha256", pa.string()),
        pa.field("is_top_critic", pa.bool_()),
        pa.field("reference_label", pa.string()),
        pa.field("words_in_excerpt", pa.int32()),
        pa.field("review_date_placeholder_1800", pa.bool_()),
        pa.field("textblob_polarity", pa.float64()),
        pa.field("textblob_subjectivity", pa.float64()),
        pa.field("textblob_class", pa.string()),
        pa.field("vader_compound", pa.float64()),
        pa.field("vader_pos", pa.float64()),
        pa.field("vader_neu", pa.float64()),
        pa.field("vader_neg", pa.float64()),
        pa.field("vader_class", pa.string()),
        pa.field("methods_same_class", pa.bool_()),
    ])


class FilmAggregate:
    __slots__ = ("n", "top_n", "non_top_n", "tb", "vd", "tb_subjectivity",
                 "top_tb_sum", "top_vd_sum",
                 "non_tb_sum", "non_vd_sum", "agree", "tb_bins", "vd_bins", "reference_bins")

    def __init__(self):
        self.n = 0
        self.top_n = 0
        self.non_top_n = 0
        self.tb: list[float] = []
        self.vd: list[float] = []
        self.tb_subjectivity: list[float] = []
        self.top_tb_sum = self.top_vd_sum = 0.0
        self.non_tb_sum = self.non_vd_sum = 0.0
        self.agree = 0
        self.tb_bins: Counter[str] = Counter()
        self.vd_bins: Counter[str] = Counter()
        self.reference_bins: Counter[str] = Counter()

    def add(self, r: dict[str, Any]) -> None:
        self.n += 1
        tb = r["textblob_polarity"]
        vd = r["vader_compound"]
        self.tb.append(tb)
        self.vd.append(vd)
        self.tb_subjectivity.append(r["textblob_subjectivity"])
        self.agree += int(r["methods_same_class"])
        self.tb_bins[r["textblob_class"]] += 1
        self.vd_bins[r["vader_class"]] += 1
        self.reference_bins[r["reference_label"]] += 1
        if r["is_top_critic"]:
            self.top_n += 1
            self.top_tb_sum += tb
            self.top_vd_sum += vd
        else:
            self.non_top_n += 1
            self.non_tb_sum += tb
            self.non_vd_sum += vd


def describe(values: list[float]) -> tuple[float | None, float | None, float | None, float | None]:
    if not values:
        return None, None, None, None
    # Explicit sample standard deviation (ddof=1); zero if only one observation
    import numpy as np
    a = np.asarray(values, dtype=np.float64)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if len(a) > 1 else None
    median = float(np.median(a))
    q25, q75 = np.quantile(a, [0.25, 0.75], method="linear")
    return mean, std, median, float(q75 - q25)


def film_records(ids: list[str], stats: dict[str, FilmAggregate]):
    for film_id in ids:
        a = stats.get(film_id)
        if a is None or a.n == 0:
            yield {"film_id": film_id, "review_count": 0, "top_critic_review_count": 0,
                   "other_critic_review_count": 0, "principal_ge5": False,
                   "top_critic_sensitivity_ge3": False,
                   "mean_textblob_polarity": None, "sd_textblob_polarity": None,
                   "median_textblob_polarity": None, "iqr_textblob_polarity": None,
                   "mean_textblob_subjectivity": None,
                   "mean_vader_compound": None, "sd_vader_compound": None,
                   "median_vader_compound": None, "iqr_vader_compound": None,
                   "tb_positive_share": None, "tb_negative_share": None,
                   "tb_neutral_share": None, "vader_positive_share": None,
                   "vader_negative_share": None, "vader_neutral_share": None,
                   "method_disagreement_rate": None, "reference_fresh_share": None,
                   "top_critic_mean_textblob_polarity": None,
                   "other_critic_mean_textblob_polarity": None,
                   "top_critic_mean_vader_compound": None,
                   "other_critic_mean_vader_compound": None}
            continue
        tbm, tbsd, tbmed, tbiqr = describe(a.tb)
        vdm, vdsd, vdmed, vdiqr = describe(a.vd)
        subjectivity = sum(a.tb_subjectivity) / a.n
        yield {"film_id": film_id, "review_count": a.n,
               "top_critic_review_count": a.top_n,
               "other_critic_review_count": a.non_top_n,
               "principal_ge5": a.n >= 5, "top_critic_sensitivity_ge3": a.top_n >= 3,
               "mean_textblob_polarity": tbm, "sd_textblob_polarity": tbsd,
               "median_textblob_polarity": tbmed, "iqr_textblob_polarity": tbiqr,
               "mean_textblob_subjectivity": subjectivity,
               "mean_vader_compound": vdm, "sd_vader_compound": vdsd,
               "median_vader_compound": vdmed, "iqr_vader_compound": vdiqr,
               "tb_positive_share": a.tb_bins["positive"] / a.n,
               "tb_negative_share": a.tb_bins["negative"] / a.n,
               "tb_neutral_share": a.tb_bins["neutral"] / a.n,
               "vader_positive_share": a.vd_bins["positive"] / a.n,
               "vader_negative_share": a.vd_bins["negative"] / a.n,
               "vader_neutral_share": a.vd_bins["neutral"] / a.n,
               "method_disagreement_rate": 1 - a.agree / a.n,
               "reference_fresh_share": a.reference_bins["positive"] / a.n,
               "top_critic_mean_textblob_polarity": a.top_tb_sum / a.top_n if a.top_n else None,
               "other_critic_mean_textblob_polarity": a.non_tb_sum / a.non_top_n if a.non_top_n else None,
               "top_critic_mean_vader_compound": a.top_vd_sum / a.top_n if a.top_n else None,
               "other_critic_mean_vader_compound": a.non_vd_sum / a.non_top_n if a.non_top_n else None}


def score_one(text: str, textblob_cls, vader_analyzer, tb_bound: float, vd_bound: float) -> dict[str, Any]:
    blob = textblob_cls(text).sentiment
    vader = vader_analyzer.polarity_scores(text)
    raw = {"textblob_polarity": float(blob.polarity),
           "textblob_subjectivity": float(blob.subjectivity),
           "vader_compound": float(vader["compound"]),
           "vader_pos": float(vader["pos"]),
           "vader_neu": float(vader["neu"]),
           "vader_neg": float(vader["neg"])}
    if not (all(math.isfinite(x) for x in raw.values()) and
            -1 <= raw["textblob_polarity"] <= 1 and
            0 <= raw["textblob_subjectivity"] <= 1 and
            -1 <= raw["vader_compound"] <= 1 and
            all(0 <= raw[k] <= 1 for k in ("vader_pos", "vader_neu", "vader_neg")) and
            (abs(sum(raw[k] for k in ("vader_pos", "vader_neu", "vader_neg")) - 1) <= 0.005
             or (all(raw[k] == 0 for k in ("vader_pos", "vader_neu", "vader_neg"))
                 and raw["vader_compound"] == 0))):
        raise ValueError("Nonfinite or out-of-bounds sentiment scores encountered")
    # Store rounded values and classify them to avoid inconsistencies in persisted outputs.
    raw = {k: round(v, 6) for k, v in raw.items()}
    raw["textblob_class"] = classify_textblob(raw["textblob_polarity"], tb_bound)
    raw["vader_class"] = classify_vader(raw["vader_compound"], vd_bound)
    raw["methods_same_class"] = raw["textblob_class"] == raw["vader_class"]
    return raw


def validate_preflight(root: Path, spec: dict, design: dict, pre: dict, config_path: Path, pre_path: Path):
    if pre["status"] != spec["required_preflight_status"] or pre.get("failed_checks"):
        raise ValueError("Phase 6S v0.1 preflight has not passed")
    if not all(pre["checks"].values()) or not pre["checks"]:
        raise ValueError("Phase 6S v0.1 preflight checks incomplete")
    if sha256_file(config_path) != spec["frozen_design_config_sha256"] or \
            pre["design_config_sha256"] != spec["frozen_design_config_sha256"]:
        raise ValueError("Frozen v0.1 design configuration changed")
    raw = root / design["source"]["review_csv_relative_path"]
    master = root / design["source"]["master_relative_path"]
    if not raw.is_file() or not master.is_file():
        raise FileNotFoundError("Frozen review CSV or canonical master missing")
    digest = sha256_file(raw)
    if digest != spec["frozen_raw_review_sha256"] or digest != design["source"]["expected_sha256"] or \
            digest != pre["review_source_sha256"]:
        raise ValueError("Raw Rotten Tomatoes source SHA-256 differs from the frozen archive")
    if pre["canonical_master"]["row_count"] != spec["expected_unique_films"] or \
            pre["review_diagnostics"]["canonical_counts"]["score_eligible_review_rows"] != \
            spec["expected_canonical_score_eligible_rows"]:
        raise ValueError("Frozen counts disagree with Phase 6S v0.1 report")
    if not pre["prior_phase6a_source_verification"]["all_present_and_unchanged"]:
        raise ValueError("Frozen Phase 6A/6A-R source verification did not pass")
    for item in pre["prior_phase6a_source_verification"]["files"]:
        p = root / item["relative_path"]
        if not p.is_file():
            raise FileNotFoundError(f"Prior source file absent: {item['relative_path']}")
        h = hashlib.sha256(p.read_text(encoding="utf-8-sig", errors="replace").encode("utf-8")).hexdigest()
        if h != item["current_normalized_sha256"]:
            raise ValueError(f"Prior source file modified: {item['relative_path']}")
    return raw, master, digest


def execute(root: Path, spec: dict, design: dict, pre: dict, config_path: Path, pre_path: Path,
            version_info: dict, textblob_cls, vader_analyzer, batch_size: int | None = None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pandas as pd
    raw, master, raw_hash = validate_preflight(root, spec, design, pre, config_path, pre_path)
    ids = read_master(master, spec["expected_unique_films"])
    canonical = set(ids)
    tb_bound = float(design["required_models"]["textblob"]["primary_polarity_bins"]["neutral_inclusive"][1])
    vd_bound = float(design["required_models"]["vader"]["primary_compound_bins"]["positive_if_greater_than_or_equal"])
    batch_size = batch_size or spec["processing"]["review_batch_size"]
    if batch_size < 1:
        raise ValueError("Invalid batch size")
    out_review = root / spec["outputs"]["review_parquet"]
    out_film = root / spec["outputs"]["film_parquet"]
    out_report = root / spec["outputs"]["report_json"]
    out_summary = root / spec["outputs"]["summary_txt"]
    destinations = [out_review, out_film, out_report, out_summary]
    existing = [str(p) for p in destinations if p.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing v0.2 output(s): {existing}")
    out_review.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    overall = Counter()
    canonical_counts = Counter()
    tb_cats = Counter()
    vd_cats = Counter()
    cross = Counter()
    ref_tb = Counter()
    ref_vd = Counter()
    groups: dict[str, FilmAggregate] = defaultdict(FilmAggregate)
    seen: dict[str, bytes] = {}
    rows: list[dict] = []
    schema = review_schema(pa)
    completed = False
    with tempfile.TemporaryDirectory(prefix="_phase6s_v02_stage_", dir=str(out_review.parent)) as temp:
        stagedir = Path(temp)
        stage_review = stagedir / "reviews.parquet"
        stage_film = stagedir / "films.parquet"
        stage_report = stagedir / "report.json"
        stage_summary = stagedir / "summary.txt"
        writer = None
        try:
            with raw.open("r", encoding="utf-8-sig", newline="", errors="replace") as f:
                reader = csv.DictReader(f)
                if sorted(reader.fieldnames or []) != sorted(CSV_COLUMNS):
                    raise ValueError("Review CSV schema differs from frozen source")
                for row in reader:
                    overall["raw_rows"] += 1
                    rid = (row["reviewId"] or "").strip()
                    if not rid:
                        raise ValueError("Missing review ID despite passing v0.1")
                    fingerprint = "\x1f".join((row.get(col) or "") for col in FINGERPRINT_COLUMNS)
                    digest = hashlib.blake2b(fingerprint.encode("utf-8", "replace"), digest_size=16).digest()
                    old = seen.get(rid)
                    if old is not None:
                        overall["duplicates"] += 1
                        if digest != old:
                            raise ValueError("Conflicting duplicate review ID")
                        continue
                    seen[rid] = digest
                    overall["distinct_review_rows"] += 1
                    film_id = (row["id"] or "").strip()
                    ref = verdict(row["reviewState"] or "")
                    second = sentiment_label(row["scoreSentiment"] or "")
                    if ref is None or second is None or ref != second:
                        raise ValueError("Unrecognized/mismatched review polarity reference label")
                    if film_id not in canonical:
                        continue
                    canonical_counts["review_rows"] += 1
                    raw_text = row["reviewText"] or ""
                    if not raw_text.strip():
                        canonical_counts["empty_text_rows"] += 1
                        continue
                    clean = normalize(raw_text)
                    if not clean:
                        raise ValueError("Preflight-eligible text became empty during normalization")
                    top = top_critic(row["isTopCritic"] or "")
                    placeholder = (row["creationDate"] or "").strip().startswith("1800-01-01")
                    scored = score_one(clean, textblob_cls, vader_analyzer, tb_bound, vd_bound)
                    result = {
                        "film_id": film_id,
                        "review_key_sha256": hashlib.sha256(rid.encode("utf-8")).hexdigest(),
                        "is_top_critic": top,
                        "reference_label": ref,
                        "words_in_excerpt": len(clean.split()),
                        "review_date_placeholder_1800": placeholder,
                        **scored,
                    }
                    rows.append(result)
                    groups[film_id].add(result)
                    canonical_counts["scored_review_rows"] += 1
                    canonical_counts["top_critic_rows"] += int(top)
                    canonical_counts["date_1800_01_01_rows"] += int(placeholder)
                    tb_cats[scored["textblob_class"]] += 1
                    vd_cats[scored["vader_class"]] += 1
                    if scored["vader_pos"] == scored["vader_neu"] == scored["vader_neg"] == 0:
                        canonical_counts["vader_zero_component_mass_rows"] += 1
                    cross[f"{scored['textblob_class']}|{scored['vader_class']}"] += 1
                    ref_tb[f"{ref}|{scored['textblob_class']}"] += 1
                    ref_vd[f"{ref}|{scored['vader_class']}"] += 1
                    if len(rows) >= batch_size:
                        if writer is None:
                            writer = pq.ParquetWriter(stage_review, schema=schema, compression="snappy")
                        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                        rows.clear()
                    if overall["raw_rows"] % 200000 == 0:
                        print(f"  Read {overall['raw_rows']:,} raw rows; scored {canonical_counts['scored_review_rows']:,} canonical reviews", flush=True)
            if rows:
                if writer is None:
                    writer = pq.ParquetWriter(stage_review, schema=schema, compression="snappy")
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
                rows.clear()
        finally:
            if writer is not None:
                writer.close()
        films = list(film_records(ids, groups))
        film_df = pd.DataFrame.from_records(films)
        if not film_df["film_id"].is_unique or len(film_df) != len(ids):
            raise ValueError("Film table is not a unique 13,180-row master spine")
        film_df.to_parquet(stage_film, engine="pyarrow", compression="snappy", index=False)
        verified_counts = {
            "canonical_review_rows": canonical_counts["review_rows"],
            "canonical_missing_text_rows": canonical_counts["empty_text_rows"],
            "score_eligible_review_rows": canonical_counts["scored_review_rows"],
            "top_critic_eligible_rows": canonical_counts["top_critic_rows"],
            "date_1800_01_01_rows": canonical_counts["date_1800_01_01_rows"],
            "unique_canonical_films": len(ids),
            "films_with_text": sum(f["review_count"] >= 1 for f in films),
            "films_ge5": sum(f["principal_ge5"] for f in films),
            "films_top_ge3": sum(f["top_critic_sensitivity_ge3"] for f in films),
            "vader_zero_component_mass_rows": canonical_counts["vader_zero_component_mass_rows"],
            "raw_rows": overall["raw_rows"],
            "distinct_review_rows": overall["distinct_review_rows"],
            "duplicate_review_ids": overall["duplicates"],
        }
        expected_counts = {
            "canonical_review_rows": spec["expected_canonical_review_rows_including_missing_text"],
            "canonical_missing_text_rows": spec["expected_canonical_missing_text_rows"],
            "score_eligible_review_rows": spec["expected_canonical_score_eligible_rows"],
            "top_critic_eligible_rows": spec["expected_canonical_top_critic_eligible_rows"],
            "date_1800_01_01_rows": spec["expected_canonical_review_date_placeholder_rows"],
            "unique_canonical_films": spec["expected_unique_films"],
            "films_with_text": spec["expected_films_with_text"],
            "films_ge5": spec["expected_films_ge5"],
            "films_top_ge3": spec["expected_films_top_ge3"],
            "raw_rows": design["source"]["expected_rows"],
            "distinct_review_rows": design["source"]["expected_distinct_reviews"],
            "duplicate_review_ids": design["source"]["expected_duplicate_ids"],
        }
        mismatches = {k: {"expected": expected_counts[k], "actual": verified_counts[k]}
                      for k in expected_counts if expected_counts[k] != verified_counts[k]}
        if mismatches:
            raise ValueError(f"Dataset QA mismatches: {mismatches}. No outputs published.")
        pf_reviews = pq.ParquetFile(stage_review)
        try:
            parquet_rows = pf_reviews.metadata.num_rows
        finally:
            pf_reviews.close()
        pf_films = pq.ParquetFile(stage_film)
        try:
            film_rows = pf_films.metadata.num_rows
        finally:
            pf_films.close()
        if parquet_rows != verified_counts["score_eligible_review_rows"] or film_rows != verified_counts["unique_canonical_films"]:
            raise ValueError("Parquet row count does not match internal count")
        file_hashes = {"review_parquet": sha256_file(stage_review), "film_parquet": sha256_file(stage_film)}
        report = {
            "phase": "6S", "version": "v0.2", "status": "PASS_V02_DUAL_SCORING",
            "data_handling": "NUMERIC_SCORES_ONLY_NO_REVIEW_TEXT_NAMES_URLS_OR_RAW_REVIEW_IDS",
            "post_outcome_no_predictive_model_changes": True,
            "design_v01_sha256": sha256_file(config_path),
            "v02_spec_sha256": sha256_file(root / "config/phase6s_v02_scoring_spec.json"),
            "prior_preflight_sha256": sha256_file(pre_path),
            "review_archive_sha256": raw_hash,
            "versions": version_info,
            "counts": verified_counts,
            "qa_count_mismatches": mismatches,
            "textblob_classes": dict(sorted(tb_cats.items())),
            "vader_classes": dict(sorted(vd_cats.items())),
            "method_class_cross_tab": dict(sorted(cross.items())),
            "reference_vs_textblob_cross_tab": dict(sorted(ref_tb.items())),
            "reference_vs_vader_cross_tab": dict(sorted(ref_vd.items())),
            "agreement_proportion": sum(v for k,v in cross.items() if k.split('|')[0]==k.split('|')[1]) / parquet_rows,
            "outputs": {"review_parquet": spec["outputs"]["review_parquet"],
                        "film_parquet": spec["outputs"]["film_parquet"]},
            "output_sha256": file_hashes,
            "warnings": ["Critic excerpts may contain mixed/ironic sentiment or film-topic negativity.",
                         "Fresh/Rotten and scoreSentiment are the same binary reference encoding, not independent annotation.",
                         "Reference-alignment tables are descriptive QA, not evidence of model validity.",
                         "All scoring uses post-outcome criticism. Do not change frozen predictive models.",
                         "Review identifiers are SHA256-pseudonymized, not guaranteed anonymous."]
        }
        summary = ("DMC PHASE 6S v0.2 — DUAL SENTIMENT SCORING\n"
                   "STATUS: PASS_V02_DUAL_SCORING\n"
                   f"Score-eligible canonical reviews: {parquet_rows:,}\n"
                   f"Canonical film rows: {film_rows:,}\n"
                   f"Films with >=5 review excerpts: {verified_counts['films_ge5']:,}\n"
                   f"Films with >=3 Top Critic excerpts: {verified_counts['films_top_ge3']:,}\n"
                   f"TextBlob / VADER exact class agreement: {report['agreement_proportion']:.4%}\n"
                   "Fresh/Rotten labels were not inputs to either sentiment algorithm.\n"
                   "No original Phase 6A/6A-R or predictive model files modified.\n")
        stage_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        stage_summary.write_text(summary, encoding="utf-8")
        # All evidence computed and verified before publishing any file. Refuse overwrites.
        for final in destinations:
            if final.exists():
                raise FileExistsError(f"Output appeared during run: {final}")
        published = []
        try:
            for src, dst in ((stage_review,out_review),(stage_film,out_film),(stage_report,out_report),(stage_summary,out_summary)):
                os.replace(src,dst)
                published.append(dst)
        except OSError:
            for path in reversed(published):
                path.unlink(missing_ok=True)
            raise
        completed = True
    if completed:
        print(summary)
        print(f"Report: {out_report}")
        return 0
    raise RuntimeError("Unreachable: v0.2 did not complete")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    root = args.root.resolve()
    spec_path = root / "config/phase6s_v02_scoring_spec.json"
    config_path = root / "config/phase6s_design_freeze_v01.json"
    pre_path = root / "reports/phase6s/v01_preflight/report.json"
    try:
        spec, config, pre = [json_read(p) for p in (spec_path, config_path, pre_path)]
        versions = version_checks(spec)
        from textblob import TextBlob
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        analyzer = SentimentIntensityAnalyzer()
        print("DMC Phase 6S v0.2 — dual scoring under frozen Phase 6S v0.1 design", flush=True)
        return execute(root, spec, config, pre, config_path, pre_path, versions, TextBlob, analyzer)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

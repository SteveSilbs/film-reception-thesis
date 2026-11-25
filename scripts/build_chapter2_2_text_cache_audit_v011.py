#!/usr/bin/env python3
"""Read-only provenance and coverage audit for cached film-description text.

Does NOT generate training text, fit vectorizers, query APIs, or modify inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

import pandas as pd

DEFAULT_MASTER = "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet"
DEFAULT_SPLITS = "data/processed/phase1c_temporal_split_assignments_v01.parquet"
DEFAULT_OUT = "reports/chapter2/tfidf_text_cache_audit_v011"
EXTENSIONS = (".json", ".json.gz", ".jsonl", ".jsonl.gz", ".ndjson", ".ndjson.gz")
PLACEHOLDERS = {"", "n/a", "na", "none", "null", "undefined", "tbd", "not available", "no overview found", "no plot found", "plot not available"}
LEAKAGE_HINTS = re.compile(r"\b(?:rotten tomatoes|tomatometer|metacritic|critic score|audience score|critics consensus|imdb rating|reviews? (?:praised|panned|raved|were positive))\b", re.I)
WORD_RE = re.compile(r"\b[\w]+(?:[-'][\w]+)*\b", re.UNICODE)
IMDB_RE = re.compile(r"tt\d{6,12}$")
DATE_KEYS = ("retrieved_at_utc", "fetched_at_utc", "retrieved_at", "fetched_at", "cache_timestamp", "downloaded_at")


def string_id(value) -> str | None:
    if value is None or not isinstance(value, (str, int, float)):
        return None
    if pd.isna(value):
        return None
    result = str(value).strip()
    if not result or result.lower() in ("none", "nan", "null", "<na>"):
        return None
    return result


def numeric_id(value) -> str | None:
    v = string_id(value)
    if v is None:
        return None
    if re.fullmatch(r"\d+(?:\.0+)?", v):
        return str(int(float(v)))
    return None


def word_count(value) -> int:
    return len(WORD_RE.findall(value)) if isinstance(value, str) else 0


def usable_description(value, min_words: int = 10) -> tuple[bool, int, str]:
    if not isinstance(value, str):
        return False, 0, "not_a_string"
    clean = " ".join(value.split())
    if clean.lower().strip(". ") in PLACEHOLDERS:
        return False, 0, "placeholder_or_empty"
    count = word_count(clean)
    if count < min_words:
        return False, count, "too_short"
    return True, count, "usable"


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json_documents(path: Path, max_bytes: int):
    """Iterate safely through normal JSON or stream JSONL, bounding each record.

    Unlike v0.1, a large JSONL file is not discarded in its entirety.
    """
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    lower = path.name.lower()
    if any(lower.endswith(ext) for ext in (".jsonl", ".jsonl.gz", ".ndjson", ".ndjson.gz")):
        with opener(path, "rb") as fh:
            for index, line in enumerate(fh, 1):
                if len(line) > max_bytes:
                    raise ValueError(f"json_line_exceeds_limit_at_{index}")
                if line.strip():
                    obj = json.loads(line.decode("utf-8-sig"))
                    if isinstance(obj, dict):
                        yield obj
        return
    with opener(path, "rb") as fh:
        blob = fh.read(max_bytes + 1)
    if len(blob) > max_bytes:
        raise ValueError("json_decompressed_exceeds_limit")
    obj = json.loads(blob.decode("utf-8-sig"))
    if isinstance(obj, dict):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                yield item


def lowered_keys(payload: dict) -> dict:
    return {str(k).lower(): v for k, v in payload.items()}


def safe_key(key) -> str:
    """Include schema field names, never arbitrary key contents, in reports."""
    value = str(key)
    if len(value) > 48 or not re.fullmatch(r"[\w .-]+", value):
        return "<nonstandard-key>"
    return value


def traverse_json(obj, max_depth: int = 8, max_nodes: int = 30000):
    """Yield (object, key_path) over bounded nested dict/list tree.

    Path is key names only (never contents); list indexes are normalized [*].
    """
    pending = [(obj, "$", 0)]
    seen = 0
    while pending:
        node, path, depth = pending.pop()
        seen += 1
        if seen > max_nodes:
            raise ValueError("json_nodes_exceeds_limit")
        if isinstance(node, dict):
            yield node, path
            if depth < max_depth:
                for key, value in reversed(list(node.items())):
                    if isinstance(value, (dict, list)):
                        pending.append((value, f"{path}.{safe_key(key)}", depth + 1))
        elif isinstance(node, list) and depth < max_depth:
            for item in reversed(node):
                if isinstance(item, (dict, list)):
                    pending.append((item, path + "[*]", depth + 1))


def source_candidate(payload: dict, path: Path, imdb_to_film: dict, tmdb_to_film: dict, min_words: int):
    """Recognize leaf OMDb/TMDb descriptions using exact payload IDs.

    Filename-only OMDb matches are deliberately PROVISIONAL, never verified.
    """
    stem = path.name.lower().split(".")[0]
    x = lowered_keys(payload)
    has_plot = "plot" in x
    has_overview = "overview" in x
    if has_plot:
        # A Plot key without the rest of an OMDb movie object is diagnostic only.
        if str(x.get("response", "true")).lower() == "false":
            return None, "omdb_api_failure"
        inner = string_id(x.get("imdbid") or x.get("imdb_id"))
        filename_id = stem if IMDB_RE.fullmatch(stem) else None
        if inner is not None and not IMDB_RE.fullmatch(inner.lower()):
            return None, "omdb_invalid_payload_imdb_id"
        if inner and filename_id and inner.lower() != filename_id:
            return None, "omdb_filename_payload_id_conflict"
        # Omit non-movie Plot nodes that lack any external identity and an IMDb-name file.
        identifier = inner.lower() if inner else filename_id
        if identifier is None:
            return None, "plot_without_imdb_identity"
        if identifier not in imdb_to_film:
            return None, "omdb_not_in_canonical"
        confidence = "payload_id" if inner else "filename_only"
        raw = x["plot"]
        ok, words, reason = usable_description(raw, min_words)
        return {"film_id": imdb_to_film[identifier], "source": "omdb_plot", "identity": confidence,
                "usable": ok, "words": words, "reason": reason,
                "text_hash": hashlib.sha256(" ".join(raw.split()).encode("utf-8")).hexdigest() if isinstance(raw, str) else None,
                "leakage_hint": bool(LEAKAGE_HINTS.search(raw)) if isinstance(raw, str) else False,
                "retrieval_meta": any(string_id(x.get(k)) for k in DATE_KEYS),
                "path": str(path).replace("\\", "/")}, None
    if has_overview:
        # An 'overview' alone may belong to API metadata or another non-film object.
        if not ("title" in x or "original_title" in x):
            return None, "overview_without_movie_title"
        identifier = numeric_id(x.get("id"))
        if identifier is None:
            return None, "overview_without_tmdb_id"
        if identifier not in tmdb_to_film:
            return None, "tmdb_not_in_canonical"
        raw = x["overview"]
        ok, words, reason = usable_description(raw, min_words)
        return {"film_id": tmdb_to_film[identifier], "source": "tmdb_overview", "identity": "payload_id",
                "usable": ok, "words": words, "reason": reason,
                "text_hash": hashlib.sha256(" ".join(raw.split()).encode("utf-8")).hexdigest() if isinstance(raw, str) else None,
                "leakage_hint": bool(LEAKAGE_HINTS.search(raw)) if isinstance(raw, str) else False,
                "retrieval_meta": any(string_id(x.get(k)) for k in DATE_KEYS),
                "path": str(path).replace("\\", "/")}, None
    if any(key in x for key in ("synopsis", "description", "plot_summary", "storyline")):
        return None, "other_description_field_not_automatically_linked"
    return None, None


def load_master(path: Path):
    cols = ("film_id", "imdb_id", "tmdb_movie_id", "tmdb_movie_id_release", "critic_score", "audience_score")
    table = pd.read_parquet(path, columns=list(cols))
    if table.film_id.isna().any() or table.film_id.duplicated().any():
        raise ValueError("Canonical film_id must be unique and nonmissing")
    if table.critic_score.isna().any() or table.audience_score.isna().any():
        raise ValueError("Four-target coverage not complete: critic or audience scores missing")
    ids = [string_id(x) for x in table.film_id]
    if any(x is None for x in ids):
        raise ValueError("Blank canonical film_id")
    imdb = defaultdict(set)
    tmdb = defaultdict(set)
    for row in table.itertuples(index=False):
        fid = string_id(row.film_id)
        imdb_id = string_id(row.imdb_id)
        if imdb_id:
            imdb[imdb_id].add(fid)
        for value in (row.tmdb_movie_id, row.tmdb_movie_id_release):
            t = numeric_id(value)
            if t:
                tmdb[t].add(fid)
    amb_imdb = {key for key, value in imdb.items() if len(value) != 1}
    amb_tmdb = {key for key, value in tmdb.items() if len(value) != 1}
    return table, {k: next(iter(v)) for k, v in imdb.items() if len(v) == 1}, {k: next(iter(v)) for k, v in tmdb.items() if len(v) == 1}, amb_imdb, amb_tmdb


def split_values(split_path: Path, master_film_ids: set, split_column: str | None = None):
    if not split_path.is_file():
        return {}, {"available": False, "reason": "split_file_not_found"}
    import pyarrow.parquet as pq
    names = pq.ParquetFile(split_path).schema_arrow.names
    if "film_id" not in names:
        return {}, {"available": False, "reason": "split_file_no_film_id", "columns": names}
    if split_column:
        if split_column not in names:
            return {}, {"available": False, "reason": "requested_split_column_absent", "columns": names}
        chosen = split_column
    else:
        candidates = [c for c in names if "split" in c.lower() and c.lower() != "film_id" and not any(t in c.lower() for t in ("count", "candidate", "reason", "flag"))]
        preferred = [c for c in candidates if c.lower() in ("selected_split", "split", "temporal_split", "split_assignment", "phase1c_selected_split")]
        chosen = preferred[0] if len(preferred) == 1 else candidates[0] if len(candidates) == 1 else None
        if chosen is None:
            return {}, {"available": False, "reason": "split_column_ambiguous_or_missing", "candidate_columns": candidates, "columns": names}
    part = pd.read_parquet(split_path, columns=["film_id", chosen])
    part.film_id = part.film_id.map(string_id)
    if part.film_id.duplicated().any() or set(part.film_id) != master_film_ids:
        return {}, {"available": False, "reason": "split_membership_not_exactly_canonical", "column": chosen, "rows": len(part)}
    mapping = dict(zip(part.film_id, part[chosen].astype(str)))
    return mapping, {"available": True, "column": chosen, "split_counts": dict(Counter(mapping.values()))}


def run(root: Path, master_rel: str = DEFAULT_MASTER, splits_rel: str = DEFAULT_SPLITS, out_rel: str = DEFAULT_OUT,
        min_words: int = 10, max_json_bytes: int = 8_388_608, split_column: str | None = None, expected_films: int = 13180):
    master_path = root / master_rel
    split_path = root / splits_rel
    if not master_path.exists():
        raise FileNotFoundError(master_path)
    master, imdb_to_film, tmdb_to_film, amb_imdb, amb_tmdb = load_master(master_path)
    if expected_films and len(master) != expected_films:
        raise ValueError(f"Expected {expected_films} canonical films, found {len(master)}")
    film_ids = {string_id(x) for x in master.film_id}
    split_map, split_info = split_values(split_path, film_ids, split_column)
    paths = []
    for d in ("data/raw", "data/processed", "data/interim"):
        sub = root / d
        if sub.exists():
            paths.extend(p for p in sub.rglob("*") if p.is_file() and p.name.lower().endswith(EXTENSIONS))
    paths.sort()
    candidates = defaultdict(list)
    counters = Counter()
    source_dirs = Counter()
    failure_samples = defaultdict(list)
    text_node_paths = Counter()
    top_level_keysets = Counter()
    max_parse_examples = 10
    for n, path in enumerate(paths, 1):
        counters["json_like_files_seen"] += 1
        try:
            docs = read_json_documents(path, max_json_bytes)
            for payload in docs:
                counters["objects_examined"] += 1
                top_level_keysets["|".join(sorted(safe_key(k) for k in payload.keys())[:15])] += 1
                for node, keypath in traverse_json(payload):
                    counters["nested_dictionary_nodes_examined"] += 1
                    keys = lowered_keys(node)
                    if any(k in keys for k in ("plot", "overview", "synopsis", "description", "plot_summary", "storyline")):
                        counters["text_bearing_dictionary_nodes"] += 1
                        text_node_paths[keypath] += 1
                    candidate, rejection = source_candidate(node, path, imdb_to_film, tmdb_to_film, min_words)
                    if candidate:
                        candidate["json_node_path"] = keypath
                        candidates[candidate["film_id"]].append(candidate)
                        counters[f"{candidate['source']}_matched_objects"] += 1
                        if candidate["identity"] == "filename_only":
                            counters["provisional_filename_only_matched_objects"] += 1
                        else:
                            counters["verified_id_matched_objects"] += 1
                        source_dirs[str(path.parent.relative_to(root)).replace("\\", "/")] += 1
                    elif rejection:
                        counters[f"rejection_{rejection}"] += 1
                        if len(failure_samples[rejection]) < 5:
                            failure_samples[rejection].append(str(path.relative_to(root)).replace("\\", "/"))
        except Exception as e:
            kind = (str(e).split("_at_")[0] if isinstance(e, ValueError) and str(e).startswith(("json_decompressed_exceeds_limit", "json_line_exceeds_limit", "json_nodes_exceeds_limit")) else "file_parse_error")
            counters[kind] += 1
            if len(failure_samples[kind]) < 5:
                failure_samples[kind].append(str(path.relative_to(root)).replace("\\", "/"))
        if n % 5000 == 0:
            print(f"Scanned {n:,}/{len(paths):,} cached JSON-like files...", flush=True)
    rows = []
    for row in master.itertuples(index=False):
        fid = string_id(row.film_id)
        matched = candidates.get(fid, [])
        om = [x for x in matched if x["source"] == "omdb_plot"]
        tm = [x for x in matched if x["source"] == "tmdb_overview"]
        om_ok = [x for x in om if x["usable"] and x["identity"] == "payload_id"]
        tm_ok = [x for x in tm if x["usable"] and x["identity"] == "payload_id"]
        usable = om_ok + tm_ok
        # Distinct hashes for the same provider can result from alternate edits/snapshots.
        per_source_hashes = {src: len({x["text_hash"] for x in usable if x["source"] == src}) for src in ("omdb_plot", "tmdb_overview")}
        rows.append({
            "film_id": fid, "imdb_id": string_id(row.imdb_id), "tmdb_movie_id": numeric_id(row.tmdb_movie_id),
            "split": split_map.get(fid, "UNASSIGNED"),
            "omdb_candidate_records": len(om), "tmdb_candidate_records": len(tm),
            "omdb_usable_verified": int(bool(om_ok)), "tmdb_usable_verified": int(bool(tm_ok)),
            "either_usable_verified": int(bool(usable)),
            "omdb_max_words": max((x["words"] for x in om), default=0),
            "tmdb_max_words": max((x["words"] for x in tm), default=0),
            "omdb_distinct_usable_texts": per_source_hashes["omdb_plot"],
            "tmdb_distinct_usable_texts": per_source_hashes["tmdb_overview"],
            "any_leakage_keyword_hint": int(any(x["leakage_hint"] for x in usable)),
            "any_retrieval_metadata": int(any(x["retrieval_meta"] for x in matched)),
            "provisional_filename_only_candidate": int(any(x["identity"] == "filename_only" for x in matched)),
        })
    output = pd.DataFrame(rows)
    out = root / out_rel
    out.mkdir(parents=True, exist_ok=True)
    film_csv = out / "film_text_coverage.csv"
    output.to_csv(film_csv, index=False)
    split_summary = output.groupby("split", dropna=False).agg(
        films=("film_id", "count"), omdb_usable=("omdb_usable_verified", "sum"),
        tmdb_usable=("tmdb_usable_verified", "sum"), any_usable=("either_usable_verified", "sum")
    ).reset_index()
    split_csv = out / "split_text_coverage.csv"
    split_summary.to_csv(split_csv, index=False)
    c = {"master_films": len(master), "master_unique_film_ids": len(film_ids),
         "omdb_usable_films": int(output.omdb_usable_verified.sum()),
         "tmdb_usable_films": int(output.tmdb_usable_verified.sum()),
         "either_usable_films": int(output.either_usable_verified.sum()),
         "films_without_verified_usable_text": int((1 - output.either_usable_verified).sum()),
         "both_sources_usable_films": int(((output.omdb_usable_verified == 1) & (output.tmdb_usable_verified == 1)).sum()),
         "films_with_same_source_text_conflicts": int(((output.omdb_distinct_usable_texts > 1) | (output.tmdb_distinct_usable_texts > 1)).sum()),
         "films_with_keyword_leakage_hints": int(output.any_leakage_keyword_hint.sum()),
         "films_with_retrieval_metadata": int(output.any_retrieval_metadata.sum()),
         "files_scanned": len(paths)}
    report = {
        "diagnostics": {
            "text_node_paths_top_30": dict(text_node_paths.most_common(30)),
            "top_level_keysets_top_15": dict(top_level_keysets.most_common(15)),
            "source_matched_verified_ids": counters["verified_id_matched_objects"],
            "source_matched_filename_only_provisional": counters["provisional_filename_only_matched_objects"],
            "no_verified_usable_reason": ("No canonical films possess usable descriptions with verified source-payload IDs; inspect nested text paths, provisional filename matches and rejection counts" if not c["either_usable_films"] else None),
        },
        "phase": "chapter2_2_tfidf_text_cache_audit", "version": "v0.1.1", "status": "AUDIT_COMPLETE_PROVENANCE_NOT_ESTABLISHED",
        "purpose": "Candidate cached plot/synopsis coverage ONLY, not pre-release certification or vectorization",
        "counts": c, "raw_scan": dict(counters), "split_info": split_info,
        "ambiguous_external_imdb_id_count": len(amb_imdb),
        "ambiguous_external_tmdb_id_count": len(amb_tmdb),
        "candidate_source_directories_top_30": dict(source_dirs.most_common(30)),
        "rejection_example_paths": dict(failure_samples),
        "parameters": {"min_words": min_words, "max_json_bytes": max_json_bytes, "expected_films": expected_films},
        "input": {"canonical_master_path": master_rel, "canonical_master_sha256": sha256_path(master_path),
                  "frozen_split_path": splits_rel, "split_sha256": sha256_path(split_path) if split_path.is_file() else None},
        "outputs": {"film_coverage": str(film_csv.relative_to(root)).replace("\\", "/"),
                    "split_coverage": str(split_csv.relative_to(root)).replace("\\", "/")},
        "limitations": [
            "Raw JSON count and keys do not establish valid, canonical, usable text coverage.",
            "Nested payloads through depth eight are scanned; deeper or nonstandard schemas require separate mapping.",
            "Only verified payload IDs count toward usable coverage; filename-only IMDb joins are provisional and excluded.",
            "Large JSON objects and overlong JSONL lines are skipped and reported; ordinary JSONL is streamed.",
            "Cache retrieval metadata or file modification times do NOT establish historical pre-release availability.",
            "Keyword leakage checks are advisory and cannot prove that descriptions are reception-free.",
            "Text has not been exported; no TF-IDF vectors, score models, or target-based selection produced.",
        ],
    }
    if not c["either_usable_films"]:
        report["status"] = "HOLD_NO_VERIFIED_USABLE_TEXT_DIAGNOSE_STRUCTURE"
    report_file = out / "report.json"
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "counts": c, "split_info": split_info,
                      "report": str(report_file)}, indent=2))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--master", default=DEFAULT_MASTER)
    p.add_argument("--splits", default=DEFAULT_SPLITS)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--split-column", default=None)
    p.add_argument("--min-words", type=int, default=10)
    p.add_argument("--max-json-bytes", type=int, default=8_388_608)
    p.add_argument("--expected-films", type=int, default=13180)
    args = p.parse_args(argv)
    try:
        run(Path(args.root).resolve(), args.master, args.splits, args.out,
            args.min_words, args.max_json_bytes, args.split_column, args.expected_films)
    except Exception as exc:
        print(f"AUDIT_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

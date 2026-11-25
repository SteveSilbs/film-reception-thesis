# Chapter 2.2 TF–IDF cached-description audit v0.1.1

**Purpose:** Correct the under-recognition discovered in the original v0.1 cache audit, and diagnose where the existing OMDb/TMDb plot descriptions are located. This is a **read-only source audit**, NOT corpus export, historical pre-release certification, model training, or TF–IDF vectorization.

## Why v0.1.1 exists

The original audit reported 0/13,180 usable films after inspecting 18,732 JSON files, even though a separate byte-pattern scan found description-key strings in 12,489 files. The v0.1 code recognizes movie records only as *top-level* JSON dictionaries, with exact `Plot`/`overview` casing and strict payload-ID fields. If the cache consists of nested wrappers or different field casing, all candidates can be missed. The old audit's zero is therefore **not evidence that all 13,180 films lack text**.

v0.1.1 scans nested JSON dictionaries through depth eight (bounded to 30,000 nodes per document), recognizes case-insensitive `plot` and `overview`, streams ordinary JSONL line by line, reports diagnostic key paths and rejection reasons, and preserves strict film identity verification. No review text or plot descriptions are exported.

## Install

Unzip into the repository root. This adds *new*, distinctly versioned files and **does not overwrite** `build_chapter2_2_text_cache_audit_v01.py` or its results.

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_Text_Cache_Audit_v011.zip" -DestinationPath . -Force
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_text_cache_audit_v011.py
.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_text_cache_audit_v011.py --root .
```

**QA tests:** 23 synthetic tests; one full Parquet test depends on PyArrow. PyArrow 26.0.0 is already present in the user's `.venv_phase6s`. In the build environment 22 tests passed and that one test was skipped because PyArrow was not installed.

## Outputs

New directory: `reports\chapter2\tfidf_text_cache_audit_v011\`

- `report.json` — film/source counts, raw-scan counters, *new* nested JSON path diagnostics, rejection examples, source directories, source input SHA-256 hashes.
- `film_text_coverage.csv` — **exactly 13,180 canonical films** with strict source-specific usable-text flags and provisional matches.
- `split_text_coverage.csv` — `train`, `validation`, `test` coverage using the existing Phase 1C roster.

The status is `AUDIT_COMPLETE_PROVENANCE_NOT_ESTABLISHED` if at least one canonical film has a verified usable description, or `HOLD_NO_VERIFIED_USABLE_TEXT_DIAGNOSE_STRUCTURE` if not. **Neither status certifies historical availability or permits immediate pre-release TF–IDF modeling.**

## Identity rules

- Recognized OMDb descriptions require a `plot` field and an `imdbID`/`imdb_id` payload identifier matching the canonical IMDb ID (also cross-checked against filename when it is an IMDb filename). **Filename-only links are provisional and never counted as verified usable text.**
- Recognized TMDb descriptions require `overview`, a film `title` or `original_title`, and a numeric `id` that uniquely matches the canonical TMDb mapping.
- Records with conflicting identifiers, missing text, placeholder `N/A`, short excerpts (`<10` words), and unrecognized schemas are reported but not silently promoted to valid text.
- The audit never merges films by title and never modifies the master, frozen splits, or earlier analyses.

## What to upload

Upload `reports\chapter2\tfidf_text_cache_audit_v011\report.json` and `split_text_coverage.csv`. The report's `diagnostics.text_node_paths_top_30`, `raw_scan.rejection_*`, and `candidate_source_directories_top_30` should distinguish a nested-schema problem from unresolved identity and text-length problems.

## Continuing to TF–IDF

If substantial verified coverage is found, the **next separate phase** should freeze a one-row-per-film text source (with 13,180 canonical IDs; missing text explicitly flagged), inspect a limited privacy-compliant sample locally, audit plot-vs-review leakage and historical availability, then freeze vectorizer and train/validation/test procedures. Training-only vocabulary/IDF fitting is mandatory. OMDb/TMDb cache provenance alone does *not* establish pre-release availability.

# DMC Chapter 2.2 — Canonical Plot Corpus v0.2

**Scope:** 13,180 films, frozen Phase 1C splits. This builds a **retrospective** text corpus; historical pre-release availability remains **unverified**. Does **not** fit TF-IDF, train a model, or modify frozen results.

## Prerequisites

The original `scripts/build_chapter2_2_text_cache_audit_v011.py` must still be installed. Its report and `film_text_coverage.csv` must have been generated from the unchanged master/splits.

Install this ZIP at the project root, retaining all existing files:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_2_Plot_Corpus_v02.zip" -DestinationPath . -Force
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_chapter2_2_plot_corpus_v02.py
.\.venv_phase6s\Scripts\python.exe scripts\build_chapter2_2_plot_corpus_v02.py --root .
.\.venv_phase6s\Scripts\python.exe scripts\verify_chapter2_2_plot_corpus_v02.py --root .
```

**Do not use `--overwrite-only-v02` unless intentionally regenerating this separately versioned corpus.** The builder refuses to overwrite v0.2 output by default. It never touches existing v0.1/0.1.1 audit reports.

## New outputs

- `data/processed/chapter2_2_plot_corpus_v02.parquet`: exact canonical film IDs, description, selected source, source hashes, split, and provenance flags. **Third-party text: keep local.**
- `data/processed/chapter2_2_four_targets_v02.parquet`: the same film IDs and frozen split, with `critic_score`, `audience_score`, `signed_gap_audience_minus_critic`, `absolute_gap`. Targets are deliberately kept separate from text for leakage protection.
- `reports/chapter2/tfidf_plot_corpus_v02/report.json`: numeric QA summary, input/output hashes.
- `reports/chapter2/tfidf_plot_corpus_v02/source_decisions.csv`: metadata-only provenance and ambiguity decisions.
- `reports/chapter2/tfidf_plot_corpus_v02/missing_films.csv`: film IDs held due to missing or ambiguous description.
- `reports/chapter2/tfidf_plot_corpus_v02/split_corpus_coverage.csv`: freeze-compatible split coverage.

## Selection policy

1. Verified TMDb direct movie-details `overview` (`$.movie_details_payload`).
2. Other verified TMDb movie-overview sources.
3. Verified OMDb `Plot`.
4. If the highest-priority available source has multiple different texts **at that same priority**, hold the film rather than choosing based on length, ratings, or target scores.
5. Use exact payload IDs and the already-verified master mapping; no title-only or filename-only joins.
6. Minimum 10 words, exactly as in v0.1.1. If a source fails, fall back according to priority.

The 23 previously observed TMDb text-version conflicts often reflect differences between direct-detail and find-API caches. These are recorded; the policy is never chosen after evaluating model performance.

## Limitations

The upstream v0.1.1 audit found **13,169/13,180** films with verified usable candidate descriptions, but the stricter policy above may hold additional films for same-priority conflicts. The builder reports actual selected coverage; do not assume 13,169 without executing it.

`retrieved_at_utc` describes when the *cache* was retrieved, not the first historical availability of that wording. **Do not call any TF-IDF model using these descriptions a pre-release forecasting model.** This corpus enables an explicitly retrospective experiment until stronger source provenance is obtained.

Source text may have licenses and API-use terms. Keep textual Parquet files local and avoid posting raw excerpts or proprietary content unnecessarily.

Run this module with `.venv_phase6s` (pandas + pyarrow). The 13th test is skipped if PyArrow is absent; your Windows environment already has it.

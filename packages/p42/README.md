# DMC Thesis: Predicting Critic–Audience Reception Gaps

This repository supports a Fall 2026 DMC master's thesis investigating which **pre-release film characteristics** are associated with differences between Rotten Tomatoes critic and audience scores for American theatrical feature films.

## Targets

For film *i*:

`score_gap = audience_score - critic_score`

### A. Gap direction

At configurable threshold `T`:

- **Audience higher**: gap > +T
- **Similar reception**: -T <= gap <= +T
- **Critic higher**: gap < -T

`T` is evaluated at 5, 10, and 15 percentage points; ±10 is provisional primary. These labels describe **relative score direction**, not whether either group liked the film.

### B. Polarization / isolation

Using Rotten Tomatoes' 60% positive threshold:

- **Both positive**: audience >= 60 and critics >= 60
- **Both negative**: audience < 60 and critics < 60
- **Audience positive / critics negative**: audience >= 60 and critics < 60
- **Critics positive / audience negative**: critics >= 60 and audience < 60

The final two states are cross-threshold polarization. A binary `is_polarized` field identifies them.

## Data window and target measurement time

Phase 0 treats **April 12, 2023** as the provisional Rotten Tomatoes source snapshot date because the schema-matching Massive Rotten Tomatoes Movies & Reviews dataset documents a scrape date of 2023-04-12. Exact file provenance/version remains to be confirmed before thesis freeze.

The empirical theatrical-release window is therefore currently:

`1970-01-01 <= release_date_theaters <= 2023-04-12`

The Rotten Tomatoes critic and audience scores are interpreted as **point-in-time values observed in that April 2023 snapshot**, not as reconstructed release-week scores. Rotten Tomatoes scores can evolve over time as reviews/ratings accumulate or historical reviews are added.

Because the source snapshot predates the August 27, 2026 thesis reference date by **1,233 days (approximately 3.38 years)**, the current corpus should not be described as covering releases through 2026 or "to the present." Unless a newer approved source is added, the study period should be stated explicitly as **1970 through April 12, 2023**.


## Canonical schema contract

Source-specific Rotten Tomatoes/Kaggle field names exist only at the raw ingestion boundary in `src/dmc_thesis/schema.py`. Immediately after validation, the source is normalized to project-wide snake-case analytical columns.

Key canonical fields are defined once in `config/project.yaml` under `schema`, including:

- `film_id`
- `critic_score`
- `audience_score`
- `release_date_theaters`
- `release_date_streaming`
- `runtime_minutes`

Target thresholds and class definitions are configured separately under `target`; they do **not** repeat the score-column names. `src/dmc_thesis/labels.py` reads the canonical score columns from `schema` and is the sole implementation of target construction. Notebooks summarize those targets but do not redefine them.

## Primary questions

1. Which film-level characteristics are associated with critic–audience disagreement?
2. How stable are those relationships across release eras?
3. How accurately can pre-release metadata classify a film into the three reception groups?
4. How well calibrated are the predicted probabilities?
5. Which features contribute most to out-of-sample predictions?


## Temporal missingness and Rotten Tomatoes policy-era proxies

Phase 0 reports metadata missingness by release decade for both the date-eligible population and the final scored candidate cohort. Missingness can vary sharply by era, so missing-value indicators and imputation may inadvertently encode release period. These diagnostics are exported and must be revisited during temporal validation.

The project also records release-date proxies around two documented Rotten Tomatoes policy changes: the **August 28, 2018 Tomatometer critic-criteria refresh** and the **May 23, 2019 Verified Audience Ratings launch**. These fields describe when a film was released relative to those policy dates; they do **not** identify which exact critic pool or audience-score variant produced the stored April 2023 snapshot score.

## Leakage rule

The primary predictive model should use only information plausibly known **before or at theatrical release**. Exclude critic/audience review text, final box office, awards, and later popularity signals from the primary model.

Review-language NLP can be a separate explanatory analysis if the thesis committee approves it.

## Structure

```text
config/              project parameters
data/raw/            immutable source files (not committed)
data/interim/        cleaned/joined data (not committed)
data/processed/      modeling tables (not committed)
docs/                research design and project notes
notebooks/           numbered analysis notebooks
reports/figures/     generated figures
scripts/             ingestion scripts
src/dmc_thesis/      reusable Python package
tests/               unit tests
.github/workflows/   GitHub Actions CI
```

## Setup

```bash
git clone <YOUR-REPOSITORY-URL>
cd dmc-film-reception-thesis

python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest -q
```

Download the FiveThirtyEight seed file:

```bash
python scripts/download_fivethirtyeight.py
```

The FiveThirtyEight file is for pipeline testing and historical reference only; it is not the primary Phase 0 corpus. The current RT empirical release window ends April 12, 2023.

## Notebook order

1. `00_environment.ipynb`
2. `01_phase0_rt_corpus_audit.ipynb` — executed Phase 0 target-corpus audit
3. `01_seed_data_audit.ipynb` — FiveThirtyEight historical seed/reference only
4. `02_target_definition.ipynb`
4. `03_metadata_ingestion.ipynb`
5. `04_eda.ipynb`
6. `05_baseline_models.ipynb`
7. `06_tuned_models.ipynb`
8. `07_temporal_validation.ipynb`
9. `08_explainability_and_error_analysis.ipynb`
10. `09_final_figures_tables.ipynb`

## Proposal milestones

- Data preparation: week of 2026-09-21
- Exploratory analysis: week of 2026-10-12
- Modeling: week of 2026-11-09
- Thesis writing: 2026-11-16 through 2026-11-30
- Completed draft: 2026-11-30
- Defense: week of 2026-12-07

See `docs/project_plan.md`.

## Critic-review support layer

Phase 0 can ingest the paired `rotten_tomatoes_movie_reviews.csv` from the massive 2023 Rotten Tomatoes dataset. The archive is deduplicated by `reviewId` and summarized by film. These counts are used to assess how much archived critic-review support sits behind each Tomatometer and how closely the archived Fresh/Rotten mix reproduces the movie-table score.

The stored Rotten Tomatoes critic score remains the outcome. Review counts, reconstruction diagnostics, and review text are **not** primary pre-release model features. The primary cohort is not filtered or weighted by critic-review count; configurable 5/10/20/40-review minimums are sensitivity analyses only. Audience-rating counts are not present in this 2023 source, so audience-side measurement reliability remains an explicit limitation unless a compatible count source is later added.

## Reproducibility contract

Phase 0 uses a stricter reproducibility contract than ordinary exploratory notebooks:

1. **Pinned raw sources.** `config/project.yaml` stores SHA-256 hashes for both raw Rotten Tomatoes files. Phase 0 calls `assert_sha256(...)` and stops if either source changes.
2. **Exact environment.** `.python-version` pins CPython 3.13.7 and `requirements-lock.txt` pins every direct execution dependency. For a thesis rebuild, install the lock rather than the ranged `requirements.txt`.
3. **Canonical Parquet.** `data/processed/phase0_rt_candidate_cohort.parquet` is the required typed analytical artifact. The compressed CSV is a deterministic interchange mirror, not the canonical typed table.
4. **Deterministic text/compressed exports.** JSON keys are sorted, newlines are normalized, and gzip CSV files use `mtime=0` with no embedded filename so identical inputs produce identical bytes in the locked environment.
5. **Tested Phase 0 library rules.** Duplicate classification, row-level eligibility, exclusion reasons, the population ledger, target logic, review reliability logic, regime indicators, schema normalization, and reproducibility utilities live under `src/dmc_thesis/` with unit tests.
6. **Output integrity manifest.** `reports/phase0/phase0_output_hashes.json` records SHA-256 and byte size for every final Phase 0 output (excluding the hash manifest itself to avoid recursion).

Recommended clean rebuild:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python scripts/verify_environment.py
pytest -q
python scripts/run_phase0.py
```

The ranged `requirements.txt` remains convenient for development; `requirements-lock.txt` is the archival/thesis execution specification.

The tracked Phase 0 notebook is intentionally kept **output-free**. `scripts/run_phase0.py` executes it in the locked environment and writes the rendered execution copy to `reports/phase0/phase0_executed_notebook.ipynb`; this avoids committing stale notebook outputs as if they were current results.

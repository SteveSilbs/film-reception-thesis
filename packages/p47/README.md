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

## Phase 0B preflight

After a successful strict Phase 0 rebuild, run:

```powershell
python scripts/run_phase0b_preflight.py
```

This verifies the canonical 16,492-row Phase 0 Parquet input, creates a target-blind external-match seed, and flags runtime records requiring Phase 0B review. It does **not** yet exclude films for U.S. theatrical or feature-film scope; those decisions require external evidence. See `docs/phase0b_scope.md`.

For the first external-ID matching stage, download and pin the official IMDb Non-Commercial `title.basics` snapshot:

```powershell
python scripts/download_phase0b_imdb_basics.py
python scripts/build_phase0b_imdb_basics_candidates.py
```

The download is stored under `data/raw/imdb/` (Git-ignored by the existing `data/raw/*` rule) and a dated SHA-256 source manifest is written under `reports/phase0b/`.

## Phase 0B v0.2 — IMDb match resolution

After the v0.1 `title.basics` candidates have been generated, run:

```powershell
python scripts/resolve_phase0b_imdb_matches.py
```

The resolver is **target-blind**: critic score, audience score, score gap, polarization, and reception classes are prohibited inputs. Candidates are ranked using only identity evidence (normalized title, year, runtime, candidate multiplicity, and the pre-existing Phase 0 identity-review flag).

The key distinction is:

- `proposed_imdb_id` = deterministic top-ranked candidate; not automatically trusted.
- `accepted_imdb_id` = populated only for a rule-based `high_confidence_auto_match`.

All other candidate-bearing films are isolated in `reports/phase0b/phase0b_imdb_manual_review.csv`, while films with no `title.basics` candidate are written to `reports/phase0b/phase0b_imdb_unmatched_second_pass.csv` for a second-pass search. See `docs/phase0b_match_resolution_v0_2.md` for the exact scoring and confidence rules.

## Phase 0B v0.3 — IMDb AKA-assisted second pass

v0.3 operates only on films that remained unresolved after v0.2. Previously accepted
v0.2 IMDb IDs are frozen and cannot be changed by the second-pass resolver.

Run:

```powershell
python scripts/download_phase0b_imdb_akas.py
python scripts/build_phase0b_imdb_second_pass_candidates.py
python scripts/resolve_phase0b_imdb_second_pass.py
```

The second pass adds IMDb `title.akas` evidence, a cautious ±2-year candidate search,
and article-stripped title keys for recall. A two-year year difference and
article-stripped-only evidence are **manual-review evidence only** and can never
trigger automatic acceptance. `region=US` in IMDb AKA data strengthens title identity
but is explicitly **not** used as proof of a U.S. theatrical release.

The final v0.3 resolution is written to
`data/interim/phase0b_imdb_match_resolution_v03.csv.gz`. Only frozen v0.2 matches and
new rule-passing v0.3 high-confidence matches contain `accepted_imdb_id`.
See `docs/phase0b_match_resolution_v0_3.md`.

## Phase 0B v0.4 — crew-assisted identity resolution

After completing v0.3, unresolved IMDb identities can be enriched with exact director/writer evidence from IMDb `title.crew` and `name.basics`. v0.4 freezes all IMDb IDs accepted through v0.3, uses crew evidence only for external-ID linkage, and includes a director-based residual candidate-recovery pass for films that still lacked any candidate.

Run:

```powershell
python -m pytest -q
python scripts/download_phase0b_imdb_crew_names.py
python scripts/build_phase0b_imdb_crew_residual_candidates.py
python scripts/resolve_phase0b_imdb_crew_residual.py
```

See `docs/phase0b_match_resolution_v0_4.md` for the acceptance rules and leakage safeguards.

## Phase 0B v0.5 — Cast-Assisted Disambiguation & Manual-Review Triage

v0.5 freezes all IMDb IDs accepted through v0.4. The Rotten Tomatoes source used by this
project has no cast field, so IMDb principal cast is included only as human-review context;
it is not automatic match evidence. A strict writer-based residual recovery pass may add
new identities when title/year/runtime evidence also clears conservative thresholds.

Run:

```powershell
python scripts/download_phase0b_imdb_principals.py
python scripts/build_phase0b_imdb_cast_triage_candidates.py
python scripts/resolve_phase0b_imdb_cast_triage.py
```

The primary review artifact is
`reports/phase0b/phase0b_imdb_manual_review_triage_v05.csv`.

## Phase 0B v0.6 — Structured Manual Adjudication & Identity Freeze

v0.6 stops broad automatic matching. It freezes all 14,903 IMDb IDs accepted through v0.5
and creates a target-blind decision ledger for the 1,589 remaining films. Manual review has
three terminal outcomes only: accept a known v0.5 candidate, accept an externally researched
IMDb ID with documented evidence, or explicitly leave the film unresolved.

Prepare the worksheet once:

```powershell
python scripts/prepare_phase0b_manual_adjudication_v06.py
```

Review `reports/phase0b/phase0b_imdb_manual_adjudication_v06.csv` in Excel or another CSV
editor. Edit **only** the `manual_*` columns. During review, check progress/validity with:

```powershell
python scripts/validate_phase0b_manual_adjudication_v06.py
```

When every row has a valid terminal decision, freeze identity with:

```powershell
python scripts/freeze_phase0b_identity_v06.py
```

The canonical identity artifact becomes
`data/processed/phase0b_identity_freeze_v06.parquet`. The original `accepted_imdb_id`
field is preserved for automated provenance; manual decisions populate the separate
`final_imdb_id`. Duplicate IMDb mappings are reported rather than silently deduplicated.
See `docs/phase0b_manual_adjudication_v0_6.md`.

## Phase 0B v0.7 — Provisional U.S.-Theatrical Feature Scope

v0.7 allows the thesis to continue before every v0.6 manual identity case is finished. It preserves all 16,492 Phase 0 films, uses the 14,903 v0.5 auto-accepted IMDb IDs plus any already-completed valid v0.6 manual accepts, and leaves the remaining identity cases explicitly pending/unresolved for later correction.

Build the current working identity and provisional feature evidence:

```powershell
python scripts/build_phase0b_provisional_scope_bridge_v07.py
```

For U.S.-theatrical evidence, create a TMDB API Read Access Token and store it only in the Git-ignored `.env` file:

```text
TMDB_API_READ_TOKEN=YOUR_TOKEN_HERE
```

Test a small resumable API batch if desired:

```powershell
python scripts/fetch_phase0b_tmdb_us_release_evidence_v07.py --limit 25
```

Then resume/complete the remaining working IMDb IDs:

```powershell
python scripts/fetch_phase0b_tmdb_us_release_evidence_v07.py
```

Finally build the provisional scope:

```powershell
python scripts/build_phase0b_provisional_us_scope_v07.py
```

A row is `provisional_in_scope` only when it currently has a defensible IMDb identity, provisionally usable feature-film evidence, and a TMDB U.S. release entry of type 2 (limited theatrical) or 3 (theatrical). Every other row is retained with a review/pending status. v0.7 makes **zero final thesis exclusions** and is designed to be rerun after later v0.6 identity decisions. See `docs/phase0b_provisional_scope_v0_7.md`.

## Phase 0B v0.8 — Provisional Scope Audit & Selection Diagnostics

After v0.7 creates the current 16,492-row provisional scope ledger, v0.8 audits the 13,181 provisionally in-scope films against the 3,311 retained pending/review films. It does not alter the v0.7 scope flag or make final thesis exclusions.

Run:

```bash
python scripts/build_phase0b_scope_audit_v08.py
python scripts/verify_phase0b_v08_outputs.py
```

The audit reports scope coverage by decade, language, primary genre, identity state/source, feature status, and TMDB release evidence; flags repeated working IMDb IDs; and compares critic/audience outcomes across the already-fixed scope groups as a post-hoc selection diagnostic only. Target outcomes never enter the inclusion rule.

## Phase 0B v0.8.2 — Audit Corrections, Genre Repair & Identity Override

v0.8.2 preserves the v0.8 audit while adding a separate effective correction layer. It repairs the primary-genre diagnostic from canonical Phase 0 `genres_raw` and records documented corrections to proven historical identity errors without overwriting frozen v0.7 IDs. Only corrected identities are rechecked against IMDb/TMDB; all other v0.7 scope flags are invariant.

Run:

```powershell
python scripts/fetch_phase0b_v082_override_tmdb_evidence.py
python scripts/build_phase0b_scope_audit_v082.py
python scripts/verify_phase0b_v082_outputs.py
```

The target-blind Phase 1A handoff becomes `data/processed/phase0b_provisional_in_scope_v082.parquet`. See `docs/phase0b_audit_corrections_v0_8_2.md`.

## Phase 1A v0.1 — Provisional Metadata Enrichment Baseline

Phase 1A begins from the target-blind Phase 0B v0.8.2 handoff of 13,180 provisionally in-scope films. v0.1 builds a one-row-per-film metadata backbone plus a normalized IMDb person-credit table using the already-pinned RT/IMDb/TMDB evidence. It does not yet create the final model matrix.

Run:

```powershell
python -m pytest -q
python scripts/build_phase1a_metadata_baseline_v01.py
python scripts/verify_phase1a_v01_outputs.py
```

The backbone explicitly excludes critic/audience targets, score-derived labels, box office, streaming-release date, critic-review counts, and awards. The principal artifact is `data/processed/phase1a_metadata_backbone_v01.parquet`; detailed IMDb director/writer/principal-cast links are stored separately in `data/processed/phase1a_imdb_person_links_v01.parquet`. See `docs/phase1a_metadata_baseline_v0_1.md`.

## Phase 1A v0.1 — Closed Handoff

Phase 1A v0.1 is closed as the verified metadata baseline. Phase 1B verifies its output-hash manifest before consuming `phase1a_metadata_backbone_v01.parquet` and `phase1a_imdb_person_links_v01.parquet`. See `docs/phase1a_closeout_v0_1.md`.

## Phase 1B v0.1 — Feature Engineering & Predictor Eligibility Review

Phase 1B converts the target-free Phase 1A metadata handoff into a reviewed predictor-candidate frame and a conservative core predictor matrix. It creates multi-label genre indicators, grouped rating/language features, transparent rating-content indicators, release-timing features, structured personnel counts, and temporally guarded corpus-relative career-history summaries.

Run:

```powershell
python -m pytest -q
python scripts/build_phase1b_features_v01.py
python scripts/verify_phase1b_v01_outputs.py
```

No new API download is required. Critic/audience outcomes, score-derived labels, box office, streaming timing, critic-review support, and awards remain prohibited. High-cardinality distributor/language preprocessing is deliberately deferred to later training folds. See `docs/phase1b_feature_engineering_v0_1.md`.

## Phase 1C v0.1 — Modeling Design & Temporal-Split Preflight

Phase 1C closes the Phase 1B target-free feature handoff and freezes the experimental protocol before model fitting. The preferred chronological split is training 1970–2014, validation 2015–2018, and held-out test 2019–2023. Alternative split boundaries are diagnostic only; model performance cannot choose among them. Outcomes are stored separately from the predictor matrices, fitted preprocessing is training-only, random train/test splitting is prohibited for the primary workflow, and all Phase 1C outputs are SHA-256 manifested.

Build and verify with:

```powershell
python scripts/build_phase1c_design_preflight_v01.py
python scripts/verify_phase1c_v01_outputs.py
```

### Phase 1B/1C v0.1.1 chronology hotfix

The modeling chronology is anchored to Rotten Tomatoes `releaseDateTheaters`, the same field used to build the Phase 0 cohort and bound by the April 12, 2023 snapshot. TMDB country-specific theatrical dates remain scope/release-pattern evidence only and do not move an older RT film into a later rerelease year for feature engineering or temporal splitting.

## Phase 2A v0.1 — Baseline Model Training & Inner Temporal Validation

Phase 2A is the first model-fitting stage, but it remains entirely inside the frozen 1970–2014 training era. It consumes the 37-feature Phase 1B core matrix plus the Phase 1C split/outcome artifacts, verifies their hashes and the Phase 1C design freeze, and evaluates the predeclared dummy, regularized linear, and histogram-gradient-boosting families across the four expanding temporal folds.

Run:

```powershell
python -m pytest -q
python scripts/build_phase2a_inner_validation_v01.py
python scripts/verify_phase2a_v01_outputs.py
```

Phase 2A selects hyperparameters **within** each frozen model family using only inner training-era folds. It does not choose a final model family, does not use the 2015–2018 validation period for performance, and does not evaluate the 2019–2023 final test period. Phase 2B will perform the frozen-family validation checkpoint on 2015–2018 only. See `docs/phase2a_inner_temporal_validation_v0_1.md`.

## Phase 2A v0.1 — Closed Development Handoff

Phase 2A is closed before the validation checkpoint is opened. Its development-era metrics and the nine selected within-family hyperparameter configurations are recorded in `docs/phase2a_closeout_v0_1.md`. No Phase 2A result permits expansion of the frozen search space.

## Phase 2B v0.1 — Frozen-Family Validation Checkpoint on 2015–2018

Phase 2B refits the nine Phase-2A-frozen configurations on all 9,002 training films from 1970–2014 and evaluates each once on the 2,297-film 2015–2018 validation period. One model family per task is then frozen using only that task's predeclared primary metric. The 1,881 films from 2019–2023 remain untouched.

Run:

```powershell
python -m pytest -q
python scripts/build_phase2b_validation_checkpoint_v01.py
python scripts/verify_phase2b_v01_outputs.py
```

Phase 2B performs no hyperparameter search, new feature selection, class-weight changes, threshold tuning, probability calibration, or secondary-predictor modeling. It generates no 2019–2023 predictions or performance metrics. The machine-readable handoff to Phase 2C is `reports/phase2b/phase2b_v01_final_model_specifications.json`. See `docs/phase2b_validation_checkpoint_v0_1.md`.

## Phase 2C v0.1 — one-time final evaluation

After Phase 2B v0.1 has frozen one model specification per task, run:

```powershell
python scripts/verify_phase2b_v01_outputs.py
python -m pytest -q
python scripts/build_phase2c_final_evaluation_v01.py
python scripts/verify_phase2c_v01_outputs.py
```

Phase 2C verifies the upstream hash chain, refits only the three frozen specifications on the combined 1970–2018 development period (11,299 films), and performs the primary final evaluation on the frozen 2019–2023 test period (1,881 films). No model selection or retuning is allowed in Phase 2C. After the first valid Phase 2C run, the primary test is considered consumed; later model changes must be labeled sensitivity/robustness/exploratory analyses rather than a second primary final test. See `docs/phase2c_final_evaluation_v0_1.md`.

## Phase 2C v0.1 — Closed Primary Test

Phase 2C is closed after the locked 2019–2023 primary final test. The primary final-test results and the rule that later model changes must be sensitivity/robustness/exploratory are documented in `docs/phase2c_closeout_v0_1.md`.

## Phase 3A v0.1 — Final Results Consolidation, Error Analysis & Interpretive Diagnostics

Phase 3A performs post-primary interpretation of the already-locked Phase 2C predictions. It does not fit or modify any model.

Run:

```powershell
python -m pytest -q
python scripts/build_phase3a_interpretive_diagnostics_v01.py
python scripts/verify_phase3a_v01_outputs.py
```

The stage consolidates the Phase 2A/2B/2C performance trajectory, adds deterministic bootstrap uncertainty from frozen predictions, analyzes confusion/error structure and regression residuals, describes validation-to-test outcome/covariate shift, and reports preexisting predictor-defined subgroup/genre performance. All subgroup, drift, and probability-bin analyses are explicitly post-primary descriptive/exploratory and cannot redefine the primary result. See `docs/phase3a_interpretive_diagnostics_v0_1.md`.

## Phase 3A v0.1 — Closed Interpretive Handoff

Phase 3A is closed after consolidating the locked final results, bootstrap uncertainty, error structure, and validation-to-test drift. Its reports are descriptive/post-primary and do not authorize changes to the Phase 2C primary specifications. See `docs/phase3a_closeout_v0_1.md`.

## Phase 3B v0.1 — Interpretive Figures, Tables & Post-Primary Sensitivity

Phase 3B turns the frozen Phase 2C/3A results into publication-oriented figures/tables and executes only explicitly labeled post-primary robustness/interpretability analyses. The official ±10 Phase 2C result remains authoritative.

Run:

```powershell
python scripts/verify_phase3a_v01_outputs.py
python -m pytest -q
python scripts/build_phase3b_interpretive_sensitivity_v01.py
python scripts/verify_phase3b_v01_outputs.py
```

Phase 3B executes the predeclared ±5/±15 target-definition sensitivity with the already-frozen primary HGB hyperparameters (no retuning), evaluates frozen predictions under critic-review-support filters without using review counts as predictors, and performs permutation importance from exact frozen-specification refits for interpretation only. It records all ten post-primary estimator refits explicitly. Calibration, alternate decision-threshold tuning, expanded secondary-predictor models, and revised-population analyses remain separately versioned future sensitivities. See `docs/phase3b_interpretive_figures_sensitivity_v0_1.md`.

## Phase 3C v0.1 — Narrow Post-Primary Probability/Decision Closeout

Phase 3C is the final bounded modeling closeout. It performs **zero estimator refits** and consumes only the already-selected Phase 2B validation probabilities and locked Phase 2C final-test probabilities. Two probability transformations are fitted on 2015–2018 validation data only: one-parameter temperature scaling for the three-class primary task and monotonic intercept/slope logistic recalibration for the polarization probabilities. One alternate polarization decision threshold is selected on the same validation period using balanced accuracy, the frozen primary metric for that task. The selected transformations and threshold are then transported unchanged to 2019–2023 for explicitly post-primary sensitivity evaluation.

Run:

```powershell
python scripts/verify_phase3b_v01_outputs.py
python -m pytest -q
python scripts/build_phase3c_closeout_v01.py
python scripts/verify_phase3c_v01_outputs.py
```

Phase 3C does not search calibration methods, refit any HGB estimator, alter predictors/hyperparameters/class weights, generate a final-test threshold curve, or use the final test to select calibration parameters or a decision threshold. The validation transformation is transported from probabilities produced by the 1970–2014 fit to probabilities from the same frozen specification refitted on 1970–2018; this enlarged-training-window transport is reported as a limitation. Temperature scaling is required to preserve the primary multiclass argmax decisions exactly. The locked Phase 2C results remain authoritative regardless of whether the transported transformations improve post-primary probability or decision diagnostics. After Phase 3C, ordinary model development is closed; a future scope-corrected rerun is permitted only as a separately versioned population reproducibility analysis. See `docs/phase3c_probability_threshold_closeout_v0_1.md`.

## Phase 4A v0.1.1 — definitive analysis package & reporting freeze

After Phase 3C closes predictive model development, Phase 4A consolidates the verified evidence into the canonical technical package for final reporting. It performs zero estimator fits, zero probability transformations, zero threshold searches, and no new model/feature/hyperparameter selection.

```powershell
python scripts/verify_phase3c_v01_outputs.py
python -m pytest -q
python scripts/build_phase4a_definitive_analysis_package_v01.py
python scripts/verify_phase4a_v01_outputs.py
```

Outputs are written under `reports/phase4a/`, including eight canonical tables, an 8-main/9-appendix freeze of all 17 Phase 3B/3C figures, machine-readable results registries, methods/analysis audit, limitations registry, research-question/evidence matrix, and an analytical interpretation guide. The v0.1.1 reporting-clarity hotfix adds already-existing locked secondary metrics, clarifies the RQ1 metadata wording and polarization reporting statuses, and marks the reporting freeze closed; it performs no new analysis. Phase 2C remains the authoritative primary result throughout.

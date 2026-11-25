# DMC Chapter 2 — All-Data, Nonchronological Metadata + Critic-Review TF-IDF Fusion (v0.1)

## Research question

**When chronological restrictions are removed, does combining film metadata with all available published critic-review excerpts explain observed Rotten Tomatoes Critic Scores, Audience Scores, Signed Gaps, or Absolute Gaps better than either source independently?**

This experiment is **retrospective, nonchronological, film-level cross-validated score reconstruction**. It is **not prerelease forecasting**, nor a fresh independent test of generalization. Reviews are published after films are evaluated and may be part of the evidence used to generate Rotten Tomatoes Critic Scores.

**This experiment deliberately uses the original Phase1C train, validation AND 2019–2023 final-test films**. Their former test labels may be used here because the user requested an all-data retrospective analysis. This irrevocably means the 2019–2023 group must **not** be described as an untouched holdout for any new models evaluated in this study. Preserve previous chronological results as separately frozen historical benchmarks; do not pool them with this experiment's cross-validation performance.

## Input files: existing thesis repository

```
data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet
data/processed/phase1c_temporal_split_assignments_v01.parquet
data/raw/rotten_tomatoes_movie_reviews.csv
```

The script never overwrites these source files. They have **not** been supplied in this package, so no actual thesis-corpus model performance is included in the ZIP. Previous uploaded metrics cannot substitute for the missing film-level features and full raw review text.

Film IDs must match the canonical master. The archive's `id` keys are reconciled to `film_id` by existing audited exact-ID mapping routines (`cross_corpus_analysis.py`); there is no fuzzy title matching. Reviews are streamed, and exact duplicate `reviewId`s are removed; conflicting duplicate IDs cause failure. Every available excerpt in the supplied Rotten Tomatoes archive is eligible for the new all-film comparison. This does NOT include the full text of external newspaper/review articles, nor does it automatically merge any separate Stefano Leone archive; adding a second archive would require a separate exact-ID and deduplication audit. Critic-review excerpts are never exported in report CSVs or figures.

### What “all data” means

The **primary analysis is every canonical film** (expected 13,180, provided the local master still has that many). Each movie gets one **out-of-fold** prediction for each of four targets. The default minimum review support is **one** unique nonempty excerpt; all available excerpts for that film are used (no cap).

Movies with **zero** usable critic reviews are **not discarded**:

- Metadata-only predictions use all films in the training fold.
- Review-only predictions use the **outer training-fold median** when the evaluation film has insufficient review text. This explicit fallback prevents silently dropping observations, but interpret all-film review-only scores with care.
- Blended and stacked predictions use the **metadata-only prediction** for films without sufficient reviews. This is a missing-review fallback, not an assertion that text was used.
- The median-dummy baseline uses the outer training-fold median for **every** evaluation film.
- The main second table reports **only films with eligible critic-review text** for an apples-to-apples direct comparison. Additional breakdowns separate review-count bands and the original Phase1C groups.

You may specify `-MinReviews 5` as a **separate sensitivity run in a new output folder** to align the support threshold with prior experiments. That is not the default all-available-review analysis.

## Models, evaluated separately for four outcomes

Targets, consistently derived from canonical observed scores:

1. `critic_score`
2. `audience_score`
3. `signed_gap` = `audience_score − critic_score`
4. `absolute_gap` = `abs(signed_gap)`

| Outcome | Metadata baseline | Review-text baseline |
|---|---|---|
| Critic Score | HGBT, 63 metadata features | Word 1–2 gram TF-IDF + Ridge |
| Audience Score | RF-62 (release year omitted), 10 seeds × 600 trees | Same TF-IDF/Ridge family |
| Signed Gap | HGBT, 61 metadata features (U.S. day-of-year sin/cos omitted) | Same TF-IDF/Ridge family |
| Absolute Gap | **Exploratory** RF-like metadata baseline, not verified frozen parity | Same TF-IDF/Ridge family |

The metadata pipelines are reconstructed from earlier thesis configurations and are **not proven numerically identical** to all earlier frozen incumbents. Comparisons inside the current experiment are conducted on identical film IDs. This package also evaluates a **training-fold median dummy** for every target, to check whether more complicated models add useful predictive accuracy, especially for Absolute Gap.

The review model fits `TfidfVectorizer(ngram_range=(1,2), min_df=3, max_df=.95, max_features=20000, sublinear_tf=True, strip_accents='unicode', stop_words=None)` and `Ridge(alpha=10, solver='lsqr')`. The vectorizer and regression are fitted **only within each training fold**. The review targets are fitted jointly as a multi-target Ridge on the same text representation, equivalent to separate target-specific Ridge fits under this shared design. The original 50,000-feature version is not claimed to be inferior; this package keeps the previous 20,000-term specification for a controlled family comparison.

## Leakage-safe, nonchronological nested cross-validation

- **Outer folds:** Five shuffled, decade-stratified film-level folds. Every canonical film appears in **exactly one** outer evaluation fold. Training can include films released after evaluation films; this is intentional because the user requested **nonchronological** CV.
- **Inner folds:** Five shuffled, decade-stratified film-level folds **within each outer training set**. They generate metadata and review text out-of-fold predictions used to fit stacking models.
- **Second-level selection:** Three shuffled, disjoint subsets of the inner out-of-fold predictions compare a 50/50 blend, a trained convex blend, and a second-stage Ridge stack (`alpha=10`). Selection and fitting occur **inside outer training data only**.
- **Guardrail:** The best fusion must beat the best standalone (median dummy, metadata or review) on second-level calibration MAE by **at least 1%**, or the best standalone is retained. All alternatives are still reported, regardless of selection.
- **Outer scoring:** Refit each first-stage model on all outer-training films. Apply stacking coefficients and selection weights learned only from inner predictions. Evaluate once on each outer evaluation fold. Never fit TF-IDF vocabulary on its evaluation reviews.

Second-level calibration can still be optimistic because first-stage inner OOF prediction models have overlapping training sets; the **outer-fold predictions remain held out from both stages** and therefore provide the relevant comparison. Outer folds also overlap in training data, so bootstrap confidence intervals condition on the fitted predictions and do not represent a fully independent future holdout.

The experiment compares **seven** model labels:

| Label | Interpretation |
|---|---|
| `dummy_median` | Train-fold median baseline |
| `metadata` | Best-documented metadata family for this target |
| `review` | Full critic-review TF-IDF; median fallback on zero-review films |
| `equal_blend` | 50/50 when reviews exist; metadata otherwise |
| `convex` | Inner-trained 0–100% review weight in 5% increments; metadata otherwise |
| `ridge_stack` | Second-stage Ridge on two first-stage predictions; metadata otherwise |
| `selected` | Inner-calibration-selected method; 1% guardrail; missing-review fallback documented above |

Do not confuse the **lowest observed CV MAE** (exploratory model comparison) with a preregistered independent final test. Original release-date split information is exported only as a *descriptive subgroup label*, not a training-fold restriction.

## Run: Windows PowerShell

First download `DMC_Chapter2_AllData_Nonchronological_Review_Metadata_Fusion_v01.zip` into `Downloads`. From **any** PowerShell folder:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter2_AllData_Nonchronological_Review_Metadata_Fusion_v01"

Expand-Archive `
  -LiteralPath "$HOME\Downloads\DMC_Chapter2_AllData_Nonchronological_Review_Metadata_Fusion_v01.zip" `
  -DestinationPath "$HOME\Downloads" `
  -Force

powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_AllData_Nonchronological_Metadata_Review_Fusion_v01.ps1" `
  -RepoRoot $repo
```

The launcher finds `.venv_phase6s` or `.venv`, checks required Python packages, runs the analysis, and **runs the independent verifier**. Full settings use 5 outer folds, 5 inner folds, 3 second-level folds, 20,000 TF-IDF features, and 10 × 600 RF trees per RF training fit.

### Optional quick smoke test (not thesis evidence)

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_AllData_Nonchronological_Metadata_Review_Fusion_v01.ps1" `
  -RepoRoot $repo -Quick -Jobs 1
```

This uses fewer films, trees and vocabulary features and a **separate `_QUICK` output directory**. A passing quick test confirms only that the pipeline executes; it does **not** substitute for the full analysis.

### Changing settings

The script supports `-Jobs 1`, `-MinReviews 5`, `-OuterFolds 5`, `-InnerFolds 5`, `-SecondFolds 3`, `-RFTrees 600`, `-RFSeeds '163,271,...'`, `-Bootstrap 3000`, `-OutputDir FULL_PATH`, `-MasterReviewKey COLUMN`, `-ReviewMap CSV_PATH`, and alternate input paths. Changing models or support thresholds changes the estimand and makes cross-run MAEs noncomparable unless populations are explicitly reconciled.

**Full runs save each completed outer-fold result** in `model_details/`. Re-running **the exact same code and inputs** resumes completed folds; SHA-256 fingerprints of inputs, code and settings prevent incompatible cached results. If you edit scripts, source data or parameters, choose a different output directory. Do not delete existing historical results.

## Output files

The default full output directory is:

```
reports/chapter2/all_data_nonchronological_review_metadata_fusion_v01/
```

| File | Purpose |
|---|---|
| `summary.txt` | Plain-English output summary with separate all-film, review-eligible and missing-review tables |
| `analysis_summary.json` | Data coverage, original splits, source hashes, methods, warnings, selected methods, all reported metrics |
| `metrics.csv` | MAE, RMSE and R² by target, model, all-film/matched population, original Phase1C group and review-count band |
| `paired_bootstrap.csv` | Training-conditional bootstrap comparison on outer-fold predictions; positive advantage favors candidate |
| `fold_summaries.json` | Five outer-fold cohort sizes, inner folds, level-2 selection scores, convex weights, Ridge stack coefficients |
| `all_data_oof_predictions.csv` | One held-out prediction per film per target (all 13,180 × 4 when full master unchanged) |
| `model_details/` | Resumable outer-fold checkpoints, inner OOF predictions and level-2 calibration predictions |
| `independent_verification_summary.json` | Audit of input hashes, canonical film IDs, source target arithmetic, dummy medians, all predicted models, selection, metrics, bootstrap |
| `01_matched_review_MAE_by_target.png` | Model comparison across four targets for review-eligible films |
| `02_outer_fold_MAE.png` | Outer fold stability and random-fold variation |
| `03_audience_score_scatter.png` | Retrospective Audience Score reconstruction scatterplot |

Output files contain film IDs, scores and predictions but **no full copyrighted reviews**. If the final verifier fails, **do not interpret the metrics as verified**, even if `analysis_summary.json` says PASS.

### Inspect results after execution

```powershell
$out = "$repo\reports\chapter2\all_data_nonchronological_review_metadata_fusion_v01"
Get-Content "$out\summary.txt"
Get-Content "$out\independent_verification_summary.json"
explorer $out
```

### Run the eight automated synthetic tests

```powershell
& "$repo\.venv_phase6s\Scripts\python.exe" -m pytest -q `
  "$pkg\tests\test_all_data_review_metadata_fusion_v01.py"
```

The eight synthetic tests include a **full five-outer/five-inner fold execution**, a complete four-target test, independent verification, resume after completed folds, source-hash protection, duplicate review-ID rejection, missing-review fallbacks, and detection of altered saved predictions. **These tests do not produce actual real-film results**.

## What to upload

After running the **full**, non-quick command, upload together:

1. `analysis_summary.json`
2. `metrics.csv`
3. `paired_bootstrap.csv`
4. `fold_summaries.json`
5. `independent_verification_summary.json`

You may additionally upload the 3 plots. There is no need to upload the master parquet or the copyrighted raw review archive. I can then report all four target rankings, check whether stacking wins against the stronger standalone alternative and the median dummy, quantify gains and uncertainties, and contrast the **nonchronological retrospective** results against the previously frozen **chronological retrospective** study without treating them as the same evaluation design.

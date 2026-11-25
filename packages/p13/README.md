# DMC Chapter 2 — Four-Target Metadata + Critic-Review TF-IDF Stacking v0.1

## Objective

This is the previously **untried** combination of:

1. **Film-level structured metadata**, using the reconstructed target-specific tree-based models already developed in the DMC thesis.
2. **Rotten Tomatoes critic-review excerpts** aggregated into one text document per film, represented as word-unigram/bigram TF-IDF and Ridge.
3. **Chronologically trained second-level ensemble models** learned from training-only out-of-fold predictions.

Each model is evaluated on the **same films** within each fold. The four continuous outcomes are: `critic_score`, `audience_score`, `signed_gap = audience_score - critic_score`, and `absolute_gap = abs(signed_gap)`.

**This is a RETROSPECTIVE RECONSTRUCTION study, NOT prerelease prediction.** The critic reviews were written after films were evaluated, and they may be part of the evidence underlying the Rotten Tomatoes critic score itself. Strong performance, particularly on `critic_score`, would not demonstrate an ability to predict scores before a film's release. For this reason, the review-based results must be presented separately from original prerelease-metadata forecasting results.

## Inputs — your existing repository

The package reads, but never edits:

```
data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet
data/processed/phase1c_temporal_split_assignments_v01.parquet
data/raw/rotten_tomatoes_movie_reviews.csv
```

No extra plot corpus is needed: this is **critic-review** TF-IDF, *not* TMDb/OMDb plot-description TF-IDF.

Default eligible films must have **at least five unique, nonempty critic-review excerpts**. The same film IDs are used for every model and target. This results in an expected cohort smaller than the entire 13,180-film master; report actual counts rather than assuming historical numbers. An exact archival identifier link is required. Film titles are never fuzzy-matched.

The archive is streamed, with its `reviewId` values deduplicated; an identical repeated review ID is ignored, but conflicting duplicates are rejected. The existing exact-ID mapping and deduplication routines from the previously audited Chapter 2 cross-corpus code are bundled as `cross_corpus_analysis.py`. Only development-film reviews are aggregated; final-test review text is not assembled. The script does not export source reviews.

## Target-specific metadata models

| Outcome | Metadata model in this experiment | Methodological status |
|---|---|---|
| Critic Score | HGBT with 63 target-free metadata features, historical fold-specific max leaf nodes, absolute-error loss | Reconstructed from documented HGBT incumbent settings |
| Audience Score | Random Forest on 62 features (exclude release_year), ten seeds × 600 trees per seed, maximum depth 12 | Reconstructed from documented RF-62 incumbent settings |
| Signed Gap | HGBT, 61 features excluding two U.S. theatrical day-of-year timing features, absolute-error loss | Reconstructed from documented signed-gap incumbent family |
| Absolute Gap | Random Forest with metadata features, minimum leaf 5 and max_features=11 | **Exploratory RF-like baseline**. Not demonstrated to have numerical parity with original four-target RF model; later HGBT model comparisons did not establish a frozen Absolute Gap winner. |

`metadata_plot_fusion_reference_v01.py` is a frozen source copy of the preceding experiment's metadata-model implementation. It is included to preserve provenance and exact feature lists; the new runner imports its metadata functions directly for Critic and Audience. The separate gap implementations are explicitly labeled in results.

**No claim of exact numeric parity with the original historical frozen models is made.** Model-family comparisons *inside this new run* are paired on identical films, preventing cohort differences from creating artificial fusion gains. The model families are held fixed rather than post-hoc tuned on the evaluation data.

## Review TF-IDF model

The review document for each film consists of the joined, deduplicated critic-review excerpts. `TfidfVectorizer(lowercase=True, strip_accents='unicode', ngram_range=(1,2), min_df=3, max_df=.95, max_features=20000, sublinear_tf=True, stop_words=None)` followed by `Ridge(alpha=10, solver='lsqr')`. The vocabulary and TF-IDF weights are fitted **inside each training fold**. The same representation is used for all four targets, so the four-target comparison is standardized.

A 50,000-term TF-IDF configuration was separately explored in the original merged-review text experiments, but has **not** been proven superior to this revised 20,000-term setting for all four outcomes. This experiment is a controlled test of the revised 20,000-term specification rather than an exhaustive search over vocabulary size.

## Chronological design — no final-test scoring

**Historical BT2–BT5:** Outer training ends in 1999, 2004, 2008 and 2011. Outer evaluations cover 2000–2004, 2005–2008, 2009–2011 and 2012–2014, respectively, restricted to **official Phase 1C train** films. Per-fold text coverage can reduce sample size. Chronological splits are verified by exact theatrical release date.

**Exposed validation:** Fit on eligible official 1970–2014 `train` films, evaluate once on eligible 2015–2018 official `validation` films. This validation cohort has already been examined extensively by your thesis. It is an exploratory diagnostic, NOT a novel independent holdout.

**2019–2023 test:** Official `test` film IDs, labels and archived reviews are **never included in prediction outputs or model fitting**, and test performance is never calculated. The master may be read for exact archival ID mapping and official split parity, but final-test labels are never used for outcomes, feature-selection, stacking or performance.

Each outer training window is divided into three additional chronological inner prediction periods. Metadata and review models independently predict the next time period from earlier films, creating **out-of-fold base predictions**. A second chronological layer trains the ensemble on the earlier inner OOF periods and evaluates it on the subsequent inner OOF periods. Thus the level-2 ensemble is never evaluated on base predictions whose labels it used for fitting.

The five model alternatives are:

- Metadata-only
- Review TF-IDF only
- Equal 50/50 blend
- Convex blend, with review weight on a 0.05 grid
- Two-feature Ridge stack with an intercept (`alpha=10`)

A **sixth reported outcome**, `selected`, uses the method selected by second-level chronological calibration. The method with the lowest calibration MAE among the three fusion variants must improve on the *stronger single-source model* by at least **1%** before fusion is selected; otherwise the stronger single-source model wins. A fresh final convex weight and Ridge stack are trained on all eligible inner OOF predictions and applied once to the later outer evaluation. No outer evaluation score is consulted in selection.

This avoids selection leakage but cannot eliminate temporal distribution shift, publication/sampling bias, or the mechanical relationship between critic review text and Tomatometer scores.

## Run on Windows PowerShell

Download **`DMC_Chapter2_Metadata_Review_TFIDF_Stacking_v01.zip`** into Downloads. In any PowerShell location, execute:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter2_Metadata_Review_TFIDF_Stacking_v01"

Expand-Archive `
  -LiteralPath "$HOME\Downloads\DMC_Chapter2_Metadata_Review_TFIDF_Stacking_v01.zip" `
  -DestinationPath "$HOME\Downloads" `
  -Force

powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Metadata_Review_TFIDF_Stacking_v01.ps1" `
  -RepoRoot $repo
```

The launcher uses `.venv_phase6s` if present, otherwise `.venv`. It checks dependencies before running. The original files are not modified.

**Quick syntax/integration test, separate results directory (NOT thesis evidence):**

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Metadata_Review_TFIDF_Stacking_v01.ps1" `
  -RepoRoot $repo -Quick -Jobs 1
```

The default full experiment fits metadata and review models repeatedly across chronological periods. **The RF ensemble is deliberately expensive: 10 seeds × 600 trees per training fit**, for both Audience and Absolute Gap. It saves each completed target/fold unit under `model_details`; rerunning the *same command and source files* resumes completed work. A SHA-256 + parameter signature prevents reusing cached outputs after inputs or parameters change. If you change options, choose a new `-OutputDir` rather than mixing results.

Optional controls: `-Jobs 1`, `-SkipValidation`, `-MinReviews 1`, `-MaxReviews 50`, `-RFTrees 100`, `-RFSeeds '163,271'`, `-MasterReviewKey COLUMN`, `-ReviewMap CSV_PATH`, `-OutputDir PATH`. Changing RF tree count/seed list changes the benchmark; reduced settings are sensitivity runs and must **not** be described as the documented full incumbent settings. `-MinReviews 1` changes the matched cohort. For a failed exact-ID map, inspect `review_identifier_match_audit.csv` before specifying an explicit key.

## Outputs

```
reports/chapter2/metadata_review_tfidf_stacking_v01/
```

| File | Contents |
|---|---|
| `analysis_summary.json` | Full status, canonical coverage and review ID audit, target/spec caveats, SHA-256 source hashes, aggregate metrics |
| `summary.txt` | Human-readable main comparison, by target and evaluation population |
| `metrics.csv` | MAE, RMSE, R² for six models × four targets × historical/exposed populations |
| `paired_bootstrap.csv` | Fixed-prediction paired film bootstrap comparing selected vs metadata/review/Ridge stack |
| `fold_summaries.json` | All outer/inner dates, second-level selection and learned weights/coefficients |
| `paired_predictions.csv` | Film-level results, one row per outer fold × target × film, no review text |
| `model_details/` | Checkpointed fold prediction files, chronological inner OOF and second-level calibration predictions |
| `independent_verification_summary.json` | Independent saved-output/model-selection/chronology consistency verification |
| `01_historical_MAE_by_target.png` | Historical pooled MAE for each target and model |
| `02_outer_fold_MAE.png` | Per-fold accuracy stability across four targets |
| `03_exposed_score_scatter.png` | Critic/Audience actual versus predicted for already-exposed validation |
| `run_signature.json` | Required file hashes, model settings and resume signature |

Each bootstrap interval resamples **films**, not reviews; it conditions on the fixed fitted predictions and does not capture model-training variability or shared historical training data. Where the `selected` model equals a single-source baseline, a zero MAE difference is exact by construction, not an equivalence proof. Models must be compared within the same historical or validation population, not against scores from other cohort designs.

## Run the included tests

```powershell
& "$repo\.venv_phase6s\Scripts\python.exe" -m pytest -q `
  "$pkg\tests\test_metadata_review_stacking_v01.py"
```

The tests use synthetically generated films and reviews, including deliberately wrong master split values, an identical duplicate review ID, and a conflicting duplicate that must fail. A complete synthetic run covers 4 targets × 5 outer evaluations. They verify saved-output recalculation, the chosen method, bootstrap, chronological training and no test leakage. Tests do **not** establish the actual cohort's numerical performance; only your local full run can do so.

## What to upload next

Please upload `analysis_summary.json`, `metrics.csv`, `paired_bootstrap.csv`, `fold_summaries.json`, and `independent_verification_summary.json`. The three plots are helpful but not required. No need to upload the copyrighted full review archive or film-master parquet.

**Decision criterion:** Did either convex blending or stacked Ridge reduce evaluation MAE compared with the **better of metadata-only and review-only** under chronological training-only selection? Inspect consistency by target and period, and report when the selected result is simply review-only rather than a true fusion. A strong retrospective reconstruction result does **not** establish a strong prerelease prediction model.

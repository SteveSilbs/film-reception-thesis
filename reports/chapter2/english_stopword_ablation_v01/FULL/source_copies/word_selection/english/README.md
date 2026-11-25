# DMC Word TF-IDF Supervised Feature Selection v0.2

## Purpose

**Next controlled experiment after the completed v0.1.1 study** of word TF-IDF on TMDb/OMDb plot summaries. The earlier run used a **20,000-feature** sparse word dictionary (8,995 train / 2,293 validation; final test 1,881 not scored). A 100-component SVD model achieved validation MAE **23.966** versus **24.109** for direct sparse Ridge, but did worse on RMSE and R². This v0.2 study asks whether supervised feature selection is better than unsupervised text compression.

All existing thesis files are read-only; this experiment creates new reports. **The 1,881-film final test set is not modeled or scored.** Retrospective plot-description availability at theatrical release has *not* been established; results must **not** be presented as prerelease forecasts.

## Run on Windows / PowerShell

1. Download `DMC_Word_TFIDF_FeatureSelection_v02.zip` to your Windows Downloads directory.
2. Open PowerShell (any current directory) and paste the following:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Word_TFIDF_FeatureSelection_v02"

Expand-Archive `
  -LiteralPath "$HOME\Downloads\DMC_Word_TFIDF_FeatureSelection_v02.zip" `
  -DestinationPath "$HOME\Downloads" -Force

powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_TFIDF_FeatureSelection_v02.ps1" `
  -RepoRoot $repo
```

The launcher uses `<repo>\.venv\Scripts\python.exe`, falling back to `.venv_phase6s`. It installs required Python packages into that chosen virtual environment if missing. Dependencies: `numpy pandas scipy scikit-learn matplotlib pyarrow`.

**Quick smoke test** before the main experiment (produces a *separate*, nonreportable folder):

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_TFIDF_FeatureSelection_v02.ps1" `
  -RepoRoot $repo -Quick
```

Custom experiments:

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_TFIDF_FeatureSelection_v02.ps1" `
  -RepoRoot $repo `
  -SVDComponents "50,100,200" `
  -SelectionK "500,2000,5000" `
  -CVFolds 3 -BootstrapReps 2000 -MaxFeatures 20000
```

Run time depends on CPU, memory, and disk speed; the full grid fits a maximum of **one 200-component SVD per training fold**, reusing its leading components for all requested SVD dimensions. It does not repeatedly refit the vocabulary for each candidate.

## Exact default inputs

Located within the thesis repository:

- `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet` (`film_id`, `critic_score`)
- `data/processed/chapter2_2_plot_corpus_v02.parquet` (`film_id`, `description_text`)
- `data/processed/phase1c_temporal_split_assignments_v01.parquet` (official `film_id` split assignments)

Input file locations can be overridden by `-Master`, `-Corpus`, or `-Splits`. The script rejects contradictory duplicate descriptions, invalid scores, unknown split categories, and missing canonical splits.

## Modeling protocol

**Training cross-validation only** (seed 42): default three shuffled KFold splits entirely inside the original 8,995-film train cohort. This is *not* a rolling chronological backtest. For each fold, fit the word/bigram TF-IDF vectorizer on that fold's training documents only (`min_df=3`, `max_df=0.95`, `max_features=20,000`, `sublinear_tf=True`, float32). Fit and score these fixed-`alpha=10` Ridge candidates:

1. **Reference:** unreduced TF-IDF + sparse Ridge.
2. **Unsupervised SVD/LSA:** fit a maximum-rank SVD on that fold's training TF-IDF once; use its first **50, 100, or 200** components, separately standardized on fold-training data. SVD is not centered PCA.
3. **Supervised selection:** rank each fold's TF-IDF features by `f_regression` using *fold-training labels only*; retain **500, 2,000, or 5,000** terms; fit Ridge in each selected sparse subspace. P-values are exploratory and unadjusted.

Compare each candidate using **mean cross-validation MAE**; save fold MAE, RMSE, and R². Select the best candidate before examining validation outcomes. Maintain the prior thesis **minimum 1% relative training-CV MAE improvement** rule: retain unreduced Ridge if the winning alternative does not exceed that threshold. The choice and its reason are recorded even if validation gives a different ranking.

**Once after training-CV selection**, fit the direct baseline, the best SVD candidate, and the best supervised-selection candidate on all training documents, and calculate validation MAE/RMSE/R². Do not choose new hyperparameters from validation. **No model is trained, transformed, or scored on final-test films.**

Evaluate each challenger against the unreduced reference using **2,000 paired percentile bootstrap samples of the 2,293 validation-film absolute-error differences**. Define `baseline MAE − challenger MAE`, so positive differences favor the challenger. Report the 95% percentile CI, not an unsupported blanket claim of superiority. This film-level bootstrap is descriptive and assumes exchangeable film errors.

## Outputs

`<repo>/reports/chapter2/word_tfidf_feature_selection_v02/`

| File | What it contains |
|---|---|
| `analysis_summary.json` / `.txt` | Run metadata, hashes, split counts, selection rule, final results, caveats |
| `cv_fold_metrics.csv` | Individual CV-fold results for each candidate |
| `cv_candidate_summary.csv` | Mean CV MAE, RMSE, R², ranks and complete-fold counts |
| `validation_metrics.csv` | Validation-only results of train-selected representatives and mean-only reference |
| `validation_predictions.csv` | Matched validation `film_id`, actual score and each model's prediction |
| `paired_bootstrap_results.csv` | MAE improvement and percentile 95% CI versus the direct Ridge reference |
| `selected_supervised_terms.csv` | Training-fit chosen words, F scores, unadjusted p-values, signed r, Ridge weights |
| `svd_component_variance.csv` | Training-only SVD component and cumulative variance |
| `cv_mae_comparison.png` | Matplotlib CV model comparison |
| `validation_mae_comparison.png` | Matplotlib final validation model comparison |
| `best_challenger_vs_baseline_bootstrap.png` | Matplotlib paired bootstrap distribution for the CV-retained model, or best available challenger when baseline retained |
| `supervised_selected_top_terms.png` | Matplotlib most positive/negative selected Ridge term weights |
| `methods_and_interpretation.md` | Auto-generated methodological reporting notes |

**Upload `analysis_summary.json`, `cv_candidate_summary.csv`, `validation_metrics.csv`, and `paired_bootstrap_results.csv` after the run**, ideally also the two model-comparison PNGs. We can then decide whether supervised selection meaningfully improves on the direct Ridge model without touching the final test.

## Safety and scope

This is about **TMDb/OMDb plot descriptions**, not the separate VADER/TextBlob sentiment data and not the Phase 6S review-text corpus. Retrospective synopsis text may have been revised after release, so it is *not* verified prerelease evidence. Training-CV model improvement does not repair provenance uncertainty. Coefficients and feature ranks are associations, **not causal explanations**. No variable is labeled “Top Critic” in this workflow.

## Offline tests

From the unzipped package with a Python environment that has the dependencies:

```powershell
python -m pytest -q .\tests\test_pipeline.py
```

Includes input/split checks, duplicate-text rejection, fold-only vectorizer/selector checks, paired-bootstrap tests, model-retention rule, end-to-end synthetic fit and reproducibility. The tests do not use the thesis dataset.

## Official scikit-learn guidance

- [Common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [TruncatedSVD](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)
- [f_regression](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.f_regression.html)

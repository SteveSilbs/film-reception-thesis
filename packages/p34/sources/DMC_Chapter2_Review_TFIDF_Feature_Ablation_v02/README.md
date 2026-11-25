# DMC Thesis — Chapter 2 Review-TFIDF Feature Ablation v0.2

## Purpose

Determine **which families of features actually improve retrospective reconstruction of Rotten Tomatoes critic scores** in the previously validated 20,000-term review-text TF-IDF + Ridge model. The prior matched experiment used **8,920 training films** and **2,278 validation films**, with full-text MAE **12.412847** and R² **0.694711**. This package does **not** assert new real-data findings until executed on your Windows repository. It is an exploratory feature-importance audit, not a prerelease prediction experiment.

### Main questions

1. How much does the model rely on **evaluative words** (*great, best, bad, awful,* etc.)? Contrast two ablations: an exploratory manually chosen list and the independently authored **VADER lexicon**.
2. Does **review quantity** improve reconstruction when **the same films** are maintained? Fit models using the first **5, 10, 20, or 50 distinct reviews selected by deterministic salted SHA256 ranking of review IDs**. Each cap is nested within the next. Films with fewer reviews use all available reviews; each output logs how many films actually meet the cap.
3. Do **unigrams**, **bigrams**, or the original combination predict best?
4. Do **genre labels, numbers, and English stopwords** contribute predictive signal? Remove each group, refit Ridge, and quantify the change.
5. Does adding **log(1 + review count)** as an explicit postrelease feature improve the text model? Compare count-only and count-plus-text baselines.

## Reproducible design

- Sources and exact mappings are inherited from the confirmed `DMC_Chapter2_Matched_Corpus_TFIDF_v01` experiment; this ZIP includes copies of the underlying tested code for exact reproducibility.
- Read the **canonical 13,180-film master**, **official Phase 1C splits**, **Chapter 2.2 plot corpus** (only to select common film IDs), and the **raw RT review archive**. Exact archive IDs only; no fuzzy title matching.
- Re-run the **original deduplication and review-document assembler** for the full baseline. The default run requires the prior `reports/chapter2/matched_review_vs_plot_tfidf_v01` outputs; it checks input hashes, matched film IDs, and actual **baseline predictions** to within 0.00001 points. Failure stops the experiment. In the unlikely event you intentionally changed inputs, `-NoBaselineParityCheck` waives this safety check and marks the results accordingly.
- Each candidate uses the **same training IDs** and **same validation IDs**. Train-fitted vocabulary, IDF, and model are never fitted using official validation films or final-test films.
- The 3-fold cross-validation is **inside the official training population**. It is *shuffled training CV, not rolling forward-year forecasting.* All preprocessors are refitted inside their training folds.
- The baseline is `TfidfVectorizer` (1–2 grams, lowercase, Unicode normalization, min_df=3, max_df=0.95, max_features=20,000, sublinear_tf=True, no removed stopwords) and `Ridge(alpha=10, solver='lsqr')`.
- Word-group ablations mask specified columns of the **fixed train-fitted TF-IDF matrix** and then **refit Ridge** without renormalizing. This preserves the original TF-IDF weighting of the remaining columns, isolating their incremental contribution. Unigram-only, bigram-only, and review-capped models instead fit independent train-only vectorizers.
- Manual evaluative words were chosen **after examining earlier coefficients**. They are exploratory and **not a prespecified external dictionary**. The VADER lexicon comparison uses an externally developed word list, though context-dependent usage and overlap with the target remain major limitations.
- Model comparisons use paired validation-film absolute errors. Positive `delta_mae_vs_baseline` indicates the candidate is *worse* than the full baseline, consistent with those removed features having positive incremental association with accuracy. **This is not proof of causal importance.**
- The 2.5–97.5% paired film-resampling intervals (default 2,000 draws) describe conditional sensitivity of errors; they are **not multiplicity-adjusted confirmatory intervals**. The validation set has been repeatedly examined in prior experiments, so any observed improvement is exploratory.
- **Never use these results as a prerelease predictor:** critic reviews may be part of the same evaluations that generated Rotten Tomatoes critic scores, and review counts are postrelease quantities.

## Install and run on Windows PowerShell

Download `DMC_Chapter2_Review_TFIDF_Feature_Ablation_v02.zip` to the Downloads folder. Then:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Chapter2_Review_TFIDF_Feature_Ablation_v02"
Expand-Archive `
  -LiteralPath "$HOME\Downloads\DMC_Chapter2_Review_TFIDF_Feature_Ablation_v02.zip" `
  -DestinationPath "$HOME\Downloads" `
  -Force
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Review_TFIDF_Feature_Ablation_v02.ps1" `
  -RepoRoot $repo
```

Default launcher uses `.venv_phase6s` (or `.venv`) and installs absent Python packages in that **existing** virtual environment, including VADER. The launcher runs the independent verifier automatically after all models finish. The analysis processes approximately 1.44 million archived review rows and performs multiple CV fits, so it is computationally substantial; this is normal.

A **separate-output smoke test** (does not produce thesis-ready estimates):

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Review_TFIDF_Feature_Ablation_v02.ps1" `
  -RepoRoot $repo `
  -Quick `
  -CVFolds 2 `
  -BootstrapRepetitions 100
```

If you have an intentional source-file update and deliberately want to waive exact baseline parity, append `-NoBaselineParityCheck`. Do not use that flag just to bypass a failed consistency check without investigating its cause.

## Outputs

Default: `<repo>/reports/chapter2/review_tfidf_feature_ablation_v02/`

| Output | Contents |
|---|---|
| `summary.txt` | Plain-language comparison of all models. |
| `analysis_summary.json` | Input audits, exact source hashes, legacy baseline parity, model settings, training/validation sizes, all candidate metrics, caveats. |
| `training_only_cv_fold_metrics.csv` | Training-only fold MAE and RMSE for all 14 conditions. |
| `training_only_cv_summary.csv` | Average training-only CV MAE and standard deviation. |
| `validation_metrics.csv` | Same-film validation MAE/RMSE/R²/r for all candidates. |
| `validation_predictions.csv` | Exact paired predictions for each validation film (no text). |
| `paired_ablation_percentiles.csv` | Paired error contrasts and bootstrap percentile ranges. |
| `review_cap_support.csv` | Actual number of validation films meeting 5/10/20/50 excerpt thresholds. |
| `feature_group_audit.csv` | Number of vocabulary terms removed by each feature-group ablation. |
| `review_identifier_match_audit.csv` | Exact archive ID linkage. |
| `verification_summary.json` | Independent metric/ID/parity/bootstrapping checks. |
| `01_feature_ablation_delta_MAE.png` | MAE effect of each change relative to the full baseline. |
| `02_review_count_caps.png` | MAE by review cap on identical validation films. |
| `03_unigram_bigram_comparison.png` | Unigram vs. bigram vs. combined MAE. |
| `04_train_only_CV_MAE.png` | Training-only CV overview. |

To view:

```powershell
$out = "$repo\reports\chapter2\review_tfidf_feature_ablation_v02"
Get-Content "$out\summary.txt"
explorer $out
```

Upload `analysis_summary.json`, `training_only_cv_summary.csv`, `validation_metrics.csv`, `paired_ablation_percentiles.csv`, and `verification_summary.json`; figures are welcome as well.

## Validation and test-set protocol

- Six separate automated checks including exact review ID grouping, deterministic excerpt selection, numerical ablation direction, synthetic end-to-end prior-model parity, identifier mismatch rejection, and deliberate saved-prediction corruption detection.
- No final-test text is assembled into a model document. No final-test predictions are written.
- Existing canonical data, Phase 1C split file, and previous v0.1/v0.1.1 reports are **read-only**.
- For future model development, use the CV ranking for subsequent prespecified experiments; do **not** declare whichever variant has the lowest already-explored validation MAE a new independently verified optimal model.

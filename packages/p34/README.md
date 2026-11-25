# DMC Thesis — English Stopword Ablation v0.1

**Purpose:** Repeat the actually supplied scikit-learn *word*-TF-IDF experiments twice on the same machine and thesis inputs. One run retains the original `stop_words=None`, and the second uses `stop_words="english"`. Compare matched MAE, RMSE, R², feature rankings, selected methods, and vocabulary support, without overwriting any existing thesis outputs.

## Run these PowerShell commands after downloading

In a normal Windows PowerShell window, run:

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch 1
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch 2
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch 3
```

Each batch separately completes the `None` original run, completes the English-stopword comparison, then creates comparison files. There is no need to edit any Python files yourself.

**Repository location** defaults to `$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis`. If different, add `-RepoRoot "C:\actual\path\to\dmc-film-reception-thesis"` to any command.

**Optional** — check prerequisites without executing models:

```powershell
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch all -Preflight
```

**Optional** — run all (can be very computationally intensive):

```powershell
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch all
```

**Optional** — regenerate comparisons from already computed output (no model fitting):

```powershell
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch all -CompareOnly
```

**Optional smoke test** — use `-Quick`. This uses smaller, NON-REPORTABLE datasets for programs that have native quick modes. The divisiveness experiment has no quick mode and will run fully even when `-Quick` is supplied. Quick outputs go to a separate `QUICK` folder.

**Re-run from scratch** — use `-Force`. Completed experiments are normally skipped, so you may restart a failed batch without recomputing completed pairs. `-Force` clears ONLY the selected batch's `None` and `English` results under `reports\chapter2\english_stopword_ablation_v01\...`; it does not touch the original thesis reports.

## Batch assignments

| Batch | Experiment ID | Original source / purpose |
|---|---|---|
| 1 | `word_svd` | Word TF-IDF + TruncatedSVD(200) + Ridge, plot descriptions |
| 1 | `word_selection` | Word TF-IDF + Ridge / SelectKBest / SVD, plot descriptions |
| 1 | `matched_plot_review` | Same-film, word plot TF-IDF vs critic-review TF-IDF, Critic Score |
| 2 | `review_ridge` | Critic reviews, word TF-IDF + Ridge, Critic Score |
| 2 | `divisive` | Critic reviews, word TF-IDF + Ridge for Signed and Absolute Gap; local/global ranked terms |
| 2 | `review_ablation` | Review TF-IDF + Ridge and feature-group removal comparisons |
| 3 | `chronological_stack` | Word review TF-IDF + metadata, chronological Ridge stacking, all four targets |
| 3 | `full_data_stack` | Word review TF-IDF + metadata, nested all-data five-by-five-fold Ridge stacking, all four targets |

Batch 3 is **computationally expensive**. It refits metadata Random Forest and Histogram Gradient Boosting baselines in addition to the review-text models, and the final nested all-data study may require substantial RAM and processing. Its default `-Jobs 2` deliberately limits parallelism. Keep the PC powered on; run in a normal PowerShell window, not a disconnected session.

Run just one experiment if needed:

```powershell
powershell -ExecutionPolicy Bypass -File "$HOME\Downloads\DMC_TFIDF_English_Stopword_Ablation_v01\RUN.ps1" -Batch 2 -Only divisive
```

## What is inside the ZIP?

Eight **unmodified original source packages** are bundled under `sources/` (recovered from earlier project ZIPs). At execution time, the runner copies source code to its own experiment directory. The `none` arm is a byte-identical copy; the `english` arm changes only explicit `stop_words=None` in `TfidfVectorizer` calls to `stop_words="english"`. Every changed file is hashed and recorded in `_STOPWORD_SOURCE_AUDIT.json`. The script refuses to run if the expected primary vectorizer declaration is absent or has been unexpectedly changed.

Do not edit or replace original repo files manually. The existing `.venv_phase6s` (or `.venv`) Python environment is reused. The launcher installs **only missing** common libraries; it does not perform forced upgrades.

## Where output goes

`<repo>\reports\chapter2\english_stopword_ablation_v01\FULL\`

You will find:

- `results\<experiment>\none\` — recomputed original, unchanged-vectorizer reference.
- `results\<experiment>\english\` — identical original experiment with the English stopword parameter.
- `results\<experiment>\PAIRED_METRIC_COMPARISON.csv` — matched metrics.
- `results\<experiment>\MAE_COMPARISON.png` — plain Matplotlib baseline/new comparison.
- `results\<experiment>\PAIRED_FILM_BOOTSTRAP.csv` — same-film paired MAE gains and 95% bootstrap intervals for supported prediction exports.
- `results\divisive\TOP10_TERM_CHANGES.csv` — overlap/changes in the global most divisive features.
- `ALL_METRIC_COMPARISONS.csv` — **single master** list of comparable metrics.
- `ALL_PAIRED_FILM_BOOTSTRAPS.csv` — observed per-film paired MAE gains, with descriptive 95% bootstrap intervals where matched film-level predictions permit them. A positive gain favors the English version.
- `ALL_UNMATCHED_METRICS.csv` — unpairable results, e.g. a model selected in only one arm.
- `COMPARISON_SUMMARY.csv` — experiment completion summary.
- `COMPARE_ALL_EXPERIMENTS.html` — open this in a browser for a simple readable report.
- `source_copies\...\_STOPWORD_SOURCE_AUDIT.json` — actual code-change proof.
- Individual run `console.log`, model artifacts, and original audit files, preserved per arm.

The aggregate comparison file only joins rows with matching model, target, cohort, sample-size and related labels. The supplementary paired-film intervals are *conditional on the saved predictions*, and do not adjust for hyperparameter/model-selection decisions or the large number of features and hypotheses examined. A selected model that changes between arms is not falsely compared by array position; differences appear in the unmatched report. A larger MAE improvement percentage favors English stopwords; R² is interpreted in the opposite direction.

## Original numbers versus new comparison

The cleanest experiment is to *recompute* the original `None` control in the same software environment as the `english` treatment. Otherwise changed library versions, input source revisions or other historically different experiment settings could be mistaken for stopword effects. The `none` results are intended to reproduce the corresponding original outputs; the original numeric benchmarks below are for **sanity checks only**, not automatic one-to-one parity claims:

- Prior plot word/SVD Critic Score validation MAE: about 23.943 (different scope from the separate character TF-IDF winner).
- Prior matched plot/review Critic Score validation MAEs: ~24.097 for plot and ~12.413 for reviews (2,278 matched films).
- Prior cross-corpus review Critic Score validation MAE: ~12.422 (2,282 films).
- Prior divisive-feature five-fold Signed Gap MAE: ~12.703; Absolute Gap MAE: ~9.954 (12,647 films).
- Prior full-data nested outer-OOF stacking MAEs: Critic 10.973; Audience 11.490; Signed Gap 12.591; Absolute Gap 9.854 (13,180 films).

If the `none` control does **not** reproduce the historical values within ordinary floating-point tolerance, do not attribute the full difference in historical versus English results to stopwords. First investigate source population, parameter or software versions. The report explicitly records current source code hashes and outputs.

## Important interpretation limits

1. Only *word-based* TF-IDF is modified. The historical Chapter 2.2 winning `analyzer="char_wb"` model and character-based metadata/plot residual models **cannot simply accept a stopword list**. To remove words from them requires an explicitly separate input-text preprocessing experiment. Those models are deliberately not modified here.
2. English stopwords include **not**, **no**, **never**, plus common movie-review words such as **she**. Removing them can destroy useful negation. A possible second follow-up sensitivity is retaining negation words in a custom list, but it is not mixed into this one-change experiment.
3. Review-text models are **retrospective, post-release reconstructions**, not prerelease forecasting. Critic text and Critic Scores share a measurement process.
4. The `review_ablation` package is run with its prior-original-metric parity guard disabled, because its historical baseline was constructed without English stopword filtering. The existing `'without_stopwords'` feature removal *condition* can be redundant in the English arm. Interpret its newly fitted **baseline_full** row and other condition changes accordingly; do not describe the second removal as an independent word-stopword ablation.
5. An earlier matched Top-vs-non-Top Critics study and the historical class-label TF-IDF classifiers are not included: their source launchers were not available in the recovered project ZIPs. This package intentionally makes no claim of rerunning them.
6. No new results or significance statements are being claimed in the downloadable ZIP itself. Run it against your local thesis data and review the actual outputs.

## Troubleshooting

- If it says **Missing ... parquet/CSV**: the repository path is incorrect or your local pipeline is missing its input. Check paths in `run_experiments.py` under `FILE_REQUIREMENTS`.
- If it reports a **failed experiment**: read `results\<experiment>\<arm>\console.log`. Correct the underlying data, Python, memory, or parameter problem and rerun the same command. The runner skips successful arms.
- If comparisons are missing: both arms must finish successfully; then rerun with `-CompareOnly`.
- If your OneDrive path differs: pass `-RepoRoot "..."` explicitly.
- If the old and new samples differ: do not interpret the difference as a stopword effect; inspect `ALL_UNMATCHED_METRICS.csv` and the output source audits.

## When done

Upload **`ALL_METRIC_COMPARISONS.csv`, `ALL_PAIRED_FILM_BOOTSTRAPS.csv`, `COMPARISON_SUMMARY.csv`, `ALL_UNMATCHED_METRICS.csv` and (for the divisiveness model) `TOP10_TERM_CHANGES.csv`**. Those are sufficient to begin a thesis-ready quantitative comparison without uploading full multi-gigabyte model artifacts. The full reports are available if a particular result needs deeper investigation.

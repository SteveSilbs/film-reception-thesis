# DMC Thesis — Word TF-IDF / PCA-like Dimensionality Reduction v0.1.1 (corpus-column hotfix)


## v0.1.1 fix for the canonical Chapter 2.2 plot corpus

The file `data/processed/chapter2_2_plot_corpus_v02.parquet` uses a `description_text` field. v0.1 omitted this field from automatic column detection; v0.1.1 detects it automatically. The launcher also accepts `-TextColumn description_text` for explicit selection. No underlying thesis data are changed.

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg = "$HOME\Downloads\DMC_Word_TFIDF_DimReduction_v011"
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_Word_TFIDF_DimReduction_v011.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Word_TFIDF_PCA.ps1" -RepoRoot $repo -TextColumn description_text
```

Keep the SVD experiment as the default for a 20,000-feature sparse vocabulary. PCA may require substantial memory and has a 0.5 GiB dense data guard.

## Objective and corpus

One document represents one U.S. theatrical film. **By default, the document is its selected TMDb/OMDb plot summary**, consistent with the Chapter 2.2 plot-description corpus. The target `critic_score` comes from the canonical 13,180-film v051 master. Do **not** join the VADER/TextBlob sentiment scores as features in this word-only experiment.

Optional `-Source reviews` instead aggregates up to 20 review texts per film into one document. It is **retrospective and target-overlapping**: if reviews used to calculate the Tomatometer also occur in the corpus, the model partially reconstructs the outcome; do **not** report this as prerelease prediction. The plot corpus also lacks certified prerelease provenance.

## Statistical procedure

`TfidfVectorizer` builds a **train-fitted dictionary** of word unigrams and bigrams (up to 20,000 features). The document-by-term matrix is sparse; its elements are sublinearly weighted TF-IDF values. Negation words such as "not" and "never" are deliberately retained (no automatic stop-word removal). `TruncatedSVD(n_components=100)` maps this to 100 latent text features (LSA). The script scales components using train-only statistics and fits `Ridge` regression to RT critic scores. It compares against a Ridge model on the **original unreduced sparse word TF-IDF matrix** and a train-mean baseline. **MAE**, RMSE, and R² are calculated on the existing canonical *validation* split, not the final test split. Models, reducer and vocabulary see **training data only** during fitting.

True *mean-centered* PCA is supported with `-Reducer pca`, but it requires converting the high-dimensional sparse matrix to dense, so the script refuses a run exceeding the configurable memory limit. **TruncatedSVD is not mathematically identical to PCA** because SVD here does not mean-center term columns. It is the standard computational choice for sparse TF-IDF text matrices.

## Windows PowerShell (from any directory)

Download and extract `DMC_Word_TFIDF_DimReduction_v01.zip` to `Downloads`, then run:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Word_TFIDF_DimReduction_v01"
Expand-Archive -LiteralPath "$HOME\Downloads\DMC_Word_TFIDF_DimReduction_v01.zip" -DestinationPath "$HOME\Downloads" -Force
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Word_TFIDF_PCA.ps1" -RepoRoot $repo
```

The launcher uses `$repo\.venv\Scripts\python.exe` or `.venv_phase6s` and installs missing scikit-learn/Python dependencies if necessary. It searches `data/` and `reports/` for a plot corpus and Phase 1C split file. If discovery fails, give explicit paths. Files must be CSV, CSV.GZ, or Parquet; every input must include `film_id`.

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Word_TFIDF_PCA.ps1" `
    -RepoRoot $repo -Corpus "$repo\PATH\TO\plot_corpus.parquet" `
    -Splits "$repo\PATH\TO\phase1c_temporal_split_assignments_v01.parquet"
```

**If no split file is available**, `-DerivedTemporalSplit` explicitly creates a **noncanonical** chronology-based split; avoid this if the Phase 1C assignments exist. Never use a validation MAE calculated on a noncanonical split for comparison with the previous official Chapter 2 experiments.

**Alternative review corpus**: `-Source reviews -Corpus "...\review_rows.parquet"` (the script recognizes a `review_text` column; use `--text-column` with the Python script if named differently).

**True PCA small-vocabulary example**:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Word_TFIDF_PCA.ps1" `
    -RepoRoot $repo -Reducer pca -MaxFeatures 2000 -Components 50
```

If the plot corpus contains more than one different text for a film, the script stops rather than arbitrarily selecting one. Supply a canonical single-text corpus first.

## Outputs

`reports/chapter2/word_tfidf_dim_reduction_v01/plot_svd/` (different source/reducer choices use their own subfolder):

- `analysis_summary.json`, `analysis_summary.txt` — corpus provenance, train/val/test counts, vocabulary size, validation metrics
- `word_dictionary.csv` — index, term, train-derived IDF and document frequency for every selected word/bigram
- `train_word_tfidf_sparse.npz`, `validation_word_tfidf_sparse.npz` — actual high-dimensional sparse feature matrices
- `train_vector_row_ids.csv`, `validation_vector_row_ids.csv` — film row order for the saved matrices
- `validation_metrics.csv` — mean-only vs sparse TF-IDF Ridge vs SVD/PCA + Ridge, validation only
- `validation_predictions.csv` — paired film-level validation observations and predictions, **no test**
- `reduced_model_top_terms.csv` — strongest positive/negative model-associated terms
- `component_top_words.csv`, `component_summary.csv` — top loading words and explained variance by reduced component
- `validation_observed_vs_predicted.png` — regression scatterplot
- `component_cumulative_explained_variance.png` — scree-style cumulative variance plot
- `top_predictive_terms.png` — ranked approximate word weights
- `trained_validation_models.joblib` — reproducible fitted model pipeline pieces

## Interpretation caution

TruncatedSVD/PCA is an **unsupervised** extraction of directions of variation in the vocabulary. Those directions are *not* selected for maximizing critic-score prediction. The downstream Ridge regression finds their association with critic scores. Approximate term weights back-projected from the components should be interpreted as *linear descriptive associations*, not proof that a word causes better reviews. Baseline comparisons use the same vocabulary and validation films. **The final test split must remain unscored.**

## Sources

- scikit-learn `TfidfVectorizer`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- scikit-learn `TruncatedSVD`: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- scikit-learn preprocessing/data leakage: https://scikit-learn.org/stable/common_pitfalls.html

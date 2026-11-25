DMC CHAPTER 2.6 v0.1 — TMDb/OMDb Plot-Description Sentiment (TextBlob + VADER)

Run this against your existing thesis repository. No upload of copyrighted plot text is needed.
The project data is NOT bundled. Existing Phase 2.2, Phase 6S, and prediction artifacts are NOT modified.

1. Extract this ZIP to your Windows Downloads folder using File Explorer, OR run:

Expand-Archive `
  -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter2_6_Plot_Description_Sentiment_v01.zip" `
  -DestinationPath "$env:USERPROFILE\Downloads" `
  -Force

2. Set paths (in PowerShell):

$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter2_6_Plot_Sentiment_v01"
$py = "$root\.venv_phase6s\Scripts\python.exe"

If the Phase 6S environment is unavailable, use: $py = "$root\.venv\Scripts\python.exe"

3. Install dependencies:

& $py -m pip install -r "$scriptDir\requirements.txt"

4. Validate the code without using your real film data:

& $py -m pytest -q "$scriptDir\tests\test_plot_sentiment_v01.py"

5. Run on the immutable plot corpus:

& $py "$scriptDir\scripts\run_plot_description_sentiment_v01.py" `
  --root "$root" `
  --output "$root\reports\chapter2\plot_description_sentiment_v01"

6. Verify outputs:

& $py "$scriptDir\scripts\verify_plot_description_sentiment_v01.py" `
  --output "$root\reports\chapter2\plot_description_sentiment_v01"

Expected main outputs:
  chapter26_summary.txt
  run_audit.json
  plot_film_sentiment.csv.gz                   (13,180 IDs, 13,169 scored, NO RAW DESCRIPTIONS)
  sentiment_label_distribution.csv
  sentiment_by_source_and_split.csv
  incremental_validation_comparisons.csv     (four targets x four fixed feature variants)
  standalone_sentiment_validation.csv       (plot sentiment alone vs constant baseline)
  marginal_sentiment_associations.csv      (train / validation, no test outcomes)
  validation_predictions_numeric_only.csv   (validation ONLY: 2,297 films; no test IDs)
  figures/*.png                              (eight basic Matplotlib charts)

Please upload: chapter26_summary.txt, incremental_validation_comparisons.csv, standalone_sentiment_validation.csv, marginal_sentiment_associations.csv, sentiment_label_distribution.csv, run_audit.json.
Do NOT upload raw TMDb/OMDb plot descriptions unless the repository provenance and license permits.

Interpretation reminders:
- The final 1,881 test films may have their PLOT TEXT scored descriptively, but their target values are never used for regression/evaluation.
- This is an entirely separate, retrospective experiment. It does not reopen Model V1/V2 selection or transform final-test texts with the old v0.4 TF-IDF model.
- Plot sentiment measures lexical language, not an opinion about the film. Human annotation was not carried out.
- The existing TF-IDF v0.4 validation cohort was already used, so the incremental test is exploratory, NOT independent confirmation.
- Positive delta_mae_positive_is_better means improvement over frozen TF-IDF predictions. An interval excluding zero is exploratory only.
- Original TF-IDF v0.4 and critic-review Phase 6S are untouched.

If the run refuses to overwrite an output, do not delete prior reports. Give --output a new version-specific folder, such as plot_description_sentiment_v01_retry.

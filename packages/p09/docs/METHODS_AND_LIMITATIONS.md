# DMC Chapter 2.6 v0.1: TMDb/OMDb plot-description sentiment

## Why this was added

Earlier Chapter 2 studies applied TF-IDF to 13,169 cached TMDb/OMDb short plot descriptions and TextBlob/VADER sentiment to **critic reviews**. The plot descriptions had not previously been scored with these lexicon tools. This independently versioned study fills that gap without changing prior conclusions.

## Locked inputs and coverage

- Frozen Chapter 2.2 plot corpus v0.2: 13,180 canonical film IDs; 13,169 usable descriptions; 11 missing/held. Selected sources: 13,161 TMDb overviews, 8 OMDb Plot fields.
- Split: train 9,002; validation 2,297; final test 1,881.
- Frozen four-outcome labels in a *separate* target file: Critic Score, Audience Score, Signed Gap (Audience minus Critic), Absolute Gap (absolute value of Signed Gap).
- SHA-256 checks for the plot and target Parquets, and frozen Chapter 2.2 v0.4 baseline predictions/metrics.
- Exact unique film_id join only, with source-text SHA verification.

## Descriptive scoring

- TextBlob: default `TextBlob(text).sentiment`, polarity [-1,1] and subjectivity [0,1]. Primary polarity label: negative below -0.05, positive above +0.05, otherwise neutral.
- VADER: `SentimentIntensityAnalyzer.polarity_scores(text)`, compound [-1,1] and positive/neutral/negative proportions. Primary compound label: negative <= -0.05, positive >= +0.05, otherwise neutral.
- Minimal cleaning: HTML entity decoding once and whitespace collapse; punctuation, negation, and capitalization preserved. Exports contain numeric scores only, never plot text or film titles.
- Scores exist for any corpus member with nonempty verified text, including 1,881 **test descriptions solely for unsupervised descriptive accounting**. No test target is joined for model performance or used to tune sentiment methods.
- Rates/means and inter-tool agreement refer to **lexical labels**; not validated film moods and not critic or audience opinions.

## Incremental analysis — why use frozen TF-IDF predictions?

The prior v0.4 TF-IDF experiment selected one character n-gram Ridge predictor per target using **training-only grouped cross-validation**. Its v0.4 validation and training OOF numerical predictions remain frozen. We deliberately avoid retraining TF-IDF, changing its representation, or tuning sentiment thresholds using the validation cohort.

For each target:
1. Compute frozen train OOF residual = actual training outcome minus prior train OOF TF-IDF prediction.
2. Fit one fixed-alpha Ridge correction on the training-only residual using sentiment features. `alpha=100` is a prespecified regularization constant, not selected on validation.
3. Add the predicted residual correction to frozen v0.4 validation TF-IDF predictions.
4. On the *same exact* 2,297 films, compare MAE/R² and 999 paired-bootstrap resamples of the change in mean absolute error. Export all four predeclared feature families and four outcomes, without choosing a new winner.

Feature families:
- `textblob_only`: TextBlob polarity, subjectivity; missing-text indicator.
- `vader_only`: VADER compound; missing-text indicator.
- `both_tools`: TextBlob polarity and subjectivity, VADER compound; missing-text indicator.
- `both_plus_length_sensitivity`: the above plus log(1+plot word count); missing-text indicator. This is *not* sentiment-only, but checks whether length helps explain any gain.

### Reporting boundaries

- The above is a **residual correction**, not an independently refit *joint TF-IDF+sentiment model*.
- The validation period has already been examined in prior Chapter 2.2 work. These are post-selection exploratory contrasts; bootstrap intervals do not remove selection bias.
- Some train and validation descriptions are identical. The frozen TF-IDF audit reports exact cross-split duplicates. This new analysis does not create new cross-validation folds, so it inherits that limitation.
- No claim about pre-release performance: cached descriptions' historical availability is not established.
- No evidence that negative plot language means a film was disliked.
- Critic-review sentiment Phase 6S differs in both unit (individual critic excerpt versus one description per film) and meaning (evaluative tone versus plot language), so simple agreement percentages across phases are not head-to-head method comparisons.
- Source comparison is not reliable: only eight OMDb plots were selected versus 13,161 TMDb plots.
- These are associations, not causal effects. Previous studies and reports remain frozen.

## Standalone lexical association and baseline tests

To answer the more direct question of whether plot tone is associated with ratings (without TF-IDF), we additionally fit **fixed** ridge regressors using the same four predeclared lexical/length feature sets, train-only fit and validation-only evaluation, against a constant training-mean reference. These are not selected as alternative official forecasters. The script also reports **unadjusted** Pearson and Spearman film-level correlations for TextBlob polarity, TextBlob subjectivity, and VADER compound against each of the four targets, separately in train and validation. No test target is accessed for either comparison.

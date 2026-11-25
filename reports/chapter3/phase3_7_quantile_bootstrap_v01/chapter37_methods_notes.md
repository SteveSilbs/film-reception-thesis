# Chapter 3.7 v0.1 — Post-exploratory quantile-heterogeneity tests

## Selected hypotheses (before this step, not before looking at any data)

- D01: documentary coefficient in conditional Critic Score q90 minus q10.
- G01: release year per decade coefficient in conditional Absolute Gap q90 minus q10.

These two contrasts were recommended based on Chapters 3.4–3.6. Therefore, their
nominal uncertainty intervals and Holm-adjusted p-values are **post-selection
exploratory**, *not* pre-registered confirmatory evidence. No other candidate
contrasts are tested in this phase.

## Frozen specification and data guardrails

Chapter 3.4’s exact source script (SHA256 pinned) builds the same 13,180-film
covariate matrix and category references. All four response variables are checked
against their score definitions; only film release year, MPA, release pattern,
and eligible genuine genre binary indicators enter the quantile specification.
The score inputs and all prior output files are read-only.

## Estimator and uncertainty

The original Chapter 3.4 quantile fits came from statsmodels iterative QuantReg.
This phase refits the two selected outcomes at q10 and q90 using unpenalized
QuantileRegressor solved with SciPy's HiGHS linear program (a non-smoothed
check-loss objective). Comparisons with the original q10/q90 difference are
recorded explicitly. Discrepancies above the declared tolerance are flagged,
never silently labeled exact replication. Discrete outcomes can yield multiple
valid coefficient vectors; exact solver equality is not guaranteed.

For each b=1,...,B, draw 13,180 film indices with replacement; use the SAME
bootstrap frequency weights to refit q10/q90 for Critic Score and Absolute Gap.
Estimate the sampling distribution of the two differences from successful
draws. Report 95% percentile intervals and conservative Bonferroni 97.5%
individual intervals. Approximate two-sided bootstrap-centered tests use
p=(1 + #(|delta_b - delta_obs| >= |delta_obs|))/(B+1); apply Holm correction
across the **two selected** contrasts only. This method avoids relying on a
continuous conditional-density sandwich approximation for rounded score data.

A new row-level film bootstrap is not an external replication. The row-iid
assumption ignores common franchises, studios, correlated reviewer pools,
and historical sampling/selection. The percentile bootstrap and centered
p-values are approximate and finite-B Monte Carlo resolution is reported.
Bootstraps are checkpointed every replicate; --resume verifies source hashes
and settings. Only all-success or >=95% successful draws pass the quality gate.

## Interpretation

This phase tests the equality of two coefficients in a *conditional* quantile
model. A difference does NOT imply an individual film's score changes by this
amount, nor does it prove the documentary effect or a temporal trend is causal.
The four thesis outcomes are algebraically related, and repeated analytic
selection further limits p-value interpretation.

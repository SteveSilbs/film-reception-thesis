# DMC Thesis — Chapter 3 Evidence Synthesis (v0.1)

**Status:** descriptive closeout with unresolved historical parity and inferential limitations.

## Scope and methods

The observational cohort comprises 13,180 unique U.S.-theatrical films, with four algebraically related outcomes: Critic Score, Audience Score, Signed Gap = Audience − Critic, and Absolute Gap = |Signed Gap|. The results describe retrospective Rotten Tomatoes snapshot outcomes. No new models or statistical tests were fitted in this closeout.

## Full-corpus baseline

Chapter 3.1 reported mean Critic Score 59.5043, Audience Score 61.7428, Signed Gap +2.2385, and Absolute Gap 17.0735. Overall, 34.86% of films had Absolute Gap >=20 points and 17.19% had Absolute Gap >=30 points. These are observed-cohort descriptions, not population-representative estimates.

## Film-characteristic adjusted associations

Chapter 3.2 fitted four HC3-robust multivariable OLS models with release year, MPA rating, release pattern and overlapping genre indicators. Model R² values were approximately 0.2165 (Critic), 0.1995 (Audience), 0.1030 (Signed Gap), and 0.0457 (Absolute Gap). Genre/release-pattern associations were present but noncausal. The derived gap outcomes must not be counted as independent replications.

## Robustness of nonlinear historical associations

| Outcome | Linear R² | Spline R² | ΔR² | Evaluated restrictions favoring spline |
|---|---:|---:|---:|---|
| Critic Score | 0.2135 | 0.2326 | +0.0191 | 3/3 |
| Audience Score | 0.1944 | 0.2346 | +0.0403 | 3/3 |
| Signed Gap | 0.1021 | 0.1282 | +0.0262 | 3/3 |
| Absolute Gap | 0.0441 | 0.0488 | +0.0047 | 3/3 |

The fixed-knot spline model improved in-sample R² and AIC for each of three evaluable historical restrictions for every target. The fourth restriction (through 2014) was rank deficient for all four targets, and **does not count as a success**. Fold-deletion historical contrasts and tree-method overlap indicate descriptive stability, not independent statistical replication or temporal causality. Absolute Gap retains under 5% in-sample explained variation even with splines.

## Cross-quantile descriptive candidates

The largest selected differences between conditional q=.90 and q=.10 include:
- Critic Score, genre_documentary: q10 coefficient +45.36, q90 coefficient +11.68, difference -33.68.
- Audience Score, genre_documentary: q10 coefficient +24.67, q90 coefficient +8.28, difference -16.40.
- Signed Gap, genre_documentary: q10 coefficient -2.20, q90 coefficient -22.52, difference -20.32.
- Absolute Gap, genre_documentary: q10 coefficient -1.04, q90 coefficient -11.97, difference -10.93.
- Absolute Gap, release_year_per_decade: q10 coefficient +0.30, q90 coefficient +3.53, difference +3.23.

These comparisons **were not subjected to cross-quantile inferential tests**. Distributional changes might also reflect bounded 0–100 ratings or shifting selection. Treat them as hypotheses, not findings of significantly different quantile effects.

## Creator age and career-stage evidence

Three actor-related stage contrasts had BH-adjusted q <0.05 in each of the original, long-career and composition-adjusted specifications:
- age_stage / Critic Score / young_lt35 vs mid_35_54: primary +1.661 (q=0.01191); stayer +1.631 (q=0.04767); composition-adjusted +1.393 (q=0.03684).
- age_stage / Audience Score / young_lt35 vs mid_35_54: primary +1.384 (q=0.006678); stayer +1.361 (q=0.03987); composition-adjusted +1.102 (q=0.03684).
- observed_career_stage / Audience Score / early_0_9 vs middle_10_19: primary +1.609 (q=0.0001785); stayer +1.799 (q=0.0002931); composition-adjusted +1.336 (q=0.001347).

No Signed Gap or Absolute Gap creator stage contrast was consistently significant after multiplicity correction. Director early-career advantages remain specification-dependent, and writer age/career stage contrasts are not robust. Observed career age means years since first role-specific film *observed in the thesis corpus*, not verified professional experience. Biological age versus tenure is not causally identified.

## Open source and inference issues

1. The old Phase 5L writer early-career Critic/Audience coefficients were verified against original raw files (~+2.780545 / +1.272139), while newer Chapter 3.3 v0.2 results (+2.335390 / +0.920094) still differ. The *cause* of the difference is unresolved; never mark it as an exact replication.
2. Splines and tree permutations report in-sample descriptive model behavior. The tree permutation ranking used two repeats, and the 2014-only rank-deficient restriction was skipped.
3. Quantile heterogeneity has not undergone bootstrap, Wald, or other cross-quantile inferential testing.
4. Multiple prior analytical looks and intertwined outcomes make new statistical patterns exploratory. Significance of an individual contrast should not be treated as a causal or universal career decline.
5. No raw, source-file, legacy Phase 5L, or predictive final-test file was modified during this synthesis.

## Recommendation for next research stage

Treat Chapter 3.1–3.5 as an exploratory evidence synthesis. If the thesis requires confirmation of the proposed distributional effects, pre-specify a narrow set of cross-quantile comparisons (e.g. documentary × Critic Score and release-year × upper Absolute Gap) and evaluate uncertainty in a subsequent explicit sensitivity analysis. Separately audit original versus newer writer-stage model specifications; do not let new modeling erase the source discrepancy.

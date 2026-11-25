# Chapter 3.9 — Distributional Inference Closeout (read-only)

**Classification:** Post-selection exploratory; not independent confirmation, not causal.

**Corpus:** 13,180 unique films. Frozen source SHA-256: `d8365233e31d46ddb00c6f8585092f64aad2a6f05c5ae8068b20ddc642a3aef2`.

## Two previously selected contrasts

| ID | Outcome / term | Q90−Q10 estimate | 95% paired bootstrap CI | Holm p (two selected tests) |
|---|---|---:|---|---:|
| D01 | Critic Score / documentary | -33.682 points | [-37.359, -30.154] | 0.006667 |
| G01 | Absolute Gap / release year per decade | +3.230 points/decade | [+2.607, +3.740] | 0.006667 |

The 299 film-level bootstrap draws include 99 retained from Chapter 3.7. Additional draws improve Monte Carlo resolution; they are not an independent data replication. Both Holm-adjusted p-values sit at the 299-draw resolution floor. P-values control the two *selected* tests, not the original hypothesis discovery process.

## Historical sensitivity

**D01.** The documentary coefficient differs considerably between the lower and upper conditional Critic Score quantiles: -33.68 points. The same-signed contrast ranges from -33.68 to -31.17 across historical restrictions. Under 1980–2018, it changes to -31.17, an attenuation in magnitude of 7.4%. The evidence is **relatively stable in both direction and magnitude**. Score ceilings and differential cohort selection remain possible contributors.

**G01.** For Absolute Gap, the full-sample release-year contrast is +3.23 points per decade between conditional Q90 and Q10. Excluding 2019–2023 lowers the contrast to +2.08 (35.6% attenuation). Restricting to 1980–2018 yields +1.57 (51.4% attenuation). All period point estimates are positive, but **the magnitude is sensitive to recent films**. The period restrictions have no separately computed uncertainty intervals; sign consistency does not show statistical significance in the subsets.

## Thesis-safe interpretation

> Exploratory conditional quantile regression identified two pronounced distributional associations in the retrospective Rotten Tomatoes cohort. Documentary status was much more strongly associated with improved lower-quantile Critic Scores than upper-quantile Critic Scores (Q90−Q10 coefficient difference −33.68 points). This difference remained similar in three historically restricted samples. A release-year association with Absolute Gap was substantially larger at the upper than lower conditional quantile (Q90−Q10 difference +3.23 points per decade); however, restricting the period to 1980–2018 reduced the difference to +1.57 points per decade. Paired film-level bootstrapping with 299 replicates produced 95% intervals excluding zero for both full-cohort contrasts, although the contrasts were chosen after inspecting the same data, and the nominal corrections cover only the two selected tests. The results identify distributional heterogeneity in the observed cohort, not a causal influence of genre, time, or changes in critic–audience disagreement.

## Important constraints

- A 0–100 bounded, integer-valued score scale can produce ceiling/floor effects and nonunique quantile solutions.
- The dataset is a retrospectively observed, selected Rotten Tomatoes snapshot, rather than a random draw of all theatrical releases.
- Films are treated as exchangeable within the paired-row bootstrap; this does not resolve score-update or historical-selection bias.
- The period-restricted fits show point estimates only. They cannot support claims of individually significant restricted-sample effects or equivalence across periods.
- Signed Gap and Absolute Gap derive algebraically from Critic Score and Audience Score.
- The Phase 5L writer early-career coefficient discrepancy remains unresolved: historical originals (+2.780545 Critic, +1.272139 Audience) versus Chapter 3.3 v0.2 (+2.335390, +0.920094). Do not label the writer analysis an exact replication.
- The three consistent actor-stage effects and the 12/12 evaluable spline fit improvements remain part of Chapter 3.6's broader exploratory synthesis, rather than evidence newly tested here.

## Recommendation

**Stop exploratory model proliferation for Chapter 3.** Preserve the present sensitivity results, complete the original-versus-new writer model specification audit, and move to final thesis text, figures, methods, and limitations. Any new confirmatory claim requires genuinely independent data or a prospectively locked evaluation design.

## Provenance

The analysis is a deterministic formatting and QA closeout. It fits **no models and conducts no new statistical tests**. File hashes are recorded in `chapter39_source_manifest.json`.

# Phase 4A Statistical-Results Interpretation Guide

**Purpose:** analytical scaffold only. This is not submission-ready thesis prose. Draft final narrative independently unless the thesis committee has explicitly authorized generative-AI writing within a defined scope.

## Primary directional classification
- Supported wording: the frozen metadata model contains **moderate predictive signal** for whether critics score a film higher, audiences score it higher, or reception is similar.
- Avoid: “the model reliably predicts how any individual movie will be received.”
- Report the locked Phase 2C final-test macro-F1 and its post-primary bootstrap interval; do not replace it with Phase 3B/3C sensitivities.
- Note the asymmetric class error pattern: critic-higher recall is materially stronger than similar-reception and audience-higher recall.

## Continuous score-gap regression
- Supported wording: exact audience-minus-critic gap magnitude is only **modestly predictable** and shows temporal instability.
- Avoid: implying that a roughly 19-point MAE is sufficiently precise for individual-film forecasting.
- When discussing later-year degradation, distinguish descriptive temporal drift from a causal explanation.

## Polarization
- Supported wording: the frozen model has **weak but nonzero discrimination** for polarization.
- The locked 0.50 threshold remains the official Phase 2C result.
- The validation-selected 0.31 threshold is a post-primary transport sensitivity showing that poor positive recall was partly a decision-threshold issue, not evidence of strong underlying discrimination.
- ROC AUC/ranking metrics are unchanged by monotonic recalibration.

## Film characteristics / interpretability
- Use “predictive association,” “importance to the frozen model,” or “carried predictive information.”
- Do not say a feature “caused” critic-audience disagreement.
- The strongest stable primary-model characteristics are those positive and highly ranked in both validation and final-test permutation analyses; MPA rating group, release pattern, documentary status, and English-language status are the clearest examples.

## Temporal generalization
- State that outcome distributions, release patterns, and some feature importances changed over time.
- Do not attribute final-test degradation to one variable alone. Release pattern is noteworthy because it both shifted substantially and remained an important predictor, but Phase 3A/3B did not establish causality.

## Review-support sensitivity
- Supported wording: extreme errors and weaker performance are concentrated among lower archived critic-review-support films.
- Avoid: “more critic reviews cause better prediction.” Filtering also changes the film population.
- Audience-rating support is unavailable, so measurement precision cannot be assessed symmetrically.

## Calibration
- Temperature scaling and binary logistic recalibration improved final-test probability reliability when transported from validation.
- Describe this as a **validation-trained calibration transport sensitivity** because the final estimator was refitted through 2018 after the calibration-source model had been fitted through 2014.
- Calibration improved probability quality; it did not create additional discrimination.

## Population and scope
- The primary experiment uses a **provisional 13,180-film U.S.-theatrical-market population**.
- Do not equate this operational definition with U.S. production nationality.
- A future completed scope adjudication must be a separate versioned reproducibility analysis and cannot silently replace the locked primary experiment.

## Snapshot semantics
- Scores are April-2023 snapshot measurements, not release-week Rotten Tomatoes scores.
- 2023 coverage is partial because the snapshot occurs in April.

## Claim hierarchy
1. **Primary confirmatory result:** locked Phase 2C final-test metrics.
2. **Post-primary descriptive uncertainty/error analysis:** Phase 3A.
3. **Post-primary interpretability and robustness:** Phase 3B.
4. **Post-primary calibration/decision sensitivity:** Phase 3C.
5. **No further model development:** Phase 4A consolidates evidence only.

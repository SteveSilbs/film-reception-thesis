# Phase 3A v0.1 closeout

Phase 3A is closed as the post-primary descriptive/error-analysis handoff.

The authoritative model results remain the locked Phase 2C test metrics. Phase 3A performed zero estimator fits and did not alter model family, features, hyperparameters, class weights, classification thresholds, or calibration. Its bootstrap intervals, subgroup slices, probability bins, drift summaries, high-confidence errors, and residual analyses are descriptive or exploratory.

Key handoff observations recorded before Phase 3B include:

- Primary ±10 reception-direction macro-F1: 0.420171 on 2019–2023, with post-primary bootstrap 95% interval 0.397888–0.441668.
- Primary errors are asymmetric: the frozen model overpredicts `critic_higher`, while recall is much lower for `similar_reception` and `audience_higher`.
- Validation-to-test outcome drift is substantial: audience scores increased more than critic scores and the mean audience-minus-critic gap moved toward audiences.
- The largest non-structural predictor distribution shift is the TMDB U.S. release pattern: limited-only films became much more common in 2019–2023.
- Score-gap regression degraded materially and shows increasingly negative predicted-minus-actual bias, especially in 2022–2023.
- Polarization discrimination remains weak; the locked 0.5-threshold classifier has very low positive-class recall.

These observations motivate Phase 3B figures and explicitly post-primary sensitivity/interpretability analyses. They do not permit a second primary model-selection cycle.

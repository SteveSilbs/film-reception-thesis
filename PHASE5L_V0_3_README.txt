PHASE 5L v0.3 — WITHIN-PERSON CREATOR AGE INFERENCE
===================================================

Purpose
-------
Test whether films associated with the same creator receive different critic or
audience scores at different age stages, while controlling for release-year
fixed effects.

This is the first inferential phase of Phase 5L.

Primary sample
--------------
Only creator-role units satisfying the Phase 5L v0.1 frozen primary support rule:
- >= 5 role-specific films
- >= 10 observed career years
- >= 2 age bands

Roles are analyzed separately:
- actor
- director
- writer

Primary outcomes
----------------
- critic_score
- audience_score

Primary specification
---------------------
For each role x outcome:

    reception ~ age-band indicators + creator fixed effects + release-year fixed effects

The full age-band model uses 40-44 as the reference category.

A predeclared three-stage model is also estimated:

    young:   <35
    midlife: 35-54  [REFERENCE]
    older:   55+

This produces direct "young vs midlife" and "older vs midlife" estimates.

Covariance
----------
Two-way cluster-robust standard errors:
- creator
- film

This accounts for repeated films within creators and the fact that multiple
creators can be attached to the same film.

Age-period-cohort guardrail
---------------------------
No unrestricted linear age coefficient is estimated or interpreted in the
creator-FE + release-year-FE model because:

    age = release_year - birth_year

and creator fixed effects absorb time-invariant birth cohort. The phase instead
uses predeclared nonlinear age-stage contrasts.

Multiplicity
------------
- Full age-band coefficients: Benjamini-Hochberg FDR across all primary
  actor/director/writer x critic/audience band coefficients.
- Three-stage coefficients: Benjamini-Hochberg FDR across all primary young/older
  contrasts.
- Six full-band omnibus tests: Holm adjustment.

Interpretation
--------------
The estimates are WITHIN-CREATOR ASSOCIATIONS conditional on release year.
They are not causal effects of biological aging.

For actors in particular, film-level Rotten Tomatoes reception must not be
described as direct acting-performance quality.

Prerequisites
-------------
Phase 5L v0.1 and v0.2 must both be frozen and their hash manifests must verify.

Run
---
    python scripts/build_phase5l_creator_age_inference_v03.py
    python -m pytest tests/test_phase5l_v03.py -q
    python scripts/verify_phase5l_v03_outputs.py

Review
------
    reports/phase5l/phase5l_v03_age_stage_fe_coefficients.csv
    reports/phase5l/phase5l_v03_age_band_fe_coefficients.csv
    reports/phase5l/phase5l_v03_age_band_omnibus_tests.csv
    reports/phase5l/phase5l_v03_model_diagnostics.csv
    reports/phase5l/phase5l_v03_estimand_support.csv
    reports/phase5l/phase5l_v03_summary.json

No Phase 5K files are modified.

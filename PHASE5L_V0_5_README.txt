PHASE 5L v0.5 — SURVIVORSHIP AND CAREER-AGE SENSITIVITY
========================================================

Purpose
-------
Test whether the Phase 5L age/reception findings persist under two alternative
explanations:

1. Survivorship / selective career continuation
2. Career experience rather than chronological age

A. Survivorship sensitivity
---------------------------
Restrict to the Phase 5L v0.1 PREDECLARED "stayer" sample:
- >= 8 role-specific films
- >= 15 observed years
- >= 3 age bands

Then re-estimate the three-stage chronological-age model:
- young <35
- midlife 35-54 [reference]
- older 55+

with:
- creator fixed effects
- release-year fixed effects
- two-way clustered SEs by creator and film

If the earlier chronological-age pattern disappears in this restricted sample,
selective career survival is a plausible explanation.

B. Career-age sensitivity
-------------------------
Replace chronological age with years since first observed role-specific film:

- early career: 0-9 years
- middle career: 10-19 years [reference]
- late career: 20+ years

Use the Phase 5L v0.1 primary-supported creators and the same:
- creator fixed effects
- release-year fixed effects
- two-way clustered SEs by creator and film

This asks whether reception changes with accumulated career experience rather
than biological age.

Multiplicity
------------
- 12 coefficients in each sensitivity family: Benjamini-Hochberg FDR.
- 6 omnibus tests within each family: Holm adjustment.

Interpretation
--------------
These remain within-creator associations, not causal biological-aging effects.

For actors, film reception is not direct acting-performance quality.

Run
---
    python scripts/build_phase5l_survivorship_career_age_v05.py
    python -m pytest tests/test_phase5l_v05.py -q
    python scripts/verify_phase5l_v05_outputs.py

No Phase 5K files are modified.

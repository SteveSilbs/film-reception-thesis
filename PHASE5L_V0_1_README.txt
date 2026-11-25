PHASE 5L v0.1 — CREATOR AGE DESIGN/SUPPORT FREEZE
================================================

Purpose
-------
Open a new, outcome-blind thesis branch asking whether films associated with
actors, directors, and writers are received differently across creators' ages.

This phase DOES NOT load Rotten Tomatoes critic scores, audience scores, score
gaps, or any other reception outcome. Its purpose is to establish whether the
existing film/person backbone contains adequate birth-year and within-person age
support before any reception model is specified or executed.

Frozen v0.1 design
------------------
Roles are analyzed separately:
- actor (IMDb actor/actress/cast-type credits)
- director
- writer

Chronological age:
    release_year - IMDb birth_year

Because IMDb name.basics generally provides birth year rather than exact date,
age is treated as approximately +/- 1 year.

Primary age bands:
    <25, 25-29, 30-34, 35-39, 40-44, 45-49,
    50-54, 55-59, 60-64, 65-69, 70+

Primary creator support:
- >= 5 role-specific films
- >= 10 observed calendar years from first to last role-specific film
- >= 2 distinct age bands

Predeclared "career stayer" sensitivity support:
- >= 8 role-specific films
- >= 15 observed calendar years
- >= 3 distinct age bands

Important identification guardrail
----------------------------------
Do not interpret a naive linear age coefficient from a model with both creator
fixed effects and release-year fixed effects. Chronological age satisfies:

    age = release_year - birth_year

so exact linear age, period, and cohort components are not separately identified
under creator fixed effects. Later phases should use predeclared age stages /
nonlinear contrasts, career-age analyses, and sensitivity designs rather than
claiming an unrestricted linear causal aging coefficient.

Install
-------
Copy the bundle contents into the repository root, preserving paths.

Run
---
From the repository root with .venv active:

    python scripts/build_phase5l_creator_age_design_freeze_v01.py

Then:

    python -m pytest tests/test_phase5l.py -q

Then:

    python scripts/verify_phase5l_v01_outputs.py

Review before any outcome analysis:
- reports/phase5l/phase5l_v01_role_support_summary.csv
- reports/phase5l/phase5l_v01_age_band_support.csv
- reports/phase5l/phase5l_v01_birth_year_coverage.csv
- reports/phase5l/phase5l_v01_input_schema_audit.json
- reports/phase5l/phase5l_v01_summary.json

Stop conditions
---------------
Do NOT proceed to v0.2 if:
- the role/category field is ambiguous;
- the film-key join has weak overlap;
- birth-year coverage is poor for a target role;
- primary support is too sparse across age bands;
- any reception/outcome field appears in the v0.1 bridge.

No Phase 5K files are modified by this package.

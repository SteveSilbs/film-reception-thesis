PHASE 5M v1.8 — OBSERVED PROJECT-MIX SENSITIVITY
=================================================

Purpose
-------
Phase 5M v1.7 froze an outcome-blind project-composition sensitivity after the
v1.6 complete-window replication.

v1.8 executes the frozen question:

    Does the novice-versus-established film-reception association persist after
    controlling for observed differences in the kinds of projects creators make
    at different professional stages?

The analysis is observational.

It is NOT a causal mediation analysis.

Upstream integrity
------------------
v1.8 verifies:
    Phase 5M v1.7 output hashes
    Phase 5L v0.2 reception-bridge hashes

The v1.7 frozen project-mix feature specification is used without outcome-based
feature selection.

Core project-mix block
----------------------
GENRE
    all frozen multi-label genre indicators

RUNTIME
    frozen outcome-blind standardized runtime
    runtime_z
    runtime_z squared

LANGUAGE
    language_english
    language_missing

MPA RATING
    frozen mpa_rating_group indicators, including a missing category

TEAM SIZE
    director_count
    writer_count
    principal_cast_count

Extended project-mix block
--------------------------
Adds:
    frozen top-25 distributor group + OTHER + MISSING
    log1p(production_company_count)
    production_company_count missing indicator

No budget control is inferred.

No title-based or otherwise inferred franchise/sequel control is created.

Exact-same-sample comparison
----------------------------
For every role x outcome, v1.8 first fits a BASE model on the exact rows used by
the adjusted model.

CORE SAME-SAMPLE BASE:

    Reception
        ~ Novice
        + Veteran
        + chronological 5-year AgeBand
        + Creator FE
        + ReleaseYear FE

CORE ADJUSTED:

    Reception
        ~ Novice
        + Veteran
        + chronological 5-year AgeBand
        + CoreProjectMix
        + Creator FE
        + ReleaseYear FE

EXTENDED SAME-SAMPLE BASE:

    the same base specification,
    fit on the exact rows used by the extended model

EXTENDED ADJUSTED:

    Reception
        ~ Novice
        + Veteran
        + chronological 5-year AgeBand
        + ExtendedProjectMix
        + Creator FE
        + ReleaseYear FE

Established is the experience-stage reference.

Inference
---------
All reception models use:
    creator fixed effects
    release-year fixed effects
    two-way creator + film clustered covariance

CORE multiplicity:
    BH across the six role x critic/audience novice coefficients.

EXTENDED multiplicity:
    BH across all role x outcome cells authorized by v1.7.
    v1.7 authorized actor, director, and writer, so this should be six cells.

Coefficient change
------------------
For each adjusted model v1.8 reports:

    adjusted coefficient - same-sample base coefficient

and:

    100 * (base - adjusted) / |base|

as descriptive percent attenuation.

These changes are NOT separately tested.

A positive attenuation percentage means the novice coefficient became smaller
in magnitude in the usual positive-base case.

A negative percentage means the adjusted novice coefficient became larger.

If a sign reversal occurs, the attenuation value may exceed 100%; the raw base
and adjusted coefficients must then govern interpretation.

Interpretation
--------------
If the novice coefficient attenuates materially:

    observed contemporaneous project composition statistically accounts for
    part of the novice/established reception association.

Do NOT write:
    project mix mediates the effect of experience.

Project characteristics can themselves be consequences of professional stage.

If the novice coefficient persists:

    the observed frozen project-mix measures do not explain away the
    novice/established association under this specification.

Do NOT write:
    project mix has been ruled out.

Still unmeasured include:
    budget
    validated franchise/sequel status
    marketing
    release scale
    collaborator quality
    other project attributes

Actor boundary
--------------
Rotten Tomatoes scores measure film reception, not individual acting quality.

Run
---
    python scripts/build_phase5m_project_mix_sensitivity_v18.py
    python -m pytest tests/test_phase5m_v18.py -q
    python scripts/verify_phase5m_v18_outputs.py

Primary outputs
---------------
    reports/phase5m/phase5m_v18_core_project_mix_coefficients.csv
    reports/phase5m/phase5m_v18_extended_project_mix_coefficients.csv
    reports/phase5m/phase5m_v18_novice_focal_comparison.csv
    reports/phase5m/phase5m_v18_summary.json

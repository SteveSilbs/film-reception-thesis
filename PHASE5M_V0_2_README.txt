PHASE 5M v0.2 — LATE-STARTER TRUE-CAREER FALSIFICATION
=======================================================

Purpose
-------
Phase 5M v0.1.1 reconstructed role-specific qualifying movie debut years without
opening reception outcomes. It found substantial left truncation in the original
DMC-observed career-age variable and pre-authorized actor, director, and writer
late-starter tests.

This v0.2 phase reopens critic/audience outcomes only after that design freeze.

Primary falsification
---------------------
Late starter:
    reconstructed debut age >=35

True career stages:
    early  = 0-9 years after reconstructed role debut
    middle = 10-19 years [reference]
    late   = 20+ years

For each role x outcome:

    reception ~ career-stage indicators + creator FE + release-year FE

with two-way cluster-robust SEs by creator and film.

The focal coefficient is:
    EARLY minus MIDDLE

Roles:
    actor, director, writer

Outcomes:
    critic_score, audience_score

Multiplicity:
    the six focal early-vs-middle tests are controlled with Benjamini-Hochberg FDR.

Strict sensitivity
------------------
Repeat the same model only for late starters with:
    >=2 films in early career
    >=2 films in middle career

Very-late sensitivity
---------------------
Debut age >=40 is run only for roles whose v0.1.1 outcome-blind support audit
pre-authorized it. No role can be added after viewing reception results.

Interaction test
----------------
Among the broader primary-supported sample with valid reconstructed debut age and
both early/middle career support:

    early
    late
    early x late_starter
    late x late_starter
    + creator FE
    + release-year FE

The focal interaction asks whether the early-vs-middle career contrast differs
between creators debuting at >=35 and those debuting at <=34.

Interpretation boundary
-----------------------
A positive early-vs-middle effect among creators who did not begin until age 35+
contradicts a SIMPLE "the advantage exists because creators are under 35" law.

It does NOT, by itself, prove that professional stage rather than biological
aging is causal. Within any individual, career progression and chronological
aging still move forward together. A later Phase 5M analysis can condition
career-stage contrasts on overlapping chronological-age bands and use matched
late-vs-early entrant comparisons to push that separation further.

For actors, Rotten Tomatoes film reception is not direct acting-performance
quality, and the reconstructed actor debut is earliest observed IMDb PRINCIPAL
movie acting credit rather than guaranteed first-ever acting work.

Run
---
    python scripts/build_phase5m_late_starter_falsification_v02.py
    python -m pytest tests/test_phase5m_v02.py -q
    python scripts/verify_phase5m_v02_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v02_late_starter_fe_coefficients.csv
    reports/phase5m/phase5m_v02_late_starter_strict_fe_coefficients.csv
    reports/phase5m/phase5m_v02_career_stage_late_starter_interactions.csv
    reports/phase5m/phase5m_v02_support_audit.csv
    reports/phase5m/phase5m_v02_summary.json
    reports/figures/phase5m/phase5m_v02_late_starter_early_vs_middle_forest.png
    reports/figures/phase5m/phase5m_v02_late_starter_interaction_forest.png

No Phase 5L or Phase 5K analytical results are modified.

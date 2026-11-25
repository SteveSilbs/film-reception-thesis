PHASE 5M v0.1.1 — TRUE-DEBUT RECONSTRUCTION + LATE-STARTER FALSIFICATION FREEZE
=============================================================================

Purpose
-------
Phase 5L found that "earlier professional trajectory" is a more defensible
general interpretation than a simple biological-age law. Phase 5M begins by
testing the most important vulnerability in that conclusion: Phase 5L career
age was measured from the first OBSERVED DMC role-film, not necessarily the
creator's actual earlier film career.

This v0.1 phase is outcome-blind. It:
1. reconstructs the earliest qualifying IMDb feature-film credit by person-role;
2. recalculates career age relative to that reconstructed debut;
3. quantifies left truncation in the original DMC career-age measure;
4. measures how many person-film rows change early/middle/late career stage;
5. freezes the late-starter falsification design BEFORE critic/audience scores
   are reopened.

IMDb debut definitions
----------------------
Qualifying titles are IMDb titleType == "movie" with valid startYear through 2023.

Director:
    earliest qualifying title.crew directors credit

Writer:
    earliest qualifying title.crew writers credit

Actor:
    earliest qualifying title.principals actor/actress credit

IMPORTANT ACTOR LIMITATION:
IMDb title.principals is a PRINCIPAL-credit table rather than an exhaustive
acting filmography. Therefore the actor variable is correctly described as
"earliest observed IMDb principal movie acting credit", not a guaranteed first
ever acting job. Director/writer debut reconstruction is stronger because
title.crew is the role-specific source used for those title-level credits.

True career age
---------------
    true_career_age = DMC film release year - reconstructed IMDb role debut year

Stages:
    early  = years 0-9
    middle = years 10-19
    late   = years 20+

Late-starter groups
-------------------
    early entrant:   debut age <=25
    typical entrant: debut age 26-34
    late starter:    debut age >=35
    very late:       debut age >=40  [predeclared sensitivity]

Frozen v0.2 falsification
-------------------------
Primary falsification:

Among creators who begin their qualifying role-specific movie career at age 35
or older and who have both early-career and middle-career DMC observations,
estimate:

    reception ~ true career stage + creator FE + release-year FE

The focal contrast is:

    early true career (0-9 years) versus middle true career (10-19 years)

Run separately for actor, director, writer and for critic/audience reception,
with two-way clustered standard errors by creator and film.

Why this is a falsification of a simple biological-youth law:
A creator beginning at age >=35 is already outside the Phase 5L "young <35"
stage. If that creator's first 0-9 professional years still outperform years
10-19, an early-career advantage cannot be explained solely by being under 35.

Secondary frozen test:
Use the broader eligible sample to estimate a career-stage x late-starter
interaction. A very-late-starter >=40 analysis is authorized only when at least
50 eligible creator clusters exist for the role.

Minimum role-specific late-starter sample:
50 creator clusters. Roles below this support threshold will be reported as
underpowered/not authorized rather than pooled opportunistically after outcomes
are viewed.

Run
---
From the repository root with .venv active:

    python scripts/build_phase5m_true_debut_design_freeze_v01.py

Then:

    python -m pytest tests/test_phase5m_v01.py -q

Then:

    python scripts/verify_phase5m_v01_outputs.py

The IMDb scan may take several minutes because title.basics, title.principals,
and title.crew are streamed across the full frozen local snapshots.

Review
------
    reports/phase5m/phase5m_v01_debut_coverage_by_role.csv
    reports/phase5m/phase5m_v01_left_truncation_audit.csv
    reports/phase5m/phase5m_v01_career_stage_reclassification.csv
    reports/phase5m/phase5m_v01_late_starter_support.csv
    reports/phase5m/phase5m_v01_summary.json

Stop conditions
---------------
Do NOT open reception outcomes in Phase 5M v0.2 if:
- source identity is ambiguous;
- any reconstructed debut falls after the first DMC role-film;
- debut coverage is inadequate;
- a role has fewer than 50 late-starter creator clusters with both early and
  middle true-career observations.

No Phase 5L or Phase 5K results are modified.


v0.1.1 source-year reconciliation hotfix
----------------------------------------
The initial v0.1 run correctly failed closed when a small set of reconstructed
IMDb debut years fell after the first already-frozen DMC role-film year.

The v0.1.1 policy is deliberately narrow and outcome-blind:
- preserve the raw IMDb reconstructed debut year;
- if IMDb debut is exactly one year later than the first DMC role-film year,
  use the DMC year as the effective debut year and record the row in a conflict
  audit;
- any positive discrepancy greater than one year remains a hard failure.

Rationale:
The DMC person-film-role bridge is itself evidence that the person had that role
on a qualifying corpus film. A one-calendar-year mismatch can arise from
different title/release-year conventions. The hotfix does not silently discard
the IMDb value and does not permit arbitrary reconciliation.

New audit:
    reports/phase5m/phase5m_v011_debut_year_conflict_audit.csv

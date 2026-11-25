PHASE 5L v0.4 — PERSONAL-BEST / YOUTHFUL-PEAK ANALYSIS
======================================================

Purpose
-------
Test the intuitive hypothesis:

    "Do creators disproportionately make their best-received work while young?"

The analysis is opportunity-adjusted within creator. It does not compare a
25-year-old creator with a different 65-year-old creator.

Sample
------
Phase 5L v0.1 primary-supported creator-role units, further requiring:
- >= 5 valid films for the outcome
- >= 2 observed age bands

Roles:
- actor
- director
- writer

Outcomes:
- critic score
- audience score

Age stages
----------
Young:   <35
Midlife: 35-54
Older:   55+

Tie handling
------------
Rotten Tomatoes scores are integer-valued, so personal-best ties are common.

This phase NEVER selects the earliest tied maximum. Instead, if m films share
the creator's maximum score, each receives 1/m of that creator's personal-best
weight.

Opportunity null
----------------
Within each creator-role-outcome, keep fixed:
- the creator
- all observed films
- the observed film ages/stages
- the score multiset
- the number of tied maximum films

Under the null, score positions are exchangeable over those observed film-age
slots. Thus, if m films tie for the maximum among n films, the maximum positions
are a uniformly random subset of m of the n film slots.

Primary stage tests
-------------------
For each creator, compare:

    observed fractional personal-best share in YOUNG
    minus
    fraction of all that creator's films made while YOUNG

and likewise for OLDER.

These creator-level excess shares are averaged with equal creator weight.

The randomization-null variance is available exactly from the hypergeometric
distribution; therefore Monte Carlo permutations are not required merely to
estimate null moments.

Mean best-age test
------------------
For each creator:

    mean age of tied personal-best films
    minus
    mean age of all observed films

The exact finite-population null variance is calculated under random placement
of the tied maximum slots.

Multiplicity
------------
- 12 primary stage tests (3 roles x 2 outcomes x young/older):
  Benjamini-Hochberg FDR.
- 6 mean-best-age tests:
  Holm adjustment.

Interpretation
--------------
A youthful-peak result requires evidence that personal-best work is concentrated
in the young stage BEYOND the creator's own opportunity to make films while young.

This is still an association with film reception, not a causal biological-aging
effect.

For actors, film reception is not direct measurement of acting-performance
quality.

Prerequisites
-------------
Freeze and verify Phase 5L v0.1, v0.2, and v0.3 before running.

Run
---
    python scripts/build_phase5l_personal_best_v04.py
    python -m pytest tests/test_phase5l_v04.py -q
    python scripts/verify_phase5l_v04_outputs.py

Review
------
    reports/phase5l/phase5l_v04_personal_best_stage_excess_tests.csv
    reports/phase5l/phase5l_v04_personal_best_mean_age_tests.csv
    reports/phase5l/phase5l_v04_personal_best_support_audit.csv
    reports/phase5l/phase5l_v04_summary.json

No Phase 5K files are modified.

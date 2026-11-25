PHASE 5M v0.4.1 — ACCUMULATED-EXPERIENCE CROSS-CLOCK INFERENCE
==============================================================

Background
----------
Phase 5M v0.3 reconstructed an OUTCOME-BLIND professional-experience clock:

    novice      = 0-4 prior qualifying same-role movie credits
    established = 5-14 prior qualifying movie credits
    veteran     = 15+ prior qualifying movie credits

All three roles cleared the frozen support gates, including the demanding
same-creator / same-five-year-biological-age-band sensitivity.

This phase reopens critic/audience reception only after that freeze.

Primary question
----------------
Does reception vary with accumulated movie experience after controlling broad
chronological age, calendar period, and stable creator characteristics?

Primary model
-------------
For actor, director, writer x critic/audience:

    reception
        ~ novice + veteran
        + five-year chronological-age-band indicators
        + creator FE
        + release-year FE

Reference experience stage:
    established (5-14 prior movies)

Focal contrast:
    NOVICE (0-4) minus ESTABLISHED (5-14)

Standard errors:
    two-way clustered by creator and film

Multiplicity:
    Benjamini-Hochberg FDR across the six focal novice-vs-established tests.

Joint cross-clock model
-----------------------
Add reconstructed true-career-year stage:

    reception
        ~ experience stage
        + true-career stage
        + five-year age-band controls
        + creator FE
        + release-year FE

True-career reference:
    middle career (10-19 elapsed years)

This asks whether accumulated prior-film experience retains a reception
association after accounting for elapsed professional years.

It does NOT constitute a formal "which clock wins" predictive comparison.
Such a superiority claim requires a separately frozen held-out model-comparison
phase.

Late-starter sensitivity
------------------------
Repeat the primary experience model among reconstructed debut-age >=35 creators,
only for roles pre-authorized by Phase 5M v0.3's outcome-blind support audit.

Local same-age-band sensitivity
-------------------------------
This is the strongest age-separation design in v0.4.

Keep only creator x five-year chronological-age-band cells containing BOTH:
    - at least one novice film
    - at least one established film

Then estimate the experience contrast while absorbing:
    - creator x age-band FE
    - release-year FE

Thus the novice/established contrast is identified within the same creator and
the same broad biological-age interval.

Interpretive boundary
---------------------
If the novice-vs-established contrast persists in the local same-age-band model,
a simple biological-age-only explanation becomes substantially less plausible.

However:
- it is still observational;
- novice films usually occur earlier than established films even within a
  five-year age band;
- selection into continued film work remains possible;
- project mix may change with experience;
- for actors, IMDb title.principals measures PRINCIPAL movie credits rather than
  an exhaustive acting filmography.

Therefore no causal "experience makes creators worse/better" claim is permitted.

Run
---
    python scripts/build_phase5m_experience_cross_clock_v04.py
    python -m pytest tests/test_phase5m_v04.py -q
    python scripts/verify_phase5m_v04_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v04_primary_experience_fe_coefficients.csv
    reports/phase5m/phase5m_v04_joint_experience_truecareer_coefficients.csv
    reports/phase5m/phase5m_v04_late_starter_experience_coefficients.csv
    reports/phase5m/phase5m_v04_local_same_age_band_coefficients.csv
    reports/phase5m/phase5m_v04_support_audit.csv
    reports/phase5m/phase5m_v04_summary.json

Figures
-------
    reports/figures/phase5m/phase5m_v04_primary_experience_forest.png
    reports/figures/phase5m/phase5m_v04_local_same_age_band_forest.png
    reports/figures/phase5m/phase5m_v04_cross_clock_design_comparison.png

No Phase 5L or earlier Phase 5M results are modified.


v0.4.1 computational convergence hotfix
----------------------------------------
The initial v0.4 execution reached the predeclared local same-creator/same-age-
band sensitivity but its alternating fixed-effect demeaning algorithm had not
reached the original 1e-10 convergence tolerance by the 1,000-iteration ceiling.
The last maximum update was 3.585e-08.

The v0.4.1 correction changes ONLY:
    demean_max_iter: 1,000 -> 10,000

It does NOT change:
- the 1e-10 convergence tolerance;
- any sample definition;
- experience-stage thresholds;
- chronological-age bands;
- true-career-stage thresholds;
- creator or release-year fixed effects;
- creator x age-band fixed effects in the local sensitivity;
- outcome definitions;
- target coefficients;
- clustering;
- multiplicity correction;
- interpretation rules.

The first failed v0.4 run did not complete and did not write a valid output set.
v0.4.1 outputs use the phase5m_v041_* prefix for provenance clarity.

This is a computational convergence hotfix after outcome reopening, not a
post-result analytical retuning.

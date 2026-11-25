PHASE 5M v1.1 — LAGGED IPCW SURVIVORSHIP-SENSITIVITY DESIGN FREEZE
==================================================================

Why this phase is authorized
----------------------------
Phase 5M v1.0 found multiplicity-robust selective continuation for ALL SIX
role x reception-source models.

Per +1 SD higher current-film reception, five-year continuation increased by:
    Actor critic:      +0.259 pp
    Actor audience:    +0.205 pp
    Director critic:   +2.894 pp
    Director audience: +1.890 pp
    Writer critic:     +2.248 pp
    Writer audience:   +2.447 pp

All six survived BH correction, and all six remained positive and significant
in the predeclared age-adjusted and true-career-adjusted sensitivities.

The v0.9 gate therefore authorizes an IPCW sensitivity.

v1.1 does NOT perform that sensitivity. It freezes it first.

Why the IPCW design is lagged
-----------------------------
A naive design could use a film's reception to predict its own probability of
continuation and then apply that weight to the SAME film's reception outcome.

That would be temporally incoherent.

Instead, v1.1 defines:

    PRIOR DMC YEAR t:
        reception_t
        continuation within 5 years after t

    CURRENT DMC YEAR t+k:
        reception outcome to be reweighted

where:
    k is 1 through 5 years,
    t is the immediately preceding DISTINCT DMC release year for that creator-role.

Thus the selection predictor always precedes the weighted reception outcome.

Same-year films are never ordered.

Why the selection-model unit is creator-role-year
--------------------------------------------------
The five-year continuation event is identical for all DMC films by the same
creator-role in the same calendar year.

Duplicating that event once per film would give creator-years containing more
films excessive influence in the continuation probability model.

Therefore the future selection model is fitted on exactly ONE ROW per:
    creator x role x calendar year.

If a prior year has multiple DMC films, its critic or audience reception input
will be the mean release-year-standardized reception for that creator-role-year.

Why this is ONE-STEP rather than cumulative IPCW
------------------------------------------------
The five-year continuation windows overlap.

For example:
    a 2005 risk window covers 2006-2010
    a 2007 risk window covers 2008-2012

Multiplying these probabilities as though they represented independent
sequential survival intervals would double-count overlapping future periods.

Therefore v1.2 will use the stabilized weight from the immediately preceding
eligible DMC year only.

This is explicitly:
    a one-step lagged continuation-weighted sensitivity

NOT:
    a full marginal structural survival model.

Structural target
-----------------
A current DMC film is eligible for the primary weighted sensitivity only if:

1. the creator-role has an immediately preceding distinct DMC year;
2. that prior DMC year is <=2018, so five-year continuation is fully observed;
3. the current DMC year occurs 1-5 years after the prior DMC year;
4. the prior year has continue_within_5y == 1;
5. the creator has both novice and established CURRENT target observations.

All films in the same current creator-role-year receive the same lagged weight.

Frozen stabilized weights
-------------------------
Separate selection models for:
    actor critic
    actor audience
    director critic
    director audience
    writer critic
    writer audience

DENOMINATOR
    prior ContinueWithin5Y
        ~ prior-year mean ReceptionZ
        + prior ExperienceStage
        + prior AgeBand
        + prior TrueCareerStage
        + Creator FE
        + PriorReleaseYear FE

NUMERATOR
    prior ContinueWithin5Y
        ~ prior ExperienceStage
        + prior AgeBand
        + prior TrueCareerStage
        + Creator FE
        + PriorReleaseYear FE

Estimator:
    linear probability model

The future v1.2 code will explicitly recover fitted probabilities from these
fixed-effect models.

Because an LPM can leave [0,1], both numerator and denominator predictions are
clipped at:
    0.01
    0.99

For a continuing prior risk year:

    stabilized weight = P_num(continue) / P_den(continue)

Primary truncation:
    role/source-specific 1st and 99th percentiles

Sensitivity:
    role/source-specific 5th and 95th percentiles

Positivity / stability diagnostics
----------------------------------
v1.2 must report:
- numerator and denominator prediction ranges before clipping;
- proportion clipped;
- raw weight min / p01 / median / p99 / max;
- truncated weight range;
- effective sample size;
- ESS / nominal-row ratio.

Interpretive warnings are mandatory if:
    >10% of denominator predictions require clipping
OR
    primary weighted ESS <50% of nominal rows
OR
    raw p99 weight >10.

Frozen weighted reception model
-------------------------------
For each role and corresponding reception source:

    Current ReceptionZ
        ~ Novice
        + Veteran
        + current AgeBand controls
        + Creator FE
        + ReleaseYear FE

Reference:
    Established

Estimate on the EXACT lagged-IPCW eligible target sample in three ways:

1. unweighted matched-sample OLS;
2. primary 1/99 truncated stabilized IPCW WLS;
3. 5/95 truncated IPCW WLS sensitivity.

SEs:
    two-way clustered by creator + film.

Primary weighted novice coefficients:
    BH across six role x outcome tests.

The same matched-sample UNWEIGHTED novice coefficients also form a separate
six-test BH family.

Required comparison
-------------------
The v1.2 interpretation must distinguish:

A. original Phase 5M v0.4 result;
B. unweighted result on the narrower lagged-IPCW target;
C. 1/99 weighted result on that exact same target;
D. 5/95 weighted sensitivity on that same target.

This prevents sample restriction from being mistaken for a weighting effect.

Expected survivorship direction
-------------------------------
If selective continuation causes later-stage samples to contain unusually
strong survivors, established-stage reception is biased upward.

Removing some of that selection should, in principle, make:

    Novice - Established reception

MORE POSITIVE after weighting.

That directional expectation is diagnostic, not guaranteed.

Interpretation boundary
-----------------------
Even a large weighted change does not establish a causal life-cycle effect.

The sensitivity assumes the fitted continuation model captures relevant
measured selection. Unmeasured determinants of both continuation and future
reception may remain.

The procedure is not a full marginal structural model because its 5-year risk
windows overlap and the primary design deliberately avoids multiplying them.

For actors, both continuation and reception remain film-level constructs:
continuation means another IMDb PRINCIPAL movie acting credit, and Rotten
Tomatoes film reception is not an acting-quality measure.

Run
---
    python scripts/build_phase5m_ipcw_freeze_v11.py
    python -m pytest tests/test_phase5m_v11.py -q
    python scripts/verify_phase5m_v11_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v11_lagged_ipcw_target_bridge.csv.gz
    reports/phase5m/phase5m_v11_selection_year_bridge.csv.gz
    reports/phase5m/phase5m_v11_ipcw_support_audit.csv
    reports/phase5m/phase5m_v11_lag_structure_audit.csv
    reports/phase5m/phase5m_v11_summary.json

No critic/audience reception value is read in v1.1.
No selection weight is fitted in v1.1.
No weighted trajectory is estimated in v1.1.

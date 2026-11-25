PHASE 5M v1.0 — RECEPTION-DEPENDENT CONTINUATION / SURVIVORSHIP INFERENCE
=========================================================================

Background
----------
Phase 5M v0.9 built the future-continuation outcome without loading reception.

All three roles cleared the predeclared support gate for the five-year primary:
    Actor:    41,128 rows; 1,012 within-creator continuation switchers
    Director:  4,138 rows;   277 switchers
    Writer:    5,106 rows;   475 switchers

This phase now joins the already-frozen Phase 5L release-year-standardized
critic/audience scores and executes the v0.9 model family.

Primary question
----------------
Within the same creator:

    after one of their better-received films,
    are they more likely to have another qualifying same-role movie credit
    within five years?

Outcome:
    continue_within_5y

Reception predictor:
    critic_score_year_z
or
    audience_score_year_z

Primary model
-------------
For each role x reception source:

    ContinueWithin5Y
        ~ ReceptionZ
        + Novice
        + Veteran
        + Creator FE
        + ReleaseYear FE

Experience reference:
    Established (5-14 prior qualifying movies)

Estimator:
    linear probability model

SEs:
    two-way clustered by creator and film

Focal estimand
--------------
The ReceptionZ coefficient is reported as:

    percentage-point change in five-year continuation probability
    associated with a +1 SD higher current-film reception score.

Because ReceptionZ is standardized within release year, the focal contrast is
already relative to the contemporaneous reception distribution.

Multiplicity:
    six role x reception-source focal coefficients
    controlled with Benjamini-Hochberg FDR.

Why creator fixed effects matter
--------------------------------
Creator FE make the focal comparison within-person.

The model asks whether a creator is relatively more likely to appear in another
qualifying movie after one of their own better-received films than after one of
their own weaker-received films.

Stable person-level factors are absorbed.

Release-year FE absorb broad historical differences in continuation opportunity.

Three-year sensitivity
----------------------
Repeat the same specification using:

    continue_within_3y

with the pre-frozen index-year censoring boundary through 2020.

Age-adjusted sensitivity
------------------------
Repeat the five-year model adding the frozen 5-year chronological age-band
indicators.

This asks whether any reception-dependent continuation association survives
broad age-stage adjustment.

True-career-stage sensitivity
-----------------------------
Repeat the five-year model adding:

    early career
    late career

with middle true-career years 10-19 as reference.

Experience-stage interaction
----------------------------
For each role x reception source:

    ContinueWithin5Y
        ~ ReceptionZ
        + Novice
        + Veteran
        + ReceptionZ x Novice
        + ReceptionZ x Veteran
        + Creator FE
        + ReleaseYear FE

The two interaction coefficients ask whether reception-dependent continuation
is stronger or weaker in novice/veteran stages than in the established stage.

The 12 interaction terms:
    3 roles x 2 reception sources x 2 interactions

form one BH family.

Stage-specific reception slopes are also reported as linear combinations:
    established = ReceptionZ
    novice      = ReceptionZ + ReceptionZxNovice
    veteran     = ReceptionZ + ReceptionZxVeteran

IPCW gate
---------
Phase 5M v0.9 froze a strict downstream rule:

    authorize an inverse-probability-of-continuation weighted reception
    trajectory sensitivity ONLY IF at least one of the six primary
    reception-continuation coefficients survives FDR.

Even if authorized, IPCW is NOT executed in v1.0.

It must receive its own separate design freeze first.

Interpretation
--------------
A positive focal coefficient means:

    better current-film reception is associated with greater subsequent
    qualifying-movie continuation within the same creator.

This is evidence of selective continuation / survivorship.

It does NOT establish:
- reception causally produces employment;
- lower reception causes career exit;
- no qualifying future movie means retirement;
- the creator leaves the industry;
- observed later-career reception is automatically biased by a known amount.

If selective continuation is detected, it establishes the empirical reason to
run a separately designed selection-weighted sensitivity.

Actor-specific boundary
-----------------------
Actor continuation is based on IMDb title.principals.

It therefore means:
    another PRINCIPAL movie acting credit

not:
    exhaustive acting employment,
    permanent acting-career survival,
    or individual acting quality.

Also, actor five-year continuation is very common in this selected supported
sample. The FE-LPM coefficient is useful as an average probability contrast;
individual fitted values should not be interpreted as calibrated probabilities.

Run
---
    python scripts/build_phase5m_continuation_inference_v10.py
    python -m pytest tests/test_phase5m_v10.py -q
    python scripts/verify_phase5m_v10_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v10_primary_continuation_coefficients.csv
    reports/phase5m/phase5m_v10_3y_continuation_coefficients.csv
    reports/phase5m/phase5m_v10_age_adjusted_continuation_coefficients.csv
    reports/phase5m/phase5m_v10_career_adjusted_continuation_coefficients.csv
    reports/phase5m/phase5m_v10_reception_experience_interactions.csv
    reports/phase5m/phase5m_v10_stage_specific_reception_slopes.csv
    reports/phase5m/phase5m_v10_summary.json

Figures
-------
    reports/figures/phase5m/phase5m_v10_primary_continuation_forest.png
    reports/figures/phase5m/phase5m_v10_three_year_continuation_forest.png
    reports/figures/phase5m/phase5m_v10_age_adjusted_continuation_forest.png
    reports/figures/phase5m/phase5m_v10_stage_specific_reception_slopes.png

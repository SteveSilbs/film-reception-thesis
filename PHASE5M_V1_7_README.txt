PHASE 5M v1.7 — OBSERVED PROJECT-MIX SENSITIVITY DESIGN FREEZE
================================================================

Why this phase
--------------
Phase 5M v1.6 showed that the novice-stage reception pattern is not simply a
pre-1970 panel-entry artifact, but confirmatory strength is role- and
window-sensitive.

The next internal alternative explanation is contemporaneous PROJECT MIX:

    Do creators make systematically different kinds of films while novice
    versus established, and can those observed project characteristics account
    for the reception difference?

Before fitting that model, v1.7 freezes the controls and support WITHOUT
loading critic or audience reception.

What the schema preflight established
-------------------------------------
The canonical processed DMC film metadata already contains useful observed
project composition fields:

- multi-label genre indicators;
- runtime;
- language;
- MPA rating;
- distributor;
- director/writer/principal-cast counts;
- production-company identifiers/counts/context.

The current canonical modeling schema did NOT surface:

- a validated production-budget field;
- a validated explicit franchise/sequel indicator.

v1.7 does not manufacture either variable from title strings or external data.

Canonical source
----------------
    data/processed/dmc_us_theatrical_master_1970_2023-04-12_v01.parquet

The exact file hash is frozen in:
    reports/phase5m/phase5m_v17_project_mix_source_fingerprint.json

Film identity join
------------------
Preferred:
    phase5m film_key == canonical imdb_id

Only if direct identity is unavailable:
    unique normalized title + release year

Fallback is accepted only when the canonical title-year key is unique.

The builder fails if overall film mapping coverage is below 98%.

CORE project-mix block
----------------------
The primary future adjustment block is intentionally composed of ordinary,
well-supported film descriptors:

GENRE
    genre_action
    genre_adventure
    genre_animation
    genre_anime
    genre_biography
    genre_comedy
    genre_crime
    genre_documentary
    genre_drama
    genre_fantasy
    genre_history
    genre_holiday
    genre_horror
    genre_kids_family
    genre_lgbtq
    genre_music
    genre_musical
    genre_mystery_thriller
    genre_romance
    genre_sci_fi
    genre_sports
    genre_sports_fitness
    genre_war
    genre_western

RUNTIME
    outcome-blind globally standardized runtime
    runtime_z
    runtime_z squared

LANGUAGE
    language_english
    language_missing

MPA RATING
    mpa_rating_group as frozen categorical indicators

TEAM SIZE
    director_count
    writer_count
    principal_cast_count

EXTENDED project-mix block
--------------------------
Adds:

DISTRIBUTOR
    top 25 distributors by unique-film frequency in the outcome-blind bridge
    + OTHER
    + MISSING

PRODUCTION COMPANY SCALE
    log1p(production_company_count)
    production_company_count missing indicator

Why budget and franchise are omitted
------------------------------------
They are important potential project-mix variables, but the schema preflight
did not identify validated canonical fields for either.

A title-based "sequel" heuristic would introduce measurement error and
researcher discretion, so it is not used.

Future Phase 5M v1.8 primary comparison
---------------------------------------
For each role x critic/audience outcome, first fit on the EXACT same core-ready
rows:

BASE
    Reception
        ~ Novice
        + Veteran
        + chronological AgeBand
        + Creator FE
        + ReleaseYear FE

CORE PROJECT MIX
    Reception
        ~ Novice
        + Veteran
        + chronological AgeBand
        + frozen core project-mix block
        + Creator FE
        + ReleaseYear FE

Established is the experience reference.

Two-way creator/film clustered covariance is retained.

The six novice coefficients in the CORE model form one BH family.

Why same-sample base matters
----------------------------
If adding project-mix fields requires any sample restriction, comparing the
adjusted coefficient to an old full-sample coefficient confounds:

    sample change
with
    adjustment effect.

Therefore v1.8 must compare base and adjusted models on identical rows.

Extended sensitivity
--------------------
Where v1.7 support permits, repeat the exact same comparison after adding:

    distributor group
    production-company count/missingness

Again, its base comparator uses the exact same extended rows.

Interpretation
--------------
A smaller novice coefficient after adjustment means that observed project
composition statistically accounts for part of the association.

It does NOT prove mediation, because genre, runtime, distributor, team size,
and production-company context may themselves be consequences of career stage.

If the novice coefficient persists, the appropriate conclusion is narrower:

    these observed project-mix measures do not explain away the association
    under the frozen specification.

It does not mean all project mix is controlled, because budget, explicit
franchise/sequel status, marketing, release scale, and other unmeasured
project attributes remain.

Actor boundary
--------------
Rotten Tomatoes scores are film-reception outcomes, not individual acting
quality.

Run
---
    python scripts/build_phase5m_project_mix_freeze_v17.py
    python -m pytest tests/test_phase5m_v17.py -q
    python scripts/verify_phase5m_v17_outputs.py

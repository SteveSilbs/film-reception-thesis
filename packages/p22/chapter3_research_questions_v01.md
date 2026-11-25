# DMC Chapter 3 — Full-Corpus Observational Research Questions (v0.1)

**Corpus:** the frozen provisional 13,180-film US-theatrical Rotten Tomatoes snapshot (1970–April 2023). This is not a random sample of all US film releases. Analysis is non-predictive; all available film rows may be used. Do **not** describe associations as causal.

**Outcomes:** Critic Score (`critic_score`); Audience Score (`audience_score`); Signed Gap (`audience_score - critic_score`, positive = audience higher); Absolute Gap (`abs(signed_gap)`). The gaps are derived from the first two outcomes and are not independent outcomes.

## General film-level research questions

- **C3-RQ1 — Critical reception:** Which observable film characteristics have the strongest *adjusted and unadjusted associations* with critic score?
- **C3-RQ2 — Audience reception:** Which film characteristics have the strongest associations with audience score? How do those associations differ in direction and magnitude from the associations with critic score?
- **C3-RQ3 — Direction of disagreement:** Which film characteristics are associated with audiences rating films higher than critics, or vice versa, as measured by signed gap?
- **C3-RQ4 — Magnitude of disagreement:** Which film characteristics are associated with more extreme disagreement, as measured by absolute gap and high-disagreement thresholds?
- **C3-RQ5 — Historical and genre heterogeneity:** Do these relationships differ by release era, genre membership, MPA rating, or release pattern?
- **C3-RQ6 — Robustness of associations:** Which effect estimates retain similar directions and magnitudes under adjustment, resampling, changes in subgroup definitions, and alternative explanatory model families?

## Career progression and aging research questions (added)

- **C3-RQ7 — Director career trajectories:** Across directors with enough **verified** credits, does the critic score, audience score, signed gap, or absolute gap of their associated films change as the director progresses from early to late career? Is there evidence of monotonic decline, improvement, or a nonlinear trajectory?
- **C3-RQ8 — Writer career trajectories:** Do writers' associated films exhibit similar patterns? Do director and writer trajectories differ once contributor roles, concurrent credits, genres, and time period are acknowledged?
- **C3-RQ9 — Actor career trajectories:** Do actors' associated film scores exhibit similar trends? How do results change when restricting to top-billed versus supporting cast, when those billing ranks are verifiable?
- **C3-RQ10 — Aging versus industry experience:** Are cross-sectional and nonlinear within-career associations more strongly linked to **age at release** (`release_year - birth_year`), **years since verified first professional credit** (`release_year - first_professional_credit_year`), or **cumulative prior film credits**? Explicitly test, rather than presume, a descending score trend.
- **C3-RQ11 — Selection and confounding:** Does an apparent decline survive accounting for release era, age at entry, genres, shifting collaborators, prior success, credit volume, active career duration, survival/selection into continued work, and audience/critic score availability?
- **C3-RQ12 — Career-stage form and heterogeneity:** Are associations linear, U-shaped, inverted-U, or concentrated in early/late career? How do patterns vary across debut cohorts, roles, prolific versus less-prolific creators, and time since last credit?

## CRITICAL: age versus tenure identification limit

For professional *i* and a film released at year *t*:

- Age(i,t) = t − birth_year(i)
- Tenure(i,t) = t − first_professional_credit_year(i)
- Age(i,t) − Tenure(i,t) = first_professional_credit_year(i) − birth_year(i), a **person-specific constant**.

Therefore **linear age and linear tenure are perfectly collinear after person fixed effects**, and both rise one-for-one with time. Models adding film release-year fixed effects introduce more age–period–cohort identification constraints. Simply fitting both does **not** identify whether the mechanism is biological aging or experience. Nonlinear responses, debut-age heterogeneity, and cumulative credits may produce estimable contrasts subject to additional assumptions. Compare models for explanatory adequacy, not causal identification.

## Entity data and audit contract

A future **long-format person–film–role** data table must carry, at minimum:

| Field | Requirement |
|---|---|
| `film_id` | Exactly matches a canonical film ID; film can link to multiple people |
| `person_id` | Persistent verified IMDb/TMDB person identifier; not a name-only match |
| `role` | `director`, `writer`, or `actor`; no guessed job classifications |
| `birth_year` | Source-documented; missingness preserved, not fabricated |
| `first_professional_credit_year` | Earliest independently verified credit, not earliest film in 1970–2023 corpus |
| `billing_order` (optional) | Verified cast billing order for lead-vs-support sensitivity |
| `credit_source` (recommended) | Dataset/source name and snapshot/version for provenance |

First-feature year, first-professional-credit year, cumulative role-specific credits, and career-continuity intervals are **distinct concepts**. Derive cumulative prior credits only from a sufficiently complete earlier-career credit source, and quantify missing credits outside 1970–2023 and outside US theatrical films.

**Unit of analysis:** film-level reception is shared by writers, directors, and cast. A long bridge creates multiple rows per film and repeated persons. Prevent pseudo-replication with suitable contributor weights and film/person clustering or hierarchical variance estimation. A film with 40 credited actors must not automatically count 40 times as strongly as a film with a small cast. Examine complete careers vs incomplete/left-truncated careers, verified birth-year coverage, and number of roles before inferential fitting.

## Statistical roadmap

**Phase 3.1 (completed):** full-corpus target summaries and simple group profiles.

**Phase 3.2 (this package):** baseline film-level group inference (Welch/Kruskal, pairwise, genre), four HC3-robust OLS association models, BH within predeclared families, five-fold leave-one-fold-out *effect stability*; person field readiness inventory. **No personal aging results are claimed.**

**Phase 3.3 (proposed):** validate person IDs, film-to-role bridge, dates and first-credit sources, career survivorship and coverage, and sufficient within-person support.

**Phase 3.4 (proposed):** career trajectory models using creator-person longitudinal panels, partial pooling, role-specific analyses, age-at-entry and experience variables, nonlinear/piecewise time, bias/selection sensitivity, and film/person dependencies.

**Phase 3.5 (proposed):** GAM / RF / HGBT nonlinear association and interaction sensitivity using structured film characteristics without claiming predictive generalization.

**Phase 3.6 (proposed):** formal robustness, reporting-clarity audit and evidence-to-RQ matrix.

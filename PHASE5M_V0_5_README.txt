PHASE 5M v0.5 — PEAK-VERSUS-VOLATILITY MECHANISM TEST
======================================================

Motivation
----------
Phase 5L found that personal-best films occur earlier than creators' own observed
work opportunities predict. Phase 5M then showed that accumulated prior-film
experience is often more informative than elapsed career years, including
multiplicity-robust novice-stage advantages among late-starting actors and writers.

A remaining alternative explanation is EARLY-PROFESSIONAL VOLATILITY:

    novice work may produce both more masterpieces AND more failures.

If so, personal-best concentration would not necessarily imply that novice-stage
work is generally tilted toward better reception. It could instead reflect a
wider two-sided outcome distribution.

This phase directly distinguishes:
    selective upper-tail concentration
from
    symmetric upper-and-lower-tail volatility.

Primary population
------------------
Phase 5L primary-supported creator-role units with valid Phase 5M accumulated
experience stage.

Experience stages remain frozen:
    novice      = 0-4 prior qualifying role-specific movies
    established = 5-14
    veteran     = 15+

Tail opportunity adjustment
---------------------------
For every creator-role-outcome:

    novice opportunity share =
        novice films / all observed films

For a score tail:

    novice tail share =
        fractional tail weight carried by novice films / total tail weight

    novice tail excess =
        novice tail share - novice opportunity share

Under the null, the creator's fixed score-rank positions are exchangeable across
the creator's observed experience-stage slots.

Ties
----
No tied film is arbitrarily selected.

If a cutoff falls inside a tie group, all tied films split the remaining tail
weight fractionally so the selected tail mass sums exactly to k.

Example:
    scores = 100, 90, 90, 80
    top-2 weights = 1.0, 0.5, 0.5, 0.0

Primary test
------------
Creators require:
    >=8 valid films for the outcome
    at least one novice film
    at least one established film

Define:
    upper quartile = ceil(25% of creator films), highest scores
    lower quartile = ceil(25% of creator films), lowest scores

For each creator:

    quality-volatility asymmetry =
        novice upper-quartile excess
        -
        novice lower-quartile excess

Interpretation:
    positive:
        highly received work is more concentrated in the novice stage than
        poorly received work

    approximately zero with both tails positive:
        novice work is compatible with greater two-sided volatility

    negative:
        low-tail work is more concentrated in novice work than high-tail work

Within-creator randomization variance is calculated exactly for the fixed tail
weights. The aggregate equal-creator statistic uses a large-sample normal
approximation. Six role x outcome primary asymmetry tests are controlled with
Benjamini-Hochberg FDR.

Raw reception scores are primary.

Year-standardized sensitivity
-----------------------------
Repeat the same quartile asymmetry using the Phase 5L v0.2 release-year
standardized critic/audience scores.

This tests whether broad historical score-distribution changes explain the raw
tail pattern. Its six tests form a separate BH family.

Secondary tail robustness
-------------------------
The same opportunity-adjusted framework also analyzes:
    personal best vs personal worst
    top 2 vs bottom 2
    upper quartile vs lower quartile

Best/top-2 require >=5 observed films. Quartile requires >=8.

These secondary families test whether any result is dependent on a single
extreme film.

Dispersion sensitivity
----------------------
A direct within-creator dispersion analysis complements the tail test.

Require at least:
    3 novice films
    3 established films

Using RELEASE-YEAR-STANDARDIZED reception, compute within each creator-stage:

    Gini mean difference =
        mean absolute score difference over every unordered pair of films

Then compare:

    novice GMD - established GMD

Positive values mean novice work is more dispersed.

The six role x outcome dispersion tests use paired creator-level differences,
one-sample t tests, BH correction, and 5,000 creator bootstrap repetitions for
confidence intervals.

Interpretive matrix
-------------------
Upper excess positive, lower excess near/negative, asymmetry positive:
    strongest evidence for selective early upper-tail concentration.

Upper and lower excess both positive, asymmetry near zero, dispersion positive:
    evidence favors novice volatility/experimentation.

Upper excess positive and asymmetry positive, while dispersion also positive:
    mixed mechanism: novice work may be both more variable and more upper-tail
    concentrated.

No tail or dispersion differences:
    the earlier personal-best finding may be driven by narrower maximum-specific
    behavior rather than a broad distributional mechanism.

Guardrails
----------
This is observational.

It does NOT establish:
- that low experience causes better films;
- that accumulating experience makes creators worse;
- that Rotten Tomatoes reception measures intrinsic artistic quality;
- for actors, that film reception directly measures acting quality.

The randomization null treats creator-level contributions as independent at the
aggregate stage. Because the same film can appear for multiple creators, shared
film dependence is an explicit approximation limitation.

Run
---
    python scripts/build_phase5m_peak_volatility_v05.py
    python -m pytest tests/test_phase5m_v05.py -q
    python scripts/verify_phase5m_v05_outputs.py

Key outputs
-----------
    reports/phase5m/phase5m_v05_tail_opportunity_tests.csv
    reports/phase5m/phase5m_v05_tail_asymmetry_tests.csv
    reports/phase5m/phase5m_v05_dispersion_tests.csv
    reports/phase5m/phase5m_v05_support_audit.csv
    reports/phase5m/phase5m_v05_summary.json

Figures
-------
    reports/figures/phase5m/phase5m_v05_primary_quartile_asymmetry_forest.png
    reports/figures/phase5m/phase5m_v05_upper_lower_quartile_excess.png
    reports/figures/phase5m/phase5m_v05_novice_established_dispersion_forest.png

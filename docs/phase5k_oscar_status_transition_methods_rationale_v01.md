# Phase 5K — Oscar Status-Transition / Tournament Methods Rationale

## Status of this document

This is a **post-freeze methodological interpretation addendum** built on the
immutable `phase5k-v0.3.1` checkpoint.

It does not alter:

- Academy identity resolution;
- the first-win event definition;
- PRE, washout, or POST windows;
- support thresholds;
- event-film exclusions;
- control-contamination rules;
- same-year/category matching;
- outcome definitions;
- the 76-winner or 62-event matched samples;
- Phase 5K v0.2 point estimates or intervals;
- Phase 5K v0.3/v0.3.1 reporting artifacts.

No reception outcomes are read and no new comparisons, estimator fits, formal
tests, or causal claims are introduced.

## Literature anchor

Jensen, Michael, and Heeyon Kim. 2015. “The Real Oscar Curse: The Negative
Consequences of Positive Status Shifts.” *Organization Science* 26(1): 1–21.
https://doi.org/10.1287/orsc.2014.0951

Jensen and Kim conceptualize prizes and awards as mechanisms that can generate
**sudden positive status shifts**. They situate awards within **tournament
structures**, where relative performance determines rank and categorical
rewards. They also emphasize that status hierarchies can be discontinuous:
crossing an award boundary can alter formal and informal status even when
adjacent participants are close in underlying quality.

## Mapping to the frozen Phase 5K design

Phase 5K’s matched control design has a direct conceptual correspondence to
this framework:

1. **Common tournament** — the focal winner and controls participated in the
   same Academy Awards process.
2. **Common award year** — matching fixes the annual award environment.
3. **Common acting category** — matching fixes the relevant competitive
   category.
4. **Common nomination status** — controls are nonwinning nominees, not
   arbitrary actors.
5. **Incremental status boundary** — the winner crosses the final categorical
   boundary that the nonwinning nominees do not.
6. **Frozen post-event comparison** — Phase 5K compares subsequent reception
   trajectories under predeclared windows and contamination rules.

This makes the control group a **near-winner / adjacent-status comparison**
rather than a generic untreated control group.

## Estimand implication

The primary Phase 5K matched contrast remains:

`winner PRE-to-POST reception change`
minus
`median PRE-to-POST reception change among eligible same-year/category controls`.

The Jensen–Kim framework does **not** change that estimand. It sharpens what the
estimand means.

Supported interpretation:

> Among actors who reached nomination status in the same annual acting-award
> tournament, Phase 5K describes whether the first-time winner’s subsequent
> film-reception trajectory differs from the trajectories of eligible
> nonwinning nominees from that same award year and category.

Unsupported interpretation:

> Phase 5K estimates the total causal effect of Oscar recognition.

The control nominees have themselves experienced nomination, visibility, and a
status event. Consequently, Phase 5K does not compare “Oscar exposure” with
“no Oscar exposure.” It compares crossing the final winner boundary with
remaining at the nonwinning-nominee level, subject to the frozen design.

## Why same-year/category nominees are preferable to broad nonnominee controls

Jensen and Kim discuss the possibility that nominees and nonnominees differ
systematically on observed characteristics, motivating propensity-score
adjustment in broader observational comparisons.

Phase 5K reduces that problem by design:

- controls have already cleared the nomination threshold;
- controls compete in the same year;
- controls compete in the same acting category;
- prior-winner and future-win contamination rules are frozen;
- all matching rules were frozen before reception outcomes were analyzed.

This does not establish causal exchangeability, but it creates a substantially
more comparable reference group than a random sample of actors or films.

## Important residual limitation

Exact matching on award year and acting category does not guarantee balance on
pre-event career variables such as:

- prior acting-film volume;
- career tenure;
- prior Oscar nominations;
- pre-event career composition or concentration.

Accordingly, this literature integration motivates an **outcome-blind
covariate-balance audit** of the already-frozen 62 matched events as a separate
future robustness step. That audit should diagnose the frozen design, not
rematch actors after observing reception outcomes.

## Thesis wording rules

### Preferred

- “status transition”
- “tournament structure”
- “adjacent-status comparison”
- “near-winner comparison”
- “same-year/category nonwinning nominees”
- “winner-versus-nominee divergence”
- “descriptive matched contrast”
- “conditional on nomination and the frozen eligibility rules”

### Avoid

- “randomized treatment”
- “untreated controls”
- “the causal effect of winning”
- “winning caused reception to rise/fall”
- “nominees represent actors unaffected by Oscar recognition”

## Integration boundary

This addendum strengthens theoretical and methodological interpretation only.
It is not a new Phase 5K result and must not be used to promote the existing
descriptive matched contrasts into causal estimates.

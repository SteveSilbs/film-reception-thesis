PHASE 5M v1.9 — SYNTHESIS / CLOSEOUT

Purpose:
Close the internal Phase 5M robustness program after v1.8 without fitting another outcome model.

Key v1.8 result:
All six CORE and all six EXTENDED project-mix-adjusted novice coefficients survived
their frozen BH families, and every adjusted novice coefficient exceeded its exact-
same-sample base estimate. This is a statistical amplification/suppression pattern,
not attenuation.

Interpretation:
Observed genre/runtime/language/MPA/team-size/distributor/company-scale project mix
does not explain away the novice-stage reception association under the frozen model.

Do not interpret this as causal mediation. Project mix may be endogenous to career stage.

Residual limitations:
budget; validated franchise/sequel status; collaborator quality; marketing/release scale;
one-step rather than cumulative survivorship weighting; observational identification.

Recommended thesis conclusion:
Film reception is disproportionately favorable earlier in creators' professional
trajectories, especially in novice stages, but strength varies by role and outcome.
The pattern is not well explained by a simple biological-youth law, excess novice
volatility, measured one-step selective continuation, administrative career-window
truncation, or the observed project-mix controls tested here. No causal age or
experience effect is identified.

Run:
  python scripts/build_phase5m_closeout_v19.py
  python -m pytest tests/test_phase5m_v19.py -q
  python scripts/verify_phase5m_v19_outputs.py

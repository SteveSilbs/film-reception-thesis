# Phase 5H v0.1 — Tier 3 Runtime × Reception × Time Signal Hunt

Phase 5H is a descriptive, post-model-freeze analysis of the frozen 13,180-film U.S.-theatrical universe. It asks how runtime changed from 1970 through the April 12, 2023 snapshot and how runtime is associated with critic score, audience score, and audience-minus-critic score gap.

The canonical runtime is `runtime_minutes_primary`: IMDb runtime when available, otherwise RT runtime. Missing or nonpositive runtimes are not imputed; those films remain in the canonical universe and are excluded only from runtime-specific calculations. Coverage and source provenance are reported by decade.

Predeclared runtime bands are `<80`, `80–89`, `90–99`, `100–109`, `110–119`, `120–134`, `135–149`, `150–179`, and `180+` minutes. The phase reports annual/trailing-five-year runtime trends, decade runtime distributions, runtime-band reception, runtime-band-by-decade reception, overall/decade Spearman associations, within-decade runtime quartiles, and primary-genre stratified associations for genres with at least 100 runtime-complete films.

All results are descriptive associations. Phase 5H performs zero estimator fits, does not modify Models V1/V2, does not reopen Phase 5 model development, and permits no causal claim that changing runtime would change reception.

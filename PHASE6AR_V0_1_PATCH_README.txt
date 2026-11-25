Phase 6A-R v0.1 — Review-Language Robustness Extension
======================================================

Purpose
-------
Adds a post-outcome robustness extension to the frozen Phase 6A critic-review language analysis.
It does not modify Model V1, Model V2, or the frozen Phase 6A v0.1 results.

The extension adds:
1. outcome-blind mechanical text-cleaning sensitivity for archive/HTML/boilerplate artifacts;
2. original-versus-cleaned temporal term-replication persistence auditing;
3. critic-score / era / review-support / genre conditioned discourse contrasts;
4. stricter MPA-rating and U.S.-theatrical-release-pattern conditioning sensitivity;
5. film-level within-stratum bootstrap uncertainty;
6. deterministic output hashes and a dedicated verifier.

Apply
-----
Extract this patch into the repository root after Phase 6A v0.1 and allow files to overwrite
where applicable.

Run
---
python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase6a_v01_outputs.py
python scripts/build_phase6ar_review_language_robustness_v01.py
python scripts/verify_phase6ar_v01_outputs.py

Important scientific guardrails
-------------------------------
- Estimator model fits: 0
- Model V1/V2 modification: prohibited
- Frozen Phase 6A v0.1 replacement: prohibited
- Outcome-dependent term blacklisting: prohibited
- Pre-release prediction claim from review text: prohibited
- Causal interpretation of conditioned contrasts: prohibited
- 2019–2023 remains post-outcome temporal replication context, not a new independent V2 test

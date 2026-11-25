Phase 6B v0.1 — Matched Structured Close-Reading Design Freeze
===============================================================

Purpose
-------
Freezes the matched qualitative sample, exact review-ID pool, blinded coding template,
codebook, hypotheses, and reliability-recode subset before any selected review wording
or quotation is examined.

Phase 6B v0.1 does NOT perform the close reading. The first phase allowed to read
reviewText is Phase 6B v0.2.

The design freezes:
1. 10 critic-higher / audience-higher matched pairs (20 films total);
2. two pairs from each of five historical eras;
3. strict matching on critic-score bin, era, review-support bin, primary RT genre,
   MPA rating, and TMDb U.S. theatrical release pattern;
4. six review IDs per film (120 reviews), targeting three Top Critic reviews when available;
5. deterministic publication-diverse review selection using metadata only;
6. blinded A/B film identifiers and a coding form without title/scores/reception class;
7. a 12-code qualitative codebook and 10 frozen questions;
8. a deterministic 20% reliability-recode subset;
9. future quotation eligibility restricted to the frozen review-ID pool.

Apply
-----
Extract this patch into the repository root after Phase 6A-R v0.1 and allow files to
overwrite where applicable.

Run
---
python scripts/verify_environment.py
python -m pytest -q
python scripts/verify_phase6ar_v01_outputs.py
python scripts/build_phase6b_matched_close_reading_design_v01.py
python scripts/verify_phase6b_v01_design_outputs.py

Important scientific guardrails
-------------------------------
- Review quotations examined during design freeze: 0
- reviewText column read during design freeze: NO
- Review wording used for pair selection: NO
- Review-language features used for pair selection: NO
- Estimator model fits: 0
- Model V1/V2 modification: prohibited
- Phase 6A / Phase 6A-R replacement: prohibited
- Phase 5 model-development reopening: prohibited
- Pre-release prediction claim from critic-review text: prohibited
- Causal interpretation: prohibited
- Future Phase 6B quotations must come only from the frozen review-ID pool

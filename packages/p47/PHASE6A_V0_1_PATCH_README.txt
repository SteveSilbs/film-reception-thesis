Phase 6A v0.1 — Post-Outcome Critic-Review Language Analysis

Apply this patch to the repository only after Phase 5E has built and verified successfully.

Then run:

  python scripts/verify_environment.py
  python -m pytest -q
  python scripts/verify_phase5e_v01_outputs.py
  python scripts/build_phase6a_review_language_analysis_v01.py
  python scripts/verify_phase6a_v01_outputs.py

Phase 6A requires the original pinned raw Rotten Tomatoes critic-review CSV at:
  data/raw/rotten_tomatoes_movie_reviews.csv

Expected SHA-256:
  fce65e53761e807276a16a2f1409da13148450036518323b2b37202142cb322f

Phase 6A performs zero estimator-model fits. It is post-outcome descriptive/explanatory analysis and may not reopen or modify frozen Model V1/V2.

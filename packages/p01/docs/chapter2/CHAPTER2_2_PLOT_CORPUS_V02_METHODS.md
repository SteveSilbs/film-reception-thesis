# Chapter 2.2 — Plot-text corpus construction (v0.2)

## Frozen scientific scope

- Population: exactly 13,180 US-theatrically released films in the verified master, same `film_id` set as frozen Phase 1C predictive model.
- Splits: Phase 1C split membership (`train`, `validation`, `test`) is copied without recalculation.
- Four outcomes: critic score, audience score, signed audience-minus-critic gap, absolute gap. Derived gaps are verified algebraically.
- Text: cached OMDb Plot / TMDb overview from source-payload verified IDs, ≥10 words.
- Text is never assembled from post-release critic `reviewText` or Fresh/Rotten verdicts.

## Deterministic source hierarchy

Highest precedence is the TMDb movie-details cache. Secondary TMDb overview records can fill missing details. Verified OMDb Plot is the final fallback. No target-based or text-length-based selection. Any same-priority text conflicts result in a hold. The original v0.1.1 diagnostics reported 23 films with multiple TMDb versions: these do not automatically indicate an ID error or invalidate the film.

## Provenance and validity

Audit v0.1.1 established 13,169 films with verified, usable candidate descriptions; retrieval dates were in enclosing JSON wrappers, not necessarily in the description nodes. This version retains enclosing cache retrieval time when available. Neither retrieval timestamps nor cached text prove the descriptions were historically available before film release. All historical pre-release verification flags remain false.

**Approved claim:** retrospective associations / estimation from cached plot descriptions.

**Not approved:** historically valid pre-release prediction using wording with unverified availability.

## Eligibility and avoiding sample bias

Master film-ID membership is never changed. If any film lacks eligible text, keep its row with `has_text=False` and `description_text=None`. A later text-only TF-IDF model may exclude missing-text films **in all splits according to prespecified policy**, with explicit split-specific counts and comparison to a structured-feature model on the same matched subset. Excluding records must not silently change denominator or final-test eligibility.

## TF-IDF next stage, not yet executed

Fit vocabulary and IDF **only on training films**, with train-only validation tuning and a frozen final-test plan. Compare per-target mean/median baselines and sparse linear models. Keep outcomes separated from vectorization inputs and compare direct gap models with gaps derived from the two independently predicted score models. No post-release review-text fields, Fresh/Rotten class, or human-annotation outcomes may enter predictors.

The current output does not fit any TF-IDF model and preserves all previous prediction, Phase 6A/R, Phase 6S and cohort-parity artifacts.

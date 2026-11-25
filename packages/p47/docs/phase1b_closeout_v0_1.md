# Phase 1B v0.1 Closeout

Phase 1B v0.1 is closed as the validated target-free feature-engineering and predictor-eligibility handoff for the current 13,180-film provisional corpus.

The frozen Phase 1B handoff consists of:

- `data/processed/phase1b_feature_candidates_v01.parquet`: core and secondary eligible feature candidates plus identifiers/context fields.
- `data/processed/phase1b_core_predictor_matrix_v01.parquet`: identifiers plus the 37 conservative core predictors.
- `reports/phase1b/phase1b_v01_predictor_eligibility_registry.csv`: feature-level eligibility, timing, encoding, missingness, and leakage policy.
- `reports/phase1b/phase1b_v01_output_hashes.json`: byte-level integrity manifest.

Phase 1B used no critic score, audience score, score-gap label, box office, streaming-release timing, awards, or critic-review support as predictors. High-cardinality distributor/language preprocessing was intentionally deferred so it can be fit only on training data. Corpus-relative career-history features use strictly earlier U.S. theatrical dates and remain secondary predictors.

Phase 1C may attach outcomes only after these feature artifacts have passed hash verification. Any material Phase 0B scope correction requires Phase 1A and Phase 1B to be rebuilt and versioned before model fitting resumes.

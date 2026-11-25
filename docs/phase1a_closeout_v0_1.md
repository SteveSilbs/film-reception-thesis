# Phase 1A v0.1 Closeout

Phase 1A v0.1 is closed as the validated provisional metadata-enrichment baseline.

The accepted handoff consists of:

- `data/processed/phase1a_metadata_backbone_v01.parquet`
- `data/processed/phase1a_imdb_person_links_v01.parquet`
- `reports/phase1a/phase1a_v01_output_hashes.json`

The local completed run preserved 13,180 provisionally in-scope films, produced 169,712 normalized IMDb person-credit links, and passed its output-hash verification. Phase 1B verifies the Phase 1A hash manifest before using either input artifact; silent modification of the Phase 1A handoff therefore stops the Phase 1B build.

Phase 1A remains rebuildable if a later Phase 0B identity/scope correction changes the provisional population. Such a rebuild must be treated as a documented new handoff rather than silently mixed into the existing Phase 1B v0.1 outputs.

No critic score, audience score, score-derived label, box office, streaming-release date, critic-review support count, or award outcome is admitted into the Phase 1A predictor backbone.

PHASE 0B v0.6 PATCH — STRUCTURED MANUAL ADJUDICATION & IDENTITY FREEZE

Copy this patch into the root of your existing dmc-film-reception-thesis repository and allow
Windows to replace same-named files. Do not remove .venv, data, or reports.

Then run:

1) python -m pytest -q
2) python scripts/prepare_phase0b_manual_adjudication_v06.py

The preparation step creates:
reports/phase0b/phase0b_imdb_manual_adjudication_v06.csv

IMPORTANT: run the preparation script only once. It refuses to overwrite an existing worksheet
unless --force is supplied. Do not use --force after you begin manual review.

Open the CSV in Excel. EDIT ONLY COLUMNS THAT BEGIN WITH manual_.

Allowed manual_decision values:
- accept_candidate
- accept_external
- unresolved

Every completed row requires:
- manual_reviewer
- manual_review_date in YYYY-MM-DD format
- manual_confidence = high, medium, or low

accept_candidate:
- manual_imdb_id must be one of that film's known v0.5 candidates.

accept_external:
- manual_imdb_id must be a valid tt... IMDb ID.
- manual_evidence_url_1 is required.
- manual_notes is required.

unresolved:
- manual_imdb_id must be blank.
- manual_notes is required.
- unresolved does NOT exclude the film from the thesis.

At any time, validate progress with:
python scripts/validate_phase0b_manual_adjudication_v06.py

When it reports Pending rows: 0, freeze identities with:
python scripts/freeze_phase0b_identity_v06.py

Canonical frozen identity artifact:
data/processed/phase0b_identity_freeze_v06.parquet

All 14,903 v0.5 accepted IDs are frozen. Critic/audience targets are prohibited from the review
ledger and freeze. Duplicate IMDb identities are reported, not silently deduplicated.

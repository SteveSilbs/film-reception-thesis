DMC CHAPTER 3.3 v0.1 — REUSE / RECONCILE THE EXISTING PHASE 5L CREATOR PANEL
================================================================================

Purpose
-------
Prior Phase 5L v0.1-v0.6 already studied creator chronological age, within-creator
age stages, personal-best timing and years since first OBSERVED role-specific film.
Do not repeat identity matching or call years since first observed film a creator's
true first professional credit. Prior inferential results concern Critic and Audience
scores. Chapter 3.3 will next extend age-stage and observed-career-stage analysis to
Signed Gap and Absolute Gap using a verified 4-target person-film-role panel.

This v0.1 is a PRE-MODELING AUDIT and DESCRIPTIVE PROFILE ONLY. It DOES NOT run
new fixed-effect models, infer causation, or establish true debut dates.

Before running: the original repo should contain:
  reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz
This is an existing Phase 5L output. It is NOT the same as Phase 5E-R rankings.
If missing, the script creates an inventory and exits with STOP status.

PowerShell (paste with newline after Pop-Location):
------------------------------------------------
$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_3_Legacy_Career_Extension_v01"

Push-Location $scriptDir
& $py -m pytest -q test_phase3_3_reuse.py
Pop-Location

& $py "$scriptDir\audit_phase3_3_reuse_phase5l_v01.py" `
  --root "$root" `
  --output "$root\reports\chapter3\phase3_3_creator_panel_reuse_v01"

Files on successful audited join:
---------------------------------
phase33_legacy_file_inventory.csv    Whether original Phase 5L source reports exist
phase33_film_key_candidates.csv      All considered film-key mappings, with overlap and mismatches
phase33_bridge_audit.json           Source hashes, row counts, role coverage, chronology flags
phase33_four_target_creator_panel.csv.gz   Reconciled creator x film x role data
phase33_descriptive_stage_profiles.csv   Unadjusted creator-balanced and credit-weighted profiles
phase33_readiness.txt               READY / STOP and interpretation boundaries

If joins or legacy scores do not match canonical film scores, the audit stops.
Inspect the film-key candidates; do not force a fuzzy join or change score data.
Existing Phase 5L inputs are never overwritten; choose a new output folder
if repeating this script.

Important notes:
----------------
- The canonical 13,180-film master hash is enforced.
- Reuses existing person IDs; no name-based fuzzy matching.
- Credited film reception is not individual actor skill.
- Age and tenure are not separately identified as linear causal effects.
- Year mismatches must be reconciled before a formal within-creator model refit.
- True professional debut is NOT provided by first OBSERVED film in this dataset.
- Output includes person ID + film-level reception; avoid public publication of
  the long panel without a provenance/privacy check.

Next step after successful READY: audit surviving creator support rules and
reproduce the previous Phase 5L v0.3/v0.5 critic/audience estimates before
extending the same fixed-effects and two-way clustered inference to gap targets.

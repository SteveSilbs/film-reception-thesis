# Phase 6S v0.3.1a — Reversible annotation deferral

This is an **add-on to the existing v0.3.1 annotation codebook + QA package**. It adds only:

- `config/phase6s_v031a_annotation_deferral_policy.json`
- `scripts/manage_phase6s_annotation_deferral_v031a.py`
- `tests/test_phase6s_annotation_deferral_v031a.py` + synthetic fixtures
- `docs/phase6s/PHASE6S_V031A_HUMAN_VALIDATION_DEFERRAL_ADDENDUM.md`
- this README and a SHA-256 package manifest.

**No original README, v0.1–v0.3 sources, v0.3.1 codebook/validator, raw reviews, Parquet files, or coder sheets are overwritten.** It uses only the standard library in your existing `.venv_phase6s` environment. The package includes standalone fixtures so the tests do not require raw reviews or local human annotations.

## Installation (PowerShell at DMC repository root)

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\DMC_Phase6S_v031a_Reversible_Deferral.zip" -DestinationPath . -Force
.\.venv_phase6s\Scripts\python.exe -m pytest -q tests\test_phase6s_annotation_deferral_v031a.py
```

## Record today's deferral

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\manage_phase6s_annotation_deferral_v031a.py --root . --action defer
```

Expected status: `ANNOTATION_DEFERRED_COMPUTATIONAL_ONLY`. Output:

- `reports/phase6s/v031a_annotation_status/status.json` — current derived state (can be reconstructed).
- `reports/phase6s/v031a_annotation_status/events/event-000001.json` — immutable chronological event.

To view status without editing anything:

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\manage_phase6s_annotation_deferral_v031a.py --root . --action status
```

## If annotations become possible later

**1. Resume** without changing any original dataset or sample:

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\manage_phase6s_annotation_deferral_v031a.py --root . --action resume
```

**2. Use existing v0.3.1 codebook and local validator:**

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\validate_phase6s_annotations_v031.py --root . --mode draft
.\.venv_phase6s\Scripts\python.exe scripts\validate_phase6s_annotations_v031.py --root . --mode final
```

For a completed Coder A sheet but no Coder B, replace the `--mode final` command with `--mode final --single-coder`. Do not claim inter-coder reliability in that case.

**3. Register completion of annotation sheet QA only:**

```powershell
.\.venv_phase6s\Scripts\python.exe scripts\manage_phase6s_annotation_deferral_v031a.py --root . --action register-qa
```

A registered `PASS_TWO_CODER_SHEETS_COMPLETE_NOT_YET_ADJUDICATED` remains *pending human reliability and adjudication*, not a gold-standard accuracy claim. If single-coder QA was previously registered, `--action resume` can be run again when a second coder becomes available.

**Do not run `--action defer` twice in a row**: duplicate transitions fail rather than making a redundant ledger record. `--action status` is repeatable. Every event is append-only; a separately generated `status.json` is the current view.

## Caveats

- The deferral does **not** analyze S3–S5 itself; it formally authorizes a separately versioned computational-only v0.4 design under explicit claim constraints.
- Without human annotation, do not report TextBlob/VADER sentiment *accuracy* from Fresh/Rotten verdict concordance.
- Coding sheets must remain blinded; do not share excerpts, row labels, or notes in ordinary reports or through version control.
- Failed prerequisite source/hash or sample checks block new decisions. The amendment was tested on synthetic copies; run it locally to establish your repository's actual status.

For methods, see `docs/phase6s/PHASE6S_V031A_HUMAN_VALIDATION_DEFERRAL_ADDENDUM.md`.

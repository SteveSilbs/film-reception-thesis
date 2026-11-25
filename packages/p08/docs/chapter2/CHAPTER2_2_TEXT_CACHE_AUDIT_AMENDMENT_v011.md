# Chapter 2.2 Cached Text Audit v0.1.1 — Reversible Schema-Recognition Correction

## Motivation and evidence

The v0.1 read-only cache audit examined 18,730 JSON objects from 18,732 files, but returned zero identified source candidates, zero usable text, and an empty candidate-source-directory summary. Earlier byte-level inspection found keys resembling plot descriptions in 12,489 JSON-like files. These are not mutually exclusive: the first audit's schema recognition was restricted to exact casing at the JSON document root. Its zero result must not be interpreted as a corpus-wide text absence.

## Scope of amendment

1. Traverse nested JSON dictionaries up to eight levels. Record only key paths and counts, never text excerpts.
2. Accept lowercase/case-varied OMDb `plot` and IMDb-ID keys and case-varied TMDb `overview`/movie metadata keys.
3. Stream newline-delimited JSON per line instead of rejecting an otherwise valid entire JSONL file because its total size exceeds the per-document safety cap.
4. Record raw recognition/rejection counts, top-level key-name signatures, matched-source directories, and provisional filename-only evidence.
5. Continue to require an **actual payload IMDb/TMDb identifier** to count a description as *verified*. Filename-only links are provisional until separately corroborated.
6. Retain the exact canonical 13,180-film population, original Phase 1C split membership, strict 10-word cutoff, SHA-256 input pins, and read-only data handling.
7. Write to a new `v011` report directory. Do not replace, retrospectively rewrite, or delete v0.1 output.

## Limitations

This is an automated schema diagnostic. Only direct OMDb movie `plot` and TMDb movie `overview` structures with recognized IDs are accepted. A wrapper with an IMDb or TMDb identifier in a *separate parent or sibling object* may still be counted as unlinked, and should trigger a separate source-specific parser using the diagnostic paths. Some large JSON/JSONL inputs may be skipped under the bounded-parser safety gates. Source metadata cannot prove that synopsis wording existed before release. Any text leakage from reviews/ratings or retrospectively edited descriptions requires separate inspection. No corpus or TF–IDF vectors are built.

## Decision

- `AUDIT_COMPLETE_PROVENANCE_NOT_ESTABLISHED`: at least one recognized verified usable text record, but historical availability and modeling eligibility unresolved.
- `HOLD_NO_VERIFIED_USABLE_TEXT_DIAGNOSE_STRUCTURE`: zero verified usable matches; inspect detailed key paths and rejection diagnostics before attempting download/retraining.

If a later human or automated audit determines that an original input was misrecognized, publish another version rather than modifying frozen results.

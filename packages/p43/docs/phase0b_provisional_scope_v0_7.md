# Phase 0B v0.7 — Provisional U.S.-Theatrical Feature Scope

## Why v0.7 exists

Phase 0B v0.6 provides the formal manual-adjudication and final identity-freeze workflow, but the thesis does not need to stop while every difficult identity is reviewed. v0.7 creates a **provisional working scope** from the identities that are defensible now and is explicitly designed to be rerun after later manual corrections.

This is not a substitute for the eventual v0.6 identity freeze. It is a bridge that allows downstream scope/enrichment work to proceed without silently discarding unresolved films.

## Identity input

v0.7 uses:

1. every v0.5 auto-accepted IMDb ID (14,903 before any later manual work), and
2. any structurally valid completed v0.6 `accept_candidate` or `accept_external` decisions already present in the manual-adjudication worksheet.

Pending v0.6 rows and explicit `unresolved` decisions remain in the 16,492-row ledger but have no provisional working IMDb ID. No film is deleted because identity work is incomplete.

## Feature-film evidence

For rows with a working IMDb ID, v0.7 joins the retained IMDb `title.basics` snapshot.

The preferred provisional feature rule is:

- IMDb `titleType == movie`, and
- IMDb runtime strictly greater than 40 minutes.

If IMDb runtime is missing, the Rotten Tomatoes runtime may be used only as a **provisional fallback diagnostic**. Short, missing-runtime, non-movie, and missing-IMDb-basics cases are sent to review rather than silently excluded.

## U.S. theatrical evidence

v0.7 uses TMDB only after an IMDb identity is available.

The workflow uses the IMDb ID with TMDB's `/find` method, then calls the matched movie's `/release_dates` endpoint. A release is provisionally documented as U.S. theatrical when the country is `US` and TMDB release type is:

- `2` — theatrical (limited), or
- `3` — theatrical.

A lack of such a TMDB entry is **not yet a final thesis exclusion**. It is recorded as “not documented in TMDB” and retained for later verification because an external database can be incomplete.

## Credential handling

TMDB authentication uses the environment variable `TMDB_API_READ_TOKEN`. The token should be placed in the repository's `.env` file. `.env` is already Git-ignored and must never be committed.

## Provisional scope status

Only rows with:

- a current working IMDb identity,
- provisionally usable feature evidence, and
- documented TMDB U.S. release type 2 or 3

receive `phase0b_v07_provisional_scope_status = provisional_in_scope`.

All other records remain in the 16,492-row ledger with an explicit pending/review status. **v0.7 makes zero final thesis exclusions.**

## Updating later

After additional v0.6 manual decisions are entered:

1. validate the v0.6 worksheet;
2. rerun `build_phase0b_provisional_scope_bridge_v07.py`;
3. rerun the TMDB capture script, which reuses cached evidence and fetches new IMDb IDs only;
4. rerun `build_phase0b_provisional_us_scope_v07.py`.

Thus later identity corrections are additive/versioned rather than reasons to restart the thesis pipeline from scratch.

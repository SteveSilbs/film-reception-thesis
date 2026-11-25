# DMC Chapter 2.2 — TF-IDF Consolidated Closeout v0.8

A **completed, self-contained reporting package** for the verified v0.2–v0.7 retrospective plot-only TF-IDF work. Does not train or score any films.

## Files
- `docs/CHAPTER2_2_TFIDF_CONSOLIDATED_RESULTS.md` — thesis-oriented results narrative.
- `docs/INTERPRETATION_GUIDE.md` — caution on inference, temporal shift and test-set governance.
- `tables/` — machine-readable results, methods, limitations, RQ-to-evidence registry, temporal and uncertainty tables.
- `figures/` — figures linked in the main Markdown.
- `sources/v02`–`sources/v07` — copied uploaded aggregate files with normalized names, *no raw plot text*.
- `manifest.json` — package SHA-256 file hashes, source mapping, and scope.
- `scripts/verify_chapter2_2_tfidf_closeout_v08.py` — read-only verifier.

## Verify the extracted package

From the extracted package root:

```powershell
python scripts/verify_chapter2_2_tfidf_closeout_v08.py --root .
```

Or call your existing environment's Python. The verifier uses only Python's standard library and does not modify files. Expected status: `PASS_V08_REPORTING_CLOSEOUT_VERIFY`.

## Study boundary

Retrospective cached plot descriptions, not proven pre-release. Train 9,002; validation 2,297, test 1,881 never scored in this branch. v0.3/v0.4 validation had already been inspected. This package compiles existing evidence; it is not a new analysis of film-level data, and does not license external test evaluation. The independently completed local v0.7 verifier status was not supplied to this package; the uploaded v0.7 source outputs were hash-checked against their manifest.

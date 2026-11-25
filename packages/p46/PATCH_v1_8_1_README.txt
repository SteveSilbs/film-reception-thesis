PHASE 0 v1.8.1 WINDOWS FIX

This patch fixes the two test failures seen on Windows:

1. Parquet timestamps are now preserved as pandas datetime64[ns] instead of being coerced to microseconds.
2. The temporary SQLite review database is always closed before deletion, including when a validation error is intentionally raised.

Files changed:
  src/dmc_thesis/reproducibility.py
  src/dmc_thesis/reviews.py

The full v1.8.1 project also pins Python 3.13.7.

After copying the two changed files into your existing project, run:
  python -m pytest -q

You should see all tests pass. Then run:
  python scripts/run_phase0.py

When that finishes, run:
  python scripts/verify_phase0_outputs.py

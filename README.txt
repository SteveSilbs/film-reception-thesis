DMC flattened master builder v0.1.1 startup hotfix

Fixes ModuleNotFoundError: No module named 'dmc_thesis' by adding <repo>/src to sys.path before project-module imports.

Extract into the repository root and allow scripts/build_flat_us_theatrical_master_v01.py to overwrite the prior copy.

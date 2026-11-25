PHASE 0B v0.8 — PROVISIONAL SCOPE AUDIT & SELECTION DIAGNOSTICS

Install:
1. Copy the patch contents into the repository root and replace matching source/config/README files.
2. Keep the existing data, reports, .venv, and .env files.
3. Activate .venv.
4. Run: python -m pytest -q
5. Run: python scripts/build_phase0b_scope_audit_v08.py
6. Run: python scripts/verify_phase0b_v08_outputs.py

v0.8 does not reclassify films. It audits the existing v0.7 13,181 / 3,311 provisional split.
Target scores are used only after scope construction for descriptive selection diagnostics.
Final thesis exclusions made by v0.8: zero.

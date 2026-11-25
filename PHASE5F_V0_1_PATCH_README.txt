Phase 5F v0.1 — Tier 1 Entity Reception Synthesis

Purpose
-------
Adds a post-freeze descriptive synthesis of the existing Phase 5E-R Reception Atlas:
- critic-vs-audience X–Y maps for actor/writer/director/genre/production-company entities;
- standardized top-10 divisiveness, highest-joint, and lowest-joint tables;
- rank-1 champion summary and figure registry.

Scientific boundary
-------------------
- consumes only hash-verified Phase 5E-R outputs;
- reuses existing Phase 5E-R ranks without reranking;
- performs zero model fits and zero new bootstraps;
- does not reopen Model V1/V2 or Phase 5 model development;
- descriptive/post-outcome only; no causal claims.

Run
---
python scripts/verify_phase5er_v01_outputs.py
python scripts/build_phase5f_tier1_entity_reception_synthesis_v01.py
python scripts/verify_phase5f_v01_outputs.py

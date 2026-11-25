# Phase 1A v0.1 — Provisional Metadata Enrichment Baseline

## Purpose

Phase 1A v0.1 begins predictor construction from the current Phase 0B v0.8.2 provisional U.S.-theatrical feature corpus. It is intentionally a **metadata baseline**, not yet a final model matrix and not a final thesis-population freeze.

The input population is:

- `data/processed/phase0b_provisional_in_scope_v082.parquet`
- expected current row count: **13,180 films**
- one effective IMDb ID per film
- zero remaining duplicate effective IMDb IDs

If later Phase 0B manual adjudication adds or corrects identities, Phase 1A is rebuilt from the updated Phase 0B handoff rather than silently editing this artifact.

## Scientific separation from targets

Phase 1A v0.1 is target-blind. It does not attach or use:

- Rotten Tomatoes critic score
- Rotten Tomatoes audience score
- critic-audience score gap
- directional reception labels
- polarity/polarization labels

It also deliberately quarantines several fields that are available in the source but are unsuitable for the baseline predictor table because they are post-release or measurement-support variables:

- RT final/accumulated box office
- RT streaming-release date
- critic-review support/count fields
- award outcomes

The purpose is to keep the first predictor backbone temporally and conceptually upstream of the reception outcomes wherever practical.

## Sources reused

No new external API is required in v0.1. The build reuses the same pinned sources already retained locally from Phase 0/0B:

1. Phase 0 canonical RT candidate cohort
2. Phase 0B v0.8.2 provisional in-scope handoff
3. IMDb `title.crew.tsv.gz`
4. IMDb `title.principals.tsv.gz`
5. IMDb `name.basics.tsv.gz`
6. TMDB U.S.-release evidence already carried in the Phase 0B v0.8.2 handoff

The three IMDb input hashes are asserted against the snapshots previously used in Phase 0B.

## Canonical RT metadata attached

The build performs a strict one-to-one `film_id` merge back to the canonical Phase 0 dataset for target-free metadata:

- title
- MPA/MPAA rating
- rating contents
- theatrical release date
- runtime
- genre
- original language
- director
- writer
- distributor
- sound mix

If a field already present in the Phase 0B artifact disagrees with the canonical Phase 0 value, execution stops.

## IMDb personnel enrichment

For each effective IMDb ID in the 13,180-film handoff, the build extracts:

- directors from `title.crew`
- writers from `title.crew`
- principal performers/participants from `title.principals`
  - actor
  - actress
  - self
  - principal ordering 1–10

Person IDs are joined to `name.basics` to retain:

- IMDb `nconst`
- primary name
- birth year where available
- death year where available
- primary-profession string

The normalized personnel artifact is kept separately from the one-row-per-film backbone. This avoids prematurely flattening all person-level information into high-cardinality modeling columns and permits later career-history feature engineering.

## One-row-per-film metadata backbone

The baseline derives deterministic metadata such as:

- RT and TMDB U.S. theatrical dates
- release year
- release decade
- release month
- release quarter
- release day of week
- release season
- RT vs. TMDB theatrical-date difference
- RT runtime
- IMDb runtime
- preferred runtime (IMDb when present, otherwise RT)
- runtime source
- RT vs. IMDb runtime difference
- IMDb start year
- RT vs. IMDb year difference
- normalized MPA rating
- normalized rating-content list and count
- RT genre list, primary genre, and genre count
- IMDb genre list, primary genre, and genre count
- literal RT/IMDb genre-set agreement diagnostic
- original language
- distributor
- sound mix
- RT director/writer names and counts
- IMDb director/writer IDs, names, and counts
- IMDb principal-cast IDs, names, and counts
- TMDB limited/theatrical release pattern
- Phase 0B identity/scope provenance

The strings containing titles, person names, source IDs, and scope provenance are retained for auditability but are not automatically treated as model predictors.

## Predictor eligibility is not finalized in v0.1

The field registry categorizes columns as:

- identifier/context
- provenance/scope
- cross-source diagnostic
- candidate predictor for Phase 1B review
- candidate requiring encoding review

Phase 1B will decide the final predictor representation, including treatment of high-cardinality fields such as distributor and personnel identities.

## Cross-source diagnostics

v0.1 reports RT/IMDb/TMDB disagreements rather than silently resolving them. The conflict summary and review queue evaluate:

- RT vs. IMDb runtime difference
- RT theatrical year vs. IMDb start-year difference
- RT theatrical date vs. first TMDB U.S. theatrical date

The queue is diagnostic only; it does not remove films from the 13,180-film provisional corpus.

## Outputs

Primary processed artifacts:

- `data/processed/phase1a_metadata_backbone_v01.parquet`
- `data/processed/phase1a_metadata_backbone_v01.csv.gz`
- `data/processed/phase1a_imdb_person_links_v01.parquet`
- `data/processed/phase1a_imdb_person_links_v01.csv.gz`

Primary reports:

- `reports/phase1a/phase1a_v01_summary.json`
- `reports/phase1a/phase1a_v01_field_registry.csv`
- `reports/phase1a/phase1a_v01_quarantined_fields.csv`
- `reports/phase1a/phase1a_v01_missingness.csv`
- `reports/phase1a/phase1a_v01_cross_source_conflict_summary.csv`
- `reports/phase1a/phase1a_v01_cross_source_conflict_queue.csv`
- `reports/phase1a/phase1a_v01_mpa_rating_levels.csv`
- `reports/phase1a/phase1a_v01_primary_genre_levels.csv`
- `reports/phase1a/phase1a_v01_language_levels.csv`
- `reports/phase1a/phase1a_v01_distributor_levels.csv`
- `reports/phase1a/phase1a_v01_tmdb_release_pattern_levels.csv`
- `reports/phase1a/phase1a_v01_person_role_counts.csv`
- `reports/phase1a/phase1a_v01_output_hashes.json`

## Run sequence

```powershell
python -m pytest -q
python scripts/build_phase1a_metadata_baseline_v01.py
python scripts/verify_phase1a_v01_outputs.py
```

No TMDB token or web request is needed for this Phase 1A v0.1 build.

## Next stage

After inspecting missingness, personnel coverage, categorical distributions, and source conflicts, the next planned stage is:

**Phase 1B — Feature Engineering & Predictor Eligibility Review**

That stage will decide how the baseline metadata becomes model features and which additional sources are worth acquiring.

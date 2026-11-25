# DMC Chapter 3 — Actor film-reception trajectories v0.1

## Goal

Descriptive Chapter 3 charts for actor-associated Rotten Tomatoes **film scores**, not evaluation of an individual actor's performance and not prediction. The program uses the full available person-film acting-credit bridge and canonical 1970–April 12, 2023 film corpus.

## Default inputs

**Repository:** `C:\Users\steph\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis`

- `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`: one row per canonical film; `imdb_id` or `film_id`, `release_year`, `critic_score`, `audience_score`, and optional theater/release-date fields.
- `reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`: Phase 5L person×film×role bridge; `person_id`, `film_key`, `role`, optional `person_name`. Only `role=actor` and equivalent explicit acting roles are used. Age does not constrain this descriptive analysis.

The Phase 5L bridge previously contained 115,932 actor credits, 52,560 actor identities, and actor links covering 12,214 films. **These are prior audit figures, not new computed results.** The script recalculates the actual eligible population and records how many actor-linked films are represented. The full canonical corpus contains 13,180 films, but some films have no documented actor link in this bridge.

The script joins film credit records to the **canonical master scores** and checks that >90% of bridge actor-film rows match a canonical `imdb_id` or `film_id` key. It aborts on missing necessary columns, many-to-many film-key matches, or scores outside 0–100.

## One-command PowerShell run

Extract `DMC_Chapter3_Actor_Career_Trajectories_v01.zip` into Downloads, then:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter3_Actor_Career_Trajectories_v01"
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Actor_Career_v01.ps1" -RepoRoot $repo
```

PowerShell launcher finds `.venv` (or `.venv_phase6s`) and checks `numpy`, `pandas`, `matplotlib`, and `pyarrow`.

To explicitly override the bridge if your file moved:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Actor_Career_v01.ps1" `
  -RepoRoot $repo `
  -BridgePath "reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz"
```

## Requested analyses

### A. Earliest vs latest observed movie

Each actor's first and last **observed film within this corpus** is identified by canonical release year and, where available, an exact matching release date. Plot the pair of **film** scores: `x = first scored film`, `y = last scored film`, separately for critic and audience. A diagonal `y=x` indicates no change.

Primary inclusion requires at least **two distinct films in two distinct release years**, both film scores and stable `person_id`, plus unambiguous date ordering at career endpoints. When an actor's first or last year contains multiple films and dates cannot disambiguate their chronology, the actor is flagged and excluded from the primary first/last comparison, rather than assigning an arbitrary first film.

### B. Up, down, neutral endpoint histogram

For each score, change = latest film minus earliest film (−100 to +100). The categorical bar plot uses **Neutral = exactly unchanged (0 score points)** by default. A separate sensitivity chart and CSV also use **Neutral = within ±5 points**. `Up` and `Down` are strictly above/below the neutral band. A real numeric histogram visualizes the full difference distribution.

### C. Every film and actor slopes

Fit a separate unweighted OLS regression for each actor and each score, using all of their observed linked films:

`film_score = actor_intercept + actor_slope * release_time_in_years + residual`

Slope is exported in **score points per calendar year** and **score points per decade**. The broad eligible set uses ≥3 scored films across ≥2 different release years. A more stable sensitivity subgroup has ≥5 films and at least 10 calendar years of observed span. OLS slope estimates are available for two-film actors too, but they are not included in the all-film slope figures because with two films the slope is just an endpoint comparison.

Figures include a faint overlay of every slope-eligible actor's complete scored film trajectory, ranked dots representing *every* fitted actor slope, histograms of slopes in the robust subgroup, and individually labeled all-film charts for the 12 most prolific robust-support actors. Histogram tails outside the 1st–99th percentiles are clipped **only for plotting**; every value remains in the CSV.

## Output

`reports/chapter3/actor_career_trajectories_v01/`

| File | Contents |
|---|---|
| `01_first_vs_last_critic_audience.png` | Two critic/audience scatterplots, earliest vs latest film scores |
| `02_up_down_neutral_counts.png` | Categorical counts, default neutral means exact score tie |
| `02b_first_last_change_histograms.png` | Distribution of first-to-last score changes |
| `02c_up_down_neutral_5point_sensitivity.png` | Alternative definition of neutral (±5) |
| `03_slope_histograms_robust.png` | Distributions of actor-level OLS slopes, critic/audience |
| `03b_actor_critic_vs_audience_slopes.png` | Correspondence of critic and audience actor slopes |
| `03c_sample_actor_all_film_trajectories.png` | Twelve prolific actors, all films, raw trajectories and fitted lines |
| `03d_every_actor_slope_rank.png` | A point for each actor's measured slope |
| `03e_all_actor_film_trajectory_overlay.png` | One faint line per actor: all films used, both score types |
| `all_actors_first_last_and_ols_slopes.csv` | Complete actor-level summary, including score deltas, slopes, eligibility, ambiguity flags, and movie endpoints |
| `actor_film_score_panel.csv.gz` | All deduplicated scored actor×film rows with chronology |
| `career_change_category_counts.csv` | Up/neutral/down under exact and ±5 neutral definitions |
| `actors_eligible_first_last.csv` | Primary eligible first/last rows |
| `example_actors_in_figure_03c.csv` | Actors chosen for readable individual plots |
| `analysis_summary.json` / `summary.txt` | Actual counts, denominator, exclusions, dates, input hashes |

**What to upload here:** `summary.txt`, `analysis_summary.json`, and the figure PNGs for interpretation. Upload the actor-level CSV if you want detailed rankings, per-actor slopes, or career-specific examples.

## Important restrictions

- The corpus is restricted to **US theatrical films in the study and only actors represented in the existing bridge**. It is not an actor's entire real-world filmography, career debut, or last-ever performance.
- Film-level Rotten Tomatoes critic and audience scores are **not personal performance scores**. Multiple actors share the same film outcome. A slope does not isolate an actor's effect on reception.
- Modern scores are measurements at the corpus snapshot, not necessarily reviews or scores observed in the release year.
- 1970s/1980s and later films may have distinct review availability and historical rating characteristics.
- Comparisons can be distorted by changing genres, acting prominence, cast billing, selective survival, and fewer late-career films. Slope is descriptive, not causal.
- Observed career duration is used; do not claim an actor retired or that their first corpus film was their debut.
- No train/test framework is used for descriptive Chapter 3 plots; all eligible linked films are included.

## Reproducing checks

```powershell
& "$repo\.venv\Scripts\python.exe" -m pytest "$pkg\tests" -q
```

Offline synthetic-data tests cover join protection, role filtering, duplicate credit removal, endpoints, OLS slopes, score ranges, eligibility and plotting. Synthetic test outputs are NOT thesis results.

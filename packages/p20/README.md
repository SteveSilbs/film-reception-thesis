# DMC Chapter 3 — Next 15 Most Prolific Actors, OLS Linear Trends v0.1

## What this does

Produces **two simple Matplotlib charts** for actors in **ranks 16–30** based on distinct scored U.S.-theatrical films in the canonical thesis corpus:

1. `01_next15_critic_score_linear_trends.png` / `.svg`
2. `02_next15_audience_score_linear_trends.png` / `.svg`

Both figures contain **ONLY actor-specific dashed OLS fitted lines** over each actor's actually observed release-year span. No film-to-film zigzags, markers, or invented intercepts. Each legend entry includes the actor's film count and fitted slope (RT points per decade).

Additional audit tables: `next15_actor_selection.csv`, `next15_actor_film_points.csv`, `next15_fitted_linear_trends.csv`, `run_summary.json`.

## Exact actors identified from the original thesis actor summary

The included `expected_top30_actor_rankings.csv` is derived from the previously completed `all_actors_first_last_and_ols_slopes.csv`; rank ties are resolved by actor name alphabetically, then person ID.

| Rank | Actor | Films |
| ---: | --- | ---: |
| 16 | Ethan Hawke | 53 |
| 17 | Jeff Bridges | 53 |
| 18 | John Cusack | 52 |
| 19 | Keanu Reeves | 52 |
| 20 | Meryl Streep | 52 |
| 21 | Richard Jenkins | 52 |
| 22 | Donald Sutherland | 51 |
| 23 | Antonio Banderas | 50 |
| 24 | Danny Glover | 50 |
| 25 | Nicole Kidman | 50 |
| 26 | Bill Murray | 49 |
| 27 | Christopher Walken | 49 |
| 28 | John Leguizamo | 49 |
| 29 | Robin Williams | 49 |
| 30 | Steve Buscemi | 49 |

## How to run, Windows PowerShell

1. Extract `DMC_Chapter3_Next15_Actor_Linear_Trends_v01.zip` to your `Downloads` folder.
2. Open **PowerShell** and paste:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter3_Next15_Actor_Linear_Trends_v01"
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Next15_Actor_Trends.ps1" -RepoRoot $repo
```

The launcher searches your repository's `.venv` / `.venv_phase6s`, or uses `py -3`, and checks `numpy`, `pandas`, `matplotlib`, and `pyarrow`.

Output is written to:

`reports\chapter3\next15_actor_linear_trends_v01\`

## Required inputs (use either source mode)

**Mode A — existing scored actor-film panel (preferred, automatic if available)**

`reports/chapter3/actor_career_trajectories_v01/actor_film_score_panel.csv.gz`

**Mode B — original canonical source files (automatic fallback)**

- `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`
- `reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`

Mode B uses the original actor career analysis's `build_panel` method, bundled as `career_v01_reference.py`, to preserve the same role restrictions, film matching, score validation, release dates, and film deduplication.

Explicit override if your files moved:

```powershell
powershell -ExecutionPolicy Bypass -File "$pkg\Run_Next15_Actor_Trends.ps1" `
    -RepoRoot $repo `
    -MasterPath "data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet" `
    -BridgePath "reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz"
```

Use `-PanelPath "C:\path\actor_film_score_panel.csv.gz"` to explicitly supply the panel instead.

### If ranking parity fails

The script deliberately checks that the **top 30** IDs, counts and fitted slopes match the earlier figure-generation run. Differences indicate a different data snapshot, altered dates, or a different actor-film bridge. Examine the reported mismatch first. To intentionally use a changed corpus, rerun the same command adding `-AllowRankingDrift`; the output will then reflect **new** ranks rather than claiming reproduction of the old figures.

## Technical design

- Rank by distinct actor-film credits, tie-breaking actor name then ID.
- Use the 16th–30th records, not ranks 1–15 repeated.
- Fit unweighted OLS: score = intercept + slope × decimal release year, separately for each actor and score type.
- Plot fitted line **only over the actor's observed film release dates** (no extrapolation to 1970 or 2023 when outside the observed career).
- 0–100 vertical scale; 1970–2023 horizontal axis; PNG at 300dpi and vector SVG.
- Film-level Rotten Tomatoes ratings are NOT direct measurements of acting performance; the analysis is retrospective and noncausal. An actor's earliest/latest observed corpus credit is NOT necessarily their professional debut/retirement.

## Tests

```powershell
& "$repo\.venv\Scripts\python.exe" -m pytest "$pkg\tests" -q
```

The tests use **synthetic data** and do not produce real thesis figures. Actual charts require the local canonical film scores and actor-film bridge/panel; their absence in the packaged files is intentional.

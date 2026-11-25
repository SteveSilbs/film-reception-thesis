# DMC Chapter 3 — Actor Career Trajectory Statistical Audit v0.4

## Why this phase exists

The 2026-11-12 v0.3 analysis retained the same **3,773 actors** in all 1,000 shared-film positive-multiplier replicates. It reported the following original (full-sample) actor-level prevalence of negative film-score slopes:

| Score | Raw scores | Year-centered scores | Adjustment (centered minus raw) |
|---|---:|---:|---:|
| Critic | 58.65% | 64.30% | +5.65 percentage points |
| Audience | 62.50% | 59.98% | −2.52 percentage points |

However, the original critic adjustment estimate fell outside v0.3's central 2.5–97.5% range under the full-strength Exponential(1) film-weight perturbation. The prevalence statistic is discontinuous at slope zero, so this difference can arise when near-zero actor slopes switch sign under large perturbations. **v0.4 evaluates this issue rather than treating these resampling ranges as formal 95% confidence intervals.**

v0.4 also addresses the large differences between career-entry decades by constructing a **descriptive common-support comparison** of early (first observed 1970–1989) versus later (first observed 1990–2019) actors, standardizing on observed film count and calendar-year span. The first observed film is *not* guaranteed to be the actor's actual debut.

## Inputs (existing thesis files)

1. `data/processed/dmc_us_theatrical_master_1970_2023-04-12_v051_release_timing.parquet`
2. `reports/phase5l/phase5l_v02_person_film_age_reception_bridge.csv.gz`
3. `reports/chapter3/actor_trajectory_statistical_audit_v02/all_actors_year_adjusted_trajectory_audit.csv`

The third input is essential for strict **v0.2 baseline parity**. All three are read-only. Frozen cohort membership is based on the original `robust_corrected` flag. The tool bundles unchanged v0.1/v0.2/v0.3 analytical modules for reproducibility; it does **not** rerun or overwrite prior phases.

## Windows PowerShell — full analysis

Save `DMC_Chapter3_Trajectory_Statistical_Audit_v04.zip` in `Downloads`, then paste:

```powershell
$repo = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$pkg  = "$HOME\Downloads\DMC_Chapter3_Trajectory_Statistical_Audit_v04"

Expand-Archive `
  -LiteralPath "$HOME\Downloads\DMC_Chapter3_Trajectory_Statistical_Audit_v04.zip" `
  -DestinationPath "$HOME\Downloads" `
  -Force

powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Trajectory_Statistical_Audit_v04.ps1" `
  -RepoRoot $repo
```

The launcher uses `.venv\Scripts\python.exe` from the project repository. If any of `numpy`, `pandas`, `matplotlib`, or `pyarrow` is missing, it installs the missing requirements. No data file is overwritten. By default it runs **500 replicates at each of four strengths** and reestimates annual means at strengths 0.25 and 1.0.

For an optional smoke test (15 replicates per strength, not for reporting):

```powershell
powershell -ExecutionPolicy Bypass `
  -File "$pkg\Run_Trajectory_Statistical_Audit_v04.ps1" `
  -RepoRoot $repo -Quick
```

If desired, include `-Reps 1000` for more repetitions per strength or `-ReestimateAll` to recompute the annual reference at every strength. `-SkipReestimation` runs only the frozen-year reference, which is closer to the original v0.2 estimand. The two reestimation switches cannot be combined.

To view the results:

```powershell
$out = "$repo\reports\chapter3\actor_trajectory_statistical_audit_v04"
Get-Content "$out\summary.txt"
explorer $out
```

## Analysis A — Film-level perturbation strength

For each canonical film, draw the same exponential weight once per replicate. For strength `s`, apply:

`w_film = (1 - s) + s * Exp(1)`

with `s = 0.10, 0.25, 0.50, 1.00`.

- `s = 1` reproduces v0.3's full-strength Exponential(1) weighting.
- `s = 0.10` keeps weights closer to one, reducing the perturbation strength.
- All weights remain strictly positive. Every actor retains every original film and release year.
- **The same film receives the same weight for all credited actors.**
- The exponential draws for a given replicate are shared across the four strengths for a paired sensitivity comparison.
- Raw and year-centered within-actor film-score slopes are re-estimated using weighted OLS, expressed as score points per decade.
- The primary run uses **frozen** annual reference means from the full canonical film corpus. Optionally, weighted annual means are recomputed counting **each unique film once**, not once per credited actor.
- Record 2.5th, 50th and 97.5th percentiles **as sensitivity distributions, not confidence intervals**.

If the median resampled prevalence moves closer to the original full-sample estimate as strength decreases, that is evidence that **weight magnitude** contributes to the earlier displacement. It is not proof that a particular strength has valid inferential coverage.

## Analysis B — Neutral slope sensitivity

The original binary classification was `negative if slope < 0`. The new analysis also classifies actors as follows:

- Negative: slope `< -1` RT point per decade.
- Neutral: `-1 <= slope <= +1` point per decade.
- Positive: slope `> +1` point per decade.

The ±1 threshold is **descriptive and prespecified**, not a clinically or statistically validated effect size. It helps assess sensitivity to near-zero regression lines.

## Analysis C — Career-entry cohorts on common support

Define entry group using **the decade of the actor's first film observed within this corpus**, not birth date or professional debut:

- Earlier: 1970–1989.
- Later: 1990–2019.

Within each group classify:

- Number of observed films: **5–7**, **8–14**, **15+**.
- Observed career span: **10–14**, **15–19**, **20–29**, **30+** years.

A common cell is retained only when **both** entry groups contain at least ten actors in that cell. For each outcome and score scale (raw or centered), compute each group's negative-slope rate in each cell. Standardize both groups to **the same pooled cell-size weights**, using the combined population of actors in the retained cells. Report excluded actors explicitly and the number of retained cells.

This analysis is **not** causal matching or formal regression adjustment. It removes *only* observable film-count/span composition differences in the retained categories. It does not equalize calendar-release periods, genres, production circumstances, role prominence, career selection, or censoring of careers in April 2023. An actor's film score is not a rating of their acting performance.

### Preliminary values from the uploaded v0.2 actor CSV

A standalone reanalysis of the user's uploaded actor-level file finds **3,561** actors in **10 common-support cells** when the ten-per-group threshold is used (1,498 earlier; 2,063 later):

| Negative slopes after common-support standardization | Earlier | Later |
|---|---:|---:|
| Raw critic | 77.24% | 50.08% |
| Year-centered critic | 69.36% | 63.27% |
| Raw audience | 73.14% | 60.19% |
| Year-centered audience | 65.73% | 59.70% |

The full local v0.4 script independently re-generates these from the original actor bridge and prior actor CSV; it will **not** assume these numbers without validation.

## Expected output folder

`reports/chapter3/actor_trajectory_statistical_audit_v04/`

| File | Contents |
|---|---|
| `summary.txt` | Key findings, direct baseline parity and strength sensitivity |
| `analysis_summary.json` | Audit status, source hashes, cohort and run settings |
| `neutral_band_baseline.csv` | Full-sample raw/adjusted negative/neutral/positive actor percentages under exact and ±1 band |
| `perturbation_replicates.csv` | Every perturbation replicate and classification for each strength, outcome and annual-reference mode |
| `perturbation_percentile_summary.csv` | Full-sample point estimates, multiplier medians, percentile ranges and displacement |
| `film_weight_diagnostics.csv` | Film multiplier min/max, effective sample size and unchanged actor cohort |
| `entry_decade_results.csv` | Unadjusted entry-decade descriptive breakdown |
| `entry_support_cell_counts.csv` | Film-count/span support by entry group |
| `common_support_cohort_comparison.csv` | Pooled-cell-standardized earlier vs later percentages and exclusions |
| `frozen_cohort_metadata.csv` | Actor IDs and prespecified cohort metadata, without score outcomes |
| `01_perturbation_strength_sensitivity.png` | Median adjustment effect by perturbation strength with sensitivity percentile bars |
| `02_resampling_centering_diagnostic.png` | Resampling median displacement from full-sample estimate |
| `03_neutral_band_sensitivity.png` | Negative-slope percentage using zero and ±1 bands |
| `04_common_support_cohort_comparison.png` | Early versus later standardized, year-centered slope prevalences |
| `05_entry_decade_context.png` | Historical cohort trend, with counts |

## What to upload

For interpretation, upload:

1. `analysis_summary.json`
2. `perturbation_percentile_summary.csv`
3. `neutral_band_baseline.csv`
4. `common_support_cohort_comparison.csv`
5. The five PNG figures (or a ZIP of the entire v0.4 output directory).

Do not interpret percentile ranges from the multiplier perturbation as classical confidence intervals. No p-values, causal effects, or true career-debut claims are generated.

## Tests

From inside the extracted package, execute:

```powershell
& "$repo\.venv\Scripts\python.exe" -m unittest discover -s "$pkg\tests" -v
```

Five automated tests cover positive shared-film weights, slope-band boundaries, actor-matched cohort calculations, and an end-to-end synthetic run (including outputs). These synthetic tests do not replace the strict production-data parity check when the real thesis data are available.

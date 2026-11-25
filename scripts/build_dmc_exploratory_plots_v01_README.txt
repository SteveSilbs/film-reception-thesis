DMC EXPLORATORY PLOT PACKAGE v0.1

1. Place:
   build_dmc_exploratory_plots_v01.py
   in:
   scripts\

2. From the repository root, with .venv active, run:

   python scripts\build_dmc_exploratory_plots_v01.py

3. Default input:
   data\processed\dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet

4. Default output:
   reports\dmc_exploratory_plots_v01\

Key outputs:
   REPORT.md
   plot_manifest.csv
   run_summary.json
   detected_columns.json
   output_hashes.csv
   plots\
   tables\

Useful variations:

   python scripts\build_dmc_exploratory_plots_v01.py --top-genres 15

PowerShell multiline example:

   python scripts\build_dmc_exploratory_plots_v01.py `
       --top-numeric-plots 10 `
       --top-categorical-plots 10

If a plot family is skipped, inspect:
   reports\dmc_exploratory_plots_v01\tables\detected_columns.csv

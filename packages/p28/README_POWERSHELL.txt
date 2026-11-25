DMC CHAPTER 3.9 — READ-ONLY DISTRIBUTIONAL EVIDENCE CLOSEOUT v0.1
================================================================
Inputs: Chapter 3.8 full-corpus paired-bootstrap/period restriction outputs.
Does NOT run new outcome models, produce new p values, modify old results,
or confer independent replication or causality.

Run these commands in Windows PowerShell. NEVER concatenate commands and
`& $py` without a line break.

Expand-Archive `
  -LiteralPath "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_9_Final_Evidence_Closeout_v01.zip" `
  -DestinationPath "$env:USERPROFILE\Downloads" `
  -Force

$root = "$env:USERPROFILE\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis"
$py = "$root\.venv\Scripts\python.exe"
$scriptDir = "$env:USERPROFILE\Downloads\DMC_Chapter3_Phase3_9_Final_Evidence_Closeout_v01"

& $py -m pip install -r "$scriptDir\requirements.txt"
& $py -m pytest -q "$scriptDir\test_chapter39_closeout_v01.py"

& $py "$scriptDir\run_chapter39_closeout_v01.py" `
  --root "$root" `
  --output "$root\reports\chapter3\phase3_9_final_evidence_closeout_v01"

The run verifies the canonical master input SHA-256 and Chapter 3.8 reporting
reconciliation. It refuses to overwrite a populated output directory.

Output files:
  chapter39_summary.txt
  chapter39_evidence_closeout.md
  chapter39_two_hypotheses.json
  chapter39_source_manifest.json
  chapter39_figure_D01_period_sensitivity.png
  chapter39_figure_G01_period_sensitivity.png

If you see a SOURCE QA FAILED error, do not change data or disable the hash
check: compare with your original Chapter 3.8 output files.

The 1980–2018 restricted fits have NO separate confidence intervals and
cannot support independent significance assertions.

To use the current conversation-uploaded files instead of the repository:
  python run_chapter39_closeout_v01.py --period <period.csv> \
    --bootstrap <extended.csv> --summary <chapter38_summary.txt> --output <new_directory>
(The final example is explanatory pseudocode; on PowerShell use backticks.)

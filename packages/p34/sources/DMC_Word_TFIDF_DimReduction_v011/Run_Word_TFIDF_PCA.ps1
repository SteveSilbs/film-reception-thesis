param(
  [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
  [string]$Corpus = "",
  [string]$TextColumn = "",
  [string]$Splits = "",
  [ValidateSet('plot','reviews')][string]$Source = "plot",
  [ValidateSet('svd','pca')][string]$Reducer = "svd",
  [int]$Components = 100,
  [int]$MaxFeatures = 20000,
  [switch]$DerivedTemporalSplit
)
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot 'run_word_tfidf_pca.py'
$venvPrimary = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$venvSecondary = Join-Path $RepoRoot '.venv_phase6s\Scripts\python.exe'
if (Test-Path $venvPrimary) { $python = $venvPrimary }
elseif (Test-Path $venvSecondary) { $python = $venvSecondary }
else { throw "No existing repo Python environment found at $venvPrimary or $venvSecondary" }
Write-Host "Repository: $RepoRoot"
Write-Host "Python: $python"
& $python -c 'import pandas,numpy,scipy,sklearn,matplotlib,joblib,pyarrow'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing missing analysis dependencies into the selected virtual environment...'
    & $python -m pip install pandas numpy scipy scikit-learn matplotlib joblib pyarrow
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed.' }
}
$argsList = @($scriptPath, '--repo-root', $RepoRoot, '--source', $Source,
  '--reducer', $Reducer, '--n-components', $Components, '--max-features', $MaxFeatures)
if ($Corpus) { $argsList += @('--corpus', $Corpus) }
if ($TextColumn) { $argsList += @('--text-column', $TextColumn) }
if ($Splits) { $argsList += @('--splits', $Splits) }
if ($DerivedTemporalSplit) { $argsList += '--derived-temporal-split' }
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "Experiment failed (exit code $LASTEXITCODE)." }

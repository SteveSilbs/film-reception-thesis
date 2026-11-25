param(
  [ValidateSet('1','2','3','all')][string]$Batch = '1',
  [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
  [string]$Only = '',
  [int]$Jobs = 2,
  [switch]$Quick,
  [switch]$Preflight,
  [switch]$CompareOnly,
  [switch]$Force
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = (Resolve-Path -LiteralPath $RepoRoot -ErrorAction Stop).Path
$python = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $repo '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $python)) {
  throw "Cannot find Python in either $repo\.venv_phase6s or $repo\.venv. The analysis uses your existing thesis venv."
}
Write-Host ''
Write-Host '==============================================' -ForegroundColor Cyan
Write-Host 'DMC THESIS / TF-IDF ENGLISH STOPWORD ABLATION' -ForegroundColor Cyan
Write-Host '==============================================' -ForegroundColor Cyan
Write-Host "Repo:   $repo"
Write-Host "Python: $python"
Write-Host "Batch:  $Batch"
if ($Quick) { Write-Warning 'QUICK mode is a smoke test only: DO NOT report these metrics in the thesis.' }
$env:PYTHONUTF8 = '1'
$env:MPLBACKEND = 'Agg'
$env:OPENBLAS_NUM_THREADS = [string][Math]::Max(1,$Jobs)
$env:MKL_NUM_THREADS = [string][Math]::Max(1,$Jobs)
# Reuse installed packages; only install packages that are actually missing.
if (-not $CompareOnly -and -not $Preflight) {
  $checks = @(
    @('numpy','numpy'),@('pandas','pandas'),@('scipy','scipy'),
    @('sklearn','scikit-learn'),@('pyarrow','pyarrow'),
    @('matplotlib','matplotlib'),@('joblib','joblib'),
    @('vaderSentiment','vaderSentiment'),@('textblob','textblob')
  )
  $missing = @()
  foreach ($pair in $checks) {
    & $python -c "import importlib.util,sys;sys.exit(0 if importlib.util.find_spec('$($pair[0])') else 1)"
    if ($LASTEXITCODE -ne 0) { $missing += $pair[1] }
  }
  if ($missing.Count -gt 0) {
    Write-Host "Installing only missing packages: $($missing -join ', ')" -ForegroundColor Yellow
    & $python -m pip install @missing
    if ($LASTEXITCODE -ne 0) { throw 'Required package installation failed.' }
  }
}
$argsToPython = @(
  (Join-Path $PSScriptRoot 'run_experiments.py'),
  '--repo-root', $repo,
  '--package-root', $PSScriptRoot,
  '--batch', $Batch,
  '--jobs', [string]$Jobs
)
if ($Only) { $argsToPython += @('--only', $Only) }
if ($Quick) { $argsToPython += '--quick' }
if ($Force) { $argsToPython += '--force' }
if ($Preflight) { $argsToPython += '--preflight' }
if ($CompareOnly) { $argsToPython += '--compare-only' }
& $python @argsToPython
if ($LASTEXITCODE -ne 0) { throw "TF-IDF batch $Batch failed (exit code $LASTEXITCODE). See console.log in the output experiment folder." }
Write-Host ''
Write-Host 'COMPLETED: compare results with the HTML and CSV in:' -ForegroundColor Green
$suffix = 'FULL'
if ($Quick) { $suffix = 'QUICK' }
Join-Path $repo "reports\chapter2\english_stopword_ablation_v01\$suffix"

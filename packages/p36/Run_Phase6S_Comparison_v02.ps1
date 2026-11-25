param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [int]$Bootstrap = 5000,
    [int]$SubgroupBootstrap = 1000,
    [int]$Seed = 5306,
    [string]$ReviewCountColumn = "",
    [string]$YearColumn = "",
    [string]$GenreColumn = ""
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $RepoRoot)) { throw "Repository not found: $RepoRoot" }
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
$script = Join-Path $PSScriptRoot 'analyze_phase6s_correlations_v02.py'
$python = Join-Path $RepoRoot '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $python)) {
    throw "No thesis Python environment found. Activate your environment or install .venv_phase6s."
}
Write-Host "Repository: $RepoRoot"
Write-Host "Python: $python"
& $python -c 'import numpy, pandas, matplotlib, pyarrow'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing required analysis packages into the selected thesis environment...' -ForegroundColor Yellow
    & $python -m pip install numpy pandas matplotlib pyarrow
    if ($LASTEXITCODE -ne 0) { throw 'Package installation failed.' }
}
$cmdargs = @($script, '--repo-root', $RepoRoot, '--bootstrap', "$Bootstrap", '--subgroup-bootstrap', "$SubgroupBootstrap", '--seed', "$Seed")
if ($ReviewCountColumn) { $cmdargs += @('--review-count-column', $ReviewCountColumn) }
if ($YearColumn) { $cmdargs += @('--year-column', $YearColumn) }
if ($GenreColumn) { $cmdargs += @('--genre-column', $GenreColumn) }
& $python @cmdargs
if ($LASTEXITCODE -ne 0) { throw "Phase 6S analysis failed, code: $LASTEXITCODE" }
Write-Host "Results: $RepoRoot\reports\chapter2\phase6s_sentiment_comparison_v02" -ForegroundColor Green

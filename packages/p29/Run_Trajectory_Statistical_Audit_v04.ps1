param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [int]$Reps = 500,
    [int]$Seed = 43,
    [int]$MinCommonCell = 10,
    [switch]$Quick,
    [switch]$ReestimateAll,
    [switch]$SkipReestimation,
    [string]$Master = "",
    [string]$Bridge = "",
    [string]$PriorActorCsv = ""
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath $RepoRoot -ErrorAction Stop).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Thesis Python environment not found: $python"
}
$script = Join-Path $PSScriptRoot 'trajectory_statistical_audit_v04.py'
if (-not (Test-Path -LiteralPath $script)) { throw "Missing package script: $script" }
& $python -c "import numpy, pandas, matplotlib, pyarrow"
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Missing dependencies; installing into the thesis .venv environment.'
    & $python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
if ($Quick) { $Reps = 15 }
$arguments = @($script, '--repo-root', $repo, '--reps', [string]$Reps,
    '--seed', [string]$Seed, '--min-common-cell', [string]$MinCommonCell)
if ($Quick) {
    $arguments += @('--output', (Join-Path $repo 'reports\chapter3\actor_trajectory_statistical_audit_v04_QUICK'))
}
if ($ReestimateAll) { $arguments += '--reestimate-all' }
if ($SkipReestimation) { $arguments += '--skip-reestimation' }
if ($Master) { $arguments += @('--master', $Master) }
if ($Bridge) { $arguments += @('--bridge', $Bridge) }
if ($PriorActorCsv) { $arguments += @('--prior-actor-csv', $PriorActorCsv) }
Write-Host "Repository: $repo"
Write-Host "Python: $python"
Write-Host "Perturbation replicates per strength: $Reps"
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Trajectory v0.4 audit failed (exit code $LASTEXITCODE)." }

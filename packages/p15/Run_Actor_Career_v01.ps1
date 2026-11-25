param(
    [string] $RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [string] $MasterPath = "",
    [string] $BridgePath = "",
    [string] $OutputDir = "",
    [double] $NeutralBand = 0,
    [int] $ExampleActors = 12
)
$ErrorActionPreference = "Stop"
$pkgDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$scriptPath = Join-Path $pkgDir "actor_career_trajectories.py"
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
if (-not (Test-Path -LiteralPath $scriptPath)) { throw "Missing script: $scriptPath" }

$pythonCandidates = @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path $RepoRoot ".venv_phase6s\Scripts\python.exe")
)
$python = $pythonCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (-not $python) {
    $python = (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
}
if (-not $python) { throw "Python not found. Activate the repository .venv or install Python." }
Write-Host "Repository: $RepoRoot"
Write-Host "Python: $python"
Write-Host "Package: $pkgDir"

& $python -c "import numpy, pandas, matplotlib, pyarrow"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Missing Python packages. Installing numpy pandas matplotlib pyarrow into this Python environment..."
    & $python -m pip install numpy pandas matplotlib pyarrow
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. Exit code $LASTEXITCODE" }
}

$argsList = @($scriptPath, '--repo-root', $RepoRoot, '--neutral-band', $NeutralBand.ToString([System.Globalization.CultureInfo]::InvariantCulture), '--example-actors', "$ExampleActors")
if ($MasterPath) { $argsList += @('--master', $MasterPath) }
if ($BridgePath) { $argsList += @('--bridge', $BridgePath) }
if ($OutputDir) { $argsList += @('--output', $OutputDir) }
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "Chapter 3 actor trajectory analysis failed (exit code $LASTEXITCODE)." }
Write-Host "Done. Open: $RepoRoot\reports\chapter3\actor_career_trajectories_v01"

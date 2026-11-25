param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [string]$PanelPath = "",
    [string]$MasterPath = "",
    [string]$BridgePath = "",
    [string]$OutputDir = "",
    [switch]$AllowRankingDrift
)
$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath($RepoRoot)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ScriptFile = Join-Path $ScriptDir "plot_next15_actor_trends.py"
if (-not (Test-Path -LiteralPath $RepoRoot -PathType Container)) {
    throw "Thesis repository does not exist: $RepoRoot"
}
$candidates = @()
foreach ($path in @(
    (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
    (Join-Path $RepoRoot ".venv_phase6s\Scripts\python.exe"),
    (Join-Path $RepoRoot "venv\Scripts\python.exe")
)) {
    if (Test-Path -LiteralPath $path -PathType Leaf) {
        $candidates += [pscustomobject]@{ Executable=$path; Prefix=@() }
    }
}
$cmd = Get-Command py -ErrorAction SilentlyContinue
if ($cmd) { $candidates += [pscustomobject]@{Executable=$cmd.Source; Prefix=@('-3')} }
$cmd = Get-Command python -ErrorAction SilentlyContinue
if ($cmd) { $candidates += [pscustomobject]@{Executable=$cmd.Source; Prefix=@()} }
if ($candidates.Count -eq 0) { throw "Python not found. Install Python 3 or activate an existing thesis virtual environment." }
$selected = $null
foreach ($candidate in $candidates) {
    # Test actual dependencies instead of picking a venv that may lack them.
    $probe = 'import numpy, pandas, matplotlib, pyarrow'
    $prefixArgs = @()
    foreach ($prefixItem in $candidate.Prefix) { $prefixArgs += [string]$prefixItem }
    try {
        & $candidate.Executable @prefixArgs -c $probe 2>$null
        if ($LASTEXITCODE -eq 0) { $selected = $candidate; break }
    } catch {
        # Continue trying the next installed thesis Python environment.
    }
}
if (-not $selected) {
    throw "No available Python environment has numpy, pandas, matplotlib and pyarrow. Install dependencies using the repository's Python: python -m pip install numpy pandas matplotlib pyarrow"
}
Write-Host "Using Python: $($selected.Executable)"
$argsToPass = @($ScriptFile, '--repo-root', $RepoRoot)
if ($PanelPath) { $argsToPass += @('--panel', $PanelPath) }
if ($MasterPath) { $argsToPass += @('--master', $MasterPath) }
if ($BridgePath) { $argsToPass += @('--bridge', $BridgePath) }
if ($OutputDir) { $argsToPass += @('--output-dir', $OutputDir) }
if ($AllowRankingDrift) { $argsToPass += '--allow-ranking-drift' }
$selectedPrefixArgs = @()
foreach ($prefixItem in $selected.Prefix) { $selectedPrefixArgs += [string]$prefixItem }
& $selected.Executable @selectedPrefixArgs @argsToPass
if ($LASTEXITCODE -ne 0) { throw "Next-15 actor plotting failed with exit code $LASTEXITCODE" }
Write-Host "SUCCESS. Open the output folder:"
if ($OutputDir) { Write-Host "$OutputDir" }
else { Write-Host (Join-Path $RepoRoot "reports\chapter3\next15_actor_linear_trends_v01") }

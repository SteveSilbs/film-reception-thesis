param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [ValidateSet('auto','panel','master_bridge','summary')][string]$Source = 'auto',
    [string]$PanelPath = '',
    [string]$MasterPath = '',
    [string]$BridgePath = '',
    [string]$SummaryPath = '',
    [int]$MinFilms = 5,
    [string]$OutputDir = ''
)
$ErrorActionPreference = 'Stop'
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
if (-not (Test-Path -LiteralPath $RepoRoot -PathType Container)) { throw "Repository not found: $RepoRoot" }
$script = Join-Path $PSScriptRoot 'average_actor_slopes_5plus.py'
$candidates = @()
foreach ($exe in @((Join-Path $RepoRoot '.venv\Scripts\python.exe'), (Join-Path $RepoRoot '.venv_phase6s\Scripts\python.exe'), (Join-Path $RepoRoot 'venv\Scripts\python.exe'))) {
    if (Test-Path -LiteralPath $exe -PathType Leaf) { $candidates += [pscustomobject]@{Exe=$exe; Args=@()} }
}
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $candidates += [pscustomobject]@{Exe=$py.Source; Args=@('-3')} }
$python = Get-Command python -ErrorAction SilentlyContinue
if ($python) { $candidates += [pscustomobject]@{Exe=$python.Source; Args=@()} }
if (-not $candidates) { throw 'Python 3 not found.' }
$selected = $null
foreach ($candidate in $candidates) {
    try {
        & $candidate.Exe @($candidate.Args) -c 'import pandas, numpy, matplotlib, pyarrow' 2>$null
        if ($LASTEXITCODE -eq 0) { $selected = $candidate; break }
    } catch { }
}
if (-not $selected) { throw 'No Python has required packages. Run: python -m pip install numpy pandas matplotlib pyarrow' }
Write-Host "Using Python: $($selected.Exe)"
$opts = @($script, '--repo-root', $RepoRoot, '--source', $Source, '--min-films', "$MinFilms")
if ($PanelPath)   { $opts += @('--panel', $PanelPath) }
if ($MasterPath)  { $opts += @('--master', $MasterPath) }
if ($BridgePath)  { $opts += @('--bridge', $BridgePath) }
if ($SummaryPath) { $opts += @('--summary', $SummaryPath) }
if ($OutputDir)   { $opts += @('--output-dir', $OutputDir) }
& $selected.Exe @($selected.Args) @opts
if ($LASTEXITCODE -ne 0) { throw "Analysis failed (exit $LASTEXITCODE)" }
Write-Host "Output folder: $RepoRoot\reports\chapter3\average_actor_trends_5plus_v01"

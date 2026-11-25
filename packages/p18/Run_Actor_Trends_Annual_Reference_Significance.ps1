param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [ValidateSet('auto','panel','master_bridge','summary')][string]$Source = 'auto',
    [string]$MasterPath = '',
    [string]$BridgePath = '',
    [string]$PanelPath = '',
    [string]$SummaryPath = '',
    [int]$MinFilms = 5,
    [int]$BootstrapReps = 1000,
    [int]$Seed = 210307,
    [int]$HACLags = 3,
    [string]$OutputDir = ''
)
$ErrorActionPreference = 'Stop'
$RepoRoot = [IO.Path]::GetFullPath($RepoRoot)
if (-not (Test-Path -LiteralPath $RepoRoot -PathType Container)) { throw "Missing repository: $RepoRoot" }
$script = Join-Path $PSScriptRoot 'actor_trend_reference_significance_v01.py'
$candidates = @()
foreach ($exe in @((Join-Path $RepoRoot '.venv\Scripts\python.exe'), (Join-Path $RepoRoot '.venv_phase6s\Scripts\python.exe'), (Join-Path $RepoRoot 'venv\Scripts\python.exe'))) {
    if (Test-Path -LiteralPath $exe -PathType Leaf) { $candidates += [pscustomobject]@{Exe=$exe; Args=@()} }
}
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { $candidates += [pscustomobject]@{Exe=$py.Source; Args=@('-3')} }
$python = Get-Command python -ErrorAction SilentlyContinue
if ($python) { $candidates += [pscustomobject]@{Exe=$python.Source; Args=@()} }
$chosen = $null
foreach ($candidate in $candidates) {
    try {
        & $candidate.Exe @($candidate.Args) -c 'import numpy,pandas,matplotlib,scipy,pyarrow' 2>$null
        if ($LASTEXITCODE -eq 0) { $chosen=$candidate; break }
    } catch {}
}
if (-not $chosen) { throw 'Requires numpy pandas matplotlib scipy pyarrow. Install into repo venv with python -m pip install numpy pandas matplotlib scipy pyarrow' }
Write-Host "Python: $($chosen.Exe)"
$opts = @($script, '--repo-root', $RepoRoot, '--source', $Source,
           '--min-films', "$MinFilms", '--bootstrap-reps', "$BootstrapReps",
           '--seed', "$Seed", '--hac-lags', "$HACLags")
if ($MasterPath)  { $opts += @('--master',$MasterPath) }
if ($BridgePath)  { $opts += @('--bridge',$BridgePath) }
if ($PanelPath)   { $opts += @('--panel',$PanelPath) }
if ($SummaryPath) { $opts += @('--summary',$SummaryPath) }
if ($OutputDir)   { $opts += @('--output-dir',$OutputDir) }
& $chosen.Exe @($chosen.Args) @opts
if ($LASTEXITCODE -ne 0) { throw "Python analysis failed: $LASTEXITCODE" }
Write-Host 'Done. Read RESULTS_AND_SIGNIFICANCE.txt in the output directory.'

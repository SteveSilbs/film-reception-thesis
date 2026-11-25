param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [string]$OutputDir = "",
    [int]$TopActors = 15,
    [int]$MinSupport = 30
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    $py = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $py)) {
    $py = (Get-Command python -ErrorAction Stop).Source
}
Write-Host "Repository: $repo"
Write-Host "Python: $py"
& $py -c 'import numpy, pandas, matplotlib, pyarrow'
if ($LASTEXITCODE -ne 0) {
    & $py -m pip install numpy pandas matplotlib pyarrow
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed ($LASTEXITCODE)" }
}
$script = Join-Path $here 'plot_actor_gallery_v01.py'
$cmd = @($script,'--repo-root',$repo,'--top-actors',"$TopActors",'--min-support',"$MinSupport")
if ($OutputDir) { $cmd += @('--output-dir',$OutputDir) }
& $py @cmd
if ($LASTEXITCODE -ne 0) { throw "Chapter 3 plotting failed (exit code $LASTEXITCODE)" }
Write-Host 'Figures saved under:' (Join-Path $repo 'reports\chapter3\actor_plot_gallery_v01')

param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [ValidateSet('auto','panel','master_bridge')][string]$Source = 'auto',
    [string]$MasterPath = '',
    [string]$BridgePath = '',
    [string]$PanelPath = '',
    [string]$OutputDir = '',
    [int]$BootstrapReps = 1999,
    [int]$Seed = 210307,
    [int]$MinFilms = 5
)
$ErrorActionPreference='Stop'
$RepoRoot=[IO.Path]::GetFullPath($RepoRoot)
if (-not (Test-Path -LiteralPath $RepoRoot -PathType Container)) { throw "Missing repo: $RepoRoot" }
$root=$PSScriptRoot
$main=Join-Path $root 'actor_trajectory_robustness_v02.py'
$verify=Join-Path $root 'verify_actor_trajectory_robustness_v02.py'
$candidates=@()
foreach($exe in @(
    (Join-Path $RepoRoot '.venv_phase6s\Scripts\python.exe'),
    (Join-Path $RepoRoot '.venv\Scripts\python.exe'),
    (Join-Path $RepoRoot 'venv\Scripts\python.exe')
)) {
    if(Test-Path -LiteralPath $exe -PathType Leaf){ $candidates+= [pscustomobject]@{Exe=$exe; Prefix=@()} }
}
$pyl=Get-Command py -ErrorAction SilentlyContinue
if($pyl){$candidates+= [pscustomobject]@{Exe=$pyl.Source;Prefix=@('-3')}}
$pyn=Get-Command python -ErrorAction SilentlyContinue
if($pyn){$candidates+= [pscustomobject]@{Exe=$pyn.Source;Prefix=@()}}
$chosen=$null
foreach($candidate in $candidates){
    try{
        & $candidate.Exe @($candidate.Prefix) -c 'import numpy,pandas,scipy,matplotlib,pyarrow' 2>$null
        if($LASTEXITCODE -eq 0){$chosen=$candidate;break}
    }catch{}
}
if(-not $chosen){throw 'No Python interpreter has numpy,pandas,scipy,matplotlib,pyarrow. Install them in .venv_phase6s or .venv.'}
Write-Host "Using Python $($chosen.Exe)"
$argsMain=@($main,'--repo-root',$RepoRoot,'--source',$Source,
            '--bootstrap-reps',"$BootstrapReps",'--seed',"$Seed",'--min-films',"$MinFilms")
if($MasterPath){$argsMain+=@('--master',$MasterPath)}
if($PanelPath){$argsMain+=@('--panel',$PanelPath)}
if($BridgePath){$argsMain+=@('--bridge',$BridgePath)}
if($OutputDir){$argsMain+=@('--output-dir',$OutputDir)}
& $chosen.Exe @($chosen.Prefix) @argsMain
if($LASTEXITCODE -ne 0){throw "Primary regression analysis failed with exit code $LASTEXITCODE"}
if(-not $OutputDir){$OutputDir=Join-Path $RepoRoot 'reports\chapter3\actor_trajectory_robustness_v02'}
& $chosen.Exe @($chosen.Prefix) $verify '--output-dir' $OutputDir
if($LASTEXITCODE -ne 0){throw "Independent saved-output verification FAILED with exit code $LASTEXITCODE"}
Write-Host "PASS. Results at: $OutputDir"

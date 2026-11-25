param(
  [ValidateSet('1','2','3','all')][string]$Batch = 'all',
  [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
  [switch]$Quick
)
$cmd = @( '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $PSScriptRoot 'RUN.ps1'), '-RepoRoot', $RepoRoot, '-Batch', $Batch, '-CompareOnly' )
if ($Quick) { $cmd += '-Quick' }
& powershell @cmd
if ($LASTEXITCODE -ne 0) { throw 'Comparison generation failed.' }

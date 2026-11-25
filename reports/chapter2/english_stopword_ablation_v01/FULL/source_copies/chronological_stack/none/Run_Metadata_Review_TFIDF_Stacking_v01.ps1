param(
    [Parameter(Mandatory=$true)][string]$RepoRoot,
    [switch]$Quick,
    [switch]$SkipValidation,
    [int]$Jobs = -1,
    [int]$RFTrees = 600,
    [string]$RFSeeds = '163,271,397,503,617,733,859,977,1091,1213',
    [int]$Bootstrap = 3000,
    [int]$MinReviews = 5,
    [int]$MaxReviews = 0,
    [string]$MasterReviewKey = '',
    [string]$ReviewMap = '',
    [string]$OutputDir = ''
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$py = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { $py = Join-Path $repo '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $py)) { throw "Missing repo Python environment: $repo\.venv_phase6s or .venv" }
Write-Host "Repository: $repo"
Write-Host "Python: $py"
& $py -c 'import numpy,pandas,pyarrow,scipy,sklearn,matplotlib'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing missing dependencies in the existing virtual environment...'
    & $py -m pip install numpy pandas pyarrow scipy scikit-learn matplotlib
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $repo 'reports\chapter2\metadata_review_tfidf_stacking_v01'
    if ($Quick) { $OutputDir += '_QUICK' }
}
$argv = @((Join-Path $here 'metadata_review_stacking_v01.py'), '--repo', $repo,
          '--output', $OutputDir, '--rf-trees', [string]$RFTrees,
          '--rf-seeds', $RFSeeds, '--bootstrap', [string]$Bootstrap,
          '--min-reviews', [string]$MinReviews, '--max-reviews', [string]$MaxReviews,
          '--jobs', [string]$Jobs)
if ($Quick) { $argv += '--quick' }
if ($SkipValidation) { $argv += '--skip-validation' }
if (-not [string]::IsNullOrWhiteSpace($MasterReviewKey)) { $argv += @('--master-key', $MasterReviewKey) }
if (-not [string]::IsNullOrWhiteSpace($ReviewMap)) { $argv += @('--review-map', $ReviewMap) }
Write-Host 'Four targets: Critic Score, Audience Score, Signed Gap, Absolute Gap'
Write-Host 'Retrospective reconstruction only; 2019-2023 final test is never scored.'
& $py @argv
if ($LASTEXITCODE -ne 0) { throw "Stacking experiment failed. Inspect $OutputDir\analysis_summary.json" }
& $py (Join-Path $here 'verify_metadata_review_stacking_v01.py') '--output' $OutputDir
if ($LASTEXITCODE -ne 0) { throw "Independent verification failed. Inspect $OutputDir" }
Write-Host "SUCCESS: experiment and independent verifier complete: $OutputDir"

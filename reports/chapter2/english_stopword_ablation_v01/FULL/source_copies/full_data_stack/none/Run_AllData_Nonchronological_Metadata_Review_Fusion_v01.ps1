param(
    [Parameter(Mandatory=$true)][string]$RepoRoot,
    [switch]$Quick,
    [int]$Jobs = -1,
    [int]$RFTrees = 600,
    [string]$RFSeeds = '163,271,397,503,617,733,859,977,1091,1213',
    [int]$OuterFolds = 5,
    [int]$InnerFolds = 5,
    [int]$SecondFolds = 3,
    [int]$MinReviews = 1,
    [int]$Bootstrap = 3000,
    [int]$Seed = 20261119,
    [string]$MasterReviewKey = '',
    [string]$ReviewMap = '',
    [string]$OutputDir = '',
    [string]$MasterPath = '',
    [string]$SplitPath = '',
    [string]$ReviewPath = ''
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$py = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    $py = Join-Path $repo '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $py)) {
    throw "Missing Python virtual environment at $repo\.venv_phase6s or $repo\.venv"
}
Write-Host "Repository: $repo"
Write-Host "Python: $py"
Write-Host 'DESIGN: retrospective nonchronological cross-validation, ALL canonical films.'
Write-Host 'The previous Phase1C test group WILL BE USED in shuffled folds. Not prerelease forecasting.'
& $py -c 'import numpy,pandas,scipy,pyarrow,sklearn,matplotlib'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing required libraries into the selected venv...'
    & $py -m pip install numpy pandas scipy pyarrow scikit-learn matplotlib
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed' }
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $repo 'reports\chapter2\all_data_nonchronological_review_metadata_fusion_v01'
    if ($Quick) { $OutputDir += '_QUICK' }
}
$cliArgs = @(
    (Join-Path $here 'all_data_review_metadata_fusion_v01.py'),
    '--repo', $repo,
    '--output', $OutputDir,
    '--jobs', [string]$Jobs,
    '--rf-trees', [string]$RFTrees,
    '--rf-seeds', $RFSeeds,
    '--outer-folds', [string]$OuterFolds,
    '--inner-folds', [string]$InnerFolds,
    '--second-folds', [string]$SecondFolds,
    '--min-reviews', [string]$MinReviews,
    '--bootstrap', [string]$Bootstrap,
    '--seed', [string]$Seed
)
if ($Quick) { $cliArgs += '--quick' }
if (-not [string]::IsNullOrWhiteSpace($MasterReviewKey)) { $cliArgs += @('--master-key', $MasterReviewKey) }
if (-not [string]::IsNullOrWhiteSpace($ReviewMap)) { $cliArgs += @('--review-map', $ReviewMap) }
if (-not [string]::IsNullOrWhiteSpace($MasterPath)) { $cliArgs += @('--master', $MasterPath) }
if (-not [string]::IsNullOrWhiteSpace($SplitPath)) { $cliArgs += @('--splits', $SplitPath) }
if (-not [string]::IsNullOrWhiteSpace($ReviewPath)) { $cliArgs += @('--reviews', $ReviewPath) }
& $py @cliArgs
if ($LASTEXITCODE -ne 0) { throw "All-data analysis failed. See messages above or $OutputDir\analysis_summary.json" }
& $py (Join-Path $here 'verify_all_data_review_metadata_fusion_v01.py') '--output' $OutputDir
if ($LASTEXITCODE -ne 0) { throw "Independent verification failed. Inspect $OutputDir" }
Write-Host "SUCCESS: all-data experiment and independent audit complete: $OutputDir"

param(
    [Parameter(Mandatory = $true)][string]$RepoRoot,
    [switch]$Quick,
    [int]$CVFolds = 3,
    [int]$BootstrapRepetitions = 2000,
    [int]$Seed = 20261112,
    [switch]$NoBaselineParityCheck,
    [string]$MasterReviewKey = '',
    [string]$ReviewMap = ''
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$python = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $repo '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Python environment not found under repository (.venv_phase6s or .venv)' }
Write-Host "Repository: $repo"
Write-Host "Python: $python"
$modules = @('numpy','pandas','scipy','pyarrow','sklearn','matplotlib','vaderSentiment')
$packages = @('numpy','pandas','scipy','pyarrow','scikit-learn','matplotlib','vaderSentiment')
$missing = @()
for ($i = 0; $i -lt $modules.Count; $i++) {
    & $python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$($modules[$i])') else 1)"
    if ($LASTEXITCODE -ne 0) { $missing += $packages[$i] }
}
if ($missing.Count -gt 0) {
    Write-Host "Installing missing dependencies: $($missing -join ', ')"
    & $python -m pip install @missing
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency installation failed' }
}
$script = Join-Path $PSScriptRoot 'review_feature_ablation_v02.py'
$command = @($script, '--repo-root', $repo,
             '--cv-folds', "$CVFolds", '--bootstrap-repetitions', "$BootstrapRepetitions", '--seed', "$Seed")
if ($Quick) { $command += '--quick' }
if ($NoBaselineParityCheck) { $command += '--no-baseline-parity-check' }
if ($MasterReviewKey) { $command += @('--master-review-key', $MasterReviewKey) }
if ($ReviewMap) { $command += @('--review-map', $ReviewMap) }
& $python @command
if ($LASTEXITCODE -ne 0) {
    throw "Feature-ablation experiment failed (exit $LASTEXITCODE). Inspect reports\chapter2\review_tfidf_feature_ablation_v02\analysis_summary.json"
}
$verification = Join-Path $PSScriptRoot 'verify_feature_ablation_v02.py'
$check = @($verification, '--repo-root', $repo)
if ($Quick) {
    $check += @('--allow-quick','--output',(Join-Path $repo 'reports\chapter2\review_tfidf_feature_ablation_v02_QUICK'))
}
& $python @check
if ($LASTEXITCODE -ne 0) { throw 'Independent verification FAILED. Do not use outputs in thesis.' }
if ($Quick) {
    Write-Host 'PASS QUICK SMOKE ONLY (not for thesis): reports\chapter2\review_tfidf_feature_ablation_v02_QUICK'
} else {
    Write-Host 'PASS COMPLETE VERIFIED: reports\chapter2\review_tfidf_feature_ablation_v02'
}

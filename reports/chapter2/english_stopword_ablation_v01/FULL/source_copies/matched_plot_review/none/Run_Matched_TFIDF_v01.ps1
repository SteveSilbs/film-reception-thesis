param(
    [Parameter(Mandatory=$true)][string]$RepoRoot,
    [switch]$Quick,
    [int]$BootstrapRepetitions = 5000,
    [int]$RandomizationRepetitions = 10000,
    [string]$MasterReviewKey = '',
    [string]$ReviewMap = ''
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$python = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = Join-Path $repo '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $python)) { throw 'Cannot find .venv_phase6s or .venv Python in repository' }
Write-Host "Repository: $repo"
Write-Host "Python: $python"
$modules = @('numpy','pandas','pyarrow','scipy','sklearn','matplotlib')
$packages = @('numpy','pandas','pyarrow','scipy','scikit-learn','matplotlib')
$missing = @()
for ($i=0; $i -lt $modules.Count; $i++) {
    & $python -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$($modules[$i])') else 1)"
    if ($LASTEXITCODE -ne 0) { $missing += $packages[$i] }
}
if ($missing.Count -gt 0) {
    Write-Host "Installing missing dependencies: $($missing -join ', ')"
    & $python -m pip install @missing
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
}
$pyScript = Join-Path $PSScriptRoot 'matched_tfidf.py'
$argsToPython = @($pyScript, '--repo-root', $repo,
    '--bootstrap-repetitions', "$BootstrapRepetitions",
    '--randomization-repetitions', "$RandomizationRepetitions")
if ($Quick) { $argsToPython += '--quick' }
if ($MasterReviewKey) { $argsToPython += @('--master-review-key', $MasterReviewKey) }
if ($ReviewMap) { $argsToPython += @('--review-map', $ReviewMap) }
& $python @argsToPython
if ($LASTEXITCODE -ne 0) { throw "Matched TF-IDF failed (exit code $LASTEXITCODE). Inspect analysis_summary.json and review_identifier_match_audit.csv under reports\chapter2\matched_review_vs_plot_tfidf_v01" }
$verifier = Join-Path $PSScriptRoot 'verify_matched_results.py'
$verifyArgs = @($verifier,'--repo-root',$repo)
if ($Quick) { $verifyArgs += '--allow-quick' }
& $python @verifyArgs
if ($LASTEXITCODE -ne 0) { throw 'Independent output verification FAILED' }
if ($Quick) {
    Write-Host "PASS QUICK ONLY - results in $repo\reports\chapter2\matched_review_vs_plot_tfidf_v01_QUICK"
} else {
    Write-Host "PASS VERIFIED - results in $repo\reports\chapter2\matched_review_vs_plot_tfidf_v01"
}

param(
    [Parameter(Mandatory=$true)][string]$RepoRoot,
    [ValidateSet('all','plot','reviews')][string]$Mode='all',
    [switch]$Quick,
    [switch]$FullCorpusDescriptive,
    [switch]$SkipRawCacheScan,
    [string]$MasterReviewKey='',
    [string]$ReviewMap='',
    [string]$TmdbCorpus='',
    [string]$OmdbCorpus=''
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$py = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = Join-Path $repo '.venv\Scripts\python.exe' }
if (-not (Test-Path $py)) { throw "Neither .venv_phase6s nor .venv Python exists under $repo" }
$script = Join-Path $PSScriptRoot 'cross_corpus_analysis.py'
Write-Host "Repo: $repo"
Write-Host "Python: $py"
Write-Host 'Checking dependencies in chosen environment...'
$deps = @('numpy','pandas','pyarrow','scipy','sklearn','matplotlib','textblob','vaderSentiment','joblib')
$packages = @('numpy','pandas','pyarrow','scipy','scikit-learn','matplotlib','textblob','vaderSentiment','joblib')
$missing = @()
for ($i=0; $i -lt $deps.Count; $i++) {
    & $py -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('$($deps[$i])') else 1)"
    if ($LASTEXITCODE -ne 0) { $missing += $packages[$i] }
}
if ($missing.Count -gt 0) {
    Write-Host "Installing missing packages: $($missing -join ', ')"
    & $py -m pip install @missing
    if ($LASTEXITCODE -ne 0) { throw 'A required dependency failed to install.' }
}
$argsList = @($script, '--repo-root', $repo, '--mode', $Mode)
if ($Quick) { $argsList += '--quick' }
if ($FullCorpusDescriptive) { $argsList += '--full-corpus-descriptive' }
if (-not $SkipRawCacheScan -and $Mode -ne 'reviews') { $argsList += '--scan-raw-cache' }
if ($MasterReviewKey) { $argsList += @('--master-review-key', $MasterReviewKey) }
if ($ReviewMap) { $argsList += @('--review-map', $ReviewMap) }
if ($TmdbCorpus) { $argsList += @('--tmdb-corpus', $TmdbCorpus) }
if ($OmdbCorpus) { $argsList += @('--omdb-corpus', $OmdbCorpus) }
& $py @argsList
if ($LASTEXITCODE -ne 0) { throw "Cross-corpus experiment failed (exit code $LASTEXITCODE). Inspect analysis_summary.json and review_identifier_match_audit.csv under reports/chapter2/cross_corpus_text_analysis_v01." }
Write-Host 'PASS — Experiment finished; see reports/chapter2/cross_corpus_text_analysis_v01.'

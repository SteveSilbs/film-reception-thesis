param(
    [Parameter(Mandatory=$true)][string]$RepoRoot,
    [string]$FilmId = '',
    [string]$FilmTitle = '',
    [int]$MinReviews = 5,
    [int]$MinDocFreq = 25,
    [int]$Vocab = 20000,
    [int]$CvFolds = 5,
    [string]$MasterReviewKey = '',
    [string]$ReviewMap = '',
    [string]$MasterPath = '',
    [string]$ReviewPath = '',
    [string]$OutputDir = ''
)
$ErrorActionPreference = 'Stop'
if (-not [string]::IsNullOrWhiteSpace($FilmId) -and -not [string]::IsNullOrWhiteSpace($FilmTitle)) {
    throw 'Provide either -FilmId or -FilmTitle, not both.'
}
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$repo = (Resolve-Path -LiteralPath $RepoRoot).Path
$py = Join-Path $repo '.venv_phase6s\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) { $py = Join-Path $repo '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $py)) {
    throw "Cannot find a thesis Python venv under $repo. Set up .venv_phase6s or .venv first."
}
& $py -c 'import numpy,pandas,pyarrow,scipy,sklearn,matplotlib'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing required packages into the selected venv...'
    & $py -m pip install -r (Join-Path $here 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $repo 'reports\chapter2\divisive_review_tfidf_features_v01'
    if (-not [string]::IsNullOrWhiteSpace($FilmId)) {
        $suffix = $FilmId -replace '[^a-zA-Z0-9_-]', '_'
        $OutputDir += "_$suffix"
    } elseif (-not [string]::IsNullOrWhiteSpace($FilmTitle)) {
        $suffix = $FilmTitle -replace '[^a-zA-Z0-9_-]', '_'
        if ($suffix.Length -gt 60) { $suffix = $suffix.Substring(0,60) }
        $OutputDir += "_$suffix"
    }
}
Write-Host 'RETROSPECTIVE exploratory study: published critical review text, shuffled film-level cross-validation.'
Write-Host "Python: $py"
Write-Host "Output: $OutputDir"
$cmdArgs = @(
    (Join-Path $here 'divisive_review_tfidf_v01.py'),
    '--repo', $repo, '--output', $OutputDir,
    '--min-reviews', "$MinReviews", '--min-doc-freq', "$MinDocFreq",
    '--vocab', "$Vocab", '--cv-folds', "$CvFolds"
)
if (-not [string]::IsNullOrWhiteSpace($FilmId)) { $cmdArgs += @('--film-id',$FilmId) }
if (-not [string]::IsNullOrWhiteSpace($FilmTitle)) { $cmdArgs += @('--film-title',$FilmTitle) }
if (-not [string]::IsNullOrWhiteSpace($MasterReviewKey)) { $cmdArgs += @('--master-review-key',$MasterReviewKey) }
if (-not [string]::IsNullOrWhiteSpace($ReviewMap)) { $cmdArgs += @('--review-map',$ReviewMap) }
if (-not [string]::IsNullOrWhiteSpace($MasterPath)) { $cmdArgs += @('--master',$MasterPath) }
if (-not [string]::IsNullOrWhiteSpace($ReviewPath)) { $cmdArgs += @('--reviews',$ReviewPath) }
& $py @cmdArgs
if ($LASTEXITCODE -ne 0) { throw 'Divisive TF-IDF experiment failed; see error output above.' }
& $py (Join-Path $here 'verify_divisive_review_tfidf_v01.py') '--output' $OutputDir
if ($LASTEXITCODE -ne 0) { throw 'Independent saved-output verification FAILED; inspect results before interpretation.' }
Write-Host "SUCCESS: results in $OutputDir"

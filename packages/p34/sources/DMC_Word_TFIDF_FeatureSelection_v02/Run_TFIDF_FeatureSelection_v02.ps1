param(
    [string]$RepoRoot = "$HOME\OneDrive\Documents\DMC_Thesis\dmc-film-reception-thesis",
    [string]$Corpus = "",
    [string]$Master = "",
    [string]$Splits = "",
    [string]$Output = "",
    [string]$TextColumn = "description_text",
    [string]$SVDComponents = "50,100,200",
    [string]$SelectionK = "500,2000,5000",
    [int]$CVFolds = 3,
    [int]$MaxFeatures = 20000,
    [int]$BootstrapReps = 2000,
    [switch]$Quick
)
$ErrorActionPreference = 'Stop'
$pythonA = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$pythonB = Join-Path $RepoRoot '.venv_phase6s\Scripts\python.exe'
if (Test-Path $pythonA) { $python = $pythonA }
elseif (Test-Path $pythonB) { $python = $pythonB }
else { throw "Missing repository Python environment: $pythonA or $pythonB" }
Write-Host "Repository: $RepoRoot"
Write-Host "Python: $python"
& $python -c 'import numpy,pandas,scipy,sklearn,matplotlib,pyarrow'
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Installing missing Python packages in the selected venv...'
    & $python -m pip install numpy pandas scipy scikit-learn matplotlib pyarrow
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
}
$argsList = @(
    (Join-Path $PSScriptRoot 'run_tfidf_feature_selection_v02.py'),
    '--repo-root', $RepoRoot,
    '--text-column', $TextColumn,
    '--svd-components', $SVDComponents,
    '--selection-k', $SelectionK,
    '--cv-folds', $CVFolds,
    '--max-features', $MaxFeatures,
    '--bootstrap-reps', $BootstrapReps
)
if ($Corpus) { $argsList += @('--corpus', $Corpus) }
if ($Master) { $argsList += @('--master', $Master) }
if ($Splits) { $argsList += @('--splits', $Splits) }
if ($Output) { $argsList += @('--output', $Output) }
if ($Quick) { $argsList += '--quick' }
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "Feature-selection experiment failed (exit code $LASTEXITCODE)" }

param(
    [ValidateSet('Inventory','Core','Extra','All')]
    [string]$Batch = 'Core',
    [string]$Repo = '',
    [string]$Python = '',
    [switch]$AllowAbsolutePaths
)
$ErrorActionPreference = 'Stop'
$kit = $PSScriptRoot
if (-not $Repo) {
    $testPaths = @((Get-Location).Path, (Split-Path $kit -Parent), $kit)
    foreach ($testPath in $testPaths) {
        if ((Test-Path (Join-Path $testPath 'scripts') -PathType Container) -and
            (Test-Path (Join-Path $testPath 'reports') -PathType Container)) {
            $Repo = $testPath
            break
        }
    }
}
if (-not $Repo) {
    Write-Host 'ERROR: Could not locate the thesis root with scripts/ and reports/.' -ForegroundColor Red
    Write-Host 'Run from the thesis root or pass -Repo "C:\path\to\dmc-film-reception-thesis".'
    exit 2
}
$Repo = (Resolve-Path $Repo).Path
if (-not $Python) {
    foreach ($candidate in @('.venv_phase6s\Scripts\python.exe', '.venv\Scripts\python.exe', '.venv_phase6s/bin/python', '.venv/bin/python')) {
        $c = Join-Path $Repo $candidate
        if (Test-Path $c -PathType Leaf) { $Python = $c; break }
    }
}
if (-not $Python) {
    $cmd = Get-Command py -ErrorAction SilentlyContinue
    if ($cmd) { $Python = 'py' } else { $Python = 'python' }
}
Write-Host "Thesis root: $Repo"
Write-Host "Python: $Python"
Write-Host "Batch: $Batch"
$arguments = @()
if ($Python -eq 'py') { $arguments += '-3' }
$arguments += @((Join-Path $kit 'runner.py'), '--repo', $Repo, '--batch', $Batch, '--kit', $kit)
if ($AllowAbsolutePaths) { $arguments += '--allow-absolute-paths' }
& $Python @arguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

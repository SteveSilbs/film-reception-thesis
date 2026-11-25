param([string]$RunFolder = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$resultsRoot = Join-Path $root 'DMC_Stopword_Comparison_Runs'
if (-not $RunFolder) {
    $latest = Get-ChildItem -Path $resultsRoot -Directory -ErrorAction Stop |
      Where-Object { Test-Path (Join-Path $_.FullName 'COMPARISON_REPORT.html') } |
      Sort-Object Name -Descending | Select-Object -First 1
    if (-not $latest) { throw "No completed report found under $resultsRoot" }
    $RunFolder = $latest.FullName
}
$RunFolder = (Resolve-Path $RunFolder).Path
$items = @('COMPARISON_REPORT.html','READ_RESULTS_FIRST.txt','metrics_comparison.csv',
           'vectorizer_coverage.csv','scripts_run.csv','script_inventory.csv',
           'manifest.json','logs') |
    ForEach-Object { Join-Path $RunFolder $_ } | Where-Object { Test-Path $_ }
$destination = Join-Path $RunFolder ('DMC_Stopword_Results_' + (Split-Path $RunFolder -Leaf) + '.zip')
if (Test-Path $destination) { Remove-Item -LiteralPath $destination -Force }
Compress-Archive -Path $items -DestinationPath $destination -CompressionLevel Optimal
Write-Host "Review package created: $destination"

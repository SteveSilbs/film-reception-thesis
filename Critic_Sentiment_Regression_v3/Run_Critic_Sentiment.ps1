param([string]$Root = (Get-Location).Path, [string]$Splits = "")
$ErrorActionPreference = "Stop"
$python = Join-Path $Root ".venv_phase6s\Scripts\python.exe"
if (!(Test-Path $python)) { $python = (Get-Command python -ErrorAction Stop).Source }
$params = @((Join-Path $PSScriptRoot "critic_sentiment.py"), "--root", $Root)
if ($Splits) { $params += @("--splits", $Splits) }
& $python @params
exit $LASTEXITCODE

# Fast tests by default; pass -Slow to include real-model tests.
param([switch]$Slow)
Set-Location (Join-Path $PSScriptRoot "..")
if ($Slow) { .\.venv\Scripts\python.exe -m pytest -m "slow or not slow" } else { .\.venv\Scripts\python.exe -m pytest }

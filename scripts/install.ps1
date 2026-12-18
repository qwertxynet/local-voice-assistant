# Windows install: creates .venv with Python 3.13 and installs pinned deps.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
py -3.13 --version | Out-Null
if (-not $?) { throw "Python 3.13 not found. Install it from python.org (tick 'py launcher')." }
if (-not (Test-Path .venv)) { py -3.13 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Write-Host "Installed. Start the app with: scripts\run.ps1"

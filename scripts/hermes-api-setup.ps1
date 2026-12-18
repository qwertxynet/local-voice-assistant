# Enables Hermes's HTTP API (localhost only, key from data\hermes_api_key.txt) and a work folder.
$h = "$env:LOCALAPPDATA\hermes\bin\hermes.exe"
$key = (Get-Content "$PSScriptRoot\..\data\hermes_api_key.txt" -Raw).Trim()
& $h config set platforms.api_server.enabled true
& $h config set platforms.api_server.extra.key $key
& $h config set platforms.api_server.extra.host 127.0.0.1
& $h config set terminal.cwd "$env:USERPROFILE\hermes-work"
Write-Host "hermes-api-setup done"

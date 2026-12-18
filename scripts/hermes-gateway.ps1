# Runs Hermes Agent's gateway in the foreground (API on 127.0.0.1:8642). Ctrl+C stops it.
Set-Location "$env:USERPROFILE\hermes-work"
& "$env:LOCALAPPDATA\hermes\bin\hermes.exe" gateway

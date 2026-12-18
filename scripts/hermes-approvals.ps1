# Every command Hermes flags as dangerous (recursive deletes, destructive PowerShell, scripts via -c...)
# goes to the user for approval, instead of Hermes's "smart" mode letting an AI judge wave it through.
& "$env:LOCALAPPDATA\hermes\bin\hermes.exe" config set approvals.mode manual
Write-Host "hermes-approvals done"

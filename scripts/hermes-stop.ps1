# Stops Hermes for real: tells the supervisor not to restart it, then ends the gateway.
New-Item -ItemType File -Force (Join-Path $env:LOCALAPPDATA 'hermes\supervisor.stop') | Out-Null
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'hermes(\.exe)?"? gateway|hermes_cli\\main\.py.* gateway' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue; "stopped gateway pid $($_.ProcessId)" }

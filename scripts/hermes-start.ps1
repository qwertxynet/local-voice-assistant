# Starts the Hermes supervisor detached from this window (through WMI), so closing a terminal,
# the Claude app or this window doesn't take Hermes down with it.
$script = Join-Path $PSScriptRoot 'hermes-supervisor.ps1'
$cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$script`""
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine = $cmd; CurrentDirectory = "$env:USERPROFILE\hermes-work" }
if ($r.ReturnValue -eq 0) { "Hermes supervisor started (pid $($r.ProcessId)). Log: $env:LOCALAPPDATA\hermes\logs\supervisor.log" }
else { "Couldn't start the supervisor (WMI code $($r.ReturnValue))." }

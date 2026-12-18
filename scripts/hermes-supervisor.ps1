# Keeps Hermes Agent's gateway running: starts it hidden, and restarts it whenever it exits.
# Why: on 2026-12-16 the gateway (a visible console window) stopped at 17:33 with no crash, no
# Ctrl+C and no reboot, and nothing brought it back, so background tasks silently stopped working.
# Start it with scripts/hermes-start.ps1 (detached from any terminal); stop with scripts/hermes-stop.ps1.
$ErrorActionPreference = 'Continue'
$exe = Join-Path $env:LOCALAPPDATA 'hermes\bin\hermes.exe'
$log = Join-Path $env:LOCALAPPDATA 'hermes\logs\supervisor.log'
$stop = Join-Path $env:LOCALAPPDATA 'hermes\supervisor.stop'
function Write-Log($msg) { Add-Content -Path $log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" }

$created = $false
$mutex = New-Object System.Threading.Mutex($true, 'Local\HermesGatewaySupervisor', [ref]$created)
if (-not $created) { Write-Log 'another supervisor is already running; exiting'; exit 0 }
Remove-Item $stop -ErrorAction SilentlyContinue
Set-Location "$env:USERPROFILE\hermes-work"
Write-Log "supervisor started (pid $PID)"
while (-not (Test-Path $stop)) {
    $t0 = Get-Date
    Write-Log 'starting gateway'
    $p = Start-Process -FilePath $exe -ArgumentList 'gateway' -WindowStyle Hidden -PassThru
    $p.WaitForExit()
    $ran = [int]((Get-Date) - $t0).TotalSeconds
    Write-Log "gateway exited with code $($p.ExitCode) after $ran s"
    if (Test-Path $stop) { break }
    # crashing straight away (e.g. port busy): back off instead of spinning
    if ($ran -lt 60) { Start-Sleep -Seconds 60 } else { Start-Sleep -Seconds 5 }
}
Write-Log 'supervisor stopping (stop file found)'
Remove-Item $stop -ErrorAction SilentlyContinue

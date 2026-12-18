# Mode A: lets the 3591 (and only it) reach Hermes over Tailscale.
#   scripts\hermes-network.ps1 -Peer 100.x.y.z      # the 3591's Tailscale IPv4 (tailscale ip -4 on it)
#   scripts\hermes-network.ps1 -Local               # back to this-laptop-only (127.0.0.1)
# Restart the gateway afterwards (scripts\hermes-gateway.ps1). Firewall changes ask for admin approval.
param([string]$Peer, [switch]$Local)

$hermes = "$env:LOCALAPPDATA\hermes\bin\hermes.exe"
$ts = "C:\Program Files\Tailscale\tailscale.exe"
$rule = "Hermes API 8642"

if ($Local) {
    & $hermes config set platforms.api_server.extra.host 127.0.0.1
    Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList "-NoProfile -Command Remove-NetFirewallRule -Group '$rule' -ErrorAction SilentlyContinue"
    Write-Host "Hermes is local-only again (127.0.0.1). Restart the gateway."
    return
}

if (-not $Peer -or $Peer -notmatch '^100\.\d{1,3}\.\d{1,3}\.\d{1,3}$') { throw "Give -Peer <the 3591's Tailscale IPv4, 100.x.y.z>" }
$me = (& $ts ip -4 | Select-Object -First 1).Trim()
if ($me -notmatch '^100\.') { throw "This laptop has no Tailscale address yet (is Tailscale signed in?)" }

# 1) Hermes listens only on the Tailscale address: unreachable from the home Wi-Fi.
& $hermes config set platforms.api_server.extra.host $me

# 2) Firewall: allow 8642 from the 3591 only, and block it from every other address
#    (block rules beat any broad "allow python" rule Windows may have created).
function Get-Ranges([string]$ip) {
    $b = [System.Net.IPAddress]::Parse($ip).GetAddressBytes(); [Array]::Reverse($b)
    $n = [BitConverter]::ToUInt32($b, 0)
    $toIp = { param($v) $x = [BitConverter]::GetBytes([uint32]$v); [Array]::Reverse($x); ([System.Net.IPAddress]$x).ToString() }
    $r = @()
    if ($n -gt 0) { $r += "0.0.0.0-" + (& $toIp ($n - 1)) }
    if ($n -lt [uint32]::MaxValue) { $r += (& $toIp ($n + 1)) + "-255.255.255.255" }
    return ($r -join ",")
}
$block = Get-Ranges $Peer
$cmd = @"
Remove-NetFirewallRule -Group '$rule' -ErrorAction SilentlyContinue
New-NetFirewallRule -Group '$rule' -DisplayName '$rule allow 3591' -Direction Inbound -Protocol TCP -LocalPort 8642 -RemoteAddress $Peer -Action Allow -Profile Any | Out-Null
New-NetFirewallRule -Group '$rule' -DisplayName '$rule block others' -Direction Inbound -Protocol TCP -LocalPort 8642 -RemoteAddress $block -Action Block -Profile Any | Out-Null
"@
$tmp = "$env:TEMP\hermes-fw.ps1"
Set-Content -Path $tmp -Value $cmd -Encoding utf8
Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$tmp`""
netsh advfirewall firewall show rule name=all | Select-String "Hermes API 8642" | ForEach-Object { $_.Line }
Write-Host "Hermes will listen on ${me}:8642 for $Peer only. Restart the gateway (scripts\hermes-gateway.ps1)."
Write-Host "On the 3591 set Settings > Background worker > Address to http://${me}:8642"

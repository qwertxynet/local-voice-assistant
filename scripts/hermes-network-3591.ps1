# Opens Hermes to the voice-assistant laptop only. Usage: .\hermes-network-3591.ps1 -Peer <its Tailscale IP>
param([Parameter(Mandatory = $true)][string]$Peer)
Start-Transcript -Path "$PSScriptRoot\..\docs\benchmarks\hermes-network.log" -Force | Out-Null
& "$PSScriptRoot\hermes-network.ps1" -Peer $Peer
Stop-Transcript | Out-Null

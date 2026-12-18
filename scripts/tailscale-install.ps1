# Installs Tailscale (official MSI from pkgs.tailscale.com). Windows will ask for admin approval.
$msi = "$env:TEMP\tailscale-setup.msi"
$arch = "amd64"
$page = Invoke-WebRequest -UseBasicParsing "https://pkgs.tailscale.com/stable/?mode=json"
$file = ($page.Content | ConvertFrom-Json).MSIs.$arch
Write-Host "Downloading $file"
Invoke-WebRequest -UseBasicParsing "https://pkgs.tailscale.com/stable/$file" -OutFile $msi
$sig = Get-AuthenticodeSignature $msi
Write-Host "Signature: $($sig.Status) by $($sig.SignerCertificate.Subject)"
if ($sig.Status -ne "Valid" -or $sig.SignerCertificate.Subject -notmatch "Tailscale") { throw "Bad signature, not installing" }
try {
    Start-Process msiexec.exe -ArgumentList "/i `"$msi`" /qb" -Verb RunAs -Wait -ErrorAction Stop
} catch {
    Write-Host "NOT INSTALLED: the Windows admin prompt was declined or closed. Run this again at the laptop and click Yes."
    return
}
if (-not (Test-Path "C:\Program Files\Tailscale\tailscale.exe")) { Write-Host "NOT INSTALLED: installer finished but tailscale.exe is missing."; return }
& "C:\Program Files\Tailscale\tailscale.exe" version
Write-Host "tailscale-install done: now sign in from the Tailscale icon in the taskbar tray."

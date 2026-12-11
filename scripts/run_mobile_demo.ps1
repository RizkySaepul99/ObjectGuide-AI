[CmdletBinding()]
param(
    [ValidateSet("tunnel", "lan")]
    [string]$Mode = "tunnel",
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $projectRoot

$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[ERROR] .venv tidak ditemukan. Jalankan scripts\setup_windows.ps1 terlebih dahulu." -ForegroundColor Red
    exit 1
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ObjectGuide AI - Mobile Demo Launcher (Mode: $Mode)       " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

if ($Mode -eq "tunnel") {
    $cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($null -eq $cfCmd) {
        Write-Host "[ERROR] cloudflared belum terpasang di laptop ini." -ForegroundColor Red
        Write-Host "Pasang gratis (Rp0, tanpa akun) dengan perintah:" -ForegroundColor Yellow
        Write-Host "  winget install --id Cloudflare.cloudflared -e" -ForegroundColor White
        Write-Host "Setelah selesai, buka ulang PowerShell lalu jalankan skrip ini lagi." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "[INFO] Menjalankan server Streamlit di http://localhost:$Port ..." -ForegroundColor Green
    $stArgs = @(
        "-m", "streamlit", "run", "app\main.py",
        "--server.port", "$Port",
        "--server.address", "127.0.0.1",
        "--server.headless", "true"
    )
    $stProc = Start-Process -FilePath $venvPython -ArgumentList $stArgs -WorkingDirectory $projectRoot -PassThru -NoNewWindow

    try {
        Start-Sleep -Seconds 3
        Write-Host "[INFO] Membuka Cloudflare Quick Tunnel HTTPS..." -ForegroundColor Green
        Write-Host "[INFO] Buka URL https://*.trycloudflare.com yang muncul di bawah pada Chrome HP Android." -ForegroundColor Yellow
        Write-Host "[INFO] Tekan Ctrl+C untuk menghentikan server dan tunnel." -ForegroundColor Yellow
        & cloudflared tunnel --url "http://127.0.0.1:$Port"
    } finally {
        if ($null -ne $stProc -and -not $stProc.HasExited) {
            Write-Host "`n[INFO] Menghentikan proses Streamlit..." -ForegroundColor Cyan
            Stop-Process -Id $stProc.Id -Force -ErrorAction SilentlyContinue
        }
    }
} else {
    Write-Host "[INFO] Menjalankan mode LAN/Hotspot (cadangan offline)..." -ForegroundColor Green
    $lanIps = Get-NetIPAddress -AddressFamily IPv4 |
        Where-Object {
            $_.IPAddress -notlike "127.*" -and
            $_.IPAddress -notlike "169.254.*" -and
            $_.IPAddress -notlike "192.168.56.*" -and
            $_.InterfaceAlias -notmatch "VirtualBox|vEthernet|Loopback"
        } | Select-Object -ExpandProperty IPAddress

    if ($lanIps) {
        Write-Host "[INFO] Alamat IP LAN yang terdeteksi (abaikan 192.168.56.x):" -ForegroundColor Yellow
        foreach ($ip in $lanIps) {
            Write-Host "  http://${ip}:${Port}" -ForegroundColor White
        }
    } else {
        Write-Host "[WARN] Tidak ada IP LAN non-virtual terdeteksi. Gunakan http://localhost:$Port" -ForegroundColor Yellow
    }

    & $venvPython -m streamlit run app\main.py --server.port $Port --server.address 0.0.0.0 --server.headless true
}

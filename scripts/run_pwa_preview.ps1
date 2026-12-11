[CmdletBinding()]
param(
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pwaDir = Join-Path $projectRoot "mobile_pwa"
$onnxPath = Join-Path $pwaDir "models\best.onnx"
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $onnxPath)) {
    Write-Host "[ERROR] mobile_pwa\models\best.onnx belum ada!" -ForegroundColor Red
    Write-Host "Jalankan dulu: .\.venv\Scripts\python.exe scripts\export_onnx_for_mobile.py --imgsz 320" -ForegroundColor Yellow
    exit 1
}

$cfCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if ($null -eq $cfCmd) {
    Write-Host "[ERROR] cloudflared belum terpasang. Pasang: winget install --id Cloudflare.cloudflared -e" -ForegroundColor Red
    exit 1
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ObjectGuide AI - Mobile Live PWA Server (100% On-Device)  " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "[INFO] Server file statis hanya untuk memuat halaman & best.onnx ke HP." -ForegroundColor Green
Write-Host "[INFO] Seluruh inferensi kamera & suara berjalan 100% di HP Android!" -ForegroundColor Green

$httpProc = Start-Process -FilePath $venvPython -ArgumentList @("-m", "http.server", "$Port", "--bind", "127.0.0.1", "--directory", "$pwaDir") -PassThru -NoNewWindow

try {
    Start-Sleep -Seconds 2
    Write-Host "[INFO] Buka URL https://*.trycloudflare.com di Chrome HP Android." -ForegroundColor Yellow
    Write-Host "[INFO] Setelah terbuka, ketuk menu Chrome -> Add to Home screen / Install App." -ForegroundColor Yellow
    & cloudflared tunnel --url "http://127.0.0.1:$Port"
} finally {
    if ($null -ne $httpProc -and -not $httpProc.HasExited) {
        Stop-Process -Id $httpProc.Id -Force -ErrorAction SilentlyContinue
    }
}

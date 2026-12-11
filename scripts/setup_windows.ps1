[CmdletBinding()]
param(
    [switch]$SkipGitInit,
    [switch]$SkipPipUpgrade
)

$ErrorActionPreference = "Stop"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ObjectGuide AI - Tahap 0 Windows Setup (Python 3.12)      " -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $projectRoot
Write-Host "[INFO] Project directory: $projectRoot"

if ($projectRoot -match "OneDrive") {
    Write-Host "[WARN] Folder proyek terdeteksi berada di dalam OneDrive!" -ForegroundColor Yellow
    Write-Host "[WARN] Sangat disarankan memindahkan proyek ke luar OneDrive, misal: C:\Projects\ObjectGuide-AI" -ForegroundColor Yellow
}

# 1. Verify Python 3.12
Write-Host "`n[STEP 1/5] Memeriksa Python 3.12..." -ForegroundColor Green
try {
    $py312Version = & py -3.12 --version 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Python 3.12 tidak ditemukan."
    }
    Write-Host "[OK] Ditemukan: $py312Version"
} catch {
    Write-Host "[ERROR] Python 3.12 belum terpasang atau tidak terdaftar di py launcher." -ForegroundColor Red
    Write-Host "Jalankan perintah berikut lalu ulangi setup:" -ForegroundColor Yellow
    Write-Host "  winget install --id Python.Python.3.12 -e" -ForegroundColor White
    exit 1
}

# 2. Create virtual environment
Write-Host "`n[STEP 2/5] Menyiapkan virtual environment (.venv)..." -ForegroundColor Green
$venvDir = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    & py -3.12 -m venv $venvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Gagal membuat .venv dengan Python 3.12." -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] .venv berhasil dibuat."
} else {
    Write-Host "[OK] .venv sudah ada, memakai environment yang tersedia."
}

if (-not $SkipPipUpgrade) {
    Write-Host "[INFO] Memperbarui pip, setuptools, dan wheel..."
    & $venvPython -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Gagal memperbarui pip." -ForegroundColor Red
        exit 1
    }
}

# 3. Install PyTorch CUDA 13.0
Write-Host "`n[STEP 3/5] Memasang PyTorch CUDA 13.0 (cu130)..." -ForegroundColor Green
& $venvPython -m pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Gagal memasang PyTorch cu130. Periksa koneksi internet atau ketersediaan wheel cu130." -ForegroundColor Red
    exit 1
}

# 4. Install project dependencies without downgrading CUDA PyTorch
Write-Host "`n[STEP 4/5] Memasang dependensi proyek dari requirements.txt..." -ForegroundColor Green
$reqFile = Join-Path $projectRoot "requirements.txt"
& $venvPython -m pip install -r $reqFile --extra-index-url https://download.pytorch.org/whl/cu130
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Gagal memasang dependensi dari requirements.txt." -ForegroundColor Red
    exit 1
}

# 5. Initialize Git repository if requested
if (-not $SkipGitInit) {
    Write-Host "`n[STEP 5/5] Memeriksa repositori Git..." -ForegroundColor Green
    if (-not (Test-Path (Join-Path $projectRoot ".git"))) {
        $gitCmd = Get-Command git -ErrorAction SilentlyContinue
        if ($null -ne $gitCmd) {
            & git init | Out-Null
            Write-Host "[OK] Repositori Git diinisialisasi."
        } else {
            Write-Host "[WARN] Git tidak ditemukan di PATH. Lewati git init." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[OK] Repositori Git sudah aktif."
    }
}

# Quick CUDA verification
Write-Host "`n[VERIFY] Verifikasi cepat Python 3.12 dan PyTorch CUDA..." -ForegroundColor Cyan
& $venvPython -c "import sys, torch; print('Python:', sys.version.split()[0]); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

Write-Host "`n============================================================" -ForegroundColor Cyan
Write-Host "  Setup selesai! Langkah berikutnya (Audit & Benchmark):    " -ForegroundColor Cyan
Write-Host "  .\.venv\Scripts\python.exe scripts\audit_environment.py --benchmark-models" -ForegroundColor White
Write-Host "============================================================" -ForegroundColor Cyan

# FRUITVISION AI - Windows PowerShell Environment Setup Script
# Run from inside FRUITVISION_AI directory:
#   powershell -ExecutionPolicy Bypass -File .\setup_env.ps1

$ErrorActionPreference = "Stop"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " FRUITVISION AI - Windows Environment Setup" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Verify Python 3.10+
$pyVersion = python --version 2>&1
Write-Host "[1/6] Detected Python: $pyVersion"

# 2. Create Virtual Environment
if (-Not (Test-Path ".\.venv")) {
    Write-Host "[2/6] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    python -m venv .venv
} else {
    Write-Host "[2/6] Virtual environment (.venv) already exists." -ForegroundColor Green
}

$pipExe = ".\.venv\Scripts\pip.exe"
$pyExe = ".\.venv\Scripts\python.exe"

# 3. Upgrade pip
Write-Host "[3/6] Upgrading pip..." -ForegroundColor Yellow
& $pyExe -m pip install --upgrade pip --no-cache-dir

# 4. Install PyTorch (CUDA 12.4 if NVIDIA GPU present, else CPU)
$hasNvidia = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($hasNvidia) {
    Write-Host "[4/6] NVIDIA GPU detected. Installing PyTorch with CUDA 12.4..." -ForegroundColor Yellow
    & $pipExe install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir
} else {
    Write-Host "[4/6] No NVIDIA GPU detected. Installing CPU PyTorch..." -ForegroundColor Yellow
    & $pipExe install torch torchvision --no-cache-dir
}

# 5. Install project requirements
Write-Host "[5/6] Installing requirements.txt..." -ForegroundColor Yellow
& $pipExe install -r requirements.txt --no-cache-dir

# 6. Create project folder structure & initialize metadata schemas
Write-Host "[6/6] Initializing folder structure and metadata CSVs..." -ForegroundColor Yellow
& $pyExe setup_folders.py

Write-Host "`nSetup complete! Activate the environment anytime with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor White

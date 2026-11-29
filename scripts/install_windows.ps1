<#
.SYNOPSIS
    OpenFriday AI Assistant — Windows One-Click Installer
.DESCRIPTION
    Automated installation script for Windows 10/11. Configures Python >= 3.10,
    creates an isolated virtual environment (.venv), installs required dependencies,
    and downloads local foundation model weights.
.PARAMETER SkipModels
    Skips the automated download of foundation models.
.PARAMETER PythonPath
    Explicit path to python.exe if not registered in system PATH.
.PARAMETER Help
    Displays usage guidance.
#>

param(
    [switch]$SkipModels,
    [switch]$Help,
    [string]$PythonPath
)

if ($Help) {
    Write-Host "Usage: powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 [options]" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -SkipModels    Skip the automatic foundation model download"
    Write-Host "  -PythonPath    Specify custom path to python.exe"
    Write-Host "  -Help          Show this help message"
    exit 0
}

# Bypass execution policy for current process
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force

$ErrorActionPreference = "Stop"

# Resolve repository root
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = (Resolve-Path (Join-Path $ScriptDir "..")).Path
Set-Location $RootDir

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "                  OpenFriday AI Assistant — Windows Installer                   " -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""

# ------------------------------------------------------------------------------
# 1. Python >= 3.10 Detection & Probing
# ------------------------------------------------------------------------------
Write-Host "Step 1: Probing for Python >= 3.10..." -ForegroundColor Cyan

$PythonCmd = $null
$PythonArgs = @()

if ($PythonPath -and (Test-Path $PythonPath)) {
    try {
        $check = & $PythonPath -c "import sys; print(sys.version_info[:2] >= (3, 10))" 2>$null
        if ($check -match "True") {
            $PythonCmd = $PythonPath
            $PythonArgs = @()
        }
    } catch {}
}

if (-not $PythonCmd) {
    # Probe py launcher candidates
    $candidates = @(
        @("py", "-3.12"),
        @("py", "-3.11"),
        @("py", "-3.10"),
        @("py"),
        @("python")
    )

    foreach ($cand in $candidates) {
        $bin = $cand[0]
        $subargs = if ($cand.Length -gt 1) { $cand[1..($cand.Length-1)] } else { @() }

        if (Get-Command $bin -ErrorAction SilentlyContinue) {
            try {
                $testArgs = $subargs + @("-c", "import sys; print(sys.version_info[:2] >= (3, 10))")
                $verCheck = & $bin $testArgs 2>$null
                if ($verCheck -match "True") {
                    $PythonCmd = $bin
                    $PythonArgs = $subargs
                    break
                }
            } catch {}
        }
    }
}

if (-not $PythonCmd) {
    Write-Host "[ERROR] Python 3.10 or higher is required but was not found on your system." -ForegroundColor Red
    Write-Host ""
    Write-Host "Please install Python >= 3.10 using one of the following methods:" -ForegroundColor Yellow
    Write-Host "  1. Windows Package Manager: winget install Python.Python.3.10" -ForegroundColor Yellow
    Write-Host "  2. Official Download:       https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "  (Ensure 'Add python.exe to PATH' is checked during installation)" -ForegroundColor Yellow
    exit 1
}

$pyVer = & $PythonCmd ($PythonArgs + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"))
Write-Host "[OK] Detected compatible Python: $PythonCmd (v$pyVer)" -ForegroundColor Green

# ------------------------------------------------------------------------------
# 2. Virtual Environment Setup (.venv)
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "Step 2: Configuring virtual environment (.venv)..." -ForegroundColor Cyan

$VenvDir = Join-Path $RootDir ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "  Creating virtual environment at $VenvDir..."
    $createArgs = $PythonArgs + @("-m", "venv", $VenvDir)
    & $PythonCmd $createArgs
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) {
        Write-Host "[ERROR] Failed to create virtual environment." -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "[OK] Virtual environment already exists at $VenvDir." -ForegroundColor Green
}

# ------------------------------------------------------------------------------
# 3. Pip Upgrade & Package Dependencies
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "Step 3: Upgrading pip and installing dependencies..." -ForegroundColor Cyan

& $VenvPy -m pip install --quiet --upgrade pip setuptools wheel

if (Test-Path (Join-Path $RootDir "requirements.txt")) {
    Write-Host "  Installing requirements.txt..."
    & $VenvPy -m pip install -r (Join-Path $RootDir "requirements.txt")
} else {
    Write-Host "  Installing core runtime packages (PyQt6, sounddevice, pywin32, etc.)..."
    & $VenvPy -m pip install --quiet "PyQt6>=6.5.0" sounddevice numpy pyautogui pyperclip Pillow requests pywin32 pywinctl
}

Write-Host "[OK] Dependencies installed successfully." -ForegroundColor Green

# ------------------------------------------------------------------------------
# 4. Model Weights Downloader Hook
# ------------------------------------------------------------------------------
if (-not $SkipModels) {
    Write-Host ""
    Write-Host "Step 4: Checking and downloading AI model weights..." -ForegroundColor Cyan
    $DownloaderScript = Join-Path $RootDir "scripts\download_models.py"
    & $VenvPy $DownloaderScript
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[WARNING] Model downloader exited with non-zero code ($LASTEXITCODE)." -ForegroundColor Yellow
    }
} else {
    Write-Host ""
    Write-Host "Step 4: Skipping model download (-SkipModels specified)." -ForegroundColor Yellow
}

# ------------------------------------------------------------------------------
# 5. Completion Summary
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "================================================================================" -ForegroundColor Green
Write-Host "                   OpenFriday Installation Completed Successfully!              " -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "To start OpenFriday:" -ForegroundColor Cyan
Write-Host "  • Double-click: scripts\run_windows.bat" -ForegroundColor White
Write-Host "  • Or run:       .\.venv\Scripts\python.exe bridge.py" -ForegroundColor White
Write-Host ""

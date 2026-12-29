<#
.SYNOPSIS
    OpenFriday AI Assistant — Windows One-Click Installer
.DESCRIPTION
    Automated installation script for Windows 10/11. Configures Python >= 3.10,
    creates an isolated virtual environment (.venv), installs required dependencies
    and optional extras, provisions llama-server, downloads local foundation model
    weights, and creates Start Menu and Desktop shortcuts.
.PARAMETER SkipModels
    Skips the automated download of foundation models.
.PARAMETER SkipLlama
    Skips the automated llama.cpp (llama-server) binary provisioning.
.PARAMETER WithVoice
    Installs optional offline Whisper STT support (faster-whisper).
.PARAMETER WithExtras
    Installs all optional extras (faster-whisper, openpyxl).
.PARAMETER NoShortcuts
    Skips creating Start Menu and Desktop shortcuts.
.PARAMETER OpenPermissions
    Opens Windows Privacy Settings panes for any blocked or missing permissions.
.PARAMETER SkipPermissions
    Skips running the permission doctor at the end of installation.
.PARAMETER PythonPath
    Explicit path to python.exe if not registered in system PATH.
.PARAMETER Help
    Displays usage guidance.
#>

param(
    [switch]$SkipModels,
    [switch]$SkipLlama,
    [switch]$WithVoice,
    [switch]$WithExtras,
    [switch]$NoShortcuts,
    [switch]$OpenPermissions,
    [switch]$SkipPermissions,
    [switch]$Help,
    [string]$PythonPath
)

if ($Help) {
    Write-Host "Usage: powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1 [options]" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Options:"
    Write-Host "  -WithVoice       Install optional offline Whisper STT (faster-whisper)"
    Write-Host "  -WithExtras      Install all optional extras (faster-whisper, openpyxl)"
    Write-Host "  -SkipLlama       Skip automatic llama.cpp (llama-server) provisioning"
    Write-Host "  -SkipModels      Skip the automatic foundation model download"
    Write-Host "  -NoShortcuts     Skip creating Start Menu and Desktop shortcuts"
    Write-Host "  -OpenPermissions Open Windows Privacy Settings panes if microphone is blocked"
    Write-Host "  -SkipPermissions Skip running check_permissions.py after install"
    Write-Host "  -PythonPath      Specify custom path to python.exe"
    Write-Host "  -Help            Show this help message"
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

# Warn if running elevated (creates admin-owned .venv/shortcuts & triggers UIPI mismatch)
try {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    if ($principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        Write-Host "[WARNING] Running installer as Administrator." -ForegroundColor Yellow
        Write-Host "  OpenFriday is designed for standard-user (least-privilege) installation." -ForegroundColor Yellow
        Write-Host "  Elevated installs can leave admin-owned .venv/cache files that block normal launches." -ForegroundColor Yellow
        Write-Host ""
    }
} catch {}

# Check Microsoft Visual C++ 2015-2022 Runtime DLLs (required by PyQt6 and llama-server.exe)
$Sys32 = Join-Path $env:SystemRoot "System32"
if (-not ((Test-Path (Join-Path $Sys32 "vcruntime140.dll")) -and (Test-Path (Join-Path $Sys32 "msvcp140.dll")))) {
    Write-Host "[WARNING] Microsoft Visual C++ 2015-2022 Redistributable DLLs were not found." -ForegroundColor Yellow
    Write-Host "  If OpenFriday or llama-server fails to start, install it with:" -ForegroundColor Yellow
    Write-Host "    winget install Microsoft.VCRedist.2015+.x64" -ForegroundColor Yellow
    Write-Host ""
}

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
        @("py", "-3.13"),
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
    Write-Host "  1. Windows Package Manager: winget install Python.Python.3.11" -ForegroundColor Yellow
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

if ($WithExtras) {
    Write-Host "  Installing optional extras (faster-whisper, openpyxl)..."
    try {
        & $VenvPy -m pip install "faster-whisper>=1.0.0" "openpyxl>=3.1.0"
    } catch {
        Write-Host "[WARNING] One or more optional extras failed to install. Core features remain available." -ForegroundColor Yellow
    }
} elseif ($WithVoice) {
    Write-Host "  Installing optional voice extra (faster-whisper)..."
    try {
        & $VenvPy -m pip install "faster-whisper>=1.0.0"
    } catch {
        Write-Host "[WARNING] faster-whisper failed to install. Core features remain available." -ForegroundColor Yellow
    }
}

Write-Host "[OK] Dependencies installed successfully." -ForegroundColor Green

# ------------------------------------------------------------------------------
# 4. llama.cpp (llama-server) Provisioning
# ------------------------------------------------------------------------------
if (-not $SkipLlama) {
    Write-Host ""
    Write-Host "Step 4: Checking / provisioning llama.cpp (llama-server)..." -ForegroundColor Cyan
    $LlamaInstaller = Join-Path $RootDir "scripts\install_llama_cpp.py"
    if (Test-Path $LlamaInstaller) {
        try {
            & $VenvPy $LlamaInstaller
            if ($LASTEXITCODE -ne 0) {
                Write-Host "[WARNING] llama-server provisioning returned code $LASTEXITCODE. You can retry with: .\.venv\Scripts\python.exe scripts\install_llama_cpp.py" -ForegroundColor Yellow
            }
        } catch {
            Write-Host "[WARNING] llama-server provisioning encountered an error (non-fatal): $_" -ForegroundColor Yellow
        }
    }
} else {
    Write-Host ""
    Write-Host "Step 4: Skipping llama.cpp provisioning (-SkipLlama specified)." -ForegroundColor Yellow
}

# ------------------------------------------------------------------------------
# 5. Model Weights Downloader Hook
# ------------------------------------------------------------------------------
if (-not $SkipModels) {
    Write-Host ""
    Write-Host "Step 5: Checking and downloading AI model weights..." -ForegroundColor Cyan
    $DownloaderScript = Join-Path $RootDir "scripts\download_models.py"
    & $VenvPy $DownloaderScript
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[WARNING] Model downloader exited with non-zero code ($LASTEXITCODE)." -ForegroundColor Yellow
    }
} else {
    Write-Host ""
    Write-Host "Step 5: Skipping model download (-SkipModels specified)." -ForegroundColor Yellow
}

# ------------------------------------------------------------------------------
# 6. Start Menu & Desktop Shortcuts (Non-Fatal)
# ------------------------------------------------------------------------------
if (-not $NoShortcuts) {
    Write-Host ""
    Write-Host "Step 6: Creating Start Menu and Desktop shortcuts..." -ForegroundColor Cyan
    try {
        $WshShell = New-Object -ComObject WScript.Shell
        $RunBat = Join-Path $RootDir "scripts\run_windows.bat"

        $StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
        if (Test-Path $StartMenuDir) {
            $StartShortcut = $WshShell.CreateShortcut((Join-Path $StartMenuDir "OpenFriday.lnk"))
            $StartShortcut.TargetPath = $RunBat
            $StartShortcut.WorkingDirectory = $RootDir
            $StartShortcut.Description = "OpenFriday AI Desktop Assistant"
            $StartShortcut.Save()
            Write-Host "[OK] Created Start Menu shortcut." -ForegroundColor Green
        }

        $DesktopDir = [Environment]::GetFolderPath("Desktop")
        if ($DesktopDir -and (Test-Path $DesktopDir)) {
            $DeskShortcut = $WshShell.CreateShortcut((Join-Path $DesktopDir "OpenFriday.lnk"))
            $DeskShortcut.TargetPath = $RunBat
            $DeskShortcut.WorkingDirectory = $RootDir
            $DeskShortcut.Description = "OpenFriday AI Desktop Assistant"
            $DeskShortcut.Save()
            Write-Host "[OK] Created Desktop shortcut." -ForegroundColor Green
        }
    } catch {
        Write-Host "[WARNING] Could not create Windows shortcuts (non-fatal): $_" -ForegroundColor Yellow
    }
}

# ------------------------------------------------------------------------------
# 7. Permission Doctor & Completion Summary
# ------------------------------------------------------------------------------
$PermScript = Join-Path $RootDir "scripts\check_permissions.py"
if (-not $SkipPermissions -and (Test-Path $PermScript)) {
    try {
        if ($OpenPermissions) {
            & $VenvPy $PermScript --open-settings
        } else {
            & $VenvPy $PermScript
        }
    } catch {}
}

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Green
Write-Host "                   OpenFriday Installation Completed Successfully!              " -ForegroundColor Green
Write-Host "================================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "To start OpenFriday:" -ForegroundColor Cyan
Write-Host "  • Desktop / Start Menu: OpenFriday shortcut" -ForegroundColor White
Write-Host "  • Desktop UI (default): scripts\run_windows.bat" -ForegroundColor White
Write-Host "  • Bridge Daemon / CLI:  scripts\run_windows.bat --daemon" -ForegroundColor White
Write-Host ""

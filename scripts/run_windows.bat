@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0\.."

echo =======================================================
echo            Starting OpenFriday AI Assistant
echo =======================================================

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found ^(.venv^)!
    echo Please run the installer first:
    echo     powershell -ExecutionPolicy Bypass -File scripts\install_windows.ps1
    echo.
    pause
    exit /b 1
)

set "NEED_DOWNLOAD=0"
if not exist "models\LFM3-Omni-2B-GGUF\LFM3-Omni-2B-Q4_K_M.gguf" set "NEED_DOWNLOAD=1"
if not exist "models\LFM3-Omni-2B-GGUF\mmproj-LFM3-Omni-2B-Q4_K_M.gguf" set "NEED_DOWNLOAD=1"
if "!NEED_DOWNLOAD!"=="1" (
    echo [WARNING] Model weights not found in models\LFM3-Omni-2B-GGUF\.
    echo Running model downloader...
    ".venv\Scripts\python.exe" scripts\download_models.py
    if !errorlevel! neq 0 (
        echo [ERROR] Model download failed!
        pause
        exit /b 1
    )
)

echo Launching OpenFriday Assistant...
set "PYTHONPATH=%CD%;%PYTHONPATH%"

if exist "bridge.py" (
    ".venv\Scripts\python.exe" bridge.py %*
) else if exist "Interface\interface.py" (
    ".venv\Scripts\python.exe" Interface\interface.py %*
) else (
    echo [ERROR] Neither bridge.py nor Interface\interface.py was found!
    pause
    exit /b 1
)

if !errorlevel! neq 0 (
    echo.
    echo OpenFriday Assistant exited with error code !errorlevel!.
    pause
)
endlocal

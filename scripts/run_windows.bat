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

set "LAUNCH_MODE=ui"
set "SKIP_MODEL_CHECK=0"
set "FORWARD_ARGS="

for %%A in (%*) do (
    if /I "%%~A"=="--daemon" (
        set "LAUNCH_MODE=bridge"
    ) else if /I "%%~A"=="--cli" (
        set "LAUNCH_MODE=bridge"
    ) else if /I "%%~A"=="--status" (
        set "LAUNCH_MODE=bridge"
        set "SKIP_MODEL_CHECK=1"
        set "FORWARD_ARGS=!FORWARD_ARGS! %%A"
    ) else if /I "%%~A"=="--prompt" (
        set "LAUNCH_MODE=bridge"
        set "FORWARD_ARGS=!FORWARD_ARGS! %%A"
    ) else if /I "%%~A"=="--help" (
        set "SKIP_MODEL_CHECK=1"
        set "FORWARD_ARGS=!FORWARD_ARGS! %%A"
    ) else if /I "%%~A"=="-h" (
        set "SKIP_MODEL_CHECK=1"
        set "FORWARD_ARGS=!FORWARD_ARGS! %%A"
    ) else (
        set "FORWARD_ARGS=!FORWARD_ARGS! %%A"
    )
)

if "!SKIP_MODEL_CHECK!"=="0" (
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
)

set "PYTHONPATH=%CD%;%CD%\Interface;%PYTHONPATH%"

if /I "!LAUNCH_MODE!"=="bridge" (
    if exist "bridge.py" (
        echo Launching OpenFriday Bridge / CLI...
        ".venv\Scripts\python.exe" bridge.py !FORWARD_ARGS!
    ) else (
        echo [ERROR] bridge.py was not found!
        pause
        exit /b 1
    )
) else if exist "Interface\interface.py" (
    echo Launching OpenFriday Desktop UI...
    ".venv\Scripts\python.exe" Interface\interface.py !FORWARD_ARGS!
) else if exist "bridge.py" (
    echo Launching OpenFriday Bridge...
    ".venv\Scripts\python.exe" bridge.py !FORWARD_ARGS!
) else (
    echo [ERROR] Neither Interface\interface.py nor bridge.py was found!
    pause
    exit /b 1
)

if !errorlevel! neq 0 (
    echo.
    echo OpenFriday Assistant exited with error code !errorlevel!.
    pause
)
endlocal

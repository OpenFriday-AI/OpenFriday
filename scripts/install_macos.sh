#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — One-Click Setup Installer for macOS
# ==============================================================================
# Supported Platforms: macOS 12+ (Monterey, Ventura, Sonoma, Sequoia)
#                      Apple Silicon (M1/M2/M3/M4 arm64) & Intel (x86_64)
# ==============================================================================

set -euo pipefail

# Terminal colors
BOLD="\033[1m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
RESET="\033[0m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

SKIP_MODELS=false
SKIP_BREW=false
SKIP_LLAMA=false
WITH_VOICE=false
WITH_EXTRAS=false
CREATE_APP_LAUNCHER=true
OPEN_PERMISSIONS=false
SKIP_PERMISSIONS=false

for arg in "$@"; do
    case "$arg" in
        --skip-models)
            SKIP_MODELS=true
            ;;
        --skip-brew)
            SKIP_BREW=true
            ;;
        --skip-llama)
            SKIP_LLAMA=true
            ;;
        --with-voice)
            WITH_VOICE=true
            ;;
        --with-extras)
            WITH_EXTRAS=true
            WITH_VOICE=true
            ;;
        --no-app-bundle)
            CREATE_APP_LAUNCHER=false
            ;;
        --open-permissions)
            OPEN_PERMISSIONS=true
            ;;
        --skip-permissions)
            SKIP_PERMISSIONS=true
            ;;
        -h|--help)
            echo "Usage: bash scripts/install_macos.sh [options]"
            echo ""
            echo "Options:"
            echo "  --with-voice        Install optional offline Whisper STT (faster-whisper)"
            echo "  --with-extras       Install all optional extras (faster-whisper, openpyxl)"
            echo "  --skip-llama        Skip automatic llama.cpp (llama-server) provisioning"
            echo "  --skip-models       Do not automatically run model downloader"
            echo "  --skip-brew         Skip Homebrew system dependencies installation"
            echo "  --no-app-bundle     Skip creating ~/Applications/OpenFriday.app launcher"
            echo "  --open-permissions  Open macOS Privacy & Security panes for missing permissions"
            echo "  --skip-permissions  Skip running the permission doctor at the end"
            echo "  -h, --help          Show this help message and exit"
            exit 0
            ;;
        *)
            echo -e "${YELLOW}Unknown option: $arg (ignoring)${RESET}"
            ;;
    esac
done

# Guard against running with sudo (breaks Homebrew, .venv ownership, and TCC attribution)
if [ "$EUID" -eq 0 ]; then
    echo -e "${RED}${BOLD}Error: Do not run install_macos.sh with sudo.${RESET}"
    echo -e "Running as root breaks Homebrew and creates root-owned .venv / OpenFriday.app files."
    echo -e "Run normally as your macOS user instead:"
    echo -e "  ${BOLD}bash scripts/install_macos.sh $*${RESET}"
    exit 1
fi

echo -e "${CYAN}${BOLD}"
echo "================================================================================"
echo "                   OpenFriday AI Assistant — macOS Installer                    "
echo "================================================================================"
echo -e "${RESET}"

# ------------------------------------------------------------------------------
# 1. Architecture & OS Verification
# ------------------------------------------------------------------------------
echo -e "${CYAN}Step 1: Checking system architecture and platform...${RESET}"

ARCH="$(uname -m)"
OS_VERSION="$(sw_vers -productVersion 2>/dev/null || echo "Unknown")"

echo -e "  Architecture:  ${BOLD}${ARCH}${RESET}"
echo -e "  macOS Version: ${BOLD}${OS_VERSION}${RESET}"

if [ "$ARCH" = "arm64" ]; then
    echo -e "  Hardware Type: ${GREEN}Apple Silicon (M-Series SoC with Metal GPU acceleration)${RESET}"
else
    echo -e "  Hardware Type: Intel x86_64"
fi

# ------------------------------------------------------------------------------
# 2. Homebrew & System Libraries
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 2: Checking Homebrew package manager...${RESET}"

BREW_BIN=""
if command -v brew &>/dev/null; then
    BREW_BIN="$(command -v brew)"
elif [ "$ARCH" = "arm64" ] && [ -x "/opt/homebrew/bin/brew" ]; then
    BREW_BIN="/opt/homebrew/bin/brew"
elif [ -x "/usr/local/bin/brew" ]; then
    BREW_BIN="/usr/local/bin/brew"
elif [ -x "/opt/homebrew/bin/brew" ]; then
    BREW_BIN="/opt/homebrew/bin/brew"
fi

if [ -n "$BREW_BIN" ]; then
    echo -e "${GREEN}[OK] Found Homebrew at: $BREW_BIN${RESET}"
    if [ "$SKIP_BREW" = false ]; then
        BREW_PKGS=(portaudio ffmpeg cmake)
        HAS_COMPAT_PY=false
        for pycand in python3.13 python3.12 python3.11 python3.10 python3; do
            if command -v "$pycand" &>/dev/null && "$pycand" -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
                HAS_COMPAT_PY=true
                break
            fi
        done
        if [ "$HAS_COMPAT_PY" = false ]; then
            BREW_PKGS+=(python@3.11)
        fi
        echo "  Installing required system dependencies (${BREW_PKGS[*]})..."
        "$BREW_BIN" install "${BREW_PKGS[@]}" || {
            echo -e "${YELLOW}  Warning: Homebrew install returned non-zero. Continuing...${RESET}"
        }
    fi
else
    echo -e "${YELLOW}  Notice: Homebrew not detected.${RESET}"
    echo "  To install Homebrew, run:"
    echo '    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
fi

# ------------------------------------------------------------------------------
# 3. Python >= 3.10 Verification
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 3: Verifying Python installation...${RESET}"

PYTHON_BIN=""
BREW_PY_CANDIDATES=()
if [ -n "$BREW_BIN" ]; then
    BREW_PREFIX="$("$BREW_BIN" --prefix 2>/dev/null || true)"
    if [ -n "$BREW_PREFIX" ]; then
        BREW_PY_CANDIDATES+=(
            "$BREW_PREFIX/opt/python@3.12/bin/python3.12"
            "$BREW_PREFIX/opt/python@3.11/bin/python3.11"
            "$BREW_PREFIX/opt/python@3.10/bin/python3.10"
        )
    fi
fi

for candidate in "${BREW_PY_CANDIDATES[@]}" python3.13 python3.12 python3.11 python3.10 python3; do
    if [ -n "$candidate" ] && command -v "$candidate" &>/dev/null; then
        if "$candidate" -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
            PYTHON_BIN="$(command -v "$candidate")"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo -e "${RED}${BOLD}Error: Python 3.10 or higher is required but was not found.${RESET}"
    echo "Please install Python 3.11 via: brew install python@3.11"
    exit 1
fi

PY_VERSION="$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")"
echo -e "${GREEN}[OK] Found compatible Python: ${BOLD}$PYTHON_BIN${RESET} (v$PY_VERSION)"

# ------------------------------------------------------------------------------
# 4. Virtual Environment Creation & Dependencies
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 4: Configuring virtual environment (.venv)...${RESET}"

VENV_DIR="$ROOT_DIR/.venv"
if [ ! -d "$VENV_DIR" ] || [ ! -f "$VENV_DIR/bin/python3" ]; then
    echo "  Creating virtual environment at $VENV_DIR..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    echo -e "${GREEN}[OK] Virtual environment created.${RESET}"
else
    echo -e "${GREEN}[OK] Virtual environment already exists.${RESET}"
fi

VENV_PY="$VENV_DIR/bin/python3"

echo "  Upgrading pip, setuptools, and wheel..."
"$VENV_PY" -m pip install --quiet --upgrade pip setuptools wheel

echo "  Installing OpenFriday core dependencies..."
if [ -f "$ROOT_DIR/requirements.txt" ]; then
    "$VENV_PY" -m pip install -r "$ROOT_DIR/requirements.txt"
else
    "$VENV_PY" -m pip install --quiet "PyQt6>=6.5.0" sounddevice numpy pyautogui pyperclip Pillow requests pywinctl
fi

if [ "$WITH_EXTRAS" = true ]; then
    echo "  Installing optional extras (faster-whisper, openpyxl)..."
    "$VENV_PY" -m pip install "faster-whisper>=1.0.0" "openpyxl>=3.1.0" || {
        echo -e "${YELLOW}  Warning: One or more optional extras failed to install. Core features remain available.${RESET}"
    }
elif [ "$WITH_VOICE" = true ]; then
    echo "  Installing optional voice extra (faster-whisper)..."
    "$VENV_PY" -m pip install "faster-whisper>=1.0.0" || {
        echo -e "${YELLOW}  Warning: faster-whisper failed to install. Core features remain available.${RESET}"
    }
fi

echo -e "${GREEN}[OK] Python dependencies installed.${RESET}"

# ------------------------------------------------------------------------------
# 5. llama.cpp (llama-server) Provisioning
# ------------------------------------------------------------------------------
if [ "$SKIP_LLAMA" = false ]; then
    echo -e "\n${CYAN}Step 5: Checking / provisioning llama.cpp (llama-server)...${RESET}"
    if command -v llama-server &>/dev/null || [ -x "$ROOT_DIR/lfm3_inference_engines/bin/llama-server" ]; then
        echo -e "${GREEN}[OK] llama-server is already installed.${RESET}"
    elif [ -n "$BREW_BIN" ] && [ "$SKIP_BREW" = false ]; then
        echo "  Installing llama.cpp via Homebrew (Metal-accelerated)..."
        if "$BREW_BIN" install llama.cpp; then
            echo -e "${GREEN}[OK] llama.cpp installed via Homebrew.${RESET}"
        elif [ -f "$ROOT_DIR/scripts/install_llama_cpp.py" ]; then
            echo -e "${YELLOW}  Homebrew install failed; falling back to install_llama_cpp.py...${RESET}"
            "$VENV_PY" "$ROOT_DIR/scripts/install_llama_cpp.py" || {
                echo -e "${YELLOW}  Warning: llama-server provisioning did not complete. Run 'brew install llama.cpp' manually.${RESET}"
            }
        fi
    elif [ -f "$ROOT_DIR/scripts/install_llama_cpp.py" ]; then
        "$VENV_PY" "$ROOT_DIR/scripts/install_llama_cpp.py" || {
            echo -e "${YELLOW}  Warning: llama-server provisioning did not complete. Run 'brew install llama.cpp' manually.${RESET}"
        }
    fi
else
    echo -e "\n${YELLOW}Step 5: Skipping llama.cpp provisioning (--skip-llama).${RESET}"
fi

# ------------------------------------------------------------------------------
# 6. Clickable ~/Applications/OpenFriday.app Launcher Wrapper (Optional/Non-Fatal)
# ------------------------------------------------------------------------------
if [ "$CREATE_APP_LAUNCHER" = true ]; then
    echo -e "\n${CYAN}Step 6: Creating ~/Applications/OpenFriday.app launcher...${RESET}"
    APP_DIR="$HOME/Applications/OpenFriday.app"
    if mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources" 2>/dev/null; then
        cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>OpenFriday</string>
    <key>CFBundleDisplayName</key>
    <string>OpenFriday Assistant</string>
    <key>CFBundleIdentifier</key>
    <string>io.friday.assistant</string>
    <key>CFBundleVersion</key>
    <string>0.2.0</string>
    <key>CFBundleShortVersionString</key>
    <string>0.2.0</string>
    <key>CFBundleExecutable</key>
    <string>OpenFriday</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>OpenFriday uses the microphone for live voice mode and voice commands.</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>OpenFriday inspects the active screen to assist with visual desktop tasks.</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>OpenFriday sends Apple Events to automate desktop applications on your behalf.</string>
    <key>NSInputMonitoringUsageDescription</key>
    <string>OpenFriday monitors global keyboard shortcuts so you can summon or stop the assistant.</string>
</dict>
</plist>
PLIST
        cat > "$APP_DIR/Contents/MacOS/OpenFriday" <<LAUNCHER
#!/usr/bin/env bash
export PATH="/opt/homebrew/bin:/usr/local/bin:\$PATH"
exec bash "$ROOT_DIR/scripts/run_macos.sh" "\$@"
LAUNCHER
        chmod +x "$APP_DIR/Contents/MacOS/OpenFriday" || true
        if command -v codesign &>/dev/null; then
            ENTITLEMENTS_FILE="$ROOT_DIR/packaging/macos/entitlements.plist"
            if [ -f "$ENTITLEMENTS_FILE" ]; then
                codesign --force --deep --sign - --entitlements "$ENTITLEMENTS_FILE" "$APP_DIR" 2>/dev/null || true
            else
                codesign --force --deep --sign - "$APP_DIR" 2>/dev/null || true
            fi
        fi
        echo -e "${GREEN}[OK] Created clickable launcher: $APP_DIR${RESET}"
        echo -e "${YELLOW}  Note: Because this launcher invokes .venv/bin/python3 via a shell wrapper,${RESET}"
        echo -e "${YELLOW}  macOS may attribute TCC permissions to your terminal or python3 binary.${RESET}"
        echo -e "${YELLOW}  For standalone app attribution, use the packaged OpenFriday.dmg release.${RESET}"
    else
        echo -e "${YELLOW}  Warning: Could not create $APP_DIR (non-fatal).${RESET}"
    fi
fi

# ------------------------------------------------------------------------------
# 7. Model Weights Downloader Hook
# ------------------------------------------------------------------------------
if [ "$SKIP_MODELS" = false ]; then
    echo -e "\n${CYAN}Step 7: Checking and downloading AI foundation weights...${RESET}"
    "$VENV_PY" "$ROOT_DIR/scripts/download_models.py"
else
    echo -e "\n${YELLOW}Step 7: Skipping model download (--skip-models).${RESET}"
fi

# ------------------------------------------------------------------------------
# 8. macOS Permissions Guidance
# ------------------------------------------------------------------------------
echo -e "\n${YELLOW}${BOLD}================================================================================"
echo "                 IMPORTANT: macOS Security & Privacy Permissions                "
echo "================================================================================${RESET}"
echo -e "To allow OpenFriday to perform desktop automation, voice listening, and hotkeys:"
echo -e "  1. Open ${BOLD}System Settings -> Privacy & Security${RESET}"
echo -e "  2. Select ${BOLD}Accessibility${RESET} and enable OpenFriday / Terminal / iTerm2"
echo -e "  3. Select ${BOLD}Screen Recording${RESET} and enable OpenFriday / Terminal / iTerm2"
echo -e "  4. Select ${BOLD}Input Monitoring${RESET} if using global keyboard shortcuts"
echo -e "  5. Select ${BOLD}Microphone${RESET} and grant access when prompted on initial launch"
echo -e "  6. Unsigned/ad-hoc note: after updating OpenFriday, macOS may ask you to re-toggle these permissions."
echo -e "     If Gatekeeper blocks a downloaded .dmg app, run:"
echo -e "       ${BOLD}xattr -dr com.apple.quarantine /Applications/OpenFriday.app${RESET}"

# ------------------------------------------------------------------------------
# 9. Finalize Executable Permissions
# ------------------------------------------------------------------------------
chmod +x "$ROOT_DIR/scripts/"*.sh "$ROOT_DIR/scripts/"*.py 2>/dev/null || true
if [ "$SKIP_PERMISSIONS" = false ] && [ -f "$ROOT_DIR/scripts/check_permissions.py" ]; then
    PERM_ARGS=()
    if [ "$OPEN_PERMISSIONS" = true ]; then
        PERM_ARGS+=(--open-settings)
    fi
    "$VENV_PY" "$ROOT_DIR/scripts/check_permissions.py" "${PERM_ARGS[@]}" || true
fi

echo -e "\n${GREEN}${BOLD}================================================================================"
echo "                   OpenFriday Installation Completed Successfully!              "
echo "================================================================================${RESET}"
echo -e "To start OpenFriday:"
echo -e "  • Double-click:  ${BOLD}~/Applications/OpenFriday.app${RESET}"
echo -e "  • Desktop UI:    ${BOLD}bash scripts/run_macos.sh${RESET}"
echo -e "  • Bridge / CLI:  ${BOLD}bash scripts/run_macos.sh --daemon${RESET}"
echo ""

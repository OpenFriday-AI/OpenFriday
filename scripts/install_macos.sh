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

for arg in "$@"; do
    case "$arg" in
        --skip-models)
            SKIP_MODELS=true
            ;;
        --skip-brew)
            SKIP_BREW=true
            ;;
        -h|--help)
            echo "Usage: bash scripts/install_macos.sh [options]"
            echo ""
            echo "Options:"
            echo "  --skip-models   Do not automatically run model downloader"
            echo "  --skip-brew     Skip Homebrew system dependencies installation"
            echo "  -h, --help      Show this help message and exit"
            exit 0
            ;;
        *)
            echo -e "${YELLOW}Unknown option: $arg (ignoring)${RESET}"
            ;;
    esac
done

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

IS_APPLE_SILICON=false
if [ "$ARCH" = "arm64" ]; then
    IS_APPLE_SILICON=true
    echo -e "  Hardware Type: ${GREEN}Apple Silicon (M-Series SoC with Metal hardware acceleration)${RESET}"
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
elif [ -f "/opt/homebrew/bin/brew" ]; then
    BREW_BIN="/opt/homebrew/bin/brew"
elif [ -f "/usr/local/bin/brew" ]; then
    BREW_BIN="/usr/local/bin/brew"
fi

if [ -n "$BREW_BIN" ]; then
    echo -e "${GREEN}[OK] Found Homebrew at: $BREW_BIN${RESET}"
    if [ "$SKIP_BREW" = false ]; then
        BREW_PKGS=(portaudio ffmpeg cmake)
        HAS_COMPAT_PY=false
        for pycand in python3.12 python3.11 python3.10 python3; do
            if command -v "$pycand" &>/dev/null && "$pycand" -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
                HAS_COMPAT_PY=true
                break
            fi
        done
        if [ "$HAS_COMPAT_PY" = false ]; then
            BREW_PKGS+=(python@3.10)
        fi
        echo "  Installing required development dependencies (${BREW_PKGS[*]})..."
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
# Check Homebrew Python paths first, then system paths
BREW_PY310=""
if [ -n "$BREW_BIN" ]; then
    BREW_PREFIX="$("$BREW_BIN" --prefix 2>/dev/null || true)"
    if [ -n "$BREW_PREFIX" ] && [ -x "$BREW_PREFIX/opt/python@3.10/bin/python3.10" ]; then
        BREW_PY310="$BREW_PREFIX/opt/python@3.10/bin/python3.10"
    fi
fi

for candidate in "$BREW_PY310" python3.12 python3.11 python3.10 python3; do
    if [ -n "$candidate" ] && command -v "$candidate" &>/dev/null; then
        if "$candidate" -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
            PYTHON_BIN="$(command -v "$candidate")"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo -e "${RED}${BOLD}Error: Python 3.10 or higher is required but was not found.${RESET}"
    echo "Please install Python 3.10 via: brew install python@3.10"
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

echo "  Installing OpenFriday dependencies..."
if [ -f "$ROOT_DIR/requirements.txt" ]; then
    "$VENV_PY" -m pip install -r "$ROOT_DIR/requirements.txt"
else
    "$VENV_PY" -m pip install --quiet "PyQt6>=6.5.0" sounddevice numpy pyautogui pyperclip Pillow requests pywinctl
fi

if ! command -v llama-server &>/dev/null && [ ! -x "$ROOT_DIR/lfm3_inference_engines/bin/llama-server" ]; then
    echo -e "${YELLOW}  Note: For local llama.cpp Metal GPU inference on macOS, install llama.cpp:${RESET}"
    echo "    brew install llama.cpp"
fi

echo -e "${GREEN}[OK] Dependencies installed.${RESET}"

# ------------------------------------------------------------------------------
# 5. Model Weights Downloader Hook
# ------------------------------------------------------------------------------
if [ "$SKIP_MODELS" = false ]; then
    echo -e "\n${CYAN}Step 5: Checking and downloading AI foundation weights...${RESET}"
    "$VENV_PY" "$ROOT_DIR/scripts/download_models.py"
else
    echo -e "\n${YELLOW}Step 5: Skipping model download (--skip-models).${RESET}"
fi

# ------------------------------------------------------------------------------
# 6. macOS Permissions Guidance
# ------------------------------------------------------------------------------
echo -e "\n${YELLOW}${BOLD}================================================================================"
echo "                 IMPORTANT: macOS Security & Privacy Permissions                "
echo "================================================================================${RESET}"
echo -e "To allow OpenFriday to perform desktop automation, voice listening, and hotkeys:"
echo -e "  1. Open ${BOLD}System Settings -> Privacy & Security${RESET}"
echo -e "  2. Select ${BOLD}Accessibility${RESET} and ensure your Terminal / iTerm2 is enabled"
echo -e "  3. Select ${BOLD}Screen Recording${RESET} and ensure your Terminal / iTerm2 is enabled"
echo -e "  4. Select ${BOLD}Microphone${RESET} and grant access when prompted on initial launch"

# ------------------------------------------------------------------------------
# 7. Finalize Executable Permissions
# ------------------------------------------------------------------------------
chmod +x "$ROOT_DIR/scripts/"*.sh "$ROOT_DIR/scripts/"*.py 2>/dev/null || true

echo -e "\n${GREEN}${BOLD}================================================================================"
echo "                   OpenFriday Installation Completed Successfully!              "
echo "================================================================================${RESET}"
echo -e "To start OpenFriday, run:"
echo -e "    ${BOLD}bash scripts/run_macos.sh${RESET}"
echo ""

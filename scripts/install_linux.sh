#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — One-Click Setup Installer for Linux
# ==============================================================================
# Supported Distributions: Ubuntu, Debian, Pop!_OS, Mint, Fedora, RHEL,
#                          Arch Linux, Manjaro, openSUSE
#
# Requirements: Python >= 3.10, Qt6, Vulkan, ALSA/PulseAudio/PipeWire
# ==============================================================================

set -euo pipefail

# Color palette for terminal output
BOLD="\033[1m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
RESET="\033[0m"

# Resolve repository root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

SKIP_MODELS=false
SKIP_SYSTEM_DEPS=false
ASSUME_YES=false

# Parse CLI arguments
for arg in "$@"; do
    case "$arg" in
        --skip-models)
            SKIP_MODELS=true
            ;;
        --skip-system-deps)
            SKIP_SYSTEM_DEPS=true
            ;;
        -y|--yes)
            ASSUME_YES=true
            ;;
        -h|--help)
            echo "Usage: bash scripts/install_linux.sh [options]"
            echo ""
            echo "Options:"
            echo "  --skip-models       Do not automatically run model downloader"
            echo "  --skip-system-deps  Skip installing system packages via apt/dnf/pacman/zypper"
            echo "  -y, --yes           Automatically answer yes to package manager prompts"
            echo "  -h, --help          Show this help message and exit"
            exit 0
            ;;
        *)
            echo -e "${YELLOW}Unknown option: $arg (ignoring)${RESET}"
            ;;
    esac
done

echo -e "${CYAN}${BOLD}"
echo "================================================================================"
echo "                   OpenFriday AI Assistant — Linux Installer                    "
echo "================================================================================"
echo -e "${RESET}"

# ------------------------------------------------------------------------------
# 1. Package Manager Probing & System Dependencies
# ------------------------------------------------------------------------------
if [ "$SKIP_SYSTEM_DEPS" = false ]; then
    echo -e "${CYAN}Step 1: Probing system package manager and dependencies...${RESET}"

    PKG_MANAGER=""
    PKG_INSTALL_CMD=()

    if [ -f /etc/os-release ]; then
        # shellcheck disable=SC1091
        . /etc/os-release
        DISTRO_ID="${ID:-}"
        DISTRO_LIKE="${ID_LIKE:-}"
    else
        DISTRO_ID="unknown"
        DISTRO_LIKE=""
    fi

    echo -e "  Detected Distribution: ${BOLD}${DISTRO_ID}${RESET} (${DISTRO_LIKE:-standalone})"

    if command -v apt-get &>/dev/null && ([[ "$DISTRO_ID" =~ (debian|ubuntu|pop|mint) ]] || [[ "$DISTRO_LIKE" =~ (debian|ubuntu) ]]); then
        PKG_MANAGER="apt"
        DEBIAN_PACKAGES=(
            python3-venv
            python3-pip
            python3-dev
            build-essential
            libgl1-mesa-dev
            libxkbcommon-x11-0
            pulseaudio-utils
            alsa-utils
            libasound2-dev
            portaudio19-dev
            libdbus-1-dev
            vulkan-tools
            mesa-vulkan-drivers
        )
        PKG_INSTALL_CMD=(apt-get install -y "${DEBIAN_PACKAGES[@]}")
    elif command -v dnf &>/dev/null && ([[ "$DISTRO_ID" =~ (fedora|rhel|centos|almalinux|rocky) ]] || [[ "$DISTRO_LIKE" =~ (fedora|rhel) ]]); then
        PKG_MANAGER="dnf"
        FEDORA_PACKAGES=(
            python3-devel
            python3-pip
            gcc-c++
            mesa-libGL-devel
            libxkbcommon-x11
            pulseaudio-utils
            alsa-utils
            alsa-lib-devel
            portaudio-devel
            dbus-devel
            vulkan-tools
            mesa-vulkan-drivers
        )
        PKG_INSTALL_CMD=(dnf install -y "${FEDORA_PACKAGES[@]}")
    elif command -v pacman &>/dev/null && ([[ "$DISTRO_ID" =~ (arch|manjaro|endeavouros) ]] || [[ "$DISTRO_LIKE" =~ arch ]]); then
        PKG_MANAGER="pacman"
        ARCH_PACKAGES=(
            python
            python-pip
            base-devel
            mesa
            libxkbcommon
            pipewire-pulse
            alsa-utils
            alsa-lib
            portaudio
            dbus
            vulkan-tools
        )
        PKG_INSTALL_CMD=(pacman -S --needed --noconfirm "${ARCH_PACKAGES[@]}")
    elif command -v zypper &>/dev/null && ([[ "$DISTRO_ID" =~ (opensuse|sles) ]] || [[ "$DISTRO_LIKE" =~ suse ]]); then
        PKG_MANAGER="zypper"
        SUSE_PACKAGES=(
            python3-devel
            python3-pip
            gcc-c++
            Mesa-libGL-devel
            libxkbcommon-x11-0
            pulseaudio-utils
            alsa-utils
            alsa-devel
            portaudio-devel
            dbus-1-devel
            vulkan-tools
        )
        PKG_INSTALL_CMD=(zypper --non-interactive install "${SUSE_PACKAGES[@]}")
    fi

    if [ -n "$PKG_MANAGER" ]; then
        echo -e "  Found package manager: ${BOLD}$PKG_MANAGER${RESET}"
        SUDO_CMD=""
        if [ "$EUID" -ne 0 ]; then
            if command -v sudo &>/dev/null; then
                SUDO_CMD="sudo"
            else
                echo -e "${YELLOW}  Warning: 'sudo' not available and not root. Skipping system package installation.${RESET}"
                PKG_INSTALL_CMD=()
            fi
        fi

        if [ ${#PKG_INSTALL_CMD[@]} -gt 0 ]; then
            INSTALL_OK=true
            if [ "$ASSUME_YES" = false ] && [ "$EUID" -ne 0 ]; then
                echo -ne "  Install required system libraries via ${PKG_MANAGER}? [Y/n]: "
                read -r reply || reply="y"
                if [[ "$reply" =~ ^[Nn] ]]; then
                    INSTALL_OK=false
                    echo -e "${YELLOW}  Skipping system package installation at user request.${RESET}"
                fi
            fi

            if [ "$INSTALL_OK" = true ]; then
                echo -e "  Installing system libraries..."
                if [ -n "$SUDO_CMD" ]; then
                    if [ "$PKG_MANAGER" = "apt" ]; then
                        $SUDO_CMD apt-get update -qq || true
                    fi
                    if $SUDO_CMD "${PKG_INSTALL_CMD[@]}"; then
                        echo -e "${GREEN}[OK] System dependencies installed successfully.${RESET}"
                    else
                        echo -e "${YELLOW}  Warning: Package installation returned non-zero. Continuing with virtual environment...${RESET}"
                    fi
                else
                    if [ "$PKG_MANAGER" = "apt" ]; then
                        apt-get update -qq || true
                    fi
                    if "${PKG_INSTALL_CMD[@]}"; then
                        echo -e "${GREEN}[OK] System dependencies installed successfully.${RESET}"
                    else
                        echo -e "${YELLOW}  Warning: Package installation returned non-zero. Continuing with virtual environment...${RESET}"
                    fi
                fi
            fi
        fi
    else
        echo -e "${YELLOW}  Notice: Package manager could not be auto-detected. Proceeding assuming system packages are satisfied.${RESET}"
    fi
else
    echo -e "${CYAN}Step 1: Skipping system package installation as requested.${RESET}"
fi

# ------------------------------------------------------------------------------
# 2. Python >= 3.10 Verification
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 2: Verifying Python installation...${RESET}"

PYTHON_BIN=""
for candidate in python3 python python3.12 python3.11 python3.10; do
    if command -v "$candidate" &>/dev/null; then
        if "$candidate" -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
            PYTHON_BIN="$(command -v "$candidate")"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo -e "${RED}${BOLD}Error: Python 3.10 or higher is required but was not found on your system.${RESET}"
    echo -e "Please install Python >= 3.10 using your distribution's package manager and re-run this script."
    exit 1
fi

PY_VERSION="$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")"
echo -e "${GREEN}[OK] Found compatible Python: ${BOLD}$PYTHON_BIN${RESET} (v$PY_VERSION)"

# ------------------------------------------------------------------------------
# 3. Virtual Environment Creation & Dependencies
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 3: Setting up isolated virtual environment (.venv)...${RESET}"

VENV_DIR="$ROOT_DIR/.venv"
if [ ! -d "$VENV_DIR" ] || [ ! -f "$VENV_DIR/bin/python3" ]; then
    echo "  Creating virtual environment at $VENV_DIR..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    echo -e "${GREEN}[OK] Virtual environment created.${RESET}"
else
    echo -e "${GREEN}[OK] Virtual environment already exists at $VENV_DIR.${RESET}"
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

echo -e "${GREEN}[OK] Virtual environment dependencies installed.${RESET}"

# ------------------------------------------------------------------------------
# 4. FreeDesktop Application Launcher & D-Bus Service
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 4: Installing FreeDesktop launcher and system integration...${RESET}"

USER_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$USER_DATA_DIR/applications"
ICONS_DIR="$USER_DATA_DIR/icons/hicolor/scalable/apps"
DBUS_DIR="$USER_DATA_DIR/dbus-1/services"

mkdir -p "$APPS_DIR" "$ICONS_DIR" "$DBUS_DIR"

UI_RUN_SCRIPT="$ROOT_DIR/Interface/run.sh"

# Install scalable icon
ICON_SRC="$ROOT_DIR/Interface/data/icons/io.friday.assistant.svg"
if [ -f "$ICON_SRC" ]; then
    cp "$ICON_SRC" "$ICONS_DIR/io.friday.assistant.svg"
    echo -e "${GREEN}[OK] Application icon installed to $ICONS_DIR.${RESET}"
fi

# Install desktop entry
DESKTOP_SRC="$ROOT_DIR/Interface/data/io.friday.assistant.desktop"
if [ -f "$DESKTOP_SRC" ]; then
    # Match specific action flags before rewriting the main Exec entry
    sed \
        -e "s|^Exec=friday-ui --listen|Exec=$UI_RUN_SCRIPT --listen|" \
        -e "s|^Exec=friday-ui --query-input|Exec=$UI_RUN_SCRIPT --query-input|" \
        -e "s|^Exec=friday-ui.*|Exec=$UI_RUN_SCRIPT %u|" \
        "$DESKTOP_SRC" > "$APPS_DIR/io.friday.assistant.desktop"

    if command -v update-desktop-database &>/dev/null; then
        update-desktop-database "$APPS_DIR" 2>/dev/null || true
    fi
    echo -e "${GREEN}[OK] Desktop launcher installed to $APPS_DIR.${RESET}"
fi

# Install D-Bus session service
SERVICE_SRC="$ROOT_DIR/Interface/data/org.friday.Assistant.service"
if [ -f "$SERVICE_SRC" ]; then
    sed -e "s|^Exec=.*|Exec=$UI_RUN_SCRIPT|" "$SERVICE_SRC" > "$DBUS_DIR/org.friday.Assistant.service"
    echo -e "${GREEN}[OK] D-Bus service registered in $DBUS_DIR.${RESET}"
fi

# ------------------------------------------------------------------------------
# 5. Model Weights Downloader Hook
# ------------------------------------------------------------------------------
if [ "$SKIP_MODELS" = false ]; then
    echo -e "\n${CYAN}Step 5: Checking and downloading AI model weights...${RESET}"
    "$VENV_PY" "$ROOT_DIR/scripts/download_models.py"
else
    echo -e "\n${YELLOW}Step 5: Skipping model download as requested (--skip-models).${RESET}"
    echo "  You can download models at any time by running: python3 scripts/download_models.py"
fi

# ------------------------------------------------------------------------------
# 6. Ensure Permissions & Completion
# ------------------------------------------------------------------------------
chmod +x "$ROOT_DIR/scripts/"*.sh "$ROOT_DIR/scripts/"*.py 2>/dev/null || true

echo -e "\n${GREEN}${BOLD}================================================================================"
echo "                   OpenFriday Installation Completed Successfully!              "
echo "================================================================================${RESET}"
echo -e "You can now start OpenFriday using any of the following methods:"
echo -e "  1. FreeDesktop App Menu: Search for '${BOLD}Friday${RESET}' in your desktop application launcher"
echo -e "  2. Terminal Execution:   ${BOLD}bash scripts/run_linux.sh${RESET}"
echo -e "  3. Hotkey / CLI:         ${BOLD}./scripts/run_linux.sh --listen${RESET}"
echo ""

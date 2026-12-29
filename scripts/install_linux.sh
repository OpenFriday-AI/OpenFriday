#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — One-Click Setup Installer for Linux
# ==============================================================================
# Supported Distributions: Debian, Ubuntu, Pop!_OS, Linux Mint,
#                          Fedora, RHEL, Rocky, AlmaLinux,
#                          Arch Linux, Manjaro, EndeavourOS, openSUSE
#
# Requirements: Python >= 3.10, Qt6/OpenGL/XKB, PortAudio/PipeWire/PulseAudio,
#               Vulkan, D-Bus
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
SKIP_LLAMA=false
WITH_VOICE=false
WITH_EXTRAS=false
SETUP_PERMISSIONS=false
SKIP_PERMISSIONS=false
LEGACY_INPUT_GROUP=false
ALLOW_ROOT=false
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
        --setup-permissions)
            SETUP_PERMISSIONS=true
            ;;
        --skip-permissions)
            SKIP_PERMISSIONS=true
            ;;
        --legacy-input-group)
            SETUP_PERMISSIONS=true
            LEGACY_INPUT_GROUP=true
            ;;
        --allow-root)
            ALLOW_ROOT=true
            ;;
        -y|--yes)
            ASSUME_YES=true
            ;;
        -h|--help)
            echo "Usage: bash scripts/install_linux.sh [options]"
            echo ""
            echo "Options:"
            echo "  --with-voice          Install optional offline Whisper STT (faster-whisper)"
            echo "  --with-extras         Install all optional extras (faster-whisper, openpyxl, evdev)"
            echo "  --setup-permissions   Configure Wayland /dev/uinput uaccess udev rule & modules-load.d"
            echo "  --legacy-input-group  Use legacy GROUP='input' udev rule (non-systemd fallback only)"
            echo "  --skip-permissions    Skip optional Linux input/GPU permission setup prompt"
            echo "  --allow-root          Allow running installer directly as root (not recommended)"
            echo "  --skip-llama          Skip automatic llama.cpp (llama-server) provisioning"
            echo "  --skip-models         Do not automatically run model downloader"
            echo "  --skip-system-deps    Skip installing system packages via apt/dnf/pacman/zypper"
            echo "  -y, --yes             Automatically answer yes to package manager prompts"
            echo "  -h, --help            Show this help message and exit"
            exit 0
            ;;
        *)
            echo -e "${YELLOW}Unknown option: $arg (ignoring)${RESET}"
            ;;
    esac
done

# Guard against accidental `sudo bash scripts/install_linux.sh` creating root-owned .venv/config
if [ "$EUID" -eq 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$ALLOW_ROOT" = false ]; then
    echo -e "${RED}${BOLD}Error: Do not run install_linux.sh with sudo.${RESET}"
    echo -e "Running as root creates a root-owned .venv, desktop launcher, and model cache that break your normal desktop user."
    echo -e "Run normally instead (it will prompt for sudo only where needed):"
    echo -e "  ${BOLD}bash scripts/install_linux.sh $*${RESET}"
    exit 1
fi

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

    if command -v apt-get &>/dev/null && ([[ "$DISTRO_ID" =~ (debian|ubuntu|pop|mint|kali|zorin) ]] || [[ "$DISTRO_LIKE" =~ (debian|ubuntu) ]]); then
        PKG_MANAGER="apt"
        DEBIAN_PACKAGES=(
            python3-venv
            python3-pip
            python3-dev
            build-essential
            libgl1
            libegl1
            libgl1-mesa-dev
            libglib2.0-0
            libfontconfig1
            libxkbcommon-x11-0
            libxcb-cursor0
            libxcb-icccm4
            libxcb-image0
            libxcb-keysyms1
            libxcb-render-util0
            libxcb-shape0
            libxcb-xinerama0
            libxcb-xkb1
            pulseaudio-utils
            alsa-utils
            libasound2-dev
            libportaudio2
            portaudio19-dev
            libdbus-1-3
            libdbus-1-dev
            vulkan-tools
            mesa-vulkan-drivers
            xdg-desktop-portal
            bubblewrap
        )
        PKG_INSTALL_CMD=(apt-get install -y "${DEBIAN_PACKAGES[@]}")
    elif command -v dnf &>/dev/null && ([[ "$DISTRO_ID" =~ (fedora|rhel|centos|almalinux|rocky) ]] || [[ "$DISTRO_LIKE" =~ (fedora|rhel) ]]); then
        PKG_MANAGER="dnf"
        FEDORA_PACKAGES=(
            python3-devel
            python3-pip
            gcc-c++
            mesa-libGL-devel
            mesa-libEGL
            glib2
            fontconfig
            libxkbcommon
            libxkbcommon-x11
            xcb-util-cursor
            xcb-util-image
            xcb-util-renderutil
            xcb-util-wm
            xcb-util-keysyms
            pulseaudio-utils
            alsa-utils
            alsa-lib-devel
            portaudio-devel
            dbus-libs
            dbus-devel
            vulkan-tools
            mesa-vulkan-drivers
            xdg-desktop-portal
            bubblewrap
        )
        PKG_INSTALL_CMD=(dnf install -y "${FEDORA_PACKAGES[@]}")
    elif command -v pacman &>/dev/null && ([[ "$DISTRO_ID" =~ (arch|manjaro|endeavouros|cachyos|garuda) ]] || [[ "$DISTRO_LIKE" =~ arch ]]); then
        PKG_MANAGER="pacman"
        ARCH_PACKAGES=(
            python
            python-pip
            base-devel
            mesa
            glib2
            fontconfig
            libxkbcommon
            libxkbcommon-x11
            xcb-util-cursor
            xcb-util-image
            xcb-util-keysyms
            xcb-util-renderutil
            xcb-util-wm
            pipewire-pulse
            alsa-utils
            alsa-lib
            portaudio
            dbus
            vulkan-tools
            vulkan-icd-loader
            xdg-desktop-portal
            bubblewrap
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
            libxcb-cursor0
            pulseaudio-utils
            alsa-utils
            alsa-devel
            portaudio-devel
            dbus-1-devel
            vulkan-tools
            xdg-desktop-portal
            bubblewrap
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
                APT_ENV=()
                if [ "$PKG_MANAGER" = "apt" ] && [ "$ASSUME_YES" = true ]; then
                    APT_ENV=(env DEBIAN_FRONTEND=noninteractive)
                fi
                if [ -n "$SUDO_CMD" ]; then
                    if [ "$PKG_MANAGER" = "apt" ]; then
                        $SUDO_CMD "${APT_ENV[@]}" apt-get update -qq || true
                    fi
                    if $SUDO_CMD "${APT_ENV[@]}" "${PKG_INSTALL_CMD[@]}"; then
                        echo -e "${GREEN}[OK] System dependencies installed successfully.${RESET}"
                    else
                        echo -e "${YELLOW}  Warning: Package installation returned non-zero. Continuing with virtual environment...${RESET}"
                    fi
                else
                    if [ "$PKG_MANAGER" = "apt" ]; then
                        "${APT_ENV[@]}" apt-get update -qq || true
                    fi
                    if "${APT_ENV[@]}" "${PKG_INSTALL_CMD[@]}"; then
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
for candidate in python3 python python3.13 python3.12 python3.11 python3.10; do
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

echo "  Installing OpenFriday core dependencies..."
if [ -f "$ROOT_DIR/requirements.txt" ]; then
    "$VENV_PY" -m pip install -r "$ROOT_DIR/requirements.txt"
else
    "$VENV_PY" -m pip install --quiet "PyQt6>=6.5.0" sounddevice numpy pyautogui pyperclip Pillow requests pywinctl
fi

if [ "$WITH_EXTRAS" = true ]; then
    echo "  Installing optional extras (faster-whisper, openpyxl, evdev)..."
    "$VENV_PY" -m pip install "faster-whisper>=1.0.0" "openpyxl>=3.1.0" "evdev>=1.6.0" || {
        echo -e "${YELLOW}  Warning: One or more optional extras failed to install. Core features remain available.${RESET}"
    }
elif [ "$WITH_VOICE" = true ]; then
    echo "  Installing optional voice extra (faster-whisper)..."
    "$VENV_PY" -m pip install "faster-whisper>=1.0.0" || {
        echo -e "${YELLOW}  Warning: faster-whisper failed to install. Core features remain available.${RESET}"
    }
fi

echo -e "${GREEN}[OK] Virtual environment dependencies installed.${RESET}"

# ------------------------------------------------------------------------------
# 4. llama.cpp (llama-server) Inference Binary Provisioning
# ------------------------------------------------------------------------------
if [ "$SKIP_LLAMA" = false ]; then
    echo -e "\n${CYAN}Step 4: Checking / provisioning llama.cpp (llama-server)...${RESET}"
    if [ -f "$ROOT_DIR/scripts/install_llama_cpp.py" ]; then
        "$VENV_PY" "$ROOT_DIR/scripts/install_llama_cpp.py" || {
            echo -e "${YELLOW}  Warning: llama-server auto-provisioning did not complete. You can retry with:${RESET}"
            echo "    python3 scripts/install_llama_cpp.py"
        }
    fi
else
    echo -e "\n${YELLOW}Step 4: Skipping llama.cpp provisioning (--skip-llama).${RESET}"
fi

# ------------------------------------------------------------------------------
# 5. FreeDesktop Application Launcher, Icon & D-Bus Service
# ------------------------------------------------------------------------------
echo -e "\n${CYAN}Step 5: Installing FreeDesktop launcher, icon, and D-Bus integration...${RESET}"

USER_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}"
APPS_DIR="$USER_DATA_DIR/applications"
ICONS_DIR="$USER_DATA_DIR/icons/hicolor/scalable/apps"
DBUS_DIR="$USER_DATA_DIR/dbus-1/services"

mkdir -p "$APPS_DIR" "$ICONS_DIR" "$DBUS_DIR"

# Remove legacy Jarvis / superseded Friday desktop, icon, and D-Bus files
# that otherwise leave duplicate or broken entries in application launchers.
LEGACY_FILES=(
    "$APPS_DIR/io.jarvis.assistant.desktop"
    "$ICONS_DIR/io.jarvis.assistant.svg"
    "$DBUS_DIR/io.friday.assistant.service"
    "$DBUS_DIR/org.jarvis.Assistant.service"
)
REMOVED_LEGACY=0
for legacy_file in "${LEGACY_FILES[@]}"; do
    if [ -e "$legacy_file" ] || [ -L "$legacy_file" ]; then
        rm -f "$legacy_file"
        REMOVED_LEGACY=$((REMOVED_LEGACY + 1))
    fi
done
if [ "$REMOVED_LEGACY" -gt 0 ]; then
    echo -e "${GREEN}[OK] Cleaned up $REMOVED_LEGACY legacy desktop/D-Bus file(s).${RESET}"
fi

UI_RUN_SCRIPT="$ROOT_DIR/scripts/run_linux.sh"

# Install scalable icon
ICON_SRC="$ROOT_DIR/Interface/data/icons/io.friday.assistant.svg"
if [ -f "$ICON_SRC" ]; then
    cp "$ICON_SRC" "$ICONS_DIR/io.friday.assistant.svg"
    if command -v gtk-update-icon-cache &>/dev/null; then
        gtk-update-icon-cache -f -t "$USER_DATA_DIR/icons/hicolor" 2>/dev/null || true
    fi
    echo -e "${GREEN}[OK] Application icon installed to $ICONS_DIR.${RESET}"
fi

# Install desktop entry
DESKTOP_SRC="$ROOT_DIR/Interface/data/io.friday.assistant.desktop"
if [ -f "$DESKTOP_SRC" ]; then
    # Match specific action flags before rewriting the main Exec entry
    sed \
        -e "s|^Exec=friday-ui --listen|Exec=\"$UI_RUN_SCRIPT\" --listen|" \
        -e "s|^Exec=friday-ui --query-input|Exec=\"$UI_RUN_SCRIPT\" --query-input|" \
        -e "s|^Exec=friday-ui.*|Exec=\"$UI_RUN_SCRIPT\" %u|" \
        "$DESKTOP_SRC" > "$APPS_DIR/io.friday.assistant.desktop"
    chmod 644 "$APPS_DIR/io.friday.assistant.desktop"

    if command -v update-desktop-database &>/dev/null; then
        update-desktop-database "$APPS_DIR" 2>/dev/null || true
    fi
    if command -v kbuildsycoca6 &>/dev/null; then
        kbuildsycoca6 --noincremental 2>/dev/null || true
    elif command -v kbuildsycoca5 &>/dev/null; then
        kbuildsycoca5 --noincremental 2>/dev/null || true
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
# 6. Model Weights Downloader Hook
# ------------------------------------------------------------------------------
if [ "$SKIP_MODELS" = false ]; then
    echo -e "\n${CYAN}Step 6: Checking and downloading AI model weights...${RESET}"
    "$VENV_PY" "$ROOT_DIR/scripts/download_models.py"
else
    echo -e "\n${YELLOW}Step 6: Skipping model download as requested (--skip-models).${RESET}"
    echo "  You can download models at any time by running: python3 scripts/download_models.py"
fi

# ------------------------------------------------------------------------------
# 7. Optional Wayland Input (/dev/uinput uaccess) & Permission Doctor
# ------------------------------------------------------------------------------
if [ "$SKIP_PERMISSIONS" = false ]; then
    DO_PERM_SETUP=false
    if [ "$SETUP_PERMISSIONS" = true ]; then
        DO_PERM_SETUP=true
    elif [ "$ASSUME_YES" = false ] && [ -t 0 ]; then
        echo ""
        echo -ne "${CYAN}Optional:${RESET} Configure scoped /dev/uinput uaccess rule for Wayland mouse/keyboard automation (no 'input' group needed)? [y/N]: "
        read -r perm_reply || perm_reply="n"
        if [[ "$perm_reply" =~ ^[Yy] ]]; then
            DO_PERM_SETUP=true
        fi
    elif [ ! -t 0 ] && [ "$ASSUME_YES" = false ]; then
        echo -e "\n${YELLOW}Note: Non-interactive stdin detected; skipped Wayland /dev/uinput setup prompt.${RESET}"
        echo -e "  To enable Wayland mouse/keyboard injection later, run:"
        echo -e "    ${BOLD}sudo bash packaging/linux/setup_uinput.sh${RESET}"
    fi

    if [ "$DO_PERM_SETUP" = true ]; then
        echo -e "\n${CYAN}Step 7: Configuring Linux /dev/uinput uaccess rule and modules-load.d...${RESET}"
        SETUP_HELPER="$ROOT_DIR/packaging/linux/setup_uinput.sh"
        TARGET_USER="${SUDO_USER:-${USER:-$(id -un)}}"
        HELPER_ARGS=()
        if [ "$LEGACY_INPUT_GROUP" = true ]; then
            HELPER_ARGS+=(--legacy-input-group "$TARGET_USER")
        fi
        if [ -f "$SETUP_HELPER" ]; then
            chmod +x "$SETUP_HELPER" 2>/dev/null || true
            if [ "$EUID" -eq 0 ]; then
                bash "$SETUP_HELPER" "${HELPER_ARGS[@]}" || echo -e "${YELLOW}  Warning: setup_uinput.sh returned non-zero.${RESET}"
            elif command -v sudo &>/dev/null; then
                sudo bash "$SETUP_HELPER" "${HELPER_ARGS[@]}" || echo -e "${YELLOW}  Warning: setup_uinput.sh returned non-zero.${RESET}"
            elif command -v pkexec &>/dev/null; then
                pkexec bash "$SETUP_HELPER" "${HELPER_ARGS[@]}" || echo -e "${YELLOW}  Warning: setup_uinput.sh returned non-zero.${RESET}"
            else
                echo -e "${YELLOW}  Warning: Neither sudo nor pkexec available. Run as root: bash $SETUP_HELPER${RESET}"
            fi
        else
            echo -e "${YELLOW}  Warning: Missing helper $SETUP_HELPER.${RESET}"
        fi
        # Ensure render group hint only if /dev/dri/renderD* is not already accessible
        if compgen -G "/dev/dri/renderD*" >/dev/null; then
            RENDER_NODE="$(ls /dev/dri/renderD* 2>/dev/null | head -n1)"
            if [ -n "$RENDER_NODE" ] && [ ! -r "$RENDER_NODE" ] && getent group render &>/dev/null; then
                if [ "$EUID" -eq 0 ]; then
                    usermod -aG render "$TARGET_USER" 2>/dev/null && echo -e "${GREEN}[OK] Added '$TARGET_USER' to group 'render'.${RESET}" || true
                elif command -v sudo &>/dev/null; then
                    sudo usermod -aG render "$TARGET_USER" 2>/dev/null && echo -e "${GREEN}[OK] Added '$TARGET_USER' to group 'render'.${RESET}" || true
                fi
                echo -e "${YELLOW}  Note: Log out and back in for 'render' group membership to take effect.${RESET}"
            fi
        fi
    fi
fi

chmod +x "$ROOT_DIR/scripts/"*.sh "$ROOT_DIR/scripts/"*.py "$ROOT_DIR/packaging/linux/"*.sh 2>/dev/null || true

if [ -f "$ROOT_DIR/scripts/check_permissions.py" ]; then
    "$VENV_PY" "$ROOT_DIR/scripts/check_permissions.py" || true
fi

echo -e "\n${GREEN}${BOLD}================================================================================"
echo "                   OpenFriday Installation Completed Successfully!              "
echo "================================================================================${RESET}"
echo -e "You can now start OpenFriday using any of the following methods:"
echo -e "  1. FreeDesktop App Menu: Search for '${BOLD}Friday${RESET}' in your desktop application launcher"
echo -e "  2. Desktop UI (default): ${BOLD}bash scripts/run_linux.sh${RESET}"
echo -e "  3. Bridge Daemon / CLI:  ${BOLD}bash scripts/run_linux.sh --daemon${RESET}  (or --cli / --status)"
echo -e "  4. Permission Doctor:    ${BOLD}python3 scripts/check_permissions.py${RESET}"
echo ""

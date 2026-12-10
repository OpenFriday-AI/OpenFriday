#!/usr/bin/env bash
# ==============================================================================
# OpenFriday v0.2 — Multi-OS Container Install & GUI Verification Runner
# ==============================================================================
# Usage:
#   bash docker/install_matrix/run_matrix.sh linux              # All 4 Linux distros (Xvfb + PNG screenshots)
#   bash docker/install_matrix/run_matrix.sh linux <distro>     # Single Linux distro (debian|ubuntu|fedora|arch)
#   bash docker/install_matrix/run_matrix.sh gui <distro>       # Interactive Linux GUI shared to your host desktop
#   bash docker/install_matrix/run_matrix.sh macos              # Start dockurr/macos (Web GUI: http://localhost:8006)
#   bash docker/install_matrix/run_matrix.sh windows            # Start dockurr/windows (Web GUI: http://localhost:8007)
#   bash docker/install_matrix/run_matrix.sh down               # Stop all matrix containers
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"

BOLD="\033[1m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
RESET="\033[0m"

check_docker() {
    if ! command -v docker &>/dev/null; then
        echo -e "${RED}[ERROR] Docker CLI is not installed.${RESET}"
        exit 1
    fi
    if ! docker info &>/dev/null; then
        echo -e "${RED}[ERROR] Docker daemon is not running or not reachable.${RESET}"
        echo -e "Start it with: ${BOLD}sudo systemctl start docker${RESET}"
        exit 1
    fi
}

check_kvm() {
    if [ ! -e /dev/kvm ]; then
        echo -e "${RED}[ERROR] /dev/kvm not found. KVM hardware virtualization is required for macOS/Windows containers.${RESET}"
        exit 1
    fi
}

usage() {
    cat <<EOF
OpenFriday v0.2 Multi-OS Container Test Matrix

Commands:
  linux [distro]   Run clean-room install + Xvfb GUI screenshot test on all 4 Linux distros
                   (debian, ubuntu, fedora, arch) or a single distro.
  gui <distro>     Run clean-room install & share the live OpenFriday GUI onto your host desktop.
                   <distro> must be one of: debian, ubuntu, fedora, arch.
  macos            Start dockurr/macos KVM container (Web GUI: http://localhost:8006, VNC: 5900).
  windows          Start dockurr/windows KVM container (Web GUI: http://localhost:8007, RDP: 3389).
  down             Stop and remove all matrix containers (keeps persistent VM volumes).

Environment overrides:
  TEST_LLAMA=1         Also test scripts/install_llama_cpp.py inside Linux containers.
  TEST_MODELS=1        Also test scripts/download_models.py inside Linux containers.
  GUI_SOAK_SECONDS=5   Seconds to keep the GUI open during Xvfb smoke verification.
  MACOS_VERSION=14     macOS version for dockurr/macos (13, 14, 15).
  WINDOWS_VERSION=11   Windows version for dockurr/windows (10, 11).
EOF
}

CMD="${1:-help}"
ARG="${2:-}"

case "$CMD" in
    linux)
        check_docker
        mkdir -p "$SCRIPT_DIR/artifacts"
        if [ -n "$ARG" ]; then
            DISTROS=("$ARG")
        else
            DISTROS=(debian ubuntu fedora arch)
        fi

        PASSED=()
        FAILED=()
        for d in "${DISTROS[@]}"; do
            echo -e "\n${CYAN}${BOLD}>>> Testing Linux installer + GUI on: ${d}${RESET}"
            if GUI_MODE=xvfb docker compose -f "$COMPOSE_FILE" --profile "$d" build "$d" \
               && GUI_MODE=xvfb docker compose -f "$COMPOSE_FILE" --profile "$d" run --rm "$d"; then
                PASSED+=("$d")
            else
                FAILED+=("$d")
            fi
        done

        echo -e "\n${BOLD}========================================================================"
        echo " Linux Container Install & GUI Verification Summary"
        echo "========================================================================${RESET}"
        echo -e "  Passed (${#PASSED[@]}): ${GREEN}${PASSED[*]:-none}${RESET}"
        echo -e "  Failed (${#FAILED[@]}): ${RED}${FAILED[*]:-none}${RESET}"
        echo -e "  Screenshots & logs: ${BOLD}${SCRIPT_DIR}/artifacts/<distro>/${RESET}"
        [ "${#FAILED[@]}" -eq 0 ]
        ;;

    gui)
        check_docker
        if [[ ! "$ARG" =~ ^(debian|ubuntu|fedora|arch)$ ]]; then
            echo -e "${RED}[ERROR] Specify one of: debian, ubuntu, fedora, arch${RESET}"
            exit 1
        fi
        mkdir -p "$SCRIPT_DIR/artifacts"

        XHOST_GRANTED=0
        if command -v xhost &>/dev/null && [ -n "${DISPLAY:-}" ]; then
            if xhost +local:docker >/dev/null 2>&1; then
                XHOST_GRANTED=1
            fi
        fi
        cleanup_xhost() {
            if [ "$XHOST_GRANTED" = "1" ]; then
                xhost -local:docker >/dev/null 2>&1 || true
            fi
        }
        trap cleanup_xhost EXIT

        echo -e "${CYAN}${BOLD}>>> Launching interactive OpenFriday GUI inside ${ARG} container (shared to host display)...${RESET}"
        GUI_MODE=host INTERACTIVE_GUI=1 docker compose -f "$COMPOSE_FILE" --profile "$ARG" build "$ARG"
        GUI_MODE=host INTERACTIVE_GUI=1 docker compose -f "$COMPOSE_FILE" --profile "$ARG" run --rm "$ARG"
        ;;

    macos)
        check_docker
        check_kvm
        mkdir -p "$SCRIPT_DIR/volumes/macos"
        echo -e "${CYAN}${BOLD}>>> Starting dockurr/macos container...${RESET}"
        docker compose -f "$COMPOSE_FILE" --profile macos up -d macos
        echo -e "\n${GREEN}[OK] macOS container is starting.${RESET}"
        echo -e "  1. Open the live macOS GUI in your browser: ${BOLD}http://localhost:8006${RESET} (or VNC localhost:5900)"
        echo -e "  2. Once macOS boots, open Terminal and run:"
        echo -e "     ${BOLD}git clone <your-repo-url> ~/OpenFriday && cd ~/OpenFriday && bash scripts/install_macos.sh --skip-models${RESET}"
        echo -e "     (Or copy from the shared folder mounted at /shared inside the container)"
        echo -e "  3. Launch UI: ${BOLD}bash scripts/run_macos.sh${RESET}"
        ;;

    windows)
        check_docker
        check_kvm
        mkdir -p "$SCRIPT_DIR/volumes/windows"
        echo -e "${CYAN}${BOLD}>>> Starting dockurr/windows container...${RESET}"
        docker compose -f "$COMPOSE_FILE" --profile windows up -d windows
        echo -e "\n${GREEN}[OK] Windows container is starting.${RESET}"
        echo -e "  1. Open the live Windows GUI in your browser: ${BOLD}http://localhost:8007${RESET} (or RDP localhost:3389)"
        echo -e "  2. Once Windows boots, open PowerShell and copy the shared repo:"
        echo -e "     ${BOLD}xcopy \\\\host.lan\\Data C:\\OpenFriday /E /I /Y /EXCLUDE:...${RESET} (or copy from ${BOLD}\\\\host.lan\\Data${RESET} in Explorer)"
        echo -e "  3. Run the installer:"
        echo -e "     ${BOLD}powershell -ExecutionPolicy Bypass -File C:\\OpenFriday\\scripts\\install_windows.ps1 -SkipModels${RESET}"
        echo -e "  4. Launch UI: ${BOLD}C:\\OpenFriday\\scripts\\run_windows.bat${RESET}"
        ;;

    down)
        check_docker
        docker compose -f "$COMPOSE_FILE" --profile linux --profile macos --profile windows down
        ;;

    -h|--help|help|*)
        usage
        ;;
esac

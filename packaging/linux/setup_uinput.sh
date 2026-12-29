#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — Linux /dev/uinput Permission Setup Helper
# ==============================================================================
# Installs a scoped systemd-logind `uaccess` udev rule (preferred: no 'input'
# group membership, no logout required) and modules-load.d entry so Wayland
# virtual mouse/keyboard automation works for the active local console user.
#
# Options:
#   --legacy-input-group USER  Opt-in fallback for non-systemd distros without logind/uaccess
#   --uninstall                Remove OpenFriday udev rule and modules-load.d entry
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UDEV_RULE_DST="/etc/udev/rules.d/80-openfriday-uinput.rules"
MODULES_DST="/etc/modules-load.d/openfriday-uinput.conf"

LEGACY_USER=""
UNINSTALL=false

while [ $# -gt 0 ]; do
    case "$1" in
        --legacy-input-group)
            LEGACY_USER="${2:-}"
            shift 2
            ;;
        --uninstall)
            UNINSTALL=true
            shift
            ;;
        -h|--help)
            echo "Usage: sudo bash packaging/linux/setup_uinput.sh [--legacy-input-group USER | --uninstall]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [ "$EUID" -ne 0 ]; then
    REEXEC_ARGS=()
    if [ "$UNINSTALL" = true ]; then
        REEXEC_ARGS+=(--uninstall)
    fi
    if [ -n "$LEGACY_USER" ]; then
        REEXEC_ARGS+=(--legacy-input-group "$LEGACY_USER")
    fi
    if command -v pkexec &>/dev/null; then
        exec pkexec bash "$0" "${REEXEC_ARGS[@]}"
    elif command -v sudo &>/dev/null; then
        exec sudo bash "$0" "${REEXEC_ARGS[@]}"
    else
        echo "[ERROR] Root privileges required (run with sudo or pkexec)." >&2
        exit 1
    fi
fi

if [ "$UNINSTALL" = true ]; then
    rm -f "$UDEV_RULE_DST" "$MODULES_DST"
    if command -v udevadm &>/dev/null; then
        udevadm control --reload-rules 2>/dev/null || true
    fi
    echo "[OK] Removed OpenFriday uinput udev rule and modules-load.d configuration."
    exit 0
fi

mkdir -p /etc/udev/rules.d /etc/modules-load.d

if [ -n "$LEGACY_USER" ]; then
    cat > "$UDEV_RULE_DST" <<'EOF'
# OpenFriday legacy uinput rule (non-systemd fallback).
# Note: 'input' group grants read access to /dev/input/event* devices.
KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", GROUP="input", OPTIONS+="static_node=uinput"
EOF
    if getent group input &>/dev/null; then
        usermod -aG input "$LEGACY_USER"
        echo "[OK] Added '$LEGACY_USER' to 'input' group (legacy fallback; log out and back in)."
    else
        echo "[WARN] Group 'input' not found; skipped usermod." >&2
    fi
else
    if [ -f "$SCRIPT_DIR/80-openfriday-uinput.rules" ]; then
        cp "$SCRIPT_DIR/80-openfriday-uinput.rules" "$UDEV_RULE_DST"
    else
        cat > "$UDEV_RULE_DST" <<'EOF'
KERNEL=="uinput", SUBSYSTEM=="misc", TAG+="uaccess", OPTIONS+="static_node=uinput"
EOF
    fi
fi
chmod 0644 "$UDEV_RULE_DST"
echo "[OK] Installed $UDEV_RULE_DST."

if [ -f "$SCRIPT_DIR/openfriday-uinput.conf" ]; then
    cp "$SCRIPT_DIR/openfriday-uinput.conf" "$MODULES_DST"
else
    printf 'uinput\n' > "$MODULES_DST"
fi
chmod 0644 "$MODULES_DST"
echo "[OK] Installed $MODULES_DST."

if command -v modprobe &>/dev/null; then
    modprobe uinput 2>/dev/null || true
fi

if command -v udevadm &>/dev/null; then
    udevadm control --reload-rules 2>/dev/null || true
    udevadm trigger --subsystem-match=misc --sysname-match=uinput 2>/dev/null || true
    if [ -e /dev/uinput ]; then
        udevadm trigger /dev/uinput 2>/dev/null || true
    fi
fi

echo "[OK] /dev/uinput setup complete."

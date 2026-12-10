#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — macOS Application Runner
# ==============================================================================
# Default mode launches the native desktop UI (Interface/interface.py) with
# macOS Qt window layering hints.
# Pass --daemon, --cli, --status, or --prompt to route to bridge.py.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

# Verify virtual environment
if [ ! -f "$ROOT_DIR/.venv/bin/python3" ]; then
    echo "[ERROR] OpenFriday virtual environment not found (.venv)!"
    echo "Please set up OpenFriday first by running:"
    echo "    bash scripts/install_macos.sh"
    exit 1
fi

VENV_PY="$ROOT_DIR/.venv/bin/python3"

# Inspect mode routing flags
MODE="ui"
FORWARD_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --daemon|--cli)
            MODE="bridge"
            ;;
        --status|--prompt)
            MODE="bridge"
            FORWARD_ARGS+=("$arg")
            ;;
        *)
            FORWARD_ARGS+=("$arg")
            ;;
    esac
done

# Verify model weights presence (skip check for lightweight --status/--help queries)
SKIP_MODEL_CHECK=false
for arg in "${FORWARD_ARGS[@]}"; do
    case "$arg" in
        --status|-h|--help|--version)
            SKIP_MODEL_CHECK=true
            ;;
    esac
done

if [ "$SKIP_MODEL_CHECK" = false ]; then
    MODEL_PATH="$ROOT_DIR/models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf"
    MMPROJ_PATH="$ROOT_DIR/models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
    if [ ! -f "$MODEL_PATH" ] || [ ! -f "$MMPROJ_PATH" ]; then
        echo "[WARNING] Foundation model weights missing in $ROOT_DIR/models/LFM3-Omni-2B-GGUF/."
        echo "Running model downloader..."
        if ! "$VENV_PY" "$ROOT_DIR/scripts/download_models.py"; then
            echo "[ERROR] Model download failed. Cannot proceed without model weights."
            exit 1
        fi
    fi
fi

# Set macOS Qt platform layer rendering hint
export QT_MAC_WANTS_LAYER=1

# Ensure repository root and Interface package are on PYTHONPATH
export PYTHONPATH="$ROOT_DIR:$ROOT_DIR/Interface:${PYTHONPATH:-}"

if [ "$MODE" = "bridge" ]; then
    if [ -f "$ROOT_DIR/bridge.py" ]; then
        exec "$VENV_PY" "$ROOT_DIR/bridge.py" "${FORWARD_ARGS[@]}"
    else
        echo "[ERROR] bridge.py not found in $ROOT_DIR!"
        exit 1
    fi
fi

# Default: launch native desktop UI
if [ -f "$ROOT_DIR/Interface/interface.py" ]; then
    exec "$VENV_PY" "$ROOT_DIR/Interface/interface.py" "${FORWARD_ARGS[@]}"
elif [ -f "$ROOT_DIR/bridge.py" ]; then
    exec "$VENV_PY" "$ROOT_DIR/bridge.py" "${FORWARD_ARGS[@]}"
else
    echo "[ERROR] Neither Interface/interface.py nor bridge.py found in $ROOT_DIR!"
    exit 1
fi

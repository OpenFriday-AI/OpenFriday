#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — macOS Application Runner
# ==============================================================================
# Launches OpenFriday Assistant on macOS with proper Qt window layering.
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

# Verify model weights presence (both backbone GGUF and multimodal projector)
MODEL_PATH="$ROOT_DIR/models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf"
MMPROJ_PATH="$ROOT_DIR/models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
if [ ! -f "$MODEL_PATH" ] || [ ! -f "$MMPROJ_PATH" ]; then
    echo "[WARNING] Foundation model weights missing in $ROOT_DIR/models/LFM3-Omni-2B-GGUF/."
    echo "Running model downloader..."
    if ! "$ROOT_DIR/.venv/bin/python3" "$ROOT_DIR/scripts/download_models.py"; then
        echo "[ERROR] Model download failed. Cannot proceed without model weights."
        exit 1
    fi
fi

# Set macOS Qt platform layer rendering hint
export QT_MAC_WANTS_LAYER=1

# Ensure repository root is on PYTHONPATH
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"

# Launch OpenFriday entrypoint
if [ -f "$ROOT_DIR/bridge.py" ]; then
    exec "$ROOT_DIR/.venv/bin/python3" "$ROOT_DIR/bridge.py" "$@"
elif [ -f "$ROOT_DIR/Interface/interface.py" ]; then
    exec "$ROOT_DIR/.venv/bin/python3" "$ROOT_DIR/Interface/interface.py" "$@"
else
    echo "[ERROR] Neither bridge.py nor Interface/interface.py found in $ROOT_DIR!"
    exit 1
fi

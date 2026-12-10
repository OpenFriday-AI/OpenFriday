#!/usr/bin/env bash
# ==============================================================================
# OpenFriday v0.2 — Clean-Room Linux Container Install & GUI Smoke Verifier
# ==============================================================================
# Modes (via GUI_MODE env):
#   xvfb  (default): Installs OpenFriday, boots Xvfb :99, launches the real
#                    PyQt6 desktop window, verifies stability, and saves a PNG
#                    screenshot to /artifacts/<distro>/openfriday_<distro>.png.
#   host:            Installs OpenFriday and launches the live GUI directly on
#                    your shared host X11/Wayland display so you can interact
#                    with it visually.
# ==============================================================================

set -euo pipefail

DISTRO_NAME="${DISTRO_NAME:-linux}"
GUI_MODE="${GUI_MODE:-xvfb}"
GUI_SOAK_SECONDS="${GUI_SOAK_SECONDS:-5}"
TEST_LLAMA="${TEST_LLAMA:-0}"
TEST_MODELS="${TEST_MODELS:-0}"
INTERACTIVE_GUI="${INTERACTIVE_GUI:-0}"

SRC_DIR="/src"
WORK_DIR="/home/tester/openfriday"
OUT_DIR="/artifacts/${DISTRO_NAME}"
if ! mkdir -p "$OUT_DIR" 2>/dev/null || [ ! -w "$OUT_DIR" ]; then
    sudo mkdir -p "$OUT_DIR"
    sudo chmod 777 "$OUT_DIR"
fi

LOG_FILE="$OUT_DIR/install_verify.log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "========================================================================"
echo " OpenFriday v0.2 Container Verification — ${DISTRO_NAME} (GUI_MODE=${GUI_MODE})"
echo "========================================================================"

if [ ! -d "$SRC_DIR" ]; then
    echo "[ERROR] /src repository mount not found."
    exit 1
fi

# 1. Copy repo into clean writable workspace (exclude host venvs, models, volumes)
echo "[1/5] Staging clean workspace at ${WORK_DIR}..."
mkdir -p "$WORK_DIR"
rsync -a --delete \
    --exclude '.git' \
    --exclude '.venv' \
    --exclude 'test_venv' \
    --exclude 'models' \
    --exclude 'logs' \
    --exclude '__pycache__' \
    --exclude '.pytest_cache' \
    --exclude 'docker/install_matrix/volumes' \
    --exclude 'docker/install_matrix/artifacts' \
    "$SRC_DIR/" "$WORK_DIR/"

cd "$WORK_DIR"

# 2. Run the real Linux installer non-interactively
echo "[2/5] Running scripts/install_linux.sh..."
INSTALL_ARGS=("-y")
if [ "$TEST_MODELS" != "1" ]; then
    INSTALL_ARGS+=("--skip-models")
fi
if [ "$TEST_LLAMA" != "1" ]; then
    INSTALL_ARGS+=("--skip-llama")
fi

bash scripts/install_linux.sh "${INSTALL_ARGS[@]}"

# 3. Verify venv, core imports, and FreeDesktop registration
echo "[3/5] Verifying Python environment, imports, and FreeDesktop assets..."
VENV_PY="$WORK_DIR/.venv/bin/python3"
if [ ! -x "$VENV_PY" ]; then
    echo "[ERROR] Virtual environment Python not found at $VENV_PY"
    exit 1
fi

PYTHONPATH="$WORK_DIR:$WORK_DIR/Interface" "$VENV_PY" -c "
import PyQt6
import friday_ui
import friday_harness
import friday_bridge
import lfm3_inference_engines
print('[OK] Imports succeeded. friday_ui version:', friday_ui.__version__)
"

for asset in \
    "$HOME/.local/share/applications/io.friday.assistant.desktop" \
    "$HOME/.local/share/icons/hicolor/scalable/apps/io.friday.assistant.svg" \
    "$HOME/.local/share/dbus-1/services/org.friday.Assistant.service"; do
    if [ ! -s "$asset" ]; then
        echo "[ERROR] Expected installed desktop asset missing or empty: $asset"
        exit 1
    fi
done
echo "[OK] FreeDesktop launcher, SVG icon, and D-Bus service verified."

# 4. Prepare Display (Xvfb or Shared Host X11/Wayland)
XVFB_PID=""
cleanup() {
    if [ -n "$XVFB_PID" ] && kill -0 "$XVFB_PID" 2>/dev/null; then
        kill "$XVFB_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if [ "$GUI_MODE" = "xvfb" ]; then
    XVFB_NUM=99
    while [ -e "/tmp/.X11-unix/X${XVFB_NUM}" ] || [ -e "/tmp/.X${XVFB_NUM}-lock" ]; do
        XVFB_NUM=$((XVFB_NUM + 1))
    done
    echo "[4/5] Starting Xvfb :${XVFB_NUM} (1280x800x24) for GUI render & crash check..."
    export DISPLAY=":${XVFB_NUM}"
    export QT_QPA_PLATFORM=xcb
    export LIBGL_ALWAYS_SOFTWARE=1
    Xvfb ":${XVFB_NUM}" -screen 0 1280x800x24 -ac +extension GLX +render -noreset >/tmp/xvfb.log 2>&1 &
    XVFB_PID=$!
    sleep 1
    if ! kill -0 "$XVFB_PID" 2>/dev/null; then
        echo "[ERROR] Xvfb failed to start:"
        cat /tmp/xvfb.log || true
        exit 1
    fi
else
    echo "[4/5] Using shared host display (DISPLAY=${DISPLAY:-unset}, WAYLAND_DISPLAY=${WAYLAND_DISPLAY:-unset})..."
    if [ -n "${WAYLAND_DISPLAY:-}" ] && [ -S "${XDG_RUNTIME_DIR:-/tmp}/${WAYLAND_DISPLAY}" ]; then
        export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-wayland;xcb}"
    else
        export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
    fi
fi

# 5. Launch the real OpenFriday UI, verify it stays alive, and capture a screenshot
SCREENSHOT_PATH="$OUT_DIR/openfriday_${DISTRO_NAME}.png"

if [ "$GUI_MODE" = "host" ] && [ "$INTERACTIVE_GUI" = "1" ]; then
    echo "[5/5] Launching interactive OpenFriday UI on host display (close window to finish)..."
    exec env PYTHONPATH="$WORK_DIR:$WORK_DIR/Interface" "$VENV_PY" "$WORK_DIR/Interface/interface.py"
fi

echo "[5/5] Launching OpenFriday UI for ${GUI_SOAK_SECONDS}s soak test & screenshot capture..."
PYTHONPATH="$WORK_DIR:$WORK_DIR/Interface" "$VENV_PY" - "$SCREENSHOT_PATH" "$GUI_SOAK_SECONDS" <<'PYEOF'
import os
import sys
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication

screenshot_path = sys.argv[1]
soak_seconds = max(2, int(float(sys.argv[2])))

os.environ.setdefault("FRIDAY_HEADLESS", "0")

from friday_ui.ui.desktop_window import DesktopAssistantWindow

app = QApplication(["OpenFriday-Container-Check"])
window = DesktopAssistantWindow()
window.show()
window.raise_()

captured = {"ok": False}

def take_screenshot():
    pixmap = window.grab()
    if pixmap.isNull() or pixmap.width() < 100 or pixmap.height() < 100:
        print(f"[ERROR] Grabbed pixmap invalid: {pixmap.width()}x{pixmap.height()}", file=sys.stderr)
        app.exit(2)
        return
    saved = pixmap.save(screenshot_path, "PNG")
    if not saved:
        print(f"[ERROR] Failed to save screenshot to {screenshot_path}", file=sys.stderr)
        app.exit(3)
        return
    captured["ok"] = True
    print(f"[OK] Saved GUI screenshot ({pixmap.width()}x{pixmap.height()}): {screenshot_path}")

def finish():
    try:
        window.shutdown_workers()
    except Exception:
        pass
    window.close()
    app.quit()

QTimer.singleShot(1500, take_screenshot)
QTimer.singleShot(soak_seconds * 1000, finish)

rc = app.exec()
if rc != 0 or not captured["ok"]:
    sys.exit(rc or 4)
print("[OK] OpenFriday GUI rendered cleanly and exited without crash.")
PYEOF

echo "========================================================================"
echo " [PASS] ${DISTRO_NAME} clean-room install + GUI verification succeeded!"
echo " Screenshot: ${SCREENSHOT_PATH}"
echo "========================================================================"

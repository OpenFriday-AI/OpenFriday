#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

echo "=============================================="
echo "    Friday AI Assistant Desktop Interface     "
echo "=============================================="

has_qt_binding() {
    "$1" -c "import PyQt6" &>/dev/null || "$1" -c "import PySide6" &>/dev/null
}

resolve_python_qt() {
    local candidates=()
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python3" ]; then
        candidates+=("${VIRTUAL_ENV}/bin/python3")
    fi
    if [ -x "$PROJECT_ROOT/.venv/bin/python3" ]; then
        candidates+=("$PROJECT_ROOT/.venv/bin/python3")
    fi
    if [ -x "$SCRIPT_DIR/.venv/bin/python3" ]; then
        candidates+=("$SCRIPT_DIR/.venv/bin/python3")
    fi
    if command -v python3 &>/dev/null; then
        candidates+=("$(command -v python3)")
    fi

    for py in "${candidates[@]}"; do
        if has_qt_binding "$py"; then
            echo "$py"
            return 0
        fi
    done
    return 1
}

resolve_python_fallback() {
    if [ -n "$PYTHON_QT" ]; then
        echo "$PYTHON_QT"
    elif [ -x "$PROJECT_ROOT/.venv/bin/python3" ]; then
        echo "$PROJECT_ROOT/.venv/bin/python3"
    else
        echo "python3"
    fi
}

PYTHON_QT="$(resolve_python_qt || true)"

if [ "${1:-}" == "--build-dist" ]; then
    shift
    PY_BIN="$(resolve_python_fallback)"
    echo "* Invoking cross-platform packager ($PY_BIN)..."
    exec "$PY_BIN" build_dist.py "$@"
fi

if [ "${1:-}" == "--python" ]; then
    shift
    PY_BIN="$(resolve_python_fallback)"
    echo "* Launching Python (PyQt6 / PySide6) assistant interface ($PY_BIN)..."
    exec "$PY_BIN" interface.py "$@"
fi

if [ -n "$PYTHON_QT" ]; then
    echo "* Launching Python Qt assistant interface ($PYTHON_QT)..."
    exec "$PYTHON_QT" interface.py "$@"
fi

echo "[ERROR] No Python environment with PyQt6 or PySide6 was found."
echo "Run 'bash scripts/install_linux.sh' (or install from requirements.txt) first."
exit 1

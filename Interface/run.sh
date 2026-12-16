#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

if [ "${1:-}" == "--install-launcher" ]; then
    exec python3 - "$SCRIPT_DIR" <<'PY'
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

interface = Path(sys.argv[1])
template = interface / "data" / "io.friday.assistant.desktop"
data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
destination = data_home / "applications" / template.name
executable = str(interface / "run.sh").replace("%", "%%")
executable = re.sub(r'[\\"`$]', lambda match: "\\" + match[0], executable).replace("\\", "\\\\")
entry = template.read_text(encoding="utf-8").replace("Exec=friday-ui", f'Exec="{executable}"')

temporary = None
try:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(entry)
    temporary.chmod(0o644)
    temporary.replace(destination)
    legacy_desktop = data_home / "applications" / "io.jarvis.assistant.desktop"
    legacy_desktop.unlink(missing_ok=True)
except OSError as error:
    raise SystemExit(f"Could not update the Friday application menu entry: {error}") from None
finally:
    if temporary is not None:
        temporary.unlink(missing_ok=True)
print(f"Installed Friday application menu entry at {destination}")
PY
fi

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

#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — Fedora / RHEL (.rpm) Package Builder
# ==============================================================================
# Usage:
#   bash packaging/rpm/build_rpm.sh [--version 0.4.2] [--binary Interface/dist/Friday]
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

VERSION="${OPENFRIDAY_VERSION:-0.4.2}"
BINARY_PATH="$ROOT_DIR/Interface/dist/Friday"
OUT_DIR="$ROOT_DIR/dist/packages"

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            VERSION="${2#v}"
            shift 2
            ;;
        --binary)
            BINARY_PATH="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: bash packaging/rpm/build_rpm.sh [--version VER] [--binary PATH] [--out-dir DIR]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if ! command -v rpmbuild &>/dev/null; then
    echo "[ERROR] rpmbuild is required to build .rpm packages (install rpm-build / rpm)." >&2
    exit 1
fi

if [ ! -f "$BINARY_PATH" ]; then
    echo "[ERROR] Standalone binary not found at: $BINARY_PATH" >&2
    echo "Build it first with: python3 Interface/build_dist.py" >&2
    exit 1
fi

TOPDIR="$(mktemp -d -t openfriday-rpm-XXXXXX)"
mkdir -p "$TOPDIR"/{BUILD,RPMS,SOURCES,SPECS,SRPMS} "$OUT_DIR"

cp "$BINARY_PATH" "$TOPDIR/SOURCES/Friday"
cp "$ROOT_DIR/scripts/download_models.py" "$TOPDIR/SOURCES/download_models.py"
cp "$ROOT_DIR/scripts/install_llama_cpp.py" "$TOPDIR/SOURCES/install_llama_cpp.py"
cp "$ROOT_DIR/scripts/check_permissions.py" "$TOPDIR/SOURCES/check_permissions.py"
cp "$ROOT_DIR/friday_harness/os_permissions.py" "$TOPDIR/SOURCES/os_permissions.py"
cp "$ROOT_DIR/packaging/linux/setup_uinput.sh" "$TOPDIR/SOURCES/setup_uinput.sh"
cp "$ROOT_DIR/packaging/linux/80-openfriday-uinput.rules" "$TOPDIR/SOURCES/80-openfriday-uinput.rules"
cp "$ROOT_DIR/packaging/linux/openfriday-uinput.conf" "$TOPDIR/SOURCES/openfriday-uinput.conf"
cp "$ROOT_DIR/Interface/data/io.friday.assistant.desktop" "$TOPDIR/SOURCES/io.friday.assistant.desktop"
cp "$ROOT_DIR/Interface/data/icons/io.friday.assistant.svg" "$TOPDIR/SOURCES/io.friday.assistant.svg"
cp "$ROOT_DIR/Interface/data/org.friday.Assistant.service" "$TOPDIR/SOURCES/org.friday.Assistant.service"
if [ -f "$ROOT_DIR/Interface/data/io.friday.assistant.metainfo.xml" ]; then
    cp "$ROOT_DIR/Interface/data/io.friday.assistant.metainfo.xml" "$TOPDIR/SOURCES/io.friday.assistant.metainfo.xml"
fi
cp "$SCRIPT_DIR/openfriday.spec" "$TOPDIR/SPECS/openfriday.spec"

rpmbuild -bb \
    --define "_topdir $TOPDIR" \
    --define "_version $VERSION" \
    "$TOPDIR/SPECS/openfriday.spec"

find "$TOPDIR/RPMS" -name '*.rpm' -exec cp {} "$OUT_DIR/" \;
echo "[OK] Built RPM package(s) in: $OUT_DIR"

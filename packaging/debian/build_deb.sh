#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — Debian / Ubuntu (.deb) Package Builder
# ==============================================================================
# Usage:
#   bash packaging/debian/build_deb.sh [--version 0.4.5] [--arch amd64] [--binary Interface/dist/Friday]
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

VERSION="${OPENFRIDAY_VERSION:-0.4.5}"
ARCH="$(dpkg --print-architecture 2>/dev/null || echo amd64)"
BINARY_PATH="$ROOT_DIR/Interface/dist/Friday"
OUT_DIR="$ROOT_DIR/dist/packages"

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            VERSION="${2#v}"
            shift 2
            ;;
        --arch)
            ARCH="$2"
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
            echo "Usage: bash packaging/debian/build_deb.sh [--version VER] [--arch ARCH] [--binary PATH] [--out-dir DIR]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if ! command -v dpkg-deb &>/dev/null; then
    echo "[ERROR] dpkg-deb is required to build .deb packages." >&2
    exit 1
fi

if [ ! -f "$BINARY_PATH" ]; then
    echo "[ERROR] Standalone binary not found at: $BINARY_PATH" >&2
    echo "Build it first with: python3 Interface/build_dist.py" >&2
    exit 1
fi

STAGE_DIR="$(mktemp -d -t openfriday-deb-XXXXXX)"
mkdir -p \
    "$STAGE_DIR/DEBIAN" \
    "$STAGE_DIR/opt/openfriday" \
    "$STAGE_DIR/usr/bin" \
    "$STAGE_DIR/usr/lib/udev/rules.d" \
    "$STAGE_DIR/usr/lib/modules-load.d" \
    "$STAGE_DIR/usr/share/applications" \
    "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps" \
    "$STAGE_DIR/usr/share/dbus-1/services" \
    "$STAGE_DIR/usr/share/metainfo" \
    "$OUT_DIR"

# Install binary & helper scripts
install -m 0755 "$BINARY_PATH" "$STAGE_DIR/opt/openfriday/Friday"
install -m 0755 "$ROOT_DIR/scripts/download_models.py" "$STAGE_DIR/opt/openfriday/download_models.py"
install -m 0755 "$ROOT_DIR/scripts/install_llama_cpp.py" "$STAGE_DIR/opt/openfriday/install_llama_cpp.py"
install -m 0755 "$ROOT_DIR/scripts/check_permissions.py" "$STAGE_DIR/opt/openfriday/check_permissions.py"
install -m 0644 "$ROOT_DIR/friday_harness/os_permissions.py" "$STAGE_DIR/opt/openfriday/os_permissions.py"
install -m 0755 "$ROOT_DIR/packaging/linux/setup_uinput.sh" "$STAGE_DIR/opt/openfriday/setup_uinput.sh"
install -m 0644 "$ROOT_DIR/packaging/linux/80-openfriday-uinput.rules" \
    "$STAGE_DIR/usr/lib/udev/rules.d/80-openfriday-uinput.rules"
install -m 0644 "$ROOT_DIR/packaging/linux/openfriday-uinput.conf" \
    "$STAGE_DIR/usr/lib/modules-load.d/openfriday-uinput.conf"

# Wrapper executables in /usr/bin
cat > "$STAGE_DIR/usr/bin/openfriday" <<'EOF'
#!/usr/bin/env bash
exec /opt/openfriday/Friday "$@"
EOF
chmod 0755 "$STAGE_DIR/usr/bin/openfriday"
ln -sf /usr/bin/openfriday "$STAGE_DIR/usr/bin/friday-ui"

# Desktop integration files
install -m 0644 "$ROOT_DIR/Interface/data/io.friday.assistant.desktop" \
    "$STAGE_DIR/usr/share/applications/io.friday.assistant.desktop"
install -m 0644 "$ROOT_DIR/Interface/data/icons/io.friday.assistant.svg" \
    "$STAGE_DIR/usr/share/icons/hicolor/scalable/apps/io.friday.assistant.svg"
install -m 0644 "$ROOT_DIR/Interface/data/org.friday.Assistant.service" \
    "$STAGE_DIR/usr/share/dbus-1/services/org.friday.Assistant.service"
if [ -f "$ROOT_DIR/Interface/data/io.friday.assistant.metainfo.xml" ]; then
    install -m 0644 "$ROOT_DIR/Interface/data/io.friday.assistant.metainfo.xml" \
        "$STAGE_DIR/usr/share/metainfo/io.friday.assistant.metainfo.xml"
fi

# Control metadata
sed \
    -e "s|^Version:.*|Version: ${VERSION}|" \
    -e "s|^Architecture:.*|Architecture: ${ARCH}|" \
    "$SCRIPT_DIR/control" > "$STAGE_DIR/DEBIAN/control"
install -m 0755 "$SCRIPT_DIR/postinst" "$STAGE_DIR/DEBIAN/postinst"

DEB_OUT="$OUT_DIR/openfriday_${VERSION}_${ARCH}.deb"
dpkg-deb --build --root-owner-group "$STAGE_DIR" "$DEB_OUT"
echo "[OK] Built Debian package: $DEB_OUT"

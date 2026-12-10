#!/usr/bin/env bash
# ==============================================================================
# OpenFriday — macOS .app & .dmg Packager
# ==============================================================================
# Usage:
#   bash packaging/macos/build_dmg.sh [--version 0.2.0] [--arch arm64|x86_64] [--app Interface/dist/Friday.app]
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"

VERSION="${OPENFRIDAY_VERSION:-0.2.0}"
ARCH="$(uname -m)"
APP_SRC="$ROOT_DIR/Interface/dist/Friday.app"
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
        --app)
            APP_SRC="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: bash packaging/macos/build_dmg.sh [--version VER] [--arch arm64|x86_64] [--app PATH] [--out-dir DIR]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [ "$(uname -s)" != "Darwin" ]; then
    echo "[ERROR] build_dmg.sh must be executed on macOS (requires hdiutil)." >&2
    exit 1
fi

if ! command -v hdiutil &>/dev/null; then
    echo "[ERROR] hdiutil not found." >&2
    exit 1
fi

if [ ! -d "$APP_SRC" ]; then
    echo "[ERROR] macOS .app bundle not found at: $APP_SRC" >&2
    echo "Build it first with: python3 Interface/build_dist.py" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
STAGE_DIR="$(mktemp -d -t openfriday-dmg-XXXXXX)"
APP_DEST="$STAGE_DIR/OpenFriday.app"

cp -R "$APP_SRC" "$APP_DEST"

# Stamp canonical Info.plist with version
if [ -f "$SCRIPT_DIR/Info.plist" ]; then
    sed -E "s|<string>[0-9]+\.[0-9]+\.[0-9]+</string>|<string>${VERSION}</string>|g" \
        "$SCRIPT_DIR/Info.plist" > "$APP_DEST/Contents/Info.plist"
fi

# Include helper scripts inside Resources for post-install model/llama provisioning
mkdir -p "$APP_DEST/Contents/Resources/scripts"
cp "$ROOT_DIR/scripts/download_models.py" "$APP_DEST/Contents/Resources/scripts/"
cp "$ROOT_DIR/scripts/install_llama_cpp.py" "$APP_DEST/Contents/Resources/scripts/"

# Ad-hoc sign bundle if codesign is available (improves Gatekeeper UX locally)
if command -v codesign &>/dev/null; then
    codesign --force --deep --sign - "$APP_DEST" 2>/dev/null || true
fi

# Add Applications drag-and-drop symlink
ln -s /Applications "$STAGE_DIR/Applications"

DMG_OUT="$OUT_DIR/OpenFriday-${VERSION}-macos-${ARCH}.dmg"
if [ -f "$DMG_OUT" ]; then
    unlink "$DMG_OUT"
fi

hdiutil create \
    -volname "OpenFriday ${VERSION}" \
    -srcfolder "$STAGE_DIR" \
    -ov \
    -format UDZO \
    "$DMG_OUT"

echo "[OK] Built macOS disk image: $DMG_OUT"

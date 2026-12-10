"""
Headless PyQt6 test suite for the OpenFriday application icon (`io.friday.assistant.svg`)
and `FridayTrayIcon` high-DPI icon loading.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERFACE_DIR = PROJECT_ROOT / "Interface"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(INTERFACE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERFACE_DIR))

try:
    from PyQt6.QtCore import QSize
    from PyQt6.QtGui import QIcon, QImage, QPixmap
    from PyQt6.QtWidgets import QApplication, QWidget
except ImportError:
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QIcon, QImage, QPixmap
    from PySide6.QtWidgets import QApplication, QWidget

from friday_ui.ui.tray import FridayTrayIcon, load_app_icon, resolve_app_icon_path

ICON_PATH = INTERFACE_DIR / "data" / "icons" / "io.friday.assistant.svg"
TARGET_SIZES = (16, 24, 32, 48, 128)


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _count_pixel_classes(image: QImage) -> tuple[int, int, int]:
    """Return (opaque_count, dark_surface_count, bright_emblem_count)."""
    img = image.convertToFormat(QImage.Format.Format_ARGB32)
    opaque = 0
    dark = 0
    bright = 0
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if c.alpha() >= 180:
                opaque += 1
                lum = 0.2126 * c.red() + 0.7152 * c.green() + 0.0722 * c.blue()
                if lum < 48:
                    dark += 1
                elif lum > 160:
                    bright += 1
    return opaque, dark, bright


def test_svg_is_valid_xml_and_oled_monochrome() -> None:
    assert ICON_PATH.is_file(), f"Missing icon asset: {ICON_PATH}"
    raw = ICON_PATH.read_text(encoding="utf-8")

    # Valid XML with <svg> root and square viewBox
    root = ET.fromstring(raw)
    assert root.tag.endswith("svg")
    assert root.attrib.get("viewBox") == "0 0 128 128"

    # Legacy pink/cyan waveform colors must be gone
    lower = raw.lower()
    for legacy_hex in ("#ff1a75", "#ff2d75", "#00e5ff", "#ff4081"):
        assert legacy_hex not in lower


@pytest.mark.parametrize("size", TARGET_SIZES)
def test_svg_renders_crisp_non_empty_pixels_at_standard_sizes(qapp: QApplication, size: int) -> None:
    icon = QIcon(str(ICON_PATH))
    assert not icon.isNull()

    pixmap = icon.pixmap(QSize(size, size))
    assert not pixmap.isNull()
    assert pixmap.width() >= size
    assert pixmap.height() >= size

    image = pixmap.toImage()
    opaque, dark, bright = _count_pixel_classes(image)
    total = image.width() * image.height()

    # Must render a substantial dark OLED squircle AND visible bright monochrome bars
    assert opaque > total * 0.45, f"Icon at {size}px has too few opaque pixels ({opaque}/{total})"
    assert dark > total * 0.25, f"Icon at {size}px missing dark OLED surface ({dark}/{total})"
    assert bright >= max(3, int(total * 0.03)), f"Icon at {size}px missing crisp emblem ({bright}/{total})"

    # Top-left corner pixel (0, 0) should remain transparent (rounded squircle)
    assert image.pixelColor(0, 0).alpha() < 20


def test_qpixmap_direct_load_and_tray_icon_loader(qapp: QApplication) -> None:
    assert resolve_app_icon_path() == ICON_PATH

    direct_pm = QPixmap(str(ICON_PATH))
    assert not direct_pm.isNull()
    assert direct_pm.width() == 128
    assert direct_pm.height() == 128

    multi_icon = load_app_icon(ICON_PATH)
    assert not multi_icon.isNull()
    for sz in TARGET_SIZES:
        pm = multi_icon.pixmap(QSize(sz, sz))
        assert not pm.isNull()
        assert pm.width() >= sz
        assert pm.height() >= sz

    # Fallback procedural icon when given a non-existent path must still render cleanly
    fallback_icon = load_app_icon(ICON_PATH.parent / "does_not_exist.svg")
    assert not fallback_icon.isNull()
    fb_pm = fallback_icon.pixmap(QSize(32, 32))
    assert not fb_pm.isNull()
    opaque, dark, bright = _count_pixel_classes(fb_pm.toImage())
    assert opaque > 0 and dark > 0 and bright > 0


def test_friday_tray_icon_initializes_with_crisp_icon(qapp: QApplication) -> None:
    dummy_window = QWidget()
    try:
        # Passing an empty QIcon should auto-heal via load_app_icon()
        tray = FridayTrayIcon(dummy_window, QIcon())
        assert not tray.icon().isNull()
        assert not tray.icon().pixmap(QSize(24, 24)).isNull()
        assert tray.toolTip() == "OpenFriday AI Assistant"

        # Passing an SVG-backed QIcon also yields crisp multi-size pixmaps
        tray_svg = FridayTrayIcon(dummy_window, QIcon(str(ICON_PATH)))
        assert not tray_svg.icon().isNull()
        assert not tray_svg.icon().pixmap(QSize(32, 32)).isNull()
    finally:
        dummy_window.deleteLater()
        qapp.processEvents()

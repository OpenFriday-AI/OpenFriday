"""
System Tray & StatusNotifierItem for Friday AI Assistant.
Maintains background persistence, crisp high-DPI icon rendering, and fast
access from the desktop panel/dock.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Union

try:
    from PyQt6.QtCore import QRectF, QSize, Qt
    from PyQt6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
    from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon
except ImportError:
    from PySide6.QtCore import QRectF, QSize, Qt
    from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPen, QPixmap
    from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

try:
    from PyQt6.QtSvg import QSvgRenderer
except ImportError:
    try:
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:
        QSvgRenderer = None  # type: ignore[assignment,misc]

from ..core.state import AssistantState

DEFAULT_ICON_SIZES: tuple[int, ...] = (16, 22, 24, 32, 48, 64, 128)


def resolve_app_icon_path() -> Optional[Path]:
    """Locate the bundled OpenFriday SVG icon (`io.friday.assistant.svg`)."""
    candidates = [
        Path(__file__).resolve().parents[2] / "data" / "icons" / "io.friday.assistant.svg",
        Path(__file__).resolve().parents[3] / "Interface" / "data" / "icons" / "io.friday.assistant.svg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _render_svg_pixmap(renderer: "QSvgRenderer", logical_size: int, dpr: float = 1.0) -> QPixmap:
    """Render an SVG into a crisp, transparent high-DPI QPixmap."""
    scale = max(1.0, float(dpr))
    pixel_size = max(1, int(round(logical_size * scale)))
    pixmap = QPixmap(pixel_size, pixel_size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    renderer.render(painter, QRectF(0.0, 0.0, float(pixel_size), float(pixel_size)))
    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def _render_fallback_pixmap(logical_size: int, dpr: float = 1.0) -> QPixmap:
    """Render a procedural OLED-monochrome synth-wave icon if SVG loading fails."""
    scale = max(1.0, float(dpr))
    pixel_size = max(1, int(round(logical_size * scale)))
    pixmap = QPixmap(pixel_size, pixel_size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    s = float(pixel_size)
    pad = s * 0.05
    rect = QRectF(pad, pad, s - 2.0 * pad, s - 2.0 * pad)
    radius = s * 0.22

    painter.setBrush(QColor("#0B0B0D"))
    painter.setPen(QPen(QColor(255, 255, 255, 58), max(1.0, s * 0.02)))
    painter.drawRoundedRect(rect, radius, radius)

    # 5 symmetric monochrome synth-wave bars
    bar_heights = (0.18, 0.36, 0.54, 0.36, 0.18)
    bar_w = max(1.2, s * 0.065)
    gap = s * 0.055
    total_w = len(bar_heights) * bar_w + (len(bar_heights) - 1) * gap
    start_x = (s - total_w) * 0.5
    center_y = s * 0.5

    painter.setPen(Qt.PenStyle.NoPen)
    for idx, frac in enumerate(bar_heights):
        bh = max(2.0, s * frac)
        bx = start_x + idx * (bar_w + gap)
        by = center_y - bh * 0.5
        if idx == 2:
            painter.setBrush(QColor("#FFFFFF"))
        elif idx in (1, 3):
            painter.setBrush(QColor("#D4D8E0"))
        else:
            painter.setBrush(QColor("#9CA3AF"))
        painter.drawRoundedRect(QRectF(bx, by, bar_w, bh), bar_w * 0.5, bar_w * 0.5)

    painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


def load_app_icon(
    icon_path: Optional[Union[str, Path]] = None,
    sizes: Sequence[int] = DEFAULT_ICON_SIZES,
    dpr: Optional[float] = None,
) -> QIcon:
    """
    Build a high-DPI multi-size QIcon from `io.friday.assistant.svg`.

    Pre-renders explicit logical and HiDPI pixmaps via QSvgRenderer so system
    trays (StatusNotifierItem, X11, Wayland, macOS/Windows) display sharp edges
    at 16px, 24px, 32px, 48px, and 128px+. Falls back cleanly to a procedural
    OLED-monochrome icon if the SVG is unavailable.
    """
    resolved = Path(icon_path) if icon_path is not None else resolve_app_icon_path()
    device_ratio = dpr
    if device_ratio is None:
        app = QApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        device_ratio = float(screen.devicePixelRatio()) if screen is not None else 1.0
    device_ratio = max(1.0, float(device_ratio))

    icon = QIcon()
    if resolved is not None and resolved.is_file():
        if QSvgRenderer is not None:
            renderer = QSvgRenderer(str(resolved))
            if renderer.isValid():
                for sz in sizes:
                    icon.addPixmap(_render_svg_pixmap(renderer, sz, 1.0))
                    if device_ratio > 1.0:
                        icon.addPixmap(_render_svg_pixmap(renderer, sz, device_ratio))
                    elif sz <= 64:
                        # Also seed 2x HiDPI pixmaps for crisp tray scaling
                        icon.addPixmap(_render_svg_pixmap(renderer, sz, 2.0))
                if not icon.isNull():
                    return icon

        # Fallback to Qt's built-in icon loader
        direct = QIcon(str(resolved))
        if not direct.isNull():
            return direct

    # Procedural OLED monochrome fallback so tray icon is never blank
    for sz in sizes:
        icon.addPixmap(_render_fallback_pixmap(sz, device_ratio))
    return icon


class FridayTrayIcon(QSystemTrayIcon):
    def __init__(self, assistant_window, icon: Optional[QIcon] = None, parent=None):
        resolved_icon = self._ensure_crisp_icon(icon)
        super().__init__(resolved_icon, parent)
        self.window = assistant_window
        self.setToolTip("OpenFriday AI Assistant")

        # Prevent process exit when floating card is hidden
        QApplication.setQuitOnLastWindowClosed(False)

        # Context Menu
        self.menu = QMenu()
        self.toggle_action = QAction("Mostrar Friday (Meta+Espacio)", self)
        self.toggle_action.triggered.connect(self.toggle_window)

        self.mic_action = QAction("Escuchar ahora", self)
        self.mic_action.triggered.connect(self.trigger_listening)

        self.quit_action = QAction("Salir de Friday", self)
        self.quit_action.triggered.connect(QApplication.quit)

        self.menu.addAction(self.toggle_action)
        self.menu.addAction(self.mic_action)
        self.menu.addSeparator()
        self.menu.addAction(self.quit_action)
        self.setContextMenu(self.menu)

        # Left-click single tap toggles card
        self.activated.connect(self.on_tray_activated)

    @staticmethod
    def _ensure_crisp_icon(icon: Optional[QIcon]) -> QIcon:
        """Guarantee a non-null, pre-rasterized HiDPI icon for the system tray."""
        if icon is None or icon.isNull():
            return load_app_icon()
        # SVG-backed QIcons often report empty availableSizes(); prefer multi-size
        # rasterized pixmaps from io.friday.assistant.svg when available.
        if not icon.availableSizes():
            crisp = load_app_icon()
            if not crisp.isNull():
                return crisp
        probe = icon.pixmap(QSize(24, 24))
        if probe.isNull():
            return load_app_icon()
        return icon

    def on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.toggle_window()

    def trigger_listening(self):
        self.window.present()
        self.window.set_state(AssistantState.LISTENING)
        self.toggle_action.setText("Ocultar Friday")

    def toggle_window(self):
        if self.window.isVisible() and not self.window.isMinimized():
            self.window.hide()
            self.toggle_action.setText("Mostrar Friday (Meta+Espacio)")
        else:
            self.window.present()
            self.toggle_action.setText("Ocultar Friday")

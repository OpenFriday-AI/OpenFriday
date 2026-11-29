"""
Theme Bridge for OpenFriday Assistant
Synchronizes with desktop appearance portals (GNOME / KDE / Freedesktop).
"""

try:
    from PyQt6.QtCore import QObject, Qt, pyqtSignal
    from PyQt6.QtGui import QColor, QGuiApplication
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtCore import QObject, Qt, Signal as pyqtSignal
    from PySide6.QtGui import QColor, QGuiApplication
    from PySide6.QtWidgets import QApplication


class ThemeBridge(QObject):
    """
    Listens to QStyleHints.colorSchemeChanged and desktop portals
    to adjust contrast and accent tints dynamically.
    """
    theme_changed = pyqtSignal(bool, QColor)  # is_dark, accent_color

    def __init__(self, parent=None):
        super().__init__(parent)
        self.app = QApplication.instance()
        self.hints = self.app.styleHints() if self.app else None

        self.current_accent = QColor(0, 195, 255)
        self.is_dark = True

        if self.hints:
            self.hints.colorSchemeChanged.connect(self._on_color_scheme_changed)
            self._evaluate_current_theme()

    def _evaluate_current_theme(self):
        if self.hints:
            scheme = self.hints.colorScheme()
            if scheme == Qt.ColorScheme.Light:
                self.is_dark = False
            else:
                self.is_dark = True
        self.theme_changed.emit(self.is_dark, self.current_accent)

    def _on_color_scheme_changed(self, scheme):
        self.is_dark = (scheme != Qt.ColorScheme.Light)
        self.theme_changed.emit(self.is_dark, self.current_accent)

    def get_card_palette(self):
        """
        Returns contrast-tuned palette for dark/light modes.
        """
        if self.is_dark:
            return {
                "top": QColor(36, 33, 36, 245),
                "bottom": QColor(26, 24, 26, 248),
                "border": QColor(255, 255, 255, 28),
                "text": QColor(245, 245, 247),
                "subtext": QColor(160, 155, 160)
            }
        else:
            return {
                "top": QColor(245, 245, 248, 245),
                "bottom": QColor(230, 230, 235, 248),
                "border": QColor(0, 0, 0, 30),
                "text": QColor(25, 25, 28),
                "subtext": QColor(100, 100, 105)
            }

    def get_sidebar_tokens(self, opacity: float = 0.88) -> dict:
        """
        Return OLED-first high-contrast neutral monochrome QColor design tokens
        for the Friday docked sidebar and overlays (Codex / Linear / Vercel dark).
        """
        try:
            clamped = float(opacity)
        except (TypeError, ValueError):
            clamped = 0.88
        if clamped != clamped:  # NaN guard
            clamped = 0.88
        clamped = max(0.0, min(1.0, clamped))

        if clamped >= 0.88:
            canvas_alpha = 255
        else:
            ratio = max(0.0, min(1.0, (clamped - 0.72) / 0.16))
            canvas_alpha = int(round(215 + 40 * ratio))

        return {
            "bg_gutter": QColor(10, 10, 10, canvas_alpha),
            "bg_canvas": QColor(13, 13, 13, canvas_alpha),
            "bg_top": QColor(13, 13, 13, canvas_alpha),
            "bg_bottom": QColor(13, 13, 13, canvas_alpha),
            "bg_input": QColor(17, 17, 17),
            "input_bg": QColor(17, 17, 17),
            "bg_core": QColor(18, 18, 18),
            "card_bg": QColor(20, 20, 20),
            "bg_surface": QColor(20, 20, 20),
            "bubble_bg": QColor(22, 22, 22),
            "card_hover_bg": QColor(28, 28, 28),
            "tab_active_bg": QColor(32, 32, 32),
            "border_header": QColor(31, 31, 31),
            "border": QColor(38, 38, 38),
            "card_border": QColor(38, 38, 38),
            "input_border": QColor(38, 38, 38),
            "bubble_border": QColor(42, 42, 42),
            "border_core": QColor(51, 51, 51),
            "top_glow": QColor(38, 38, 38, 0),
            "orbit_pole": QColor(102, 102, 102),
            "orbit_equator": QColor(31, 31, 31),
            "placeholder": QColor(102, 102, 102),
            "checkbox_border": QColor(102, 102, 102),
            "icon_muted": QColor(115, 115, 115),
            "text_muted": QColor(115, 115, 115),
            "section_header": QColor(122, 122, 122),
            "text_secondary": QColor(142, 142, 142),
            "text_status": QColor(163, 163, 163),
            "check_done": QColor(163, 163, 163),
            "text_body": QColor(212, 212, 212),
            "text_wordmark": QColor(229, 229, 229),
            "text_primary": QColor(237, 237, 237),
            "chip_bg": QColor(26, 26, 26),
            "chip_border": QColor(38, 38, 38),
            "chip_text": QColor(212, 212, 212),
            "progress_track": QColor(34, 34, 34),
            "accent_neutral": QColor(229, 229, 229),
            "accent_cyan": QColor(212, 212, 212),
            "accent_violet": QColor(163, 163, 163),
            "status_online": QColor(74, 222, 128),
            "status_listening": QColor(74, 222, 128),
            "status_thinking": QColor(74, 222, 128),
            "status_working": QColor(74, 222, 128),
            "status_failed": QColor(163, 163, 163),
        }

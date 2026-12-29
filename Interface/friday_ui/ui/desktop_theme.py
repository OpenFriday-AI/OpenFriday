"""Visual tokens and scalable icons for the Friday desktop surface."""

from __future__ import annotations

from functools import lru_cache
from string import Template

try:
    from PyQt6.QtCore import QByteArray, QRectF, Qt
    from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
    from PyQt6.QtSvg import QSvgRenderer
except ImportError:
    from PySide6.QtCore import QByteArray, QRectF, Qt
    from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
    from PySide6.QtSvg import QSvgRenderer


PALETTES = {
    "dark": {
        "panel": "#17181c",
        "raised": "#202227",
        "input": "#212329",
        "line": "#2d3038",
        "line_soft": "#24262d",
        "hover": "#2a2d35",
        "text": "#f0f2f6",
        "sub": "#b8bec9",
        "muted": "#8a919e",
        "faint": "#6d7482",
        "accent": "#92b1fd",
        "success": "#8cd5b1",
        "danger": "#ee9991",
        "danger_bg": "#382727",
        "composer_line": "#353944",
        "scrollbar": "#454954",
    },
    "light": {
        "panel": "#fafaf9",
        "raised": "#f0f0ee",
        "input": "#f0f0ee",
        "line": "#dededb",
        "line_soft": "#e9e9e6",
        "hover": "#eaeae8",
        "text": "#1f1f1f",
        "sub": "#525252",
        "muted": "#707070",
        "faint": "#747474",
        "accent": "#4169a8",
        "success": "#32845c",
        "danger": "#be554b",
        "danger_bg": "#f4e6e3",
        "composer_line": "#d6d6d2",
        "scrollbar": "#b3b3af",
    },
}


# The symbols use the 24×24 coordinate grid from the desktop reference.
_ICON_MARKUP = {
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "x": '<path d="M6 6l12 12M18 6 6 18"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l4 2"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 14.4l1.6 1.2-2 3.4-1.9-.7a8.7 8.7 0 0 1-2.2 1.3l-.4 2h-4l-.4-2a8.7 8.7 0 0 1-2.2-1.3l-1.9.7-2-3.4 1.6-1.2a8.4 8.4 0 0 1 0-2.8l-1.6-1.2 2-3.4 1.9.7a8.7 8.7 0 0 1 2.2-1.3l.4-2h4l.4 2a8.7 8.7 0 0 1 2.2 1.3l1.9-.7 2 3.4-1.6 1.2a8.4 8.4 0 0 1 0 2.8Z" transform="translate(0 -1) scale(1 .98)"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "back": '<path d="M19 12H5m6-6-6 6 6 6"/>',
    "chevron": '<path d="m6 9 6 6 6-6"/>',
    "chevron_up": '<path d="m6 15 6-6 6 6"/>',
    "up": '<path d="M12 19V5m-6 6 6-6 6 6"/>',
    "mic": '<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="1"/>',
    "stop_solid": '<rect x="7" y="7" width="10" height="10" rx="2.2" fill="{color}" stroke="none"/>',
    "pause": '<path d="M8 5v14M16 5v14"/>',
    "play": '<path d="m8 5 11 7-11 7V5Z"/>',
    "check": '<path d="m4 12 5 5L20 6"/>',
    "circle": '<circle cx="12" cy="12" r="7"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v11H3V7Z"/>',
    "file": '<path d="M6 3h8l4 4v14H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2Z"/><path d="M14 3v5h4"/>',
    "monitor": '<rect x="3" y="4" width="18" height="14" rx="2"/><path d="M8 21h8m-4-3v3"/>',
    "copy": '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
    "trash": '<path d="M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2M6 6l1 14a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-14M10 11v6M14 11v6"/>',
    "rotate": '<path d="M20 10a8 8 0 1 0 1 5M20 4v6h-6"/>',
    "task": '<rect x="4" y="4" width="16" height="16" rx="2"/><path d="m8 12 2.5 2.5L16 9"/>',
    "warning": '<path d="M12 3 2 21h20L12 3Zm0 7v4m0 3v.2"/>',
    "friday_mode": (
        '<path d="M12 2.6 C13.8 2.6 14.7 4.2 16.3 5.0 C17.9 5.8 19.7 5.7 20.5 7.3 '
        'C21.3 8.9 20.3 10.5 20.3 12 C20.3 13.5 21.3 15.1 20.5 16.7 '
        'C19.7 18.3 17.9 18.2 16.3 19.0 C14.7 19.8 13.8 21.4 12 21.4 '
        'C10.2 21.4 9.3 19.8 7.7 19.0 C6.1 18.2 4.3 18.3 3.5 16.7 '
        'C2.7 15.1 3.7 13.5 3.7 12 C3.7 10.5 2.7 8.9 3.5 7.3 '
        'C4.3 5.7 6.1 5.8 7.7 5.0 C9.3 4.2 10.2 2.6 12 2.6 Z"/>'
        '<circle cx="12" cy="12" r="4.2" stroke-opacity="0.85"/>'
        '<circle cx="12" cy="12" r="1.35" fill="{color}" stroke="none"/>'
    ),
    "sidebar": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M15 4v16"/>',
}


@lru_cache(maxsize=128)
def icon(name: str, color: str, size: int) -> QIcon:
    """Provide a vector glyph rasterized at common device pixel ratios."""
    markup = _ICON_MARKUP[name].format(color=color)
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<g fill="none" stroke="{color}" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round">'
        f'{markup}</g></svg>'
    )
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    result = QIcon()
    for ratio in (1, 2, 3):
        pixmap = QPixmap(size * ratio, size * ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter, QRectF(0, 0, pixmap.width(), pixmap.height()))
        painter.end()
        pixmap.setDevicePixelRatio(ratio)
        result.addPixmap(pixmap)
    return result


_STYLE = Template("""
    QWidget#fridayDesktop, QWidget#desktopPage, QWidget#desktopViewport, QWidget#titleBar {
        background: $panel;
        color: $text;
    }
    QWidget#fridayDesktop { border-left: 1px solid $line; }
    QWidget#desktopHeader { border-bottom: 1px solid $line_soft; }
    QWidget#desktopFooter { border-top: none; }
    QLabel { background: transparent; color: $text; }
    QLabel[tone="sub"] { color: $sub; }
    QLabel[tone="muted"] { color: $muted; }
    QLabel[tone="faint"] { color: $faint; }
    QLabel[tone="accent"] { color: $accent; }
    QLabel[tone="success"] { color: $success; }
    QLabel[tone="danger"] { color: $danger; }

    QPushButton, QToolButton {
        background: transparent;
        color: $muted;
        border: 1px solid transparent;
        border-radius: 7px;
    }
    QPushButton:hover, QToolButton:hover { background: $hover; color: $text; }
    QPushButton[focusVisible="true"], QToolButton[focusVisible="true"],
    QCheckBox[focusVisible="true"], QComboBox[focusVisible="true"] {
        border: 1px solid $accent;
    }
    QPushButton:checked { background: $raised; color: $text; }
    QPushButton:disabled { color: $faint; }
    QPushButton#closeButton:hover { background: $danger_bg; color: $danger; }
    QPushButton#headerButton, QPushButton#closeButton, QPushButton#fridayModeToggleBtn { border-radius: 9px; }
    QPushButton#voiceOrb,
    QPushButton#voiceOrb:hover,
    QPushButton#voiceOrb:pressed,
    QPushButton#voiceOrb:focus {
        background: transparent;
        border: none;
        outline: none;
    }
    QPushButton#microphone { background: transparent; border-radius: 15px; color: $sub; }
    QPushButton#microphone:hover { background: $hover; color: $text; }
    QPushButton#microphone:checked { background: $text; color: $panel; }
    QPushButton#microphone:disabled { background: transparent; color: $faint; }
    QPushButton#sendButton { background: $text; border-radius: 15px; color: $panel; }
    QPushButton#sendButton:hover { background: $sub; color: $panel; }
    QPushButton#sendButton:disabled { background: $raised; border: 1px solid $line; color: $faint; }
    QPushButton#sendButton[stopping="true"] { background: $text; border: none; color: $panel; }
    QPushButton#sendButton[stopping="true"]:hover { background: $danger; color: $panel; }
    QPushButton#screenButton {
        border-radius: 14px;
        padding: 0 11px 0 9px;
        border: 1px solid transparent;
    }
    QPushButton#screenButton:hover { background: $hover; color: $text; }
    QPushButton#screenButton:checked { background: $hover; color: $text; }
    QPushButton#screenButton[screenActive="true"] {
        background: $hover;
        border: 1px solid $composer_line;
        color: $text;
        padding: 0 22px 0 9px;
    }
    QToolTip {
        background: $raised;
        color: $text;
        border: 1px solid $line;
        border-radius: 6px;
        padding: 4px 8px;
    }

    QPushButton#suggestion {
        background: transparent;
        border: 1px solid $line_soft;
        border-radius: 10px;
        color: $sub;
    }
    QPushButton#suggestion:hover {
        background: $raised;
        border-color: $line;
        color: $text;
    }
    QPushButton#suggestion[focusVisible="true"] { border-color: $accent; }
    QFrame#historyRow {
        background: transparent;
        border-radius: 9px;
    }
    QFrame#historyRow[hovered="true"] { background: $hover; }
    QPushButton#historyItem {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 9px;
        text-align: left;
    }
    QPushButton#historyItem:hover { background: transparent; }
    QPushButton#historyItem[focusVisible="true"] { border: 1px solid $accent; }
    QPushButton#historyDeleteButton {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 7px;
    }
    QPushButton#historyDeleteButton:hover { background: transparent; }
    QPushButton#historyDeleteButton[revealed="true"]:hover {
        background: $danger_bg;
        color: $danger;
    }
    QPushButton#historyDeleteButton[focusVisible="true"] { border: 1px solid $accent; }
    QPushButton#copyButton {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 0 5px;
        color: $muted;
    }
    QPushButton#copyButton[revealed="false"] {
        padding: 0 4px;
        color: transparent;
    }
    QPushButton#copyButton[revealed="true"]:hover {
        background: $hover;
        color: $text;
    }
    QPushButton#copyButton[copied="true"] {
        color: $success;
    }
    QPushButton#copyButton[focusVisible="true"] { border: 1px solid $accent; }

    QScrollArea { background: transparent; border: 0; }
    QScrollBar:vertical {
        width: 6px;
        margin: 0;
        border: none;
        background: transparent;
    }
    QScrollBar::handle:vertical {
        background: $scrollbar;
        border-radius: 3px;
        min-height: 26px;
    }
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
    QFrame#userBubble {
        background: $raised;
        border-radius: 13px;
    }
    QFrame#taskCard {
        background: $panel;
        border: 1px solid $line;
        border-radius: 10px;
    }
    QWidget#cardSection { border-top: 1px solid $line_soft; }
    QProgressBar {
        background: $line;
        border: none;
    }
    QProgressBar::chunk {
        background: $sub;
    }
    QPushButton#controlButton, QPushButton#dangerButton {
        background: $raised;
        border: 1px solid $line;
        color: $sub;
        padding: 0 9px;
    }
    QPushButton#controlButton:hover, QPushButton#dangerButton:hover { background: $hover; }
    QPushButton#dangerButton:hover { color: $danger; }
    QPushButton#controlButton[focusVisible="true"], QPushButton#dangerButton[focusVisible="true"] {
        border-color: $accent;
    }
    QPushButton#primaryAction {
        background: $text;
        color: $panel;
        border: 1px solid $text;
        padding: 0 11px;
    }
    QPushButton#primaryAction:hover { background: $sub; }
    QPushButton#primaryAction[focusVisible="true"] { border-color: $accent; }

    QFrame#composer {
        background: $input;
        border: 1px solid $composer_line;
        border-radius: 14px;
    }
    QFrame#composer[focused="true"] { border-color: $muted; }
    QWidget#attachmentViewport, QWidget#attachmentContents { background: $input; }
    QTextEdit#messageInput, QTextEdit#userMessage, QTextEdit#assistantMessage {
        background: transparent;
        color: $text;
        border: 0;
        padding: 0;
        selection-background-color: $accent;
        selection-color: $panel;
    }
    QWidget#attachmentChip {
        background: $raised;
        border: 1px solid $line;
        border-radius: 6px;
    }
    QWidget#settingsOverlay { background: rgba(0, 0, 0, 102); }
    QFrame#settingsDrawer {
        background: $panel;
        border-left: 1px solid $line;
    }
    QFrame#themeSelect {
        border: 1px solid $line;
        border-radius: 8px;
    }
    QFrame#waveSelect {
        background: $raised;
        border: 1px solid $line;
        border-radius: 12px;
    }
    QFrame#settingsCard {
        background: $raised;
        border: 1px solid $line;
        border-radius: 10px;
    }
    QPushButton#themeChoice { border-radius: 5px; }
    QPushButton#themeChoice:checked { background: $raised; color: $text; }
    QFrame#screenPopover, QLabel#toast {
        background: $raised;
        color: $text;
        border: 1px solid $line;
        border-radius: 12px;
    }
    QFrame#screenPopover QPushButton:hover { background: $hover; }
    QCheckBox {
        border: 1px solid transparent;
        color: $text;
    }
    QComboBox {
        background: $raised;
        border: 1px solid $line;
        border-radius: 6px;
        color: $text;
        padding: 4px 7px;
    }
""")


def stylesheet(theme: str) -> str:
    return _STYLE.substitute(PALETTES[theme])


def color(theme: str, token: str) -> QColor:
    return QColor(PALETTES[theme][token])

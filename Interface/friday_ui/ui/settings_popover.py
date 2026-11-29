"""
Translucent SettingsPopover drawer for Friday AI Desktop Assistant.

Provides animated show/hide anchored below the sidebar Gear icon and exposes
controls for wave visualizer style, language, window docking, glass opacity,
floating action HUD toggle, and compact runtime diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from PyQt6.QtCore import (
        QEasingCurve,
        QParallelAnimationGroup,
        QPoint,
        QPointF,
        QPropertyAnimation,
        QRect,
        QRectF,
        QSize,
        Qt,
        pyqtSignal,
    )
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QGuiApplication,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PyQt6.QtWidgets import (
        QGraphicsOpacityEffect,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QSizePolicy,
        QSlider,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    from PySide6.QtCore import (
        QEasingCurve,
        QParallelAnimationGroup,
        QPoint,
        QPointF,
        QPropertyAnimation,
        QRect,
        QRectF,
        QSize,
        Qt,
        Signal as pyqtSignal,
    )
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QGuiApplication,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PySide6.QtWidgets import (
        QGraphicsOpacityEffect,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QSizePolicy,
        QSlider,
        QVBoxLayout,
        QWidget,
    )

from ..core.config import (
    MAX_GLASS_OPACITY,
    MIN_GLASS_OPACITY,
    FridayConfig,
)
from .ui_chips import make_mono_font, make_ui_font


def _default_tokens() -> Dict[str, QColor]:
    """Return fallback OLED monochrome color tokens."""
    return {
        "bg_gutter": QColor(10, 10, 10),
        "bg_canvas": QColor(13, 13, 13),
        "bg_top": QColor(17, 17, 17),
        "bg_bottom": QColor(17, 17, 17),
        "bg_input": QColor(17, 17, 17),
        "border": QColor(38, 38, 38),
        "card_bg": QColor(20, 20, 20),
        "card_border": QColor(38, 38, 38),
        "card_hover_bg": QColor(28, 28, 28),
        "tab_active_bg": QColor(34, 34, 34),
        "border_core": QColor(82, 82, 82),
        "text_primary": QColor(237, 237, 237),
        "text_wordmark": QColor(229, 229, 229),
        "text_secondary": QColor(142, 142, 142),
        "text_muted": QColor(115, 115, 115),
        "accent_cyan": QColor(212, 212, 212),
        "accent_violet": QColor(163, 163, 163),
        "accent_neutral": QColor(229, 229, 229),
        "status_online": QColor(74, 222, 128),
        "progress_track": QColor(34, 34, 34),
    }


def _with_alpha(color: QColor, alpha: int) -> QColor:
    """Return a copy of color with alpha clamped to [0, 255]."""
    out = QColor(color)
    out.setAlpha(max(0, min(255, alpha)))
    return out


class _SegmentPillButton(QWidget):
    """Individual selectable glass pill inside a segmented control group."""

    clicked = pyqtSignal(object)

    def __init__(self, value: Any, label: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.value = value
        self._label = label
        self._selected = False
        self._hovered = False
        self._tokens = _default_tokens()

        self._font = make_ui_font(11, QFont.Weight.Medium)

        self.setFixedHeight(28)
        self.setMinimumWidth(48)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_label(self, label: str) -> None:
        self._label = label
        self.update()

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def enterEvent(self, event: object) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)  # type: ignore[arg-type]

    def leaveEvent(self, event: object) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def mousePressEvent(self, event: object) -> None:
        btn = getattr(event, "button", lambda: None)()
        if btn == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.value)
            event.accept()  # type: ignore[attr-defined]
            return
        super().mousePressEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        radius = 6.0

        primary = self._tokens.get("text_primary", QColor(237, 237, 237))
        secondary = self._tokens.get("text_secondary", QColor(142, 142, 142))
        card_bg = self._tokens.get("card_bg", QColor(20, 20, 20))
        card_hover = self._tokens.get("card_hover_bg", QColor(28, 28, 28))
        card_border = self._tokens.get("card_border", QColor(38, 38, 38))

        if self._selected:
            fill = QColor(34, 34, 34)
            border = QColor(82, 82, 82)
            text_color = primary
        elif self._hovered:
            fill = card_hover
            border = QColor(64, 64, 64)
            text_color = primary
        else:
            fill = card_bg
            border = card_border
            text_color = secondary

        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, radius, radius)

        font = QFont(self._font)
        font.setWeight(QFont.Weight.DemiBold if self._selected else QFont.Weight.Medium)
        painter.setFont(font)
        painter.setPen(text_color)
        painter.drawText(
            rect.adjusted(6.0, 0.0, -6.0, 0.0),
            int(Qt.AlignmentFlag.AlignCenter),
            self._label,
        )


class _SegmentedPillGroup(QWidget):
    """Reusable grid/row container of mutually exclusive _SegmentPillButton options."""

    option_selected = pyqtSignal(object)

    def __init__(
        self,
        items: Sequence[Tuple[Any, str]],
        columns: int = 3,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._buttons: List[_SegmentPillButton] = []
        self._value_map: Dict[Any, _SegmentPillButton] = {}
        self._current_value: Any = None

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        cols = max(1, int(columns))
        for idx, (val, label) in enumerate(items):
            btn = _SegmentPillButton(val, label, self)
            btn.clicked.connect(self._on_button_clicked)
            self._buttons.append(btn)
            self._value_map[val] = btn
            grid.addWidget(btn, idx // cols, idx % cols)

    def set_value(self, value: Any) -> None:
        self._current_value = value
        for val, btn in self._value_map.items():
            btn.set_selected(val == value)

    def update_labels(self, labels: Dict[Any, str]) -> None:
        for val, text in labels.items():
            if val in self._value_map:
                self._value_map[val].set_label(text)

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        for btn in self._buttons:
            btn.set_tokens(tokens)

    def _on_button_clicked(self, value: Any) -> None:
        self.set_value(value)
        self.option_selected.emit(value)


class _ToggleSwitch(QWidget):
    """Clean vector toggle switch with cyan pill fill when enabled."""

    toggled = pyqtSignal(bool)

    def __init__(self, checked: bool = True, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._checked = bool(checked)
        self._hovered = False
        self._tokens = _default_tokens()

        self.setFixedSize(40, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("Floating Action HUD toggle")

    def is_checked(self) -> bool:
        return self._checked

    def set_checked(self, checked: bool) -> None:
        val = bool(checked)
        if self._checked != val:
            self._checked = val
            self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def enterEvent(self, event: object) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)  # type: ignore[arg-type]

    def leaveEvent(self, event: object) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def mousePressEvent(self, event: object) -> None:
        btn = getattr(event, "button", lambda: None)()
        if btn == Qt.MouseButton.LeftButton:
            self._checked = not self._checked
            self.update()
            self.toggled.emit(self._checked)
            event.accept()  # type: ignore[attr-defined]
            return
        super().mousePressEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        radius = rect.height() * 0.5
        neutral = self._tokens.get("accent_neutral", QColor(228, 228, 231))
        bg_bottom = self._tokens.get("bg_bottom", QColor(14, 14, 17))
        track_off = self._tokens.get("progress_track", QColor(255, 255, 255, 22))
        border_base = self._tokens.get("card_border", QColor(255, 255, 255, 24))

        if self._checked:
            fill = _with_alpha(neutral, 240 if self._hovered else 215)
            border = _with_alpha(neutral, 245)
        else:
            fill = _with_alpha(track_off, min(255, track_off.alpha() + (18 if self._hovered else 0)))
            border = border_base

        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, radius, radius)

        knob_d = rect.height() - 4.0
        knob_x = rect.right() - knob_d - 2.0 if self._checked else rect.left() + 2.0
        knob_y = rect.top() + 2.0
        knob_color = QColor(bg_bottom.red(), bg_bottom.green(), bg_bottom.blue()) if self._checked else neutral
        painter.setBrush(QBrush(knob_color))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))


class _CloseButton(QWidget):
    """Subtle vector X close button in the top-right header of SettingsPopover."""

    clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._hovered = False
        self._tokens = _default_tokens()
        self.setFixedSize(24, 24)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("Close settings")

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def enterEvent(self, event: object) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)  # type: ignore[arg-type]

    def leaveEvent(self, event: object) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def mousePressEvent(self, event: object) -> None:
        btn = getattr(event, "button", lambda: None)()
        if btn == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()  # type: ignore[attr-defined]
            return
        super().mousePressEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._hovered:
            painter.setBrush(QBrush(self._tokens.get("card_hover_bg", QColor(255, 255, 255, 26))))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0))

        fg = (
            self._tokens.get("text_primary", QColor(244, 246, 250))
            if self._hovered
            else self._tokens.get("text_muted", QColor(124, 130, 146))
        )
        painter.setPen(QPen(fg, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        d = 4.0
        painter.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
        painter.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))


class _SnapRightButton(QWidget):
    """Action pill button with vector dock-right or collapse-to-pill glyph."""

    clicked = pyqtSignal()

    def __init__(
        self,
        label: str = "Snap to Right",
        icon_kind: str = "dock",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._label = label
        self._icon_kind = icon_kind
        self._hovered = False
        self._tokens = _default_tokens()
        self._font = make_ui_font(11, QFont.Weight.Medium)

        self.setFixedHeight(28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_label(self, label: str) -> None:
        self._label = label
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def enterEvent(self, event: object) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)  # type: ignore[arg-type]

    def leaveEvent(self, event: object) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)  # type: ignore[arg-type]

    def mousePressEvent(self, event: object) -> None:
        btn = getattr(event, "button", lambda: None)()
        if btn == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()  # type: ignore[attr-defined]
            return
        super().mousePressEvent(event)  # type: ignore[arg-type]

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        wordmark = self._tokens.get("text_wordmark", QColor(229, 229, 229))
        card_bg = self._tokens.get("card_bg", QColor(20, 20, 20))
        card_hover = self._tokens.get("card_hover_bg", QColor(28, 28, 28))
        card_border = self._tokens.get("card_border", QColor(38, 38, 38))
        primary = self._tokens.get("text_primary", QColor(237, 237, 237))
        secondary = self._tokens.get("text_secondary", QColor(142, 142, 142))

        fill = card_hover if self._hovered else card_bg
        border = QColor(82, 82, 82) if self._hovered else card_border
        fg = primary if self._hovered else secondary

        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # Draw centered monochrome icon + label
        painter.setFont(self._font)
        fm = painter.fontMetrics()
        text_w = fm.horizontalAdvance(self._label)
        icon_w = 12.0
        gap = 5.0
        total_w = icon_w + gap + text_w
        start_x = max(8.0, (self.width() - total_w) * 0.5)
        cy = self.height() * 0.5

        icon_color = wordmark if self._hovered else fg
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(icon_color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        if self._icon_kind == "collapse":
            chev = QPainterPath()
            chev.moveTo(start_x + 2.0, cy - 3.2)
            chev.lineTo(start_x + 5.5, cy)
            chev.lineTo(start_x + 2.0, cy + 3.2)
            painter.drawPath(chev)
            painter.drawLine(QPointF(start_x + 8.5, cy - 4.0), QPointF(start_x + 8.5, cy + 4.0))
        else:
            icon_rect = QRectF(start_x, cy - 4.5, 11.0, 9.0)
            painter.drawRoundedRect(icon_rect, 1.8, 1.8)
            painter.drawLine(QPointF(icon_rect.right() - 3.5, icon_rect.top()), QPointF(icon_rect.right() - 3.5, icon_rect.bottom()))

        painter.setPen(fg)
        text_rect = QRectF(start_x + icon_w + gap, 0.0, text_w + 4.0, self.height())
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), self._label)


class _DiagnosticsFooter(QWidget):
    """Compact status footer displaying IPC backend, engine name, and audio indicator."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens = _default_tokens()
        self._ipc_backend = "DBus"
        self._engine_name = "Local"
        self._audio_active = False

        self._font = make_mono_font(10, QFont.Weight.Normal)

        self.setFixedHeight(22)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_diagnostics(self, ipc_backend: str, engine_name: str, audio_active: bool) -> None:
        self._ipc_backend = (ipc_backend or "None").strip()
        self._engine_name = (engine_name or "").strip()
        self._audio_active = bool(audio_active)
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        wordmark = self._tokens.get("text_wordmark", QColor(229, 229, 229))
        muted = self._tokens.get("text_muted", QColor(115, 115, 115))
        border = self._tokens.get("border_header", QColor(31, 31, 31))

        # Top subtle divider
        painter.setPen(QPen(border, 1.0))
        painter.drawLine(QPointF(0.0, 0.5), QPointF(self.width(), 0.5))

        # Status dot (monochrome inside settings popover)
        cy = self.height() * 0.5 + 2.0
        dot_color = wordmark if self._audio_active else muted
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(dot_color))
        painter.drawEllipse(QRectF(2.0, cy - 3.0, 6.0, 6.0))

        audio_label = "Active" if self._audio_active else "Idle"
        if self._engine_name:
            summary = f"IPC: {self._ipc_backend} | {self._engine_name} | Audio: {audio_label}"
        else:
            summary = f"IPC: {self._ipc_backend} | Audio: {audio_label}"

        painter.setFont(self._font)
        painter.setPen(self._tokens.get("text_secondary", muted))
        text_rect = QRectF(14.0, 4.0, max(10.0, self.width() - 16.0), self.height() - 4.0)
        elided = painter.fontMetrics().elidedText(summary, Qt.TextElideMode.ElideRight, int(text_rect.width()))
        painter.drawText(text_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), elided)


class SettingsPopover(QWidget):
    """
    OLED monochrome floating drawer/popover anchored below the top-right Gear icon.

    Emits typed preference signals and supports animated fade+slide toggling,
    i18n string updates, ThemeBridge color token injection, and FridayConfig sync.
    """

    POPOVER_RADIUS = 8.0
    SLIDE_OFFSET_Y = 10

    wave_style_selected = pyqtSignal(int)
    language_selected = pyqtSignal(str)
    dock_mode_selected = pyqtSignal(str)
    snap_right_requested = pyqtSignal()
    collapse_requested = pyqtSignal()
    opacity_changed = pyqtSignal(float)
    hud_toggled = pyqtSignal(bool)
    closed = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        if parent is None:
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowStaysOnTopHint
            )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(292)
        self.setAccessibleName("Friday settings popover")

        self._tokens: Dict[str, QColor] = _default_tokens()
        self._strings: Dict[str, str] = {
            "settings_title": "Interface Settings",
            "settings_wave": "Visualizer Modality",
            "settings_language": "Language",
            "settings_dock": "Window Docking",
            "settings_dock_right": "Right Sidebar",
            "settings_dock_floating": "Floating",
            "settings_snap_right": "Snap to Right",
            "settings_opacity": "Glass Opacity",
            "settings_hud": "Floating Action HUD",
        }
        self._is_hiding: bool = False
        self._target_pos: QPoint = QPoint(0, 0)

        self._opacity_effect = QGraphicsOpacityEffect(self)
        self._opacity_effect.setOpacity(1.0)
        self.setGraphicsEffect(self._opacity_effect)

        self._anim_group: Optional[QParallelAnimationGroup] = None

        self._build_ui()
        self._apply_tokens()
        self.adjustSize()
        self.hide()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 10)
        root.setSpacing(10)

        # Header row
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)

        self._title_label = QLabel(self._strings["settings_title"], self)
        self._title_label.setFont(make_ui_font(13, QFont.Weight.DemiBold, letter_spacing_px=-0.12))

        self._close_btn = _CloseButton(self)
        self._close_btn.clicked.connect(self.hide_animated)

        header_row.addWidget(self._title_label, 1)
        header_row.addWidget(self._close_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header_row)

        # 1. Wave Style segmented pills (2x2)
        self._wave_label = self._make_section_label(self._strings["settings_wave"])
        root.addWidget(self._wave_label)

        self._wave_group = _SegmentedPillGroup(
            items=[
                (1, "1 Whisper"),
                (2, "2 Chromatic"),
                (3, "3 Harmonic"),
                (4, "4 Braided"),
            ],
            columns=2,
            parent=self,
        )
        self._wave_group.set_value(3)
        self._wave_group.option_selected.connect(lambda val: self.wave_style_selected.emit(int(val)))
        root.addWidget(self._wave_group)

        # 2. Language segmented pills
        self._lang_label = self._make_section_label(self._strings["settings_language"])
        root.addWidget(self._lang_label)

        self._lang_group = _SegmentedPillGroup(
            items=[
                ("auto", "Auto"),
                ("en", "EN"),
                ("es", "ES"),
            ],
            columns=3,
            parent=self,
        )
        self._lang_group.set_value("auto")
        self._lang_group.option_selected.connect(lambda val: self.language_selected.emit(str(val)))
        root.addWidget(self._lang_group)

        # 3. Docking segmented pills + Snap to Right / Collapse to Pill row
        self._dock_label = self._make_section_label(self._strings["settings_dock"])
        root.addWidget(self._dock_label)

        self._dock_group = _SegmentedPillGroup(
            items=[
                ("right", self._strings["settings_dock_right"]),
                ("floating", self._strings["settings_dock_floating"]),
            ],
            columns=2,
            parent=self,
        )
        self._dock_group.set_value("right")
        self._dock_group.option_selected.connect(lambda val: self.dock_mode_selected.emit(str(val)))
        root.addWidget(self._dock_group)

        dock_actions_row = QHBoxLayout()
        dock_actions_row.setContentsMargins(0, 0, 0, 0)
        dock_actions_row.setSpacing(6)

        self._snap_btn = _SnapRightButton(self._strings["settings_snap_right"], icon_kind="dock", parent=self)
        self._snap_btn.clicked.connect(self.snap_right_requested.emit)

        self._collapse_btn = _SnapRightButton("Collapse Pill", icon_kind="collapse", parent=self)
        self._collapse_btn.clicked.connect(self._on_collapse_clicked)

        dock_actions_row.addWidget(self._snap_btn, 1)
        dock_actions_row.addWidget(self._collapse_btn, 1)
        root.addLayout(dock_actions_row)

        # 4. Glass Opacity QSlider (72%..98%) with live tabular readout
        opacity_row = QHBoxLayout()
        opacity_row.setContentsMargins(0, 2, 0, 0)
        opacity_row.setSpacing(6)

        self._opacity_label = self._make_section_label(self._strings["settings_opacity"])
        self._opacity_value_label = QLabel("88%", self)
        self._opacity_value_label.setFont(make_mono_font(11, QFont.Weight.Medium))

        opacity_row.addWidget(self._opacity_label, 1)
        opacity_row.addWidget(self._opacity_value_label, 0, Qt.AlignmentFlag.AlignRight)
        root.addLayout(opacity_row)

        self._opacity_slider = QSlider(Qt.Orientation.Horizontal, self)
        self._opacity_slider.setRange(
            int(round(MIN_GLASS_OPACITY * 100)),
            int(round(MAX_GLASS_OPACITY * 100)),
        )
        self._opacity_slider.setSingleStep(1)
        self._opacity_slider.setPageStep(4)
        self._opacity_slider.setValue(88)
        self._opacity_slider.setAccessibleName("Glass Opacity")
        self._opacity_slider.valueChanged.connect(self._on_slider_changed)
        root.addWidget(self._opacity_slider)

        # 5. Floating Action HUD toggle switch
        hud_row = QHBoxLayout()
        hud_row.setContentsMargins(0, 2, 0, 2)
        hud_row.setSpacing(8)

        self._hud_label = QLabel(self._strings["settings_hud"], self)
        self._hud_label.setFont(make_ui_font(12, QFont.Weight.Medium))

        self._hud_switch = _ToggleSwitch(checked=True, parent=self)
        self._hud_switch.toggled.connect(self.hud_toggled.emit)

        hud_row.addWidget(self._hud_label, 1)
        hud_row.addWidget(self._hud_switch, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(hud_row)

        # 6. Compact Diagnostics footer
        self._diagnostics = _DiagnosticsFooter(self)
        root.addWidget(self._diagnostics)

    def _on_collapse_clicked(self) -> None:
        self.hide_animated()
        self.collapse_requested.emit()

    def _make_section_label(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setFont(make_ui_font(11, QFont.Weight.Medium))
        return label

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sync_from_config(self, cfg: FridayConfig) -> None:
        """Synchronize all controls from a FridayConfig instance without re-emitting signals."""
        self._wave_group.set_value(int(cfg.wave_style))
        self._lang_group.set_value(str(cfg.language))
        self._dock_group.set_value(str(cfg.dock_mode))

        pct = int(round(max(MIN_GLASS_OPACITY, min(MAX_GLASS_OPACITY, float(cfg.glass_opacity))) * 100))
        self._opacity_slider.blockSignals(True)
        self._opacity_slider.setValue(pct)
        self._opacity_slider.blockSignals(False)
        self._opacity_value_label.setText(f"{pct}%")

        self._hud_switch.set_checked(bool(cfg.hud_enabled))

    def set_diagnostics(self, ipc_backend: str, engine_name: str, audio_active: bool) -> None:
        """Update the compact diagnostics footer readout."""
        self._diagnostics.set_diagnostics(ipc_backend, engine_name, audio_active)

    def set_strings(self, strings: Dict[str, str]) -> None:
        """Apply localized labels across the settings drawer."""
        if strings:
            self._strings.update(strings)

        self._title_label.setText(self._strings.get("settings_title", "Interface Settings"))
        self._wave_label.setText(self._strings.get("settings_wave", "Visualizer Modality"))
        self._lang_label.setText(self._strings.get("settings_language", "Language"))
        self._dock_label.setText(self._strings.get("settings_dock", "Window Docking"))
        self._dock_group.update_labels(
            {
                "right": self._strings.get("settings_dock_right", "Right Sidebar"),
                "floating": self._strings.get("settings_dock_floating", "Floating"),
            }
        )
        self._snap_btn.set_label(self._strings.get("settings_snap_right", "Snap to Right"))
        self._opacity_label.setText(self._strings.get("settings_opacity", "Glass Opacity"))
        self._hud_label.setText(self._strings.get("settings_hud", "Floating Action HUD"))
        self.adjustSize()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        """Apply glassmorphic QColor design tokens to the popover and child controls."""
        if tokens:
            merged = _default_tokens()
            merged.update(tokens)
            self._tokens = merged
        self._apply_tokens()
        self.update()

    def toggle_animated(self, anchor_rect: QRect) -> None:
        """Toggle popover visibility with smooth fade/slide animation anchored to anchor_rect."""
        if self.isVisible() and not self._is_hiding:
            self.hide_animated()
            return
        self._show_animated(anchor_rect)

    def hide_animated(self) -> None:
        """Fade and slide out the popover, hiding and emitting `closed` when finished."""
        if not self.isVisible() or self._is_hiding:
            return

        self._stop_animation()
        self._is_hiding = True

        start_pos = self.pos()
        end_pos = start_pos - QPoint(0, self.SLIDE_OFFSET_Y)

        pos_anim = QPropertyAnimation(self, b"pos", self)
        pos_anim.setDuration(150)
        pos_anim.setStartValue(start_pos)
        pos_anim.setEndValue(end_pos)
        pos_anim.setEasingCurve(QEasingCurve.Type.InCubic)

        fade_anim = QPropertyAnimation(self._opacity_effect, b"opacity", self)
        fade_anim.setDuration(150)
        fade_anim.setStartValue(float(self._opacity_effect.opacity()))
        fade_anim.setEndValue(0.0)
        fade_anim.setEasingCurve(QEasingCurve.Type.InCubic)

        group = QParallelAnimationGroup(self)
        group.addAnimation(pos_anim)
        group.addAnimation(fade_anim)
        group.finished.connect(self._on_hide_finished)
        self._anim_group = group
        group.start()

    def sizeHint(self) -> QSize:
        base = super().sizeHint()
        return QSize(292, max(base.height(), 340))

    # ------------------------------------------------------------------
    # Painting & internal helpers
    # ------------------------------------------------------------------

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(1.0, 1.0, max(1.0, self.width() - 2.0), max(1.0, self.height() - 2.0))
        path = QPainterPath()
        path.addRoundedRect(rect, self.POPOVER_RADIUS, self.POPOVER_RADIUS)

        bg_surface = self._tokens.get("bg_input", QColor(17, 17, 17))
        border = self._tokens.get("border", QColor(38, 38, 38))

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(bg_surface))
        painter.drawPath(path)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(path)

    def _show_animated(self, anchor_rect: QRect) -> None:
        self._stop_animation()
        self._is_hiding = False
        self.adjustSize()

        target = self._compute_anchored_pos(anchor_rect)
        self._target_pos = target
        start = target - QPoint(0, self.SLIDE_OFFSET_Y)

        self.move(start)
        self._opacity_effect.setOpacity(0.0)
        self.show()
        self.raise_()

        pos_anim = QPropertyAnimation(self, b"pos", self)
        pos_anim.setDuration(180)
        pos_anim.setStartValue(start)
        pos_anim.setEndValue(target)
        pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        fade_anim = QPropertyAnimation(self._opacity_effect, b"opacity", self)
        fade_anim.setDuration(180)
        fade_anim.setStartValue(0.0)
        fade_anim.setEndValue(1.0)
        fade_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        group = QParallelAnimationGroup(self)
        group.addAnimation(pos_anim)
        group.addAnimation(fade_anim)
        self._anim_group = group
        group.start()

    def _compute_anchored_pos(self, anchor_rect: QRect) -> QPoint:
        x = anchor_rect.right() - self.width() + 4
        y = anchor_rect.bottom() + 8

        parent = self.parentWidget()
        if parent is not None:
            max_x = max(8, parent.width() - self.width() - 10)
            max_y = max(8, parent.height() - self.height() - 10)
            x = max(10, min(max_x, x))
            y = max(8, min(max_y, y))
            return QPoint(x, y)

        screen = QGuiApplication.screenAt(anchor_rect.center()) or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 8, min(avail.right() - self.width() - 8, x))
            y = max(avail.top() + 8, min(avail.bottom() - self.height() - 8, y))
        else:
            x = max(0, x)
            y = max(0, y)
        return QPoint(x, y)

    def _stop_animation(self) -> None:
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
            self._anim_group = None

    def _on_hide_finished(self) -> None:
        self._is_hiding = False
        self._anim_group = None
        self.hide()
        self._opacity_effect.setOpacity(1.0)
        self.closed.emit()

    def _on_slider_changed(self, value: int) -> None:
        self._opacity_value_label.setText(f"{value}%")
        self.opacity_changed.emit(round(value / 100.0, 2))

    def _apply_tokens(self) -> None:
        primary = self._tokens.get("text_primary", QColor(238, 238, 242))
        secondary = self._tokens.get("text_secondary", QColor(168, 170, 182))
        muted = self._tokens.get("text_muted", QColor(112, 114, 126))
        neutral = self._tokens.get("accent_neutral", QColor(228, 228, 231))
        track = self._tokens.get("progress_track", QColor(255, 255, 255, 22))

        self._title_label.setStyleSheet(f"color: {primary.name()}; background: transparent;")
        self._hud_label.setStyleSheet(f"color: {primary.name()}; background: transparent;")
        self._opacity_value_label.setStyleSheet(f"color: {secondary.name()}; background: transparent;")

        for lbl in (self._wave_label, self._lang_label, self._dock_label, self._opacity_label):
            lbl.setStyleSheet(f"color: {muted.name()}; background: transparent;")

        self._close_btn.set_tokens(self._tokens)
        self._wave_group.set_tokens(self._tokens)
        self._lang_group.set_tokens(self._tokens)
        self._dock_group.set_tokens(self._tokens)
        self._snap_btn.set_tokens(self._tokens)
        self._collapse_btn.set_tokens(self._tokens)
        self._hud_switch.set_tokens(self._tokens)
        self._diagnostics.set_tokens(self._tokens)

        track_rgba = f"rgba({track.red()}, {track.green()}, {track.blue()}, {max(40, track.alpha())})"
        accent_hex = neutral.name()
        handle_border = secondary.name()
        self._opacity_slider.setStyleSheet(
            f"""
            QSlider::groove:horizontal {{
                background: {track_rgba};
                height: 4px;
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background: {accent_hex};
                height: 4px;
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {primary.name()};
                border: 2px solid {accent_hex};
                width: 12px;
                height: 12px;
                margin: -5px 0px;
                border-radius: 7px;
            }}
            QSlider::handle:horizontal:hover {{
                border: 2px solid {handle_border};
            }}
            """
        )

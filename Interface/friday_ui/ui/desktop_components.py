"""Native Qt components used by the reference desktop sidebar."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import html
import math
import re

try:
    from PyQt6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, QSize, QSizeF, Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QColor, QFont, QIcon, QKeyEvent, QKeySequence, QPainter, QPen, QResizeEvent, QShortcut, QTextCursor, QTextOption,
    )
    from PyQt6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QTextEdit, QToolButton, QVBoxLayout, QWidget,
    )
except ImportError:
    from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, QSize, QSizeF, Qt, QTimer, Signal as pyqtSignal
    from PySide6.QtGui import (
        QColor, QFont, QIcon, QKeyEvent, QKeySequence, QPainter, QPen, QResizeEvent, QShortcut, QTextCursor, QTextOption,
    )
    from PySide6.QtWidgets import (
        QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QTextEdit, QToolButton, QVBoxLayout, QWidget,
    )

from .acoustic_wave import AcousticWave, WAVE_STYLE_NAMES, WAVE_STYLE_SUBTITLES
from .desktop_theme import PALETTES, icon
from .ui_chips import make_ui_font


@dataclass(frozen=True)
class MessageView:
    """A user or assistant turn, optionally receiving streamed text or thinking."""

    role: str
    text: str
    streaming: bool = False
    thinking: bool = False


@dataclass(frozen=True)
class HistoryEntry:
    id: str
    title: str
    detail: str = ""
    deletable: bool = True


@dataclass(frozen=True)
class StepView:
    """A row in the serialized task plan and agent evidence."""

    text: str
    state: str = "pending"
    detail: str = ""


@dataclass(frozen=True)
class ApprovalView:
    """A specific worker request awaiting a decision."""

    id: str
    description: str
    title: str = "Review before applying"


@dataclass(frozen=True)
class TaskView:
    """Read-only task snapshot owned and updated by the agent controller."""

    id: str
    title: str
    subtitle: str = ""
    status: str = ""
    current_step: str = ""
    progress: int = 0
    steps: Sequence[StepView] = ()
    approval: ApprovalView | None = None
    actions: Sequence[str] = ()
    status_tone: str = "muted"
    icon_name: str = "task"


def row(parent: QWidget, margins: tuple[int, int, int, int], gap: int = 0) -> QHBoxLayout:
    layout = QHBoxLayout(parent)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return layout


def column(parent: QWidget, margins: tuple[int, int, int, int], gap: int = 0) -> QVBoxLayout:
    layout = QVBoxLayout(parent)
    layout.setContentsMargins(*margins)
    layout.setSpacing(gap)
    return layout


def clear_layout(layout: QVBoxLayout | QHBoxLayout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.deleteLater()


def refresh_style(widget: QWidget) -> None:
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


_FOCUS_VISIBLE_TYPES = (QPushButton, QToolButton, QCheckBox, QComboBox)
_FOCUS_VISIBLE_REASONS = (
    Qt.FocusReason.TabFocusReason,
    Qt.FocusReason.BacktabFocusReason,
    Qt.FocusReason.ShortcutFocusReason,
)
_FOCUS_VISIBLE_KEYS = (
    Qt.Key.Key_Tab,
    Qt.Key.Key_Backtab,
    Qt.Key.Key_Return,
    Qt.Key.Key_Enter,
    Qt.Key.Key_Space,
    Qt.Key.Key_Up,
    Qt.Key.Key_Down,
    Qt.Key.Key_Left,
    Qt.Key.Key_Right,
)


def _set_focus_visible(widget: QWidget, visible: bool) -> None:
    if bool(widget.property("focusVisible")) == visible:
        return
    widget.setProperty("focusVisible", visible)
    if isinstance(widget, Toggle):
        widget.update()
    else:
        refresh_style(widget)


class FocusVisibleTracker(QObject):
    """Mirrors CSS :focus-visible so rings appear for keyboard navigation, not mouse clicks."""

    def __init__(self, root: QWidget) -> None:
        super().__init__(root)
        self._root = root
        self._last_input_was_keyboard = False
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Type.MouseButtonPress:
            if isinstance(obj, QWidget) and (obj is self._root or self._root.isAncestorOf(obj)):
                self._last_input_was_keyboard = False
                if isinstance(obj, _FOCUS_VISIBLE_TYPES) and obj.property("focusVisible"):
                    _set_focus_visible(obj, False)
            return False
        if etype == QEvent.Type.KeyPress:
            if isinstance(obj, QWidget) and (obj is self._root or self._root.isAncestorOf(obj)):
                mods = event.modifiers()
                if event.key() in _FOCUS_VISIBLE_KEYS or bool(
                    mods & (
                        Qt.KeyboardModifier.ControlModifier
                        | Qt.KeyboardModifier.AltModifier
                        | Qt.KeyboardModifier.MetaModifier
                    )
                ):
                    self._last_input_was_keyboard = True
            return False
        if etype == QEvent.Type.FocusIn:
            if (
                isinstance(obj, _FOCUS_VISIBLE_TYPES)
                and obj.objectName() != "voiceOrb"
                and self._root.isAncestorOf(obj)
            ):
                reason = event.reason()
                show_ring = reason in _FOCUS_VISIBLE_REASONS or (
                    reason == Qt.FocusReason.PopupFocusReason and self._last_input_was_keyboard
                )
                _set_focus_visible(obj, show_ring)
            return False
        if etype == QEvent.Type.FocusOut:
            if isinstance(obj, _FOCUS_VISIBLE_TYPES) and obj.property("focusVisible"):
                _set_focus_visible(obj, False)
            return False
        return False


def set_tone(label: QLabel, tone: str) -> None:
    if label.property("tone") != tone:
        label.setProperty("tone", tone)
        refresh_style(label)


def label(
    text: str = "",
    *,
    size: int = 13,
    tone: str = "text",
    weight: int = 400,
    wrap: bool = False,
    selectable: bool = False,
) -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setProperty("tone", tone)
    widget.setProperty("_base_font_pt", float(size))
    widget.setFont(make_ui_font(size, QFont.Weight(weight)))
    widget.setWordWrap(wrap)
    if selectable:
        widget.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
    if wrap:
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return widget


class ElidedLabel(QLabel):
    """Expose the full label to accessibility and tooltips while fitting short rows."""

    def __init__(self, *, size: int, tone: str = "text", weight: int = 400) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("tone", tone)
        self.setProperty("_base_font_pt", float(size))
        self.setFont(make_ui_font(size, QFont.Weight(weight)))
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._full_text = ""

    def set_full_text(self, text: str) -> None:
        self._full_text = text
        self.setAccessibleName(text)
        self._fit_text()

    def refit_text(self) -> None:
        self._fit_text()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self) -> None:
        display = self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, self.contentsRect().width()
        )
        self.setText(display)
        self.setToolTip(self._full_text if self._full_text != display else "")


class Glyph(QLabel):
    """A noninteractive vector icon that follows the view palette."""

    def __init__(self, name: str, size: int, tone: str = "muted", extent: int | None = None):
        super().__init__()
        self.name = name
        self._base_glyph_size = size
        self._base_extent = extent or size
        self.glyph_size = size
        self.tone = tone
        self._theme = "dark"
        self.setFixedSize(self._base_extent, self._base_extent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.set_theme("dark")

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        size = QSize(self.glyph_size, self.glyph_size)
        self.setPixmap(icon(self.name, PALETTES[theme][self.tone], self.glyph_size).pixmap(
            size, self.devicePixelRatioF()
        ))

    def set_scale(self, factor: float) -> None:
        new_size = max(8, int(round(self._base_glyph_size * factor)))
        new_extent = max(new_size, int(round(self._base_extent * factor)))
        if new_size != self.glyph_size or self.width() != new_extent:
            self.glyph_size = new_size
            self.setFixedSize(new_extent, new_extent)
            self.set_theme(self._theme)


class IconButton(QPushButton):
    """A push button with a themed icon and an explicit accessible name."""

    def __init__(
        self,
        glyph: str,
        name: str,
        *,
        text: str = "",
        role: str = "",
        glyph_size: int = 18,
        tone: str = "muted",
        active_tone: str | None = None,
        disabled_tone: str | None = None,
    ) -> None:
        super().__init__(text)
        self.glyph = glyph
        self._base_glyph_size = glyph_size
        self.glyph_size = glyph_size
        self.tone = tone
        self.active_tone = active_tone
        self.disabled_tone = disabled_tone
        self._theme = "dark"
        self._base_fixed_w: int | None = None
        self._base_fixed_h: int | None = None
        self._base_min_h: int | None = None
        self.setObjectName(role)
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setIconSize(QSize(glyph_size, glyph_size))
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setProperty("_base_font_pt", 11.0)
        self.setFont(make_ui_font(11))
        self.toggled.connect(self._refresh_icon)
        self._refresh_icon()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self._refresh_icon()

    def set_glyph(self, name: str) -> None:
        if name != self.glyph:
            self.glyph = name
            self._refresh_icon()

    def set_scale(self, factor: float) -> None:
        if self._base_fixed_w is None and self.minimumWidth() == self.maximumWidth() and self.minimumWidth() > 0:
            self._base_fixed_w = self.minimumWidth()
        if self._base_fixed_h is None and self.minimumHeight() == self.maximumHeight() and self.minimumHeight() > 0:
            self._base_fixed_h = self.minimumHeight()
        if self._base_min_h is None and self.minimumHeight() > 0 and self.minimumHeight() != self.maximumHeight():
            self._base_min_h = self.minimumHeight()

        new_glyph = max(8, int(round(self._base_glyph_size * factor)))
        if new_glyph != self.glyph_size:
            self.glyph_size = new_glyph
            self.setIconSize(QSize(new_glyph, new_glyph))
            self._refresh_icon()
        if self._base_fixed_w is not None:
            self.setFixedWidth(max(16, int(round(self._base_fixed_w * factor))))
        if self._base_fixed_h is not None:
            self.setFixedHeight(max(16, int(round(self._base_fixed_h * factor))))
        elif self._base_min_h is not None:
            self.setMinimumHeight(max(16, int(round(self._base_min_h * factor))))

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and self.disabled_tone is not None:
            self._refresh_icon()

    def _refresh_icon(self) -> None:
        if not self.isEnabled() and self.disabled_tone is not None:
            tone = self.disabled_tone
        elif self.active_tone and self.isChecked():
            tone = self.active_tone
        else:
            tone = self.tone
        shade = PALETTES[self._theme].get(tone, tone)
        self.setIcon(icon(self.glyph, shade, self.glyph_size))


class ScreenPillButton(IconButton):
    """Pill-styled Screen context button with a live dot when screen context is active."""

    def __init__(self, name: str, text: str) -> None:
        super().__init__(
            "monitor",
            name,
            text=text,
            role="screenButton",
            glyph_size=14,
            active_tone="text",
        )
        self._screen_active = False

    def set_screen_active(self, active: bool) -> None:
        active = bool(active)
        if active == self._screen_active:
            return
        self._screen_active = active
        self.setProperty("screenActive", active)
        refresh_style(self)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._screen_active:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(PALETTES[self._theme]["success"]))
        dot_size = 6.0
        x = float(self.width()) - 13.0
        y = (float(self.height()) - dot_size) * 0.5
        painter.drawEllipse(QRectF(x, y, dot_size, dot_size))
        painter.end()


def action_button(text: str, role: str, minimum_height: int = 31) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName(role)
    button.setProperty("_base_font_pt", 11.0)
    button.setProperty("_base_min_h", int(minimum_height))
    button.setFont(make_ui_font(11))
    button.setMinimumHeight(minimum_height)
    button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


class _WavePreviewStage(QWidget):
    """Live sculptural preview canvas inside the upgraded Settings WaveSelector carousel."""

    def __init__(self, wave: AcousticWave, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._wave = wave
        self._light_surface = False
        self._reduced_motion = False
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._tick)
        self.setFixedSize(92, 92)

    def set_presentation(self, *, light_surface: bool | None = None, reduced_motion: bool | None = None) -> None:
        if light_surface is not None:
            self._light_surface = bool(light_surface)
        if reduced_motion is not None:
            self._reduced_motion = bool(reduced_motion)
        self._sync_timer()
        self.update()

    def _sync_timer(self) -> None:
        if not self.isVisible() or self._reduced_motion:
            self._timer.stop()
        elif not self._timer.isActive():
            self._clock.restart()
            self._timer.start()

    def _tick(self) -> None:
        if self._reduced_motion or not self.isVisible():
            self._timer.stop()
            return
        self._wave.update(self._clock.restart() / 1000.0)
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        self._wave.render_in_rect(
            painter,
            QRectF(self.rect()),
            light_surface=self._light_surface,
            reduced_motion=self._reduced_motion,
        )
        painter.end()


class WaveSelector(QFrame):
    """Upgraded live arrow carousel cycling through the four sculptural synth-wave presets."""

    changed = pyqtSignal(int)
    _styles = tuple(WAVE_STYLE_NAMES)

    def __init__(self, wave: AcousticWave) -> None:
        super().__init__()
        self.setObjectName("waveSelect")
        self.setAccessibleName(self.tr("Synth wave"))
        self._wave = wave
        self._theme = "dark"
        self._light_surface = False
        self._reduced_motion = False
        self._index = 0

        root = column(self, (10, 12, 10, 12), 8)

        stage_row = QWidget()
        stage_layout = row(stage_row, (0, 0, 0, 0), 8)
        self._previous = IconButton("back", self.tr("Previous synth wave"), glyph_size=15)
        self._next = IconButton("arrow", self.tr("Next synth wave"), glyph_size=15)
        for button, key, offset in (
            (self._previous, Qt.Key.Key_Left, -1), (self._next, Qt.Key.Key_Right, 1),
        ):
            button.setFixedSize(34, 34)
            # Carousel arrows need click focus so Left/Right keys work immediately after clicking;
            # FocusVisibleTracker suppresses the visual outline on mouse clicks.
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.clicked.connect(lambda _checked, offset=offset: self._cycle(offset))
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(button.click)

        self._thumbnail = _WavePreviewStage(wave, self)
        stage_row.setFixedHeight(self._thumbnail.height())
        stage_row.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        stage_layout.addWidget(self._previous, 0, Qt.AlignmentFlag.AlignVCenter)
        stage_layout.addStretch(1)
        stage_layout.addWidget(self._thumbnail, 0, Qt.AlignmentFlag.AlignCenter)
        stage_layout.addStretch(1)
        stage_layout.addWidget(self._next, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(stage_row)

        meta = QWidget()
        meta_layout = column(meta, (4, 0, 4, 0), 2)
        self._name = ElidedLabel(size=13, weight=600)
        self._name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._subtitle = label(size=11, tone="muted")
        self._subtitle.setWordWrap(False)
        self._subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        meta_layout.addWidget(self._name)
        meta_layout.addWidget(self._subtitle)
        root.addWidget(meta)

        footer = QWidget()
        footer_layout = row(footer, (4, 2, 4, 0), 6)
        footer_layout.addStretch(1)
        self._dots: list[QFrame] = []
        for _ in self._styles:
            dot = QFrame()
            dot.setFixedSize(6, 6)
            footer_layout.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)
            self._dots.append(dot)
        footer_layout.addSpacing(4)
        self._position = label(size=10, tone="faint")
        self._position.setFixedWidth(40)
        self._position.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        footer_layout.addWidget(self._position, 0, Qt.AlignmentFlag.AlignVCenter)
        footer_layout.addStretch(1)
        root.addWidget(footer)

        self.set_style(int(wave.style))
        # Keep the carousel at its polished natural height inside compact settings scroll areas.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        hint_h = self.sizeHint().height()
        if hint_h > 0 and self.minimumHeight() < hint_h:
            self.setMinimumHeight(hint_h)

    def set_style(self, style: int) -> None:
        self._index = self._styles.index(style)
        style_enum = self._styles[self._index]
        self._name.set_full_text(self.tr(WAVE_STYLE_NAMES[style_enum]))
        self._subtitle.setText(self.tr(WAVE_STYLE_SUBTITLES[style_enum]))
        self._position.setText(self.tr("{0} of {1}").format(self._index + 1, len(self._styles)))
        self._sync_dots()
        self._thumbnail.update()
        self.update()

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self._light_surface = theme == "light"
        self._thumbnail.set_presentation(light_surface=self._light_surface)
        self._sync_dots()
        self.update()

    def set_reduced_motion(self, enabled: bool) -> None:
        self._reduced_motion = bool(enabled)
        self._thumbnail.set_presentation(reduced_motion=self._reduced_motion)

    def _sync_dots(self) -> None:
        palette = PALETTES[self._theme]
        active_shade = palette["text"]
        idle_shade = palette["scrollbar"]
        for idx, dot in enumerate(self._dots):
            is_current = idx == self._index
            dot.setFixedSize(14 if is_current else 6, 6)
            dot.setStyleSheet(
                f"background: {active_shade if is_current else idle_shade}; border-radius: 3px;"
            )

    def _cycle(self, offset: int) -> None:
        index = (self._index + offset) % len(self._styles)
        self.changed.emit(int(self._styles[index]))


class VoiceOrb(QPushButton):
    def __init__(self, wave: AcousticWave, *, base_size: int = 36) -> None:
        super().__init__()
        self._wave = wave
        self._light_surface = False
        self._reduced_motion = False
        self._hovered = False
        self._pressed = False
        self._frame_clock = QElapsedTimer()
        self._animation = QTimer(self)
        self._animation.setInterval(16)
        self._animation.timeout.connect(self._tick)
        self.setObjectName("voiceOrb")
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(self.tr("Open Friday Mode"))
        self.setToolTip(self.tr("Open Friday Mode"))
        self._base_size = int(base_size)
        self.setFixedSize(self._base_size, self._base_size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

    def set_scale(self, factor: float) -> None:
        size = max(26, int(round(self._base_size * factor)))
        if self.width() != size:
            self.setFixedSize(size, size)
            self.update()

    def set_presentation(self, *, light_surface: bool, reduced_motion: bool) -> None:
        self._light_surface = light_surface
        self._reduced_motion = reduced_motion
        self._sync_animation()
        self.update()

    def _sync_animation(self) -> None:
        if not self.isVisible() or self._reduced_motion:
            self._animation.stop()
        elif not self._animation.isActive():
            self._frame_clock.start()
            self._animation.start()

    def _tick(self) -> None:
        if self._reduced_motion or not self.isVisible():
            self._animation.stop()
            return
        self._wave.update(self._frame_clock.restart() / 1000)
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_animation()

    def hideEvent(self, event) -> None:
        self._animation.stop()
        self._hovered = False
        self._wave.set_pointer(0.0, 0.0, False)
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._animation.stop()
        self._hovered = False
        self._wave.set_pointer(0.0, 0.0, False)
        super().closeEvent(event)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def mouseMoveEvent(self, event) -> None:
        position = event.position() - QRectF(self.rect()).center()
        self._wave.set_pointer(math.atan2(position.y(), position.x()), 0.0, True)
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._wave.pulse_energy(1.4)
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._pressed:
            self._pressed = False
            self.update()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._pressed = False
        self._wave.set_pointer(0.0, 0.0, False)
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        rect = QRectF(self.rect())
        if self._pressed:
            inset = rect.width() * 0.03
            rect = rect.adjusted(inset, inset, -inset, -inset)
        self._wave.render_in_rect(
            painter,
            rect,
            light_surface=self._light_surface,
            reduced_motion=self._reduced_motion,
            hovered=self._hovered,
        )
        painter.end()


class DraftEdit(QTextEdit):
    """Single multiline composer with chat-style Return and Shift+Return."""

    MIN_HEIGHT = 30
    MAX_HEIGHT = 124

    submit_requested = pyqtSignal()
    focus_changed = pyqtSignal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("messageInput")
        self.setAcceptRichText(False)
        self.setProperty("_base_font_pt", 13.0)
        font = make_ui_font(13)
        self.setFont(font)
        self.document().setDefaultFont(font)
        self.setAccessibleName(self.tr("Message Friday"))
        self.setPlaceholderText(self.tr("Ask Friday anything…"))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(0)
        self.setTabChangesFocus(True)
        self._min_height = self.MIN_HEIGHT
        self._height_limit = self.MAX_HEIGHT
        self.setFixedHeight(self._min_height)
        self.document().documentLayout().documentSizeChanged.connect(self._fit_height)

    def set_scale(self, factor: float) -> None:
        font = self.font()
        scaled = max(9, int(round(13.0 * factor)))
        font.setPixelSize(scaled)
        self.setFont(font)
        self.viewport().setFont(font)
        self.document().setDefaultFont(font)
        # Qt6 stylesheet-styled QTextEdit caches placeholder font from QSS unless font-size is set.
        self.setStyleSheet(f"font-size: {scaled}px;")
        self._min_height = max(24, int(round(self.MIN_HEIGHT * factor)))
        self._height_limit = max(self._min_height, int(round(self.MAX_HEIGHT * factor)))
        self._fit_height()

    def set_height_limit(self, height: int) -> None:
        limit = max(self._min_height, min(max(self._min_height, self.MAX_HEIGHT * 2), height))
        if limit != self._height_limit:
            self._height_limit = limit
            self._fit_height()

    def _fit_height(self) -> None:
        height = int(self.document().size().height() + 2)
        height = min(self._height_limit, max(self._min_height, height))
        if height != self.height():
            self.setFixedHeight(height)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return)
            and event.modifiers() in (
                Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier,
            )
        ):
            event.accept()
            self.submit_requested.emit()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.focus_changed.emit(False)


class Toggle(QPushButton):
    """Checkable, keyboard-operable switch with the reference pill shape."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setCheckable(True)
        self.setFixedSize(40, 24)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = "#92b1fd" if self.property("focusVisible") else "#636363"
        track = "#6482be" if self.isChecked() else "#4b4b4b"
        painter.setPen(QPen(QColor(outline), 1))
        painter.setBrush(QColor(track))
        painter.drawRoundedRect(QRectF(1, 1, 38, 22), 11, 11)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        x = 21 if self.isChecked() else 5
        painter.drawEllipse(QRectF(x, 5, 14, 14))


_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_BOLD_ITALIC_RE = re.compile(r"\*\*\*([^\n*]+?)\*\*\*")
_BOLD_RE = re.compile(r"\*\*([^\n*]+?)\*\*|(?<!\w)__([^\n_]+?)__(?!\w)")
_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)([^\n*]+?)(?<!\s)\*(?!\*)")
_STRIKE_RE = re.compile(r"~~([^\n~]+?)~~")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_UL_RE = re.compile(r"^\s*[-*•]\s+(.+)$")
_OL_RE = re.compile(r"^\s*\d+[.)]\s+(.+)$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_MONO_FAMILY = "'JetBrains Mono','Fira Code','Cascadia Code','Consolas',monospace"


def _format_inline_markdown(raw: str, palette: dict[str, str]) -> str:
    """Safely format inline Markdown (code spans, links, bold, italic, strike)."""
    parts = _INLINE_CODE_RE.split(raw)
    code_bg = palette["raised"]
    code_fg = palette["text"]
    accent = palette["accent"]
    out: list[str] = []
    for idx, chunk in enumerate(parts):
        if idx % 2 == 1:
            escaped_code = html.escape(chunk, quote=True)
            out.append(
                f'<code style="background-color:{code_bg}; color:{code_fg}; '
                f'font-family:{_MONO_FAMILY}; font-size:88%;">{escaped_code}</code>'
            )
            continue
        escaped = html.escape(chunk, quote=True)
        escaped = _LINK_RE.sub(
            lambda m: (
                f'<a href="{m.group(2)}" style="color:{accent}; text-decoration:underline;">'
                f"{m.group(1)}</a>"
            ),
            escaped,
        )
        escaped = _BOLD_ITALIC_RE.sub(r"<b><i>\1</i></b>", escaped)
        escaped = _BOLD_RE.sub(lambda m: f"<b>{m.group(1) or m.group(2)}</b>", escaped)
        escaped = _ITALIC_RE.sub(r"<i>\1</i>", escaped)
        escaped = _STRIKE_RE.sub(r"<s>\1</s>", escaped)
        out.append(escaped)
    return "".join(out)


def markdown_to_html(text: str, theme: str = "dark") -> str:
    """Convert assistant Markdown into strictly HTML-escaped Qt RichText HTML."""
    palette = PALETTES.get(theme, PALETTES["dark"])
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[tuple[str, object]] = []
    i = 0
    total = len(lines)

    while i < total:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block (also tolerates unclosed fences while streaming).
        if stripped.startswith("```"):
            lang = stripped[3:].strip().split()[0] if stripped[3:].strip() else ""
            code_lines: list[str] = []
            i += 1
            while i < total and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < total and lines[i].strip().startswith("```"):
                i += 1
            blocks.append(("code", (lang, "\n".join(code_lines))))
            continue

        # Heading
        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            blocks.append(("heading", (level, heading_match.group(2).strip())))
            i += 1
            continue

        # Horizontal rule
        if _HR_RE.match(stripped):
            blocks.append(("hr", None))
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            quote_lines: list[str] = []
            while i < total and lines[i].strip().startswith(">"):
                quote_lines.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            blocks.append(("quote", quote_lines))
            continue

        # Unordered list
        if _UL_RE.match(line):
            items: list[str] = []
            while i < total:
                m = _UL_RE.match(lines[i])
                if not m:
                    break
                items.append(m.group(1).strip())
                i += 1
            blocks.append(("ul", items))
            continue

        # Ordered list
        if _OL_RE.match(line):
            items = []
            while i < total:
                m = _OL_RE.match(lines[i])
                if not m:
                    break
                items.append(m.group(1).strip())
                i += 1
            blocks.append(("ol", items))
            continue

        # Paragraph
        para_lines: list[str] = []
        while i < total:
            cur = lines[i]
            cur_s = cur.strip()
            if (
                not cur_s
                or cur_s.startswith("```")
                or _HEADING_RE.match(cur_s)
                or _HR_RE.match(cur_s)
                or cur_s.startswith(">")
                or _UL_RE.match(cur)
                or _OL_RE.match(cur)
            ):
                break
            para_lines.append(cur)
            i += 1
        blocks.append(("p", para_lines))

    if not blocks:
        return ""

    rendered: list[str] = []
    last_idx = len(blocks) - 1
    code_bg = palette["raised"]
    code_border = palette["line"]
    code_fg = palette["text"]
    faint = palette["faint"]
    sub = palette["sub"]
    line_col = palette["line"]

    for idx, (kind, payload) in enumerate(blocks):
        bottom = "0" if idx == last_idx else "7px"
        if kind == "p":
            assert isinstance(payload, list)
            body = "<br/>".join(_format_inline_markdown(p, palette) for p in payload)
            rendered.append(f'<p style="margin:0 0 {bottom} 0; line-height:142%;">{body}</p>')
        elif kind == "heading":
            level, raw_title = payload  # type: ignore[misc]
            pct = {1: 118, 2: 110, 3: 104}.get(int(level), 100)
            top = "0" if idx == 0 else "6px"
            title_html = _format_inline_markdown(str(raw_title), palette)
            rendered.append(
                f'<p style="margin:{top} 0 {bottom} 0; font-size:{pct}%; font-weight:600; '
                f'line-height:132%;">{title_html}</p>'
            )
        elif kind == "code":
            lang, code_text = payload  # type: ignore[misc]
            lang_html = ""
            if lang:
                lang_html = (
                    f'<div style="color:{faint}; font-size:78%; margin-bottom:4px; '
                    f'font-family:{_MONO_FAMILY};">{html.escape(str(lang), quote=True)}</div>'
                )
            escaped_code = html.escape(str(code_text), quote=True)
            top = "0" if idx == 0 else "3px"
            rendered.append(
                f'<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin:{top} 0 {bottom} 0; border-collapse:collapse;">'
                f'<tr><td style="background-color:{code_bg}; border:1px solid {code_border}; '
                f'padding:8px 10px;">{lang_html}'
                f'<pre style="margin:0; font-family:{_MONO_FAMILY}; font-size:86%; '
                f'white-space:pre-wrap; color:{code_fg}; line-height:136%;">{escaped_code}</pre>'
                f"</td></tr></table>"
            )
        elif kind == "ul":
            assert isinstance(payload, list)
            li_html = "".join(
                f'<li style="margin:2px 0; line-height:140%;">{_format_inline_markdown(it, palette)}</li>'
                for it in payload
            )
            rendered.append(f'<ul style="margin:0 0 {bottom} 0; -qt-list-indent:1;">{li_html}</ul>')
        elif kind == "ol":
            assert isinstance(payload, list)
            li_html = "".join(
                f'<li style="margin:2px 0; line-height:140%;">{_format_inline_markdown(it, palette)}</li>'
                for it in payload
            )
            rendered.append(f'<ol style="margin:0 0 {bottom} 0; -qt-list-indent:1;">{li_html}</ol>')
        elif kind == "quote":
            assert isinstance(payload, list)
            quote_html = "<br/>".join(_format_inline_markdown(q, palette) for q in payload)
            rendered.append(
                f'<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin:0 0 {bottom} 0; border-collapse:collapse;">'
                f'<tr><td style="border-left:2px solid {code_border}; padding:2px 0 2px 10px; '
                f'color:{sub}; line-height:140%;">{quote_html}</td></tr></table>'
            )
        elif kind == "hr":
            rendered.append(
                f'<table width="100%" cellspacing="0" cellpadding="0" '
                f'style="margin:4px 0 {bottom} 0;"><tr>'
                f'<td style="border-top:1px solid {line_col}; height:1px; font-size:1px;">&nbsp;</td>'
                f"</tr></table>"
            )

    return "".join(rendered)


class SelectableText(QTextEdit):
    """Frameless, read-only, auto-sizing text block with exact character selection."""

    def __init__(
        self,
        *,
        object_name: str = "assistantMessage",
        size: int = 13,
        markdown: bool = False,
        theme: str = "dark",
    ) -> None:
        super().__init__()
        self._markdown = bool(markdown)
        self._theme = theme
        self._raw_text = ""
        self.setObjectName(object_name)
        self.setProperty("_base_font_pt", float(size))
        self.setFont(make_ui_font(size))
        self.setReadOnly(True)
        self.setAcceptRichText(self._markdown)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        document = self.document()
        document.setDocumentMargin(0)
        document.documentLayout().documentSizeChanged.connect(self._fit_height)
        self._fit_height(document.size())

    def text(self) -> str:
        return self.toPlainText()

    def raw_text(self) -> str:
        return self._raw_text if self._markdown else self.toPlainText()

    def setText(self, text: str) -> None:
        if self._markdown:
            if text == self._raw_text:
                return
            self._raw_text = text
            if text:
                self.document().setDefaultFont(self.font())
                self.setHtml(markdown_to_html(text, self._theme))
            else:
                self.clear()
            self._fit_height(self.document().size())
            return
        self._raw_text = text
        if text != self.toPlainText():
            self.setPlainText(text)

    def set_theme(self, theme: str) -> None:
        if theme == self._theme:
            return
        self._theme = theme
        if self._markdown and self._raw_text:
            self.document().setDefaultFont(self.font())
            self.setHtml(markdown_to_html(self._raw_text, self._theme))
            self.refit_height()

    def refit_height(self) -> None:
        self.document().setDefaultFont(self.font())
        if self._markdown and self._raw_text:
            self.setHtml(markdown_to_html(self._raw_text, self._theme))
        self.document().adjustSize()
        self._fit_height(self.document().size())

    def _fit_height(self, size: QSizeF) -> None:
        height = max(1, int(math.ceil(size.height())))
        if self.height() != height:
            self.setFixedHeight(height)


class _ThinkingDot(QWidget):
    """Subtle pulsing monochrome/accent dot shown beside the inline Thinking label."""

    def __init__(self, *, theme: str = "dark", reduced_motion: bool = False) -> None:
        super().__init__()
        self._theme = theme
        self._reduced_motion = bool(reduced_motion)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._tick)
        self.setFixedSize(10, 14)

    def set_theme(self, theme: str) -> None:
        if theme != self._theme:
            self._theme = theme
            self.update()

    def set_reduced_motion(self, reduced: bool) -> None:
        self._reduced_motion = bool(reduced)
        self._sync_timer()
        self.update()

    def _sync_timer(self) -> None:
        should_run = self.isVisible() and not self._reduced_motion
        if should_run and not self._timer.isActive():
            self._timer.start()
        elif not should_run and self._timer.isActive():
            self._timer.stop()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.22) % (math.tau)
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        shade = QColor(PALETTES.get(self._theme, PALETTES["dark"])["muted"])
        alpha = 0.72 if self._reduced_motion else (0.36 + 0.56 * (0.5 + 0.5 * math.sin(self._phase)))
        shade.setAlphaF(alpha)
        painter.setBrush(shade)
        size = 6.0
        painter.drawEllipse(QRectF((self.width() - size) * 0.5, (self.height() - size) * 0.5, size, size))
        painter.end()


class _ThinkingIndicator(QWidget):
    """Calm inline Thinking indicator rendered right where the assistant reply will stream."""

    def __init__(self, *, theme: str = "dark", reduced_motion: bool = False) -> None:
        super().__init__()
        self.setObjectName("thinkingIndicator")
        layout = row(self, (0, 2, 0, 2), 7)
        self._dot = _ThinkingDot(theme=theme, reduced_motion=reduced_motion)
        self._label = label(self.tr("Thinking…"), size=13, tone="muted")
        layout.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch(1)

    def set_theme(self, theme: str) -> None:
        self._dot.set_theme(theme)

    def set_reduced_motion(self, reduced: bool) -> None:
        self._dot.set_reduced_motion(reduced)


def _blend_hex(bg_hex: str, fg_hex: str, alpha: float) -> str:
    """Blend two #rrggbb colors into an SVG-safe #rrggbb hex string."""
    bg = QColor(bg_hex)
    fg = QColor(fg_hex)
    t = max(0.0, min(1.0, float(alpha)))
    r = int(round(bg.red() + (fg.red() - bg.red()) * t))
    g = int(round(bg.green() + (fg.green() - bg.green()) * t))
    b = int(round(bg.blue() + (fg.blue() - bg.blue()) * t))
    return f"#{r:02x}{g:02x}{b:02x}"


class _CopyReplyButton(IconButton):
    """Quiet icon-only affordance at rest that reveals cleanly on turn hover or focus."""

    def __init__(self, accessible_name: str, copy_label: str, copied_label: str) -> None:
        self._copy_label = copy_label
        self._copied_label = copied_label
        self._revealed = False
        self._copied = False
        self._hovered = False
        super().__init__(
            "copy",
            accessible_name,
            text="",
            role="copyButton",
            glyph_size=12,
            tone="muted",
        )
        self.setFixedHeight(23)
        self.setProperty("revealed", False)
        self.setProperty("copied", False)
        self._refresh_icon()

    def set_revealed(self, revealed: bool) -> None:
        revealed = bool(revealed)
        if revealed == self._revealed and not self._copied:
            return
        self._revealed = revealed
        self._sync_appearance()

    def set_copied(self, copied: bool) -> None:
        copied = bool(copied)
        self._copied = copied
        self.set_glyph("check" if copied else "copy")
        self._sync_appearance()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._sync_appearance()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._sync_appearance()
        super().leaveEvent(event)

    def _sync_appearance(self) -> None:
        show_full = self._revealed or self._copied or self._hovered or self.hasFocus()
        self.setProperty("revealed", show_full)
        self.setProperty("copied", self._copied)
        if self._copied:
            self.setText(self._copied_label)
        elif show_full:
            self.setText(self._copy_label)
        else:
            self.setText("")
        self._refresh_icon()
        refresh_style(self)

    def _refresh_icon(self) -> None:
        palette = PALETTES[self._theme]
        if self._copied:
            shade = palette["success"]
        elif self._revealed or self._hovered or self.hasFocus():
            shade = palette["text"] if self._hovered else palette["muted"]
        else:
            shade = _blend_hex(palette["panel"], palette["faint"], 0.36)
        self.setIcon(icon(self.glyph, shade, self.glyph_size))


class _HistoryDeleteButton(IconButton):
    """Hover/focus-revealed delete button for HistoryRow (stays keyboard-reachable)."""

    def __init__(self, accessible_name: str) -> None:
        self._revealed = False
        self._hovered = False
        super().__init__(
            "trash",
            accessible_name,
            role="historyDeleteButton",
            glyph_size=14,
            tone="muted",
        )
        self.setFixedSize(28, 28)
        self.setProperty("revealed", False)
        self._refresh_icon()

    def set_revealed(self, revealed: bool) -> None:
        revealed = bool(revealed)
        if revealed == self._revealed:
            return
        self._revealed = revealed
        self.setProperty("revealed", revealed)
        self._refresh_icon()
        refresh_style(self)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._refresh_icon()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._refresh_icon()
        super().leaveEvent(event)

    def _refresh_icon(self) -> None:
        if not (self._revealed or self._hovered or self.hasFocus()):
            self.setIcon(QIcon())
            return
        palette = PALETTES[self._theme]
        shade = palette["danger"] if self._hovered else palette["muted"]
        self.setIcon(icon(self.glyph, shade, self.glyph_size))


class HistoryRow(QFrame):
    """Clickable conversation history row with relative timestamp and hover-revealed delete."""

    opened = pyqtSignal(str)
    delete_requested = pyqtSignal(str)

    def __init__(self, entry: HistoryEntry, *, theme: str = "dark") -> None:
        super().__init__()
        self.entry = entry
        self._theme = theme
        self._hovered = False
        self.setObjectName("historyRow")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setProperty("hovered", False)
        self.setMinimumHeight(58)

        layout = row(self, (2, 2, 8, 2), 4)
        self.open_button = action_button("", "historyItem", 54)
        self.open_button.setAccessibleName(entry.title)
        self.open_button.setAccessibleDescription(entry.detail)
        open_layout = row(self.open_button, (10, 0, 6, 0), 12)
        self._clock = Glyph("clock", 16)
        open_layout.addWidget(self._clock)
        headings = QWidget()
        headings.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        heading_layout = column(headings, (0, 0, 0, 0), 3)
        self.title_label = ElidedLabel(size=13, weight=500)
        self.title_label.set_full_text(entry.title)
        self.detail_label = ElidedLabel(size=11, tone="muted")
        self.detail_label.set_full_text(entry.detail)
        heading_layout.addWidget(self.title_label)
        heading_layout.addWidget(self.detail_label)
        self.detail_label.setVisible(bool(entry.detail))
        open_layout.addWidget(headings, 1, Qt.AlignmentFlag.AlignVCenter)
        self.open_button.clicked.connect(lambda: self.opened.emit(self.entry.id))
        layout.addWidget(self.open_button, 1)

        self.delete_button = _HistoryDeleteButton(self.tr("Delete conversation"))
        self.delete_button.setAccessibleDescription(entry.title)
        self.delete_button.clicked.connect(lambda: self.delete_requested.emit(self.entry.id))
        self.delete_button.setVisible(bool(entry.deletable))
        layout.addWidget(self.delete_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self.open_button.installEventFilter(self)
        self.delete_button.installEventFilter(self)
        self.set_theme(theme)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self._clock.set_theme(theme)
        self.delete_button.set_theme(theme)

    def _sync_hover_state(self) -> None:
        focused = self.open_button.hasFocus() or self.delete_button.hasFocus()
        revealed = self._hovered or focused
        if self.property("hovered") != self._hovered:
            self.setProperty("hovered", self._hovered)
            refresh_style(self)
        if self.entry.deletable:
            self.delete_button.set_revealed(revealed)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._sync_hover_state()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._sync_hover_state()
        super().leaveEvent(event)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj in (self.open_button, self.delete_button) and event.type() in (
            QEvent.Type.FocusIn, QEvent.Type.FocusOut,
        ):
            self._sync_hover_state()
        return super().eventFilter(obj, event)


class AssistantTurn(QWidget):
    """Clean flush-left assistant reply with Markdown rendering, thinking state, and hover-revealed copy."""

    def __init__(
        self,
        message: MessageView,
        *,
        theme: str = "dark",
        reduced_motion: bool = False,
    ) -> None:
        super().__init__()
        self._hovered = False
        body_layout = column(self, (2, 0, 2, 0), 0)
        self.body = self
        self.thinking = _ThinkingIndicator(theme=theme, reduced_motion=reduced_motion)
        self.thinking.hide()
        body_layout.addWidget(self.thinking)
        self.message = SelectableText(
            object_name="assistantMessage", size=13, markdown=True, theme=theme
        )
        body_layout.addWidget(self.message)
        body_layout.addSpacing(5)
        self.copy = _CopyReplyButton(
            self.tr("Copy reply"), self.tr("Copy"), self.tr("Copied")
        )
        self.copy.set_theme(theme)
        self.copy.clicked.connect(self._copy_text)
        self._copy_reset = QTimer(self)
        self._copy_reset.setSingleShot(True)
        self._copy_reset.timeout.connect(self._restore_copy_label)
        body_layout.addWidget(self.copy, 0, Qt.AlignmentFlag.AlignLeft)
        self.task_slot = QWidget()
        self.task_layout = column(self.task_slot, (0, 10, 0, 0))
        self.task_slot.hide()
        body_layout.addWidget(self.task_slot)
        self.copy.installEventFilter(self)
        self.set_message(message)

    def set_message(self, message: MessageView) -> None:
        show_thinking = bool(message.thinking) and not bool(message.text)
        self.thinking.setVisible(show_thinking)
        self.message.setText(message.text)
        self.message.setVisible(bool(message.text))
        self.copy.setVisible(bool(message.text) and not message.streaming and not message.thinking)
        self._sync_copy_reveal()

    def set_theme(self, theme: str) -> None:
        self.message.set_theme(theme)
        self.thinking.set_theme(theme)
        self.copy.set_theme(theme)

    def set_reduced_motion(self, reduced: bool) -> None:
        self.thinking.set_reduced_motion(reduced)

    def _sync_copy_reveal(self) -> None:
        revealed = self._hovered or self.copy.hasFocus() or self._copy_reset.isActive()
        self.copy.set_revealed(revealed)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._sync_copy_reveal()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._sync_copy_reveal()
        super().leaveEvent(event)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.copy and event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self._sync_copy_reveal()
        return super().eventFilter(obj, event)

    def _copy_text(self) -> None:
        QApplication.clipboard().setText(self.message.raw_text() or self.message.text())
        self.copy.set_copied(True)
        self._copy_reset.start(1500)

    def _restore_copy_label(self) -> None:
        self.copy.set_copied(False)
        self._sync_copy_reveal()


class UserTurn(QWidget):
    """Plain-text user message aligned right with room for wrapping."""

    def __init__(self, message: MessageView) -> None:
        super().__init__()
        layout = row(self, (32, 0, 0, 0))
        self.bubble = QFrame()
        self.bubble.setObjectName("userBubble")
        bubble_layout = column(self.bubble, (14, 11, 14, 11))
        self.message = SelectableText(object_name="userMessage", size=13)
        bubble_layout.addWidget(self.message)
        layout.addStretch()
        layout.addWidget(self.bubble, 1)
        self._text: str | None = None
        self.set_message(message)

    def set_message(self, message: MessageView) -> None:
        if self._text == message.text:
            return
        self._text = message.text
        self.message.setPlainText(message.text)
        self.refit_geometry()

    def refit_geometry(self) -> None:
        text = self._text or ""
        metrics = self.message.fontMetrics()
        width = max(metrics.horizontalAdvance(line) for line in text.splitlines() or [""])
        margins = self.bubble.layout().contentsMargins()
        self.bubble.setMaximumWidth(width + margins.left() + margins.right() + 2)
        self.message.refit_height()


class TimelineSelectionManager(QObject):
    """Enables continuous cross-block text selection, Ctrl+A, and Ctrl+C across a chat timeline."""

    def __init__(self, scroll_area: QScrollArea) -> None:
        super().__init__(scroll_area)
        self._scroll = scroll_area
        self._viewport = scroll_area.viewport()
        self._viewport.installEventFilter(self)
        page = scroll_area.widget()
        if page is not None:
            page.installEventFilter(self)
        self._watched: set[QWidget] = set()
        self._dragging = False
        self._cross_block = False
        self._anchor_widget: QWidget | None = None
        self._anchor_pos = 0
        self._anchor_vp_y = 0
        self._last_vp_pos = QPoint()
        self._autoscroll_timer = QTimer(self)
        self._autoscroll_timer.setInterval(30)
        self._autoscroll_timer.timeout.connect(self._tick_autoscroll)

    def watch_subtree(self, root: QWidget) -> None:
        """Install selection listeners on all selectable text blocks within root."""
        for widget in self._iter_selectable_in(root):
            if widget not in self._watched:
                self._watched.add(widget)
                widget.installEventFilter(self)
                if isinstance(widget, QTextEdit):
                    widget.viewport().installEventFilter(self)
                watched = self._watched
                widget.destroyed.connect(lambda _obj=None, w=widget, watched=watched: watched.discard(w))

    @staticmethod
    def _iter_selectable_in(root: QWidget) -> list[QWidget]:
        result: list[QWidget] = []
        for child in root.findChildren(QWidget):
            if isinstance(child, QTextEdit) and child.isReadOnly():
                result.append(child)
            elif isinstance(child, QLabel) and (
                child.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse
            ):
                result.append(child)
        return result

    def _ordered_widgets(self) -> list[QWidget]:
        page = self._scroll.widget()
        if page is None:
            return []
        visible = [
            w for w in self._iter_selectable_in(page)
            if w.isVisible() and self._widget_text(w)
        ]
        visible.sort(key=lambda w: (w.mapTo(page, QPoint(0, 0)).y(), w.mapTo(page, QPoint(0, 0)).x()))
        return visible

    @staticmethod
    def _widget_text(widget: QWidget) -> str:
        if isinstance(widget, QTextEdit):
            return widget.toPlainText()
        if isinstance(widget, QLabel):
            return widget.text()
        return ""

    @staticmethod
    def _selected_text(widget: QWidget) -> str:
        if isinstance(widget, QTextEdit):
            return widget.textCursor().selectedText().replace("\u2029", "\n")
        if isinstance(widget, QLabel):
            return widget.selectedText()
        return ""

    @staticmethod
    def _clear_widget(widget: QWidget) -> None:
        if isinstance(widget, QTextEdit):
            cursor = widget.textCursor()
            if cursor.hasSelection():
                cursor.clearSelection()
                widget.setTextCursor(cursor)
        elif isinstance(widget, QLabel):
            if widget.hasSelectedText():
                widget.setSelection(0, 0)

    @staticmethod
    def _select_range(widget: QWidget, start: int, end: int) -> None:
        text = TimelineSelectionManager._widget_text(widget)
        length = len(text)
        lo = max(0, min(length, start))
        hi = max(0, min(length, end))
        if isinstance(widget, QTextEdit):
            cursor = widget.textCursor()
            cursor.setPosition(lo)
            cursor.setPosition(hi, QTextCursor.MoveMode.KeepAnchor)
            widget.setTextCursor(cursor)
        elif isinstance(widget, QLabel):
            a, b = (lo, hi) if lo <= hi else (hi, lo)
            widget.setSelection(a, b - a)

    def _char_index_at(self, widget: QWidget, vp_pos: QPoint) -> int:
        if isinstance(widget, QTextEdit):
            local = widget.viewport().mapFrom(self._viewport, vp_pos)
            local.setX(max(0, min(widget.viewport().width() - 1, local.x())))
            local.setY(max(0, min(widget.viewport().height() - 1, local.y())))
            return widget.cursorForPosition(local).position()
        text = self._widget_text(widget)
        local = widget.mapFrom(self._viewport, vp_pos)
        if local.y() < widget.height() // 2:
            return 0
        return len(text)

    def _widget_at_vp(self, vp_pos: QPoint, ordered: list[QWidget]) -> QWidget | None:
        if not ordered:
            return None
        for w in ordered:
            top_left = w.mapTo(self._viewport, QPoint(0, 0))
            if top_left.y() <= vp_pos.y() <= top_left.y() + w.height():
                return w
        # Clamp to nearest block vertically
        first_y = ordered[0].mapTo(self._viewport, QPoint(0, 0)).y()
        if vp_pos.y() < first_y:
            return ordered[0]
        for w in reversed(ordered):
            if vp_pos.y() >= w.mapTo(self._viewport, QPoint(0, 0)).y():
                return w
        return ordered[-1]

    def _resolve_owner(self, obj: QObject) -> QWidget | None:
        if isinstance(obj, QWidget):
            parent = obj.parentWidget()
            if isinstance(parent, QTextEdit) and parent.viewport() is obj:
                return parent
            if obj in self._watched:
                return obj
        return None

    def clear_selection(self) -> None:
        for w in self._ordered_widgets():
            self._clear_widget(w)
        self._cross_block = False

    def has_selection(self) -> bool:
        return any(bool(self._selected_text(w)) for w in self._ordered_widgets())

    def selected_text(self) -> str:
        parts = [txt for w in self._ordered_widgets() if (txt := self._selected_text(w))]
        return "\n\n".join(parts)

    def copy_selection(self) -> bool:
        text = self.selected_text()
        if not text:
            return False
        QApplication.clipboard().setText(text)
        return True

    def select_all(self) -> bool:
        ordered = self._ordered_widgets()
        if not ordered:
            return False
        for w in ordered:
            self._select_range(w, 0, len(self._widget_text(w)))
        self._cross_block = len(ordered) > 1
        return True

    def _update_drag(self, vp_pos: QPoint) -> None:
        ordered = self._ordered_widgets()
        if not ordered or self._anchor_widget not in ordered:
            return
        target = self._widget_at_vp(vp_pos, ordered)
        if target is None:
            return
        if target is not self._anchor_widget:
            self._cross_block = True
        if not self._cross_block:
            return

        anchor_idx = ordered.index(self._anchor_widget)
        target_idx = ordered.index(target)
        target_char = self._char_index_at(target, vp_pos)

        if anchor_idx == target_idx:
            for i, w in enumerate(ordered):
                if i == anchor_idx:
                    self._select_range(w, self._anchor_pos, target_char)
                else:
                    self._clear_widget(w)
        elif anchor_idx < target_idx:
            for i, w in enumerate(ordered):
                length = len(self._widget_text(w))
                if i < anchor_idx or i > target_idx:
                    self._clear_widget(w)
                elif i == anchor_idx:
                    self._select_range(w, self._anchor_pos, length)
                elif i == target_idx:
                    self._select_range(w, 0, target_char)
                else:
                    self._select_range(w, 0, length)
        else:
            for i, w in enumerate(ordered):
                length = len(self._widget_text(w))
                if i < target_idx or i > anchor_idx:
                    self._clear_widget(w)
                elif i == target_idx:
                    self._select_range(w, target_char, length)
                elif i == anchor_idx:
                    self._select_range(w, 0, self._anchor_pos)
                else:
                    self._select_range(w, 0, length)

    def _tick_autoscroll(self) -> None:
        if not self._dragging:
            self._autoscroll_timer.stop()
            return
        y = self._last_vp_pos.y()
        h = self._viewport.height()
        sb = self._scroll.verticalScrollBar()
        margin = 28
        if y < margin:
            sb.setValue(sb.value() - max(4, (margin - y) // 2))
            self._update_drag(self._last_vp_pos)
        elif y > h - margin:
            sb.setValue(sb.value() + max(4, (y - (h - margin)) // 2))
            self._update_drag(self._last_vp_pos)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        etype = event.type()
        if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            vp_pos = obj.mapTo(self._viewport, event.position().toPoint()) if isinstance(obj, QWidget) else QPoint()
            owner = self._resolve_owner(obj)
            ordered = self._ordered_widgets()
            # Clear prior selections in other blocks whenever starting a fresh press
            for w in ordered:
                if w is not owner:
                    self._clear_widget(w)
            self._cross_block = False
            if owner is not None:
                self._dragging = True
                self._anchor_widget = owner
                self._anchor_pos = self._char_index_at(owner, vp_pos)
                self._anchor_vp_y = vp_pos.y()
                self._last_vp_pos = vp_pos
            else:
                self._dragging = False
                self._anchor_widget = None
            return False

        if etype == QEvent.Type.MouseMove and self._dragging:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._dragging = False
                self._autoscroll_timer.stop()
                return False
            vp_pos = obj.mapTo(self._viewport, event.position().toPoint()) if isinstance(obj, QWidget) else self._last_vp_pos
            self._last_vp_pos = vp_pos
            self._update_drag(vp_pos)
            if self._cross_block:
                if not self._autoscroll_timer.isActive():
                    self._autoscroll_timer.start()
                return True
            return False

        if etype == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            was_cross = self._cross_block
            self._dragging = False
            self._autoscroll_timer.stop()
            return was_cross

        return False


class TaskCard(QFrame):
    """Collapsible inline task state, evidence, controls, and approval."""

    action_requested = pyqtSignal(str, str)
    approval_decided = pyqtSignal(str, bool)

    def __init__(self, model: TaskView) -> None:
        super().__init__()
        self.setObjectName("taskCard")
        self._model: TaskView | None = None
        self._theme = "dark"
        self._approval_decided = False
        layout = column(self, (0, 0, 0, 0))
        top = QWidget()
        top_layout = row(top, (13, 12, 13, 10), 10)
        self._glyph = Glyph("task", 19)
        top_layout.addWidget(self._glyph, 0, Qt.AlignmentFlag.AlignTop)
        headings = QWidget()
        heading_layout = column(headings, (0, 0, 0, 0), 2)
        self._title = label(size=13, weight=600, wrap=True)
        self._subtitle = label(size=11, tone="muted", wrap=True)
        heading_layout.addWidget(self._title)
        heading_layout.addWidget(self._subtitle)
        top_layout.addWidget(headings, 1)
        self._status = label(size=11, tone="muted")
        top_layout.addWidget(self._status, 0, Qt.AlignmentFlag.AlignTop)
        layout.addWidget(top)

        progress_row = QWidget()
        progress_layout = row(progress_row, (13, 0, 13, 0))
        self._progress = QProgressBar()
        self._progress.setAccessibleName(self.tr("Task progress"))
        self._progress.setFixedHeight(2)
        self._progress.setTextVisible(False)
        progress_layout.addWidget(self._progress)
        layout.addWidget(progress_row)

        current = QWidget()
        current_layout = row(current, (13, 6, 9, 6), 7)
        self._current_glyph = Glyph("circle", 13, "sub")
        current_layout.addWidget(self._current_glyph)
        self._current = ElidedLabel(size=11, tone="sub")
        current_layout.addWidget(self._current, 1)
        self._details_button = IconButton(
            "chevron", self.tr("View steps"), text=self.tr("View steps"), glyph_size=13,
        )
        self._details_button.setMinimumHeight(25)
        self._details_button.setCheckable(True)
        self._details_button.toggled.connect(self._toggle_details)
        current_layout.addWidget(self._details_button)
        layout.addWidget(current)

        self._steps = QWidget()
        self._steps.setObjectName("cardSection")
        self._steps_layout = column(self._steps, (13, 4, 13, 10), 2)
        self._steps.hide()
        layout.addWidget(self._steps)

        self._approval = QWidget()
        self._approval.setObjectName("cardSection")
        approval_layout = column(self._approval, (13, 11, 13, 11), 5)
        self._approval_title = label(size=12, weight=600, wrap=True)
        self._approval_desc = label(size=11, tone="muted", wrap=True, selectable=True)
        approval_layout.addWidget(self._approval_title)
        approval_layout.addWidget(self._approval_desc)
        approval_layout.addSpacing(6)
        buttons = QWidget()
        approval_buttons = row(buttons, (0, 0, 0, 0), 7)
        approval_buttons.addStretch(1)
        self._cancel = action_button(self.tr("Cancel"), "controlButton")
        self._cancel.clicked.connect(lambda: self._decide(False))
        approval_buttons.addWidget(self._cancel)
        self._approve = action_button(self.tr("Approve changes"), "primaryAction")
        self._approve.clicked.connect(lambda: self._decide(True))
        approval_buttons.addWidget(self._approve)
        approval_layout.addWidget(buttons)
        layout.addWidget(self._approval)

        self._controls = QWidget()
        self._controls.setObjectName("cardSection")
        controls = row(self._controls, (13, 8, 11, 8), 6)
        controls.addStretch(1)
        self._action_buttons = {}
        for action, glyph, text in (
            ("pause", "pause", self.tr("Pause")),
            ("resume", "play", self.tr("Resume")),
            ("stop", "stop", self.tr("Stop")),
            ("rerun", "rotate", self.tr("Run again")),
        ):
            role = "dangerButton" if action == "stop" else "controlButton"
            button = IconButton(glyph, text, text=text, role=role, glyph_size=13, tone="sub")
            button.setMinimumHeight(31)
            button.clicked.connect(lambda _checked, action=action: self._run_action(action))
            self._action_buttons[action] = button
            controls.addWidget(button)
        layout.addWidget(self._controls)
        self.update_model(model)

    @property
    def task_id(self) -> str:
        if self._model is None:
            return ""
        return self._model.id

    def update_model(self, model: TaskView) -> None:
        previous = self._model
        if previous == model:
            return
        self._model = model
        self.setAccessibleName(model.title or self.tr("Computer task"))
        self._glyph.name = model.icon_name
        self._glyph.set_theme(self._theme)
        self._title.setText(model.title)
        self._subtitle.setText(model.subtitle)
        self._subtitle.setVisible(bool(model.subtitle))
        self._status.setText(model.status)
        set_tone(self._status, "accent" if model.approval else model.status_tone)
        if model.approval is not None:
            glyph_name, glyph_tone = "warning", "accent"
        elif model.status_tone == "success":
            glyph_name, glyph_tone = "check", "success"
        elif model.status_tone == "danger":
            glyph_name, glyph_tone = "warning", "danger"
        else:
            glyph_name, glyph_tone = "circle", "sub"
        self._current_glyph.name = glyph_name
        self._current_glyph.tone = glyph_tone
        self._current_glyph.set_theme(self._theme)
        self._current.set_full_text(model.current_step)
        self._progress.setValue(model.progress)
        self._details_button.setVisible(bool(model.steps))
        self._steps.setVisible(bool(model.steps) and self._details_button.isChecked())
        if previous is None or previous.steps != model.steps:
            self._rebuild_steps(model.steps)
        if model.approval:
            if previous is None or previous.approval != model.approval:
                self._approval_decided = False
                self._approve.setEnabled(True)
                self._cancel.setEnabled(True)
            self._approval_title.setText(model.approval.title)
            self._approval_desc.setText(model.approval.description)
        self._approval.setVisible(model.approval is not None)
        for action, button in self._action_buttons.items():
            button.setVisible(action in model.actions)
        self._controls.setVisible(bool(model.actions) and model.approval is None)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        for glyph in self.findChildren(Glyph):
            glyph.set_theme(theme)
        for button in self.findChildren(IconButton):
            button.set_theme(theme)

    def _toggle_details(self, shown: bool) -> None:
        text = self.tr("Hide steps") if shown else self.tr("View steps")
        self._details_button.setText(text)
        self._details_button.setAccessibleName(text)
        self._details_button.setToolTip(text)
        self._details_button.set_glyph("chevron_up" if shown else "chevron")
        self._steps.setVisible(shown and bool(self._model and self._model.steps))

    def _rebuild_steps(self, steps: Sequence[StepView]) -> None:
        clear_layout(self._steps_layout)
        for step in steps:
            item = QWidget()
            item_layout = row(item, (0, 5, 0, 5), 8)
            glyph_name, tone = {
                "done": ("check", "success"),
                "failed": ("warning", "danger"),
                "current": ("circle", "text"),
            }.get(step.state, ("circle", "muted"))
            item_layout.addWidget(Glyph(glyph_name, 13, tone), 0, Qt.AlignmentFlag.AlignTop)
            detail = QWidget()
            detail_layout = column(detail, (0, 0, 0, 0), 3)
            text_tone = "text" if step.state == "current" else "muted"
            detail_layout.addWidget(label(step.text, size=11, tone=text_tone, wrap=True))
            if step.detail:
                detail_layout.addWidget(label(
                    step.detail, size=11, tone="muted", wrap=True, selectable=True
                ))
            item_layout.addWidget(detail, 1)
            if step.state == "current":
                item_layout.addWidget(
                    label(self.tr("Current"), size=10, tone="faint"), 0, Qt.AlignmentFlag.AlignTop
                )
            self._steps_layout.addWidget(item)
        self.set_theme(self._theme)

    def _run_action(self, action: str) -> None:
        if self._model and action in self._model.actions and self._model.approval is None:
            self.action_requested.emit(self._model.id, action)

    def _decide(self, approved: bool) -> None:
        if not self._model or not self._model.approval or self._approval_decided:
            return
        self._approval_decided = True
        self._approve.setEnabled(False)
        self._cancel.setEnabled(False)
        self.approval_decided.emit(self._model.approval.id, approved)

"""Native Qt components used by the reference desktop sidebar."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

try:
    from PyQt6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, QSize, QSizeF, Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QColor, QFont, QKeyEvent, QKeySequence, QPainter, QPen, QResizeEvent, QShortcut, QTextCursor, QTextOption,
    )
    from PyQt6.QtWidgets import (
        QApplication, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
    )
except ImportError:
    from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QPoint, QRectF, QSize, QSizeF, Qt, QTimer, Signal as pyqtSignal
    from PySide6.QtGui import (
        QColor, QFont, QKeyEvent, QKeySequence, QPainter, QPen, QResizeEvent, QShortcut, QTextCursor, QTextOption,
    )
    from PySide6.QtWidgets import (
        QApplication, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton,
        QScrollArea, QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
    )

from .acoustic_wave import AcousticWave, WAVE_STYLE_NAMES
from .desktop_theme import PALETTES, icon
from .ui_chips import make_ui_font


@dataclass(frozen=True)
class MessageView:
    """A plain-text user or assistant turn, optionally receiving streamed text."""

    role: str
    text: str
    streaming: bool = False


@dataclass(frozen=True)
class HistoryEntry:
    id: str
    title: str
    detail: str = ""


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
    ) -> None:
        super().__init__(text)
        self.glyph = glyph
        self._base_glyph_size = glyph_size
        self.glyph_size = glyph_size
        self.tone = tone
        self.active_tone = active_tone
        self._theme = "dark"
        self._base_fixed_w: int | None = None
        self._base_fixed_h: int | None = None
        self._base_min_h: int | None = None
        self.setObjectName(role)
        self.setAccessibleName(name)
        self.setToolTip(name)
        self.setIconSize(QSize(glyph_size, glyph_size))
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

    def _refresh_icon(self) -> None:
        tone = self.active_tone if self.active_tone and self.isChecked() else self.tone
        shade = PALETTES[self._theme].get(tone, tone)
        self.setIcon(icon(self.glyph, shade, self.glyph_size))


def action_button(text: str, role: str, minimum_height: int = 31) -> QPushButton:
    button = QPushButton(text)
    button.setObjectName(role)
    button.setProperty("_base_font_pt", 11.0)
    button.setProperty("_base_min_h", int(minimum_height))
    button.setFont(make_ui_font(11))
    button.setMinimumHeight(minimum_height)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    return button


class WaveSelector(QFrame):
    """Cycle through wave styles with a stationary preview of the current choice."""

    changed = pyqtSignal(int)
    _styles = tuple(WAVE_STYLE_NAMES)

    def __init__(self, wave: AcousticWave) -> None:
        super().__init__()
        self.setObjectName("waveSelect")
        self.setAccessibleName(self.tr("Synth wave"))
        self._wave = wave
        self._light_surface = False
        layout = row(self, (4, 4, 4, 4), 4)

        self._previous = IconButton("back", self.tr("Previous synth wave"), glyph_size=16)
        self._next = IconButton("arrow", self.tr("Next synth wave"), glyph_size=16)
        for button, key, offset in (
            (self._previous, Qt.Key.Key_Left, -1), (self._next, Qt.Key.Key_Right, 1),
        ):
            button.setFixedSize(36, 36)
            button.clicked.connect(lambda _checked, offset=offset: self._cycle(offset))
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(button.click)

        self._thumbnail = QWidget()
        self._thumbnail.setFixedSize(54, 54)
        details = QWidget()
        detail_layout = column(details, (0, 0, 0, 0), 2)
        self._name = ElidedLabel(size=12, weight=600)
        self._position = label(size=10, tone="muted")
        detail_layout.addStretch(1)
        detail_layout.addWidget(self._name)
        detail_layout.addWidget(self._position)
        detail_layout.addStretch(1)
        layout.addWidget(self._previous)
        layout.addWidget(self._thumbnail)
        layout.addWidget(details, 1)
        layout.addWidget(self._next)
        self.set_style(int(wave.style))

    def set_style(self, style: int) -> None:
        self._index = self._styles.index(style)
        self._name.set_full_text(self.tr(WAVE_STYLE_NAMES[style]))
        self._position.setText(self.tr("{0} of {1}").format(self._index + 1, len(self._styles)))
        self.update()

    def set_theme(self, theme: str) -> None:
        self._light_surface = theme == "light"
        self.update()

    def _cycle(self, offset: int) -> None:
        index = (self._index + offset) % len(self._styles)
        self.changed.emit(int(self._styles[index]))

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        self._wave.render_in_rect(
            painter, QRectF(self._thumbnail.geometry()), light_surface=self._light_surface, reduced_motion=True,
        )


class VoiceOrb(QPushButton):
    def __init__(self, wave: AcousticWave) -> None:
        super().__init__()
        self._wave = wave
        self._light_surface = False
        self._reduced_motion = False
        self._frame_clock = QElapsedTimer()
        self._animation = QTimer(self)
        self._animation.setInterval(16)
        self._animation.timeout.connect(self._tick)
        self.setObjectName("voiceOrb")
        self.setAccessibleName(self.tr("Start voice input"))
        self.setToolTip(self.tr("Speak to Friday"))
        self._base_size = 69
        self.setFixedSize(self._base_size, self._base_size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

    def set_scale(self, factor: float) -> None:
        size = max(44, int(round(self._base_size * factor)))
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
        self._wave.set_pointer(0.0, 0.0, False)
        super().hideEvent(event)

    def closeEvent(self, event) -> None:
        self._animation.stop()
        self._wave.set_pointer(0.0, 0.0, False)
        super().closeEvent(event)

    def mouseMoveEvent(self, event) -> None:
        position = event.position() - QRectF(self.rect()).center()
        self._wave.set_pointer(math.atan2(position.y(), position.x()), 0.0, True)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self._wave.set_pointer(0.0, 0.0, False)
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        self._wave.render_in_rect(
            painter, QRectF(self.rect()), light_surface=self._light_surface, reduced_motion=self._reduced_motion,
        )


class DraftEdit(QTextEdit):
    """Single multiline composer with chat-style Return and Shift+Return."""

    MIN_HEIGHT = 43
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
        self._min_height = max(32, int(round(self.MIN_HEIGHT * factor)))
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
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = "#92b1fd" if self.hasFocus() else "#636363"
        track = "#6482be" if self.isChecked() else "#4b4b4b"
        painter.setPen(QPen(QColor(outline), 1))
        painter.setBrush(QColor(track))
        painter.drawRoundedRect(QRectF(1, 1, 38, 22), 11, 11)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#ffffff"))
        x = 21 if self.isChecked() else 5
        painter.drawEllipse(QRectF(x, 5, 14, 14))


class SelectableText(QTextEdit):
    """Frameless, read-only, auto-sizing text block with exact character selection."""

    def __init__(self, *, object_name: str = "assistantMessage", size: int = 13) -> None:
        super().__init__()
        self.setObjectName(object_name)
        self.setProperty("_base_font_pt", float(size))
        self.setFont(make_ui_font(size))
        self.setReadOnly(True)
        self.setAcceptRichText(False)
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

    def setText(self, text: str) -> None:
        if text != self.toPlainText():
            self.setPlainText(text)

    def refit_height(self) -> None:
        self.document().setDefaultFont(self.font())
        self.document().adjustSize()
        self._fit_height(self.document().size())

    def _fit_height(self, size: QSizeF) -> None:
        height = max(1, int(math.ceil(size.height())))
        if self.height() != height:
            self.setFixedHeight(height)


class AssistantTurn(QWidget):
    """Assistant reply with copy confirmation and a slot for an associated task card."""

    def __init__(self, message: MessageView) -> None:
        super().__init__()
        layout = row(self, (0, 0, 0, 0), 10)
        layout.addWidget(Glyph("star", 17, "text", 24), 0, Qt.AlignmentFlag.AlignTop)
        self.body = QWidget()
        body_layout = column(self.body, (0, 0, 0, 0))
        self.message = SelectableText(object_name="assistantMessage", size=13)
        body_layout.addWidget(self.message)
        body_layout.addSpacing(6)
        self.copy = IconButton("copy", self.tr("Copy reply"), text=self.tr("Copy"), glyph_size=13)
        self.copy.setFixedHeight(25)
        self.copy.clicked.connect(self._copy_text)
        self._copy_reset = QTimer(self)
        self._copy_reset.setSingleShot(True)
        self._copy_reset.timeout.connect(self._restore_copy_label)
        body_layout.addWidget(self.copy, 0, Qt.AlignmentFlag.AlignLeft)
        self.task_slot = QWidget()
        self.task_layout = column(self.task_slot, (0, 10, 0, 0))
        self.task_slot.hide()
        body_layout.addWidget(self.task_slot)
        layout.addWidget(self.body, 1)
        self.set_message(message)

    def set_message(self, message: MessageView) -> None:
        self.message.setText(message.text)
        self.message.setVisible(bool(message.text))
        self.copy.setVisible(bool(message.text) and not message.streaming)

    def _copy_text(self) -> None:
        QApplication.clipboard().setText(self.message.text())
        self.copy.setText(self.tr("Copied"))
        self.copy.set_glyph("check")
        self._copy_reset.start(1500)

    def _restore_copy_label(self) -> None:
        self.copy.setText(self.tr("Copy"))
        self.copy.set_glyph("copy")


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

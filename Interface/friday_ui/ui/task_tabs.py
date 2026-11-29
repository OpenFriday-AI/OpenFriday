"""
Task tab strip and active task progress card widgets for Friday AI Desktop Assistant.

Provides:
- ``PinnableTaskTabs``: Compact 28px horizontally scrollable pill tab strip with
  status indicators, elided titles, vector pin/close controls, and "+ New" button.
- ``CurrentTaskCard``: Glassmorphic active task summary card with step/elapsed
  metadata pill, pin toggle, 2-line wrapped/elided title, optional target context
  pill, and 60 FPS interpolated gradient progress bar with specular shimmer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

try:
    from PyQt6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, pyqtSignal
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetrics,
        QLinearGradient,
        QMouseEvent,
        QPainter,
        QPainterPath,
        QPaintEvent,
        QPen,
        QRadialGradient,
        QTextLayout,
        QTextOption,
        QWheelEvent,
    )
    from PyQt6.QtWidgets import QSizePolicy, QToolTip, QWidget
except ImportError:
    from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal as pyqtSignal
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetrics,
        QLinearGradient,
        QMouseEvent,
        QPainter,
        QPainterPath,
        QPaintEvent,
        QPen,
        QRadialGradient,
        QTextLayout,
        QTextOption,
        QWheelEvent,
    )
    from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..core.task_model import SubTaskStatus, TaskSession
from .ui_chips import (
    classify_chip_kind,
    draw_file_chip,
    format_elapsed,
    make_mono_font,
    make_ui_font,
    smart_short_path,
)


def _default_tokens() -> Dict[str, QColor]:
    """Return fallback OLED monochrome tokens matching ThemeBridge.get_sidebar_tokens."""
    return {
        "bg_gutter": QColor(10, 10, 10),
        "bg_canvas": QColor(13, 13, 13),
        "bg_top": QColor(13, 13, 13),
        "bg_bottom": QColor(13, 13, 13),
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


def _default_strings() -> Dict[str, str]:
    """Return fallback English UI strings for task widgets."""
    return {
        "current_task": "Current Task",
        "no_active_task": "Ready for your next command",
        "new_task": "+ New",
        "pin_task": "Pin task",
        "unpin_task": "Unpin task",
        "close_task": "Close task",
        "target_prefix": "Target",
    }


def _merge_tokens(tokens: Optional[Dict[str, QColor]]) -> Dict[str, QColor]:
    """Merge caller-supplied tokens over safe defaults."""
    merged = _default_tokens()
    if tokens:
        for key, value in tokens.items():
            if isinstance(value, QColor):
                merged[key] = QColor(value)
    return merged


def _make_font(pixel_size: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Create a crisp sans-serif UI font at a fixed pixel size."""
    return make_ui_font(pixel_size, weight)


def _truncate_title(title: str, max_chars: int = 15) -> str:
    """Collapse whitespace and elide text to at most ``max_chars`` characters."""
    cleaned = " ".join((title or "").split())
    if not cleaned:
        return "Untitled"
    if len(cleaned) <= max_chars:
        return cleaned
    cutoff = max(1, max_chars - 3)
    return cleaned[:cutoff].rstrip() + "..."


def _with_alpha(color: QColor, alpha: int) -> QColor:
    """Return a copy of ``color`` with clamped 0..255 alpha."""
    copy = QColor(color)
    copy.setAlpha(max(0, min(255, alpha)))
    return copy


def _lerp_color(start: QColor, end: QColor, t: float) -> QColor:
    """Linearly interpolate between two QColors."""
    clamped = max(0.0, min(1.0, t))
    return QColor(
        int(round(start.red() + (end.red() - start.red()) * clamped)),
        int(round(start.green() + (end.green() - start.green()) * clamped)),
        int(round(start.blue() + (end.blue() - start.blue()) * clamped)),
        int(round(start.alpha() + (end.alpha() - start.alpha()) * clamped)),
    )


def _draw_pin_icon(
    painter: QPainter,
    rect: QRectF,
    color: QColor,
    filled: bool,
) -> None:
    """Draw a clean tilted pushpin vector icon inside ``rect``."""
    painter.save()
    painter.translate(rect.center())
    painter.rotate(38.0)

    scale = min(rect.width(), rect.height()) / 12.0
    painter.scale(scale, scale)

    head = QPainterPath()
    head.moveTo(-2.4, -4.0)
    head.lineTo(2.4, -4.0)
    head.lineTo(1.7, -1.3)
    head.lineTo(3.1, 0.2)
    head.lineTo(-3.1, 0.2)
    head.lineTo(-1.7, -1.3)
    head.closeSubpath()

    pen = QPen(color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QBrush(color) if filled else Qt.BrushStyle.NoBrush)
    painter.drawPath(head)

    # Needle stem
    painter.drawLine(QPointF(0.0, 0.4), QPointF(0.0, 4.4))
    painter.restore()


def _draw_close_icon(painter: QPainter, rect: QRectF, color: QColor) -> None:
    """Draw a crisp vector 'x' close icon centered in ``rect``."""
    painter.save()
    cx = rect.center().x()
    cy = rect.center().y()
    half = min(rect.width(), rect.height()) * 0.28
    pen = QPen(color, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawLine(QPointF(cx - half, cy - half), QPointF(cx + half, cy + half))
    painter.drawLine(QPointF(cx + half, cy - half), QPointF(cx - half, cy + half))
    painter.restore()


def _draw_target_icon(painter: QPainter, rect: QRectF, color: QColor) -> None:
    """Draw a small vector crosshair/target icon inside ``rect``."""
    painter.save()
    center = rect.center()
    radius = min(rect.width(), rect.height()) * 0.34
    pen = QPen(color, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(center, radius, radius)
    painter.setBrush(QBrush(color))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(center, radius * 0.36, radius * 0.36)
    painter.restore()


@dataclass
class _TabRects:
    """Computed geometry and hit targets for a single mini-tab in content space."""

    task: TaskSession
    pill_rect: QRectF
    dot_center: QPointF
    text_rect: QRectF
    pin_rect: Optional[QRectF]
    close_rect: Optional[QRectF]
    display_title: str


class PinnableTaskTabs(QWidget):
    """Compact 28px horizontally scrollable strip of pinnable task mini-tabs."""

    task_selected = pyqtSignal(str)
    task_pin_toggled = pyqtSignal(str)
    task_closed = pyqtSignal(str)
    new_task_requested = pyqtSignal()

    STRIP_HEIGHT = 30
    PILL_HEIGHT = 26
    PILL_RADIUS = 6.0
    PILL_GAP = 6.0
    MIN_PILL_WIDTH = 80.0
    MAX_PILL_WIDTH = 188.0
    MAX_TITLE_CHARS = 22
    NEW_BTN_GAP = 6.0
    DRAG_THRESHOLD = 5.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(self.STRIP_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

        self._tasks: List[TaskSession] = []
        self._active_task_id: Optional[str] = None
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._strings: Dict[str, str] = _default_strings()

        self._tab_font = make_ui_font(12, QFont.Weight.Medium)
        self._new_font = make_ui_font(12, QFont.Weight.Medium)

        # Animation & interaction state
        self._pulse_phase: float = 0.0
        self._active_blend: Dict[str, float] = {}
        self._highlight_x: float = 0.0
        self._highlight_w: float = 0.0
        self._highlight_initialized: bool = False

        self._scroll_x: float = 0.0
        self._max_scroll_x: float = 0.0

        self._hovered_task_id: Optional[str] = None
        self._hovered_zone: str = ""  # "tab", "pin", "close", "new"
        self._pressing: bool = False
        self._dragging: bool = False
        self._press_pos: QPointF = QPointF()
        self._drag_start_scroll: float = 0.0

        self._tab_rects: List[_TabRects] = []
        self._new_btn_rect: QRectF = QRectF()
        self._tabs_viewport: QRectF = QRectF()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_tasks(self, tasks: List[TaskSession], active_task_id: Optional[str]) -> None:
        """Replace displayed task sessions and active selection."""
        self._tasks = list(tasks or [])
        prev_active = self._active_task_id
        self._active_task_id = active_task_id

        valid_ids = {t.task_id for t in self._tasks}
        self._active_blend = {
            tid: val for tid, val in self._active_blend.items() if tid in valid_ids
        }
        for task in self._tasks:
            if task.task_id not in self._active_blend:
                self._active_blend[task.task_id] = (
                    1.0 if task.task_id == self._active_task_id else 0.0
                )

        if self._hovered_task_id not in valid_ids:
            self._hovered_task_id = None
            if self._hovered_zone in ("tab", "pin", "close"):
                self._hovered_zone = ""

        self._recompute_layout()
        if self._active_task_id and self._active_task_id != prev_active:
            self._ensure_active_visible()
        self.update()

    def set_strings(self, strings: Dict[str, str]) -> None:
        """Update localized UI strings."""
        merged = _default_strings()
        if strings:
            merged.update(strings)
        self._strings = merged
        self._recompute_layout()
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        """Update theme color tokens."""
        self._tokens = _merge_tokens(tokens)
        self.update()

    def tick(self, dt: float) -> None:
        """Advance pulse phase for running/active dot and smooth active highlight."""
        clamped_dt = max(0.0, min(0.1, float(dt)))
        if clamped_dt <= 0.0:
            return

        needs_repaint = False
        has_running = any(task.status == "running" for task in self._tasks)
        if has_running:
            self._pulse_phase = (self._pulse_phase + clamped_dt * 3.8) % (2.0 * math.pi)
            needs_repaint = True

        # Smooth per-tab active blend
        alpha = 1.0 - math.exp(-16.0 * clamped_dt)
        for task in self._tasks:
            target = 1.0 if task.task_id == self._active_task_id else 0.0
            current = self._active_blend.get(task.task_id, 0.0)
            diff = target - current
            if abs(diff) > 0.004:
                self._active_blend[task.task_id] = current + diff * alpha
                needs_repaint = True
            elif current != target:
                self._active_blend[task.task_id] = target
                needs_repaint = True

        # Smooth sliding active highlight pill geometry
        active_layout = self._find_layout(self._active_task_id)
        if active_layout is not None:
            tx = active_layout.pill_rect.x()
            tw = active_layout.pill_rect.width()
            if not self._highlight_initialized:
                self._highlight_x = tx
                self._highlight_w = tw
                self._highlight_initialized = True
                needs_repaint = True
            else:
                dx = tx - self._highlight_x
                dw = tw - self._highlight_w
                if abs(dx) > 0.25 or abs(dw) > 0.25:
                    self._highlight_x += dx * alpha
                    self._highlight_w += dw * alpha
                    needs_repaint = True
                elif self._highlight_x != tx or self._highlight_w != tw:
                    self._highlight_x = tx
                    self._highlight_w = tw
                    needs_repaint = True
        else:
            self._highlight_initialized = False

        if needs_repaint:
            self.update()

    # ------------------------------------------------------------------
    # Qt overrides & layout
    # ------------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(320, self.STRIP_HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, self.STRIP_HEIGHT)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._recompute_layout()

    def _find_layout(self, task_id: Optional[str]) -> Optional[_TabRects]:
        if not task_id:
            return None
        for item in self._tab_rects:
            if item.task.task_id == task_id:
                return item
        return None

    def _can_close_task(self, task: TaskSession) -> bool:
        return len(self._tasks) > 1 or not task.is_pinned

    def _recompute_layout(self) -> None:
        width = max(1.0, float(self.width()))
        top_y = (self.STRIP_HEIGHT - self.PILL_HEIGHT) * 0.5

        new_label = self._strings.get("new_task", "+ New")
        new_fm = QFontMetrics(self._new_font)
        new_w = max(48.0, float(new_fm.horizontalAdvance(new_label)) + 18.0)
        self._new_btn_rect = QRectF(
            max(0.0, width - new_w),
            top_y,
            new_w,
            float(self.PILL_HEIGHT),
        )

        viewport_w = max(0.0, self._new_btn_rect.left() - self.NEW_BTN_GAP)
        self._tabs_viewport = QRectF(0.0, 0.0, viewport_w, float(self.STRIP_HEIGHT))

        tab_fm = QFontMetrics(self._tab_font)
        layouts: List[_TabRects] = []
        cursor_x = 0.0
        total_tabs = len(self._tasks)

        for task in self._tasks:
            is_hovered = task.task_id == self._hovered_task_id
            show_pin = task.is_pinned or is_hovered
            show_close = is_hovered and (total_tabs > 1 or not task.is_pinned)

            display_title = _truncate_title(task.title, self.MAX_TITLE_CHARS)
            text_w = float(tab_fm.horizontalAdvance(display_title))

            left_pad = 9.0
            dot_d = 6.0
            dot_gap = 6.0
            right_pad = 9.0
            pin_slot = 15.0 if show_pin else 0.0
            close_slot = 15.0 if show_close else 0.0
            trail_gap = 4.0 if (show_pin or show_close) else 0.0

            pill_w = (
                left_pad
                + dot_d
                + dot_gap
                + text_w
                + trail_gap
                + pin_slot
                + close_slot
                + right_pad
            )
            pill_w = max(self.MIN_PILL_WIDTH, min(self.MAX_PILL_WIDTH, pill_w))
            pill_rect = QRectF(cursor_x, top_y, pill_w, float(self.PILL_HEIGHT))

            dot_center = QPointF(cursor_x + left_pad + dot_d * 0.5, top_y + self.PILL_HEIGHT * 0.5)

            right_cursor = pill_rect.right() - right_pad + 2.0
            close_rect: Optional[QRectF] = None
            pin_rect: Optional[QRectF] = None
            if show_close:
                close_rect = QRectF(right_cursor - 14.0, top_y + (self.PILL_HEIGHT - 14.0) * 0.5, 14.0, 14.0)
                right_cursor = close_rect.left() - 1.0
            if show_pin:
                pin_rect = QRectF(right_cursor - 14.0, top_y + (self.PILL_HEIGHT - 14.0) * 0.5, 14.0, 14.0)
                right_cursor = pin_rect.left() - 2.0

            text_left = dot_center.x() + dot_d * 0.5 + dot_gap
            text_right = min(pill_rect.right() - right_pad, right_cursor)
            text_rect = QRectF(text_left, top_y, max(12.0, text_right - text_left), float(self.PILL_HEIGHT))
            elided = tab_fm.elidedText(display_title, Qt.TextElideMode.ElideRight, int(text_rect.width()))

            layouts.append(
                _TabRects(
                    task=task,
                    pill_rect=pill_rect,
                    dot_center=dot_center,
                    text_rect=text_rect,
                    pin_rect=pin_rect,
                    close_rect=close_rect,
                    display_title=elided,
                )
            )
            cursor_x += pill_w + self.PILL_GAP

        self._tab_rects = layouts
        content_w = max(0.0, cursor_x - self.PILL_GAP) if layouts else 0.0
        self._max_scroll_x = max(0.0, content_w - viewport_w)
        self._scroll_x = max(0.0, min(self._max_scroll_x, self._scroll_x))

        active_layout = self._find_layout(self._active_task_id)
        if active_layout is not None and not self._highlight_initialized:
            self._highlight_x = active_layout.pill_rect.x()
            self._highlight_w = active_layout.pill_rect.width()
            self._highlight_initialized = True

    def _ensure_active_visible(self) -> None:
        active_layout = self._find_layout(self._active_task_id)
        if active_layout is None or self._tabs_viewport.width() <= 0.0:
            return
        left = active_layout.pill_rect.left()
        right = active_layout.pill_rect.right()
        vp_w = self._tabs_viewport.width()
        if left < self._scroll_x:
            self._scroll_x = max(0.0, left)
        elif right > self._scroll_x + vp_w:
            self._scroll_x = min(self._max_scroll_x, right - vp_w)

    # ------------------------------------------------------------------
    # Hit testing & events
    # ------------------------------------------------------------------

    def _hit_test(self, pos: QPointF) -> Tuple[Optional[str], str]:
        """Return ``(task_id, zone)`` where zone is 'new', 'pin', 'close', 'tab', or ''."""
        if self._new_btn_rect.contains(pos):
            return None, "new"

        if not self._tabs_viewport.contains(pos):
            return None, ""

        content_pos = QPointF(pos.x() + self._scroll_x, pos.y())
        for item in self._tab_rects:
            if not item.pill_rect.contains(content_pos):
                continue
            if item.close_rect is not None and item.close_rect.adjusted(-2, -2, 2, 2).contains(content_pos):
                return item.task.task_id, "close"
            if item.pin_rect is not None and item.pin_rect.adjusted(-2, -2, 2, 2).contains(content_pos):
                return item.task.task_id, "pin"
            return item.task.task_id, "tab"

        return None, ""

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._pressing:
            dx = pos.x() - self._press_pos.x()
            if not self._dragging and abs(dx) >= self.DRAG_THRESHOLD and self._max_scroll_x > 0.0:
                self._dragging = True
            if self._dragging:
                new_scroll = self._drag_start_scroll - dx
                self._scroll_x = max(0.0, min(self._max_scroll_x, new_scroll))
                self.update()
                return

        task_id, zone = self._hit_test(pos)
        if task_id != self._hovered_task_id or zone != self._hovered_zone:
            prev_task = self._hovered_task_id
            self._hovered_task_id = task_id
            self._hovered_zone = zone
            if prev_task != task_id:
                self._recompute_layout()
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if zone
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        if self._hovered_task_id is not None or self._hovered_zone:
            self._hovered_task_id = None
            self._hovered_zone = ""
            self._recompute_layout()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._pressing = True
        self._dragging = False
        self._press_pos = event.position()
        self._drag_start_scroll = self._scroll_x
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return

        was_dragging = self._dragging
        self._pressing = False
        self._dragging = False
        if was_dragging:
            event.accept()
            return

        task_id, zone = self._hit_test(event.position())
        if zone == "new":
            self.new_task_requested.emit()
        elif task_id is not None:
            if zone == "pin":
                self.task_pin_toggled.emit(task_id)
            elif zone == "close":
                self.task_closed.emit(task_id)
            elif zone == "tab":
                self.task_selected.emit(task_id)
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._max_scroll_x <= 0.0:
            super().wheelEvent(event)
            return

        delta = event.angleDelta().x()
        if delta == 0:
            delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return

        step = (delta / 120.0) * 44.0
        new_scroll = max(0.0, min(self._max_scroll_x, self._scroll_x - step))
        if new_scroll != self._scroll_x:
            self._scroll_x = new_scroll
            self.update()
        event.accept()

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            pos = QPointF(event.pos())
            task_id, zone = self._hit_test(pos)
            tip = ""
            if zone == "new":
                tip = self._strings.get("new_task", "+ New").lstrip("+ ").strip() or "New task"
            elif task_id is not None:
                layout = self._find_layout(task_id)
                if layout is not None:
                    if zone == "pin":
                        tip = (
                            self._strings.get("unpin_task", "Unpin task")
                            if layout.task.is_pinned
                            else self._strings.get("pin_task", "Pin task")
                        )
                    elif zone == "close":
                        tip = self._strings.get("close_task", "Close task")
                    else:
                        tip = layout.task.title
            if tip:
                QToolTip.showText(event.globalPos(), tip, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _status_dot_color(self, status: str) -> QColor:
        normalized = (status or "idle").strip().lower()
        if normalized == "running":
            return self._tokens.get("text_wordmark", QColor(229, 229, 229))
        if normalized == "done":
            return self._tokens.get("check_done", QColor(163, 163, 163))
        if normalized in ("failed", "blocked", "cancelled"):
            return self._tokens.get("text_muted", QColor(115, 115, 115))
        return self._tokens.get("text_muted", QColor(115, 115, 115))

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        # Paint horizontally scrollable tab pills inside viewport
        painter.save()
        painter.setClipRect(self._tabs_viewport)
        painter.translate(-self._scroll_x, 0.0)

        # Sliding matte active highlight behind tabs
        if self._highlight_initialized and self._highlight_w > 0.0:
            top_y = (self.STRIP_HEIGHT - self.PILL_HEIGHT) * 0.5
            hl_rect = QRectF(
                self._highlight_x,
                top_y,
                self._highlight_w,
                float(self.PILL_HEIGHT),
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(self._tokens["tab_active_bg"]))
            painter.drawRoundedRect(hl_rect, self.PILL_RADIUS, self.PILL_RADIUS)

        for item in self._tab_rects:
            self._paint_tab_pill(painter, item)

        painter.restore()

        # Subtle edge fade when scrollable content extends past right edge of viewport
        if self._max_scroll_x > 0.0 and self._scroll_x < self._max_scroll_x - 1.0:
            fade_w = 14.0
            fade_rect = QRectF(
                max(0.0, self._tabs_viewport.right() - fade_w),
                0.0,
                fade_w,
                float(self.STRIP_HEIGHT),
            )
            fade_grad = QLinearGradient(fade_rect.left(), 0.0, fade_rect.right(), 0.0)
            base_bg = self._tokens["bg_top"]
            fade_grad.setColorAt(0.0, _with_alpha(base_bg, 0))
            fade_grad.setColorAt(1.0, _with_alpha(base_bg, 220))
            painter.fillRect(fade_rect, fade_grad)

        self._paint_new_button(painter)

    def _paint_tab_pill(self, painter: QPainter, item: _TabRects) -> None:
        task = item.task
        is_hovered = task.task_id == self._hovered_task_id
        blend = self._active_blend.get(task.task_id, 1.0 if task.task_id == self._active_task_id else 0.0)

        inactive_bg = _with_alpha(self._tokens["card_bg"], 120)
        base_bg = self._tokens["card_hover_bg"] if is_hovered else inactive_bg
        if blend > 0.5:
            base_bg = self._tokens["tab_active_bg"]

        border_col = _lerp_color(
            self._tokens["card_border"],
            _with_alpha(self._tokens["text_primary"], 42),
            blend,
        )
        if is_hovered and blend < 0.5:
            border_col = _with_alpha(self._tokens["text_secondary"], 48)

        painter.setPen(QPen(border_col, 1.0))
        painter.setBrush(QBrush(base_bg))
        painter.drawRoundedRect(
            item.pill_rect.adjusted(0.5, 0.5, -0.5, -0.5),
            self.PILL_RADIUS,
            self.PILL_RADIUS,
        )

        # Status dot (subtle pulsing amber when running)
        dot_color = self._status_dot_color(task.status)
        if task.status == "running":
            pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
            glow_r = 4.6 + 1.4 * pulse
            glow = QRadialGradient(item.dot_center, glow_r)
            glow.setColorAt(0.0, _with_alpha(dot_color, int(85 + 55 * pulse)))
            glow.setColorAt(1.0, _with_alpha(dot_color, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(glow))
            painter.drawEllipse(item.dot_center, glow_r, glow_r)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(dot_color))
        painter.drawEllipse(item.dot_center, 2.7, 2.7)

        # Elided tab title
        text_color = _lerp_color(
            self._tokens["text_muted"],
            self._tokens["text_primary"],
            max(blend, 0.65 if is_hovered else 0.0),
        )
        painter.setFont(self._tab_font)
        painter.setPen(QPen(text_color))
        painter.drawText(
            item.text_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            item.display_title,
        )

        # Pin icon (monochrome highlight when pinned, subtle outline on hover)
        if item.pin_rect is not None:
            pin_hovered = is_hovered and self._hovered_zone == "pin"
            if task.is_pinned:
                pin_color = self._tokens.get("text_wordmark", QColor(229, 229, 229))
            elif pin_hovered:
                pin_color = self._tokens["text_primary"]
            else:
                pin_color = _with_alpha(self._tokens["text_muted"], 180)
            _draw_pin_icon(painter, item.pin_rect, pin_color, filled=task.is_pinned)

        # Close 'x' icon on hover
        if item.close_rect is not None:
            close_hovered = is_hovered and self._hovered_zone == "close"
            close_color = (
                self._tokens["text_primary"]
                if close_hovered
                else self._tokens["text_muted"]
            )
            _draw_close_icon(painter, item.close_rect, close_color)

    def _paint_new_button(self, painter: QPainter) -> None:
        hovered = self._hovered_zone == "new"
        fill = self._tokens["card_hover_bg"] if hovered else self._tokens["card_bg"]
        border = (
            _with_alpha(self._tokens["text_primary"], 48)
            if hovered
            else self._tokens["card_border"]
        )
        text_col = self._tokens["text_primary"] if hovered else self._tokens["text_secondary"]

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(
            self._new_btn_rect.adjusted(0.5, 0.5, -0.5, -0.5),
            self.PILL_RADIUS,
            self.PILL_RADIUS,
        )

        painter.setFont(self._new_font)
        painter.setPen(QPen(text_col))
        painter.drawText(
            self._new_btn_rect,
            Qt.AlignmentFlag.AlignCenter,
            self._strings.get("new_task", "+ New"),
        )


class CurrentTaskCard(QWidget):
    """OLED monochrome summary card for the active task with bracketed title and hairline progress."""

    pin_toggled = pyqtSignal()

    CARD_RADIUS = 8.0
    PAD_X = 16.0
    PAD_Y = 16.0
    TRACK_HEIGHT = 3.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

        self._task: Optional[TaskSession] = None
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._strings: Dict[str, str] = _default_strings()

        # Fonts
        self._header_font = make_ui_font(12, QFont.Weight.Medium, letter_spacing_px=-0.12)
        self._badge_font = make_mono_font(10, QFont.Weight.Medium)
        self._meta_font = make_mono_font(11, QFont.Weight.Normal)
        self._title_font = make_mono_font(13, QFont.Weight.Normal)
        self._pill_font = make_mono_font(11, QFont.Weight.Normal)
        self._pct_font = make_mono_font(12, QFont.Weight.Medium)

        # 60 FPS animation state
        self._display_progress: float = 0.0
        self._target_progress: float = 0.0
        self._shimmer_phase: float = 0.0
        self._pin_hover: bool = False
        self._pin_rect: QRectF = QRectF()

        self._update_card_height()

    @property
    def display_progress(self) -> float:
        """Current interpolated progress percentage (0..100)."""
        return self._display_progress

    @property
    def target_progress(self) -> float:
        """Target progress percentage (0..100)."""
        return self._target_progress

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_task(self, task: Optional[TaskSession]) -> None:
        """Bind a TaskSession (or None for idle state) to the card."""
        prev_task = self._task
        self._task = task

        if task is None:
            self._target_progress = 0.0
            if prev_task is None:
                self._display_progress = 0.0
        else:
            clamped = max(0.0, min(100.0, float(task.progress_pct)))
            self._target_progress = clamped
            if prev_task is None:
                self._display_progress = clamped

        self._update_card_height()
        self.updateGeometry()
        self.update()

    def set_strings(self, strings: Dict[str, str]) -> None:
        """Update localized UI strings."""
        merged = _default_strings()
        if strings:
            merged.update(strings)
        self._strings = merged
        self._update_card_height()
        self.updateGeometry()
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        """Update theme color tokens."""
        self._tokens = _merge_tokens(tokens)
        self.update()

    def tick(self, dt: float) -> None:
        """Smoothly interpolate display_progress and advance active shimmer phase."""
        clamped_dt = max(0.0, min(0.1, float(dt)))
        if clamped_dt <= 0.0:
            return

        needs_repaint = False
        diff = self._target_progress - self._display_progress
        if abs(diff) > 0.05:
            alpha = 1.0 - math.exp(-10.0 * clamped_dt)
            self._display_progress += diff * alpha
            needs_repaint = True
        elif self._display_progress != self._target_progress:
            self._display_progress = self._target_progress
            needs_repaint = True

        if self._task is not None and self._task.status == "running":
            self._shimmer_phase = (self._shimmer_phase + clamped_dt * 0.85) % 1.0
            needs_repaint = True

        if needs_repaint:
            self.update()

    # ------------------------------------------------------------------
    # Layout & Sizing
    # ------------------------------------------------------------------

    def _collect_reference_chips(self) -> List[Tuple[str, str]]:
        """Collect up to 3 concise file/target reference chips for the active task."""
        if self._task is None:
            return []
        chips: List[Tuple[str, str]] = []
        seen: set[str] = set()

        def _add_ref(raw: str) -> None:
            clean = " ".join((raw or "").split()).strip("`")
            if not clean:
                return
            kind = classify_chip_kind(clean)
            label = smart_short_path(clean) if kind == "file" else clean
            if label and label not in seen:
                seen.add(label)
                chips.append((label, kind))

        ctx = self._task.context
        if ctx is not None:
            if ctx.target_file:
                _add_ref(ctx.target_file)
            elif ctx.target_app:
                _add_ref(ctx.target_app)
            elif ctx.active_window and ctx.active_window.strip() != "Desktop":
                _add_ref(ctx.active_window)

        for step in self._task.tool_steps:
            if len(chips) >= 3:
                break
            detail = (step.detail or "").strip()
            if detail and classify_chip_kind(detail) == "file":
                _add_ref(detail)

        return chips[:3]

    def _target_context_text(self) -> str:
        if self._task is None:
            return ""
        ctx = self._task.context
        target = (ctx.target_file or ctx.target_app or "").strip()
        if not target and ctx.active_window and ctx.active_window.strip() != "Desktop":
            target = ctx.active_window.strip()
        if not target:
            return ""
        prefix = self._strings.get("target_prefix", "Target")
        return f"{prefix}: {target}"

    def _header_status_text(self) -> Tuple[str, QColor]:
        label = self._strings.get("current_task", "Current Task")
        color = self._tokens.get("icon_muted", self._tokens["text_muted"])
        return label, color

    def _phase_badge_text(self) -> str:
        """Return uppercase monochrome phase / active specialist subagent badge label."""
        if self._task is None:
            return ""
        phase = (getattr(self._task, "phase", "") or "").strip().lower()
        status = (self._task.status or "").strip().lower()
        sub_name = (getattr(self._task, "active_subagent_name", "") or "").strip()
        pending_approval = getattr(self._task, "pending_approval", None)

        if pending_approval is not None or phase == "awaiting_approval":
            return self._strings.get("phase_awaiting_approval", "Approval required").upper()
        if phase == "blocked" or status == "blocked":
            return self._strings.get("phase_blocked", "Blocked").upper()
        if phase == "cancelled" or status == "cancelled":
            return self._strings.get("phase_cancelled", "Cancelled").upper()
        if phase == "planning":
            return self._strings.get("phase_planning", "Planning").upper()
        if phase == "auditing":
            base = self._strings.get("phase_auditing", "Auditing").upper()
            return f"{base} · {sub_name}" if sub_name else base
        if sub_name and phase in ("executing", "tool_running", ""):
            prefix = self._strings.get("subagent_prefix", "SUBAGENT").upper()
            return f"{prefix} · {sub_name}"
        if phase == "tool_running":
            return self._strings.get("phase_tool_running", "Running tool").upper()
        if phase == "executing":
            return self._strings.get("phase_executing", "Executing").upper()
        return ""

    def _meta_pill_text(self) -> str:
        if self._task is None:
            return ""
        total = len(self._task.subtasks)
        elapsed = max(0.0, float(self._task.elapsed_s))
        elapsed_str = format_elapsed(elapsed)
        plan_ver = int(getattr(self._task, "plan_version", 1) or 1)
        ver_suffix = f" · v{plan_ver}" if plan_ver > 1 else ""
        if total > 0:
            done_count = sum(
                1
                for item in self._task.subtasks
                if item.status in (SubTaskStatus.DONE, SubTaskStatus.FAILED, SubTaskStatus.SKIPPED)
            )
            has_active = any(item.status == SubTaskStatus.ACTIVE for item in self._task.subtasks)
            current_step = min(total, done_count + (1 if has_active else 0))
            if self._task.status == "done":
                return f"{done_count}/{total}{ver_suffix}"
            if self._task.status == "failed":
                return f"{done_count}/{total} · Failed"
            if self._task.status == "blocked":
                return f"{done_count}/{total} · Blocked"
            if self._task.status == "cancelled":
                return f"{done_count}/{total} · Cancelled"
            return f"{current_step}/{total} · {elapsed_str}{ver_suffix}"
        if elapsed > 0.0 or self._task.status == "running":
            return f"{elapsed_str}{ver_suffix}"
        return ""

    def _formatted_title_text(self) -> str:
        if self._task is not None and self._task.title.strip():
            raw = " ".join(self._task.title.split())
        else:
            raw = " ".join(self._strings.get("no_active_task", "Ready for your next command").split())
        if not raw:
            return ""
        if raw.startswith("[") and raw.endswith("]"):
            return raw
        return f"[{raw}]"

    def _wrap_title_lines(self, max_width: float) -> List[str]:
        cleaned = self._formatted_title_text()
        if not cleaned:
            return [""]

        fm = QFontMetrics(self._title_font)
        if max_width <= 20.0:
            return [cleaned]

        layout = QTextLayout(cleaned, self._title_font)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        layout.setTextOption(option)
        layout.beginLayout()

        lines: List[str] = []
        offset = 0
        while len(lines) < 2:
            line = layout.createLine()
            if not line.isValid():
                break
            line.setLineWidth(max_width)
            start = line.textStart()
            length = line.textLength()
            lines.append(cleaned[start : start + length].rstrip())
            offset = start + length

        remainder = cleaned[offset:].lstrip()
        if remainder:
            lines.append(fm.elidedText(remainder, Qt.TextElideMode.ElideRight, int(max_width)))

        layout.endLayout()
        return lines or [fm.elidedText(cleaned, Qt.TextElideMode.ElideRight, int(max_width))]

    def _title_line_height(self) -> float:
        title_fm = QFontMetrics(self._title_font)
        return max(float(title_fm.lineSpacing()), 13.0 * 1.45)

    def _compute_preferred_height(self, width: float) -> int:
        inner_w = max(80.0, width - 2.0 * self.PAD_X)
        title_lines = self._wrap_title_lines(inner_w)
        title_h = len(title_lines) * self._title_line_height()

        top_row_h = 18.0
        gap_after_top = 6.0
        has_chips = bool(self._collect_reference_chips())
        target_block_h = (8.0 + 20.0) if has_chips else 0.0
        progress_block_h = (10.0 + 16.0) if self._task is not None else 0.0

        total_h = (
            self.PAD_Y
            + top_row_h
            + gap_after_top
            + title_h
            + target_block_h
            + progress_block_h
            + self.PAD_Y
        )
        return max(74, int(math.ceil(total_h)))

    def _compute_pin_rect(self, width: float) -> QRectF:
        if self._task is None:
            return QRectF()
        inner_left = self.PAD_X
        inner_right = max(inner_left + 40.0, width - self.PAD_X)
        return QRectF(inner_right - 20.0, self.PAD_Y - 1.0, 20.0, 20.0)

    def _update_card_height(self) -> None:
        ref_w = float(self.width()) if self.width() > 40 else 320.0
        self._pin_rect = self._compute_pin_rect(ref_w)
        self.setFixedHeight(self._compute_preferred_height(ref_w))

    def sizeHint(self) -> QSize:
        return QSize(320, self._compute_preferred_height(320.0))

    def minimumSizeHint(self) -> QSize:
        return QSize(200, self._compute_preferred_height(240.0))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_card_height()

    # ------------------------------------------------------------------
    # Mouse & Tooltip interactions
    # ------------------------------------------------------------------

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        over_pin = self._task is not None and self._pin_rect.contains(event.position())
        if over_pin != self._pin_hover:
            self._pin_hover = over_pin
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if over_pin
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def leaveEvent(self, event: QEvent) -> None:
        super().leaveEvent(event)
        if self._pin_hover:
            self._pin_hover = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._task is not None
            and self._pin_rect.contains(event.position())
        ):
            self.pin_toggled.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            if self._task is not None and self._pin_rect.contains(QPointF(event.pos())):
                tip = (
                    self._strings.get("unpin_task", "Unpin task")
                    if self._task.is_pinned
                    else self._strings.get("pin_task", "Pin task")
                )
                QToolTip.showText(event.globalPos(), tip, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        card_rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, self.CARD_RADIUS, self.CARD_RADIUS)

        # Solid matte surface + crisp hairline border
        painter.fillPath(card_path, QBrush(self._tokens["card_bg"]))
        painter.setPen(QPen(self._tokens["card_border"], 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(card_path)

        inner_left = self.PAD_X
        inner_right = max(inner_left + 40.0, float(self.width()) - self.PAD_X)
        inner_w = inner_right - inner_left

        # --- Top row: clean Current Task label (#737373) + meta + monochrome pin ---
        top_y = self.PAD_Y
        top_h = 18.0

        right_cursor = inner_right
        if self._task is not None:
            self._pin_rect = self._compute_pin_rect(float(self.width()))
            right_cursor = self._pin_rect.left() - 6.0

            is_pinned = self._task.is_pinned
            if is_pinned or self._pin_hover:
                btn_bg = self._tokens["tab_active_bg"] if is_pinned else self._tokens["card_hover_bg"]
                painter.setPen(QPen(self._tokens["card_border"], 1.0))
                painter.setBrush(QBrush(btn_bg))
                painter.drawRoundedRect(self._pin_rect.adjusted(0.5, 0.5, -0.5, -0.5), 5.0, 5.0)

            pin_color = (
                self._tokens.get("text_wordmark", QColor(229, 229, 229))
                if is_pinned
                else (self._tokens["text_primary"] if self._pin_hover else self._tokens["text_muted"])
            )
            _draw_pin_icon(painter, self._pin_rect.adjusted(4.0, 4.0, -4.0, -4.0), pin_color, filled=is_pinned)
        else:
            self._pin_rect = QRectF()

        meta_text = self._meta_pill_text()
        if meta_text:
            meta_fm = QFontMetrics(self._meta_font)
            meta_w = float(meta_fm.horizontalAdvance(meta_text)) + 4.0
            meta_rect = QRectF(right_cursor - meta_w, top_y, meta_w, top_h)
            right_cursor = meta_rect.left() - 8.0

            painter.setFont(self._meta_font)
            painter.setPen(QPen(self._tokens["text_muted"]))
            painter.drawText(
                meta_rect,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                meta_text,
            )

        status_label, status_color = self._header_status_text()
        badge_text = self._phase_badge_text()
        hdr_fm = QFontMetrics(self._header_font)
        hdr_nat_w = float(hdr_fm.horizontalAdvance(status_label)) + 4.0

        if badge_text and (right_cursor - inner_left) > (hdr_nat_w + 54.0):
            header_rect = QRectF(inner_left, top_y, hdr_nat_w, top_h)
            painter.setFont(self._header_font)
            painter.setPen(QPen(status_color))
            painter.drawText(
                header_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                status_label,
            )

            badge_fm = QFontMetrics(self._badge_font)
            avail_badge_w = max(36.0, right_cursor - (header_rect.right() + 6.0))
            badge_w = min(avail_badge_w, float(badge_fm.horizontalAdvance(badge_text)) + 12.0)
            badge_rect = QRectF(header_rect.right() + 6.0, top_y + 1.0, badge_w, 16.0)
            badge_path = QPainterPath()
            badge_path.addRoundedRect(badge_rect, 4.0, 4.0)
            is_urgent = (
                self._task is not None
                and (
                    getattr(self._task, "pending_approval", None) is not None
                    or getattr(self._task, "phase", "") in ("awaiting_approval", "blocked")
                )
            )
            badge_bg = self._tokens["tab_active_bg"] if is_urgent else self._tokens.get("chip_bg", QColor(26, 26, 26))
            badge_border = (
                self._tokens.get("border_core", QColor(51, 51, 51))
                if is_urgent
                else self._tokens["card_border"]
            )
            badge_fg = self._tokens["text_primary"] if is_urgent else self._tokens["text_body"]
            painter.fillPath(badge_path, QBrush(badge_bg))
            painter.setPen(QPen(badge_border, 1.0))
            painter.drawPath(badge_path)
            painter.setFont(self._badge_font)
            painter.setPen(QPen(badge_fg))
            elided_badge = badge_fm.elidedText(
                badge_text,
                Qt.TextElideMode.ElideRight,
                int(max(12.0, badge_rect.width() - 8.0)),
            )
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, elided_badge)
        else:
            header_rect = QRectF(inner_left, top_y, max(20.0, right_cursor - inner_left), top_h)
            painter.setFont(self._header_font)
            painter.setPen(QPen(status_color))
            elided_header = hdr_fm.elidedText(
                status_label,
                Qt.TextElideMode.ElideRight,
                int(header_rect.width()),
            )
            painter.drawText(
                header_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                elided_header,
            )

        # --- Bracketed Monospace Title Row (up to 3 lines, 1.45 line height) ---
        y_cursor = top_y + top_h + 6.0
        title_lines = self._wrap_title_lines(inner_w)
        line_h = self._title_line_height()

        painter.setFont(self._title_font)
        painter.setPen(
            QPen(
                self._tokens.get("text_wordmark", QColor(229, 229, 229))
                if self._task is not None
                else self._tokens["text_secondary"]
            )
        )
        for idx, line in enumerate(title_lines):
            line_rect = QRectF(inner_left, y_cursor + idx * line_h, inner_w, line_h)
            painter.drawText(
                line_rect,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line,
            )
        y_cursor += len(title_lines) * line_h

        # --- Referenced File / Context Chips (strictly monochrome) ---
        chips = self._collect_reference_chips()
        if chips:
            y_cursor += 8.0
            pill_fm = QFontMetrics(self._pill_font)
            chip_bg = self._tokens.get("chip_bg", QColor(26, 26, 26))
            chip_border = self._tokens.get("chip_border", QColor(38, 38, 38))
            chip_text = self._tokens.get("chip_text", QColor(212, 212, 212))

            cx = inner_left
            for label, kind in chips:
                avail_w = inner_right - cx
                if avail_w < 46.0:
                    break
                nat_w = 5.0 + 11.0 + 4.0 + float(pill_fm.horizontalAdvance(label)) + 7.0
                cw = min(avail_w, max(44.0, nat_w))
                chip_rect = QRectF(cx, y_cursor, cw, 20.0)
                draw_file_chip(
                    painter,
                    chip_rect,
                    label,
                    self._pill_font,
                    chip_bg,
                    chip_border,
                    chip_text,
                    icon_color=chip_text,
                    kind=kind,
                    radius=5.5,
                )
                cx += cw + 5.0
            y_cursor += 20.0

        # --- Minimalist Monochrome Hairline Progress Row + Tabular % ---
        if self._task is not None:
            y_cursor += 10.0
            row_h = 16.0
            pct_fm = QFontMetrics(self._pct_font)
            pct_slot_w = float(pct_fm.horizontalAdvance("100%")) + 6.0
            pct_rect = QRectF(inner_right - pct_slot_w, y_cursor, pct_slot_w, row_h)

            track_w = max(24.0, pct_rect.left() - 10.0 - inner_left)
            track_y = y_cursor + (row_h - self.TRACK_HEIGHT) * 0.5
            track_rect = QRectF(inner_left, track_y, track_w, self.TRACK_HEIGHT)
            track_radius = self.TRACK_HEIGHT * 0.5

            track_path = QPainterPath()
            track_path.addRoundedRect(track_rect, track_radius, track_radius)
            painter.fillPath(track_path, QBrush(self._tokens["progress_track"]))

            pct = max(0.0, min(100.0, self._display_progress))
            if pct > 0.3:
                fill_w = max(self.TRACK_HEIGHT, track_w * (pct / 100.0))
                fill_rect = QRectF(track_rect.left(), track_rect.top(), fill_w, self.TRACK_HEIGHT)
                fill_path = QPainterPath()
                fill_path.addRoundedRect(fill_rect, track_radius, track_radius)

                status_norm = (self._task.status or "").strip().lower()
                if status_norm in ("failed", "blocked", "cancelled"):
                    bar_color = self._tokens["text_muted"]
                elif status_norm == "done" or pct >= 99.5:
                    bar_color = self._tokens.get("check_done", QColor(163, 163, 163))
                else:
                    bar_color = self._tokens.get("text_wordmark", QColor(229, 229, 229))

                painter.fillPath(fill_path, QBrush(bar_color))

                if status_norm == "running" and fill_w > 14.0:
                    painter.save()
                    painter.setClipPath(fill_path)
                    shimmer_w = max(18.0, fill_w * 0.32)
                    travel = fill_w + shimmer_w * 2.0
                    sx = fill_rect.left() - shimmer_w + self._shimmer_phase * travel
                    shimmer_rect = QRectF(sx, fill_rect.top(), shimmer_w, fill_rect.height())
                    shimmer_grad = QLinearGradient(shimmer_rect.left(), 0.0, shimmer_rect.right(), 0.0)
                    shimmer_grad.setColorAt(0.0, QColor(255, 255, 255, 0))
                    shimmer_grad.setColorAt(0.5, QColor(255, 255, 255, 70))
                    shimmer_grad.setColorAt(1.0, QColor(255, 255, 255, 0))
                    painter.fillRect(shimmer_rect, shimmer_grad)
                    painter.restore()

            pct_label = f"{int(round(pct))}%"
            painter.setFont(self._pct_font)
            painter.setPen(QPen(self._tokens["text_primary"]))
            painter.drawText(
                pct_rect,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                pct_label,
            )

"""
Glassmorphic AI Harness Card for Friday AI Desktop Assistant.

Renders the nested task inspection card with four animated mini-tabs:
- Sub-tasks: progress rows with pop-in checkmarks, 60 FPS spinner, and failed details
- Tools: structured tool call traces with expandable monospace audit drawers
- Context: active desktop window, target app/file, canvas/cursor metrics, and preview
- History: session history rows with inline Pin and Re-run actions
"""

from __future__ import annotations

import base64
import math
import re
import time
from typing import Dict, List, Optional, Tuple

try:
    from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
    from PyQt6.QtGui import (
        QColor,
        QFont,
        QFontMetricsF,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
    )
    from PyQt6.QtWidgets import QSizePolicy, QWidget
except ImportError:
    from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal as pyqtSignal
    from PySide6.QtGui import (
        QColor,
        QFont,
        QFontMetricsF,
        QPainter,
        QPainterPath,
        QPen,
        QPixmap,
    )
    from PySide6.QtWidgets import QSizePolicy, QWidget

from ..core.task_model import (
    SubTaskStatus,
    TaskContextInfo,
    TaskSession,
    ToolTraceItem,
)
from .ui_chips import (
    classify_chip_kind,
    draw_file_chip,
    draw_inline_chips_text,
    format_elapsed,
    make_mono_font,
    make_ui_font,
    smart_short_path,
)

TAB_KEYS: Tuple[str, ...] = ("subtasks", "tools", "context", "history")

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F3FB-\U0001F3FF"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def _strip_emojis(text: str) -> str:
    """Remove Unicode emojis while preserving clean ASCII/text formatting."""
    if not text:
        return ""
    return _EMOJI_PATTERN.sub("", text).strip()


def _default_tokens() -> Dict[str, QColor]:
    """Return default OLED monochrome tokens matching ThemeBridge.get_sidebar_tokens."""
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
    """Return default zero-emoji UI labels for HarnessCard."""
    return {
        "tab_subtasks": "Sub-tasks",
        "tab_tools": "Tools",
        "tab_context": "Context",
        "tab_history": "History",
        "empty_subtasks": "No subtasks yet",
        "empty_tools": "No tool calls recorded",
        "empty_history": "No previous tasks in session",
        "no_active_task": "Ready for your next command",
        "pin_task": "Pin",
        "unpin_task": "Pinned",
        "rerun_task": "Re-run",
    }


def _with_alpha(color: QColor, alpha: int) -> QColor:
    """Return a copy of a QColor with the requested 0..255 alpha."""
    out = QColor(color)
    out.setAlpha(max(0, min(255, alpha)))
    return out


def _pop_scale(progress: float) -> float:
    """Compute overshoot pop-in scale (0.65 -> 1.15 -> 1.0) over progress 0..1."""
    p = max(0.0, min(1.0, progress))
    if p >= 1.0:
        return 1.0
    if p < 0.6:
        t = p / 0.6
        eased = 1.0 - (1.0 - t) ** 2
        return 0.65 + (1.15 - 0.65) * eased
    t = (p - 0.6) / 0.4
    eased = t * (2.0 - t)
    return 1.15 + (1.0 - 1.15) * eased


class HarnessCard(QWidget):
    """OLED monochrome nested card displaying Sub-tasks, Tools, Context, and History."""

    rerun_task_requested = pyqtSignal(str)
    pin_task_requested = pyqtSignal(str)
    step_expanded_toggled = pyqtSignal(str, bool)

    CARD_RADIUS = 8.0
    ROW_RADIUS = 6.0
    HEADER_HEIGHT = 38.0
    PAD_X = 16.0
    PAD_Y = 12.0
    ROW_GAP = 10.0
    SUBTASK_ROW_H = 22.0
    TOOL_ROW_H = 30.0
    HISTORY_ROW_H = 34.0
    CONTEXT_ROW_H = 28.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(QSize(240, 150))

        self._task: Optional[TaskSession] = None
        self._history: List[TaskSession] = []
        self._active_tab: str = "subtasks"
        self._strings: Dict[str, str] = _default_strings()
        self._tokens: Dict[str, QColor] = _default_tokens()

        # 60 FPS animation state
        self._spinner_angle: float = 0.0
        self._pulse_phase: float = 0.0
        self._tab_indicator_x: float = 0.0
        self._tab_indicator_w: float = 0.0
        self._tab_indicator_initialized: bool = False
        self._done_pop_progress: Dict[str, float] = {}
        self._known_subtask_statuses: Dict[str, SubTaskStatus] = {}
        self._tool_expand_anim: Dict[str, float] = {}
        self._expanded_failed_subtasks: set[str] = set()
        self._active_fallback_elapsed: float = 0.0

        # Smooth scroll state
        self._scroll_y: float = 0.0
        self._target_scroll_y: float = 0.0
        self._max_scroll: float = 0.0

        # Hover & hit-testing caches
        self._hover_tab: Optional[str] = None
        self._hover_kind: Optional[str] = None
        self._hover_id: Optional[str] = None
        self._tab_rects: Dict[str, QRectF] = {}
        self._hit_items: List[Tuple[QRectF, str, str]] = []

        # Decoded screenshot cache
        self._cached_b64: str = ""
        self._cached_pixmap: Optional[QPixmap] = None

        # Fonts (exact pixel sizes matching OLED monochrome hierarchy)
        self._tab_font = make_ui_font(12, QFont.Weight.Medium, letter_spacing_px=-0.12)
        self._row_font = make_ui_font(13, QFont.Weight.Normal)
        self._verb_font = make_ui_font(12, QFont.Weight.Medium)
        self._meta_font = make_mono_font(11, QFont.Weight.Normal)
        self._badge_font = make_mono_font(10, QFont.Weight.Medium)
        self._mono_font = make_mono_font(11, QFont.Weight.Normal)
        self._chip_font = make_mono_font(11, QFont.Weight.Normal)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sizeHint(self) -> QSize:
        return QSize(320, 236)

    def set_task(self, task: Optional[TaskSession]) -> None:
        """Bind the active TaskSession to the card and sync microanimation states."""
        if task is None:
            self._task = None
            self._known_subtask_statuses.clear()
            self._done_pop_progress.clear()
            self._tool_expand_anim.clear()
            self._expanded_failed_subtasks.clear()
            self._active_fallback_elapsed = 0.0
            self._scroll_y = 0.0
            self._target_scroll_y = 0.0
            self._update_screenshot_cache("")
            self._recompute_scroll_bounds()
            self.update()
            return

        same_task = self._task is not None and self._task.task_id == task.task_id
        self._task = task

        if not same_task:
            self._known_subtask_statuses.clear()
            self._done_pop_progress.clear()
            self._tool_expand_anim.clear()
            self._expanded_failed_subtasks.clear()
            self._active_fallback_elapsed = 0.0
            self._scroll_y = 0.0
            self._target_scroll_y = 0.0

        active_sub_ids = set()
        for sub in task.subtasks:
            active_sub_ids.add(sub.id)
            prev_status = self._known_subtask_statuses.get(sub.id)
            if sub.status == SubTaskStatus.DONE:
                if sub.id not in self._done_pop_progress or prev_status != SubTaskStatus.DONE:
                    self._done_pop_progress[sub.id] = 0.0
            else:
                self._done_pop_progress.pop(sub.id, None)
            self._known_subtask_statuses[sub.id] = sub.status

        for stale_id in list(self._done_pop_progress.keys()):
            if stale_id not in active_sub_ids:
                self._done_pop_progress.pop(stale_id, None)
                self._known_subtask_statuses.pop(stale_id, None)

        active_tool_ids = set()
        for step in task.tool_steps:
            active_tool_ids.add(step.id)
            if step.id not in self._tool_expand_anim:
                self._tool_expand_anim[step.id] = 1.0 if step.is_expanded else 0.0
        for stale_tid in list(self._tool_expand_anim.keys()):
            if stale_tid not in active_tool_ids:
                self._tool_expand_anim.pop(stale_tid, None)

        b64 = task.context.screenshot_b64 if task.context is not None else ""
        self._update_screenshot_cache(b64)
        self._compute_tab_rects()
        if self._active_tab in self._tab_rects:
            rect = self._tab_rects[self._active_tab]
            self._tab_indicator_x = rect.x()
            self._tab_indicator_w = rect.width()
            self._tab_indicator_initialized = True
        self._recompute_scroll_bounds()
        self.update()

    def set_history(self, tasks: List[TaskSession]) -> None:
        """Populate the History tab with past/pinned TaskSession entries."""
        self._history = list(tasks or [])
        self._recompute_scroll_bounds()
        self.update()

    def set_active_tab(self, tab_key: str) -> None:
        """Switch active mini-tab ('subtasks', 'tools', 'context', 'history')."""
        normalized = (tab_key or "").strip().lower()
        if normalized not in TAB_KEYS:
            return
        if normalized == self._active_tab:
            return
        self._active_tab = normalized
        self._scroll_y = 0.0
        self._target_scroll_y = 0.0
        self._hover_kind = None
        self._hover_id = None
        self._compute_tab_rects()
        self._recompute_scroll_bounds()
        self.update()

    def active_tab(self) -> str:
        """Return the currently selected mini-tab key."""
        return self._active_tab

    def set_strings(self, strings: Dict[str, str]) -> None:
        """Update localized zero-emoji UI labels."""
        merged = _default_strings()
        for key, value in (strings or {}).items():
            if isinstance(value, str):
                cleaned = _strip_emojis(value)
                if cleaned:
                    merged[key] = cleaned
        self._strings = merged
        self._compute_tab_rects()
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        """Update theme color tokens from ThemeBridge.get_sidebar_tokens()."""
        merged = _default_tokens()
        for key, value in (tokens or {}).items():
            if isinstance(value, QColor):
                merged[key] = QColor(value)
        self._tokens = merged
        self.update()

    def tick(self, dt: float) -> None:
        """Advance 60 FPS animations: spinner, tab indicator, checkmark pop-in, pulse, scroll."""
        try:
            delta = float(dt)
        except (TypeError, ValueError):
            delta = 0.016
        if delta != delta:  # NaN guard
            delta = 0.016
        delta = max(0.0, min(delta, 0.25))

        self._spinner_angle = (self._spinner_angle + 360.0 * delta) % 360.0
        self._pulse_phase = (self._pulse_phase + 3.6 * delta) % (2.0 * math.pi)

        if self._task is not None and any(
            sub.status == SubTaskStatus.ACTIVE for sub in self._task.subtasks
        ):
            self._active_fallback_elapsed += delta

        # Tab indicator slide lerp
        self._compute_tab_rects()
        target_rect = self._tab_rects.get(self._active_tab)
        if target_rect is not None:
            if not self._tab_indicator_initialized:
                self._tab_indicator_x = target_rect.x()
                self._tab_indicator_w = target_rect.width()
                self._tab_indicator_initialized = True
            else:
                k_tab = 1.0 - math.exp(-18.0 * delta)
                self._tab_indicator_x += (target_rect.x() - self._tab_indicator_x) * k_tab
                self._tab_indicator_w += (target_rect.width() - self._tab_indicator_w) * k_tab
                if abs(target_rect.x() - self._tab_indicator_x) < 0.2:
                    self._tab_indicator_x = target_rect.x()
                if abs(target_rect.width() - self._tab_indicator_w) < 0.2:
                    self._tab_indicator_w = target_rect.width()

        # Checkmark pop-in progress
        for sid, prog in list(self._done_pop_progress.items()):
            if prog < 1.0:
                self._done_pop_progress[sid] = min(1.0, prog + delta / 0.24)

        # Tool drawer expansion animation
        if self._task is not None:
            k_drawer = 1.0 - math.exp(-18.0 * delta)
            for step in self._task.tool_steps:
                target = 1.0 if step.is_expanded else 0.0
                cur = self._tool_expand_anim.get(step.id, target)
                if cur != target:
                    nxt = cur + (target - cur) * k_drawer
                    if abs(target - nxt) < 0.008:
                        nxt = target
                    self._tool_expand_anim[step.id] = nxt

        # Smooth scroll lerp
        self._recompute_scroll_bounds()
        k_scroll = 1.0 - math.exp(-16.0 * delta)
        self._scroll_y += (self._target_scroll_y - self._scroll_y) * k_scroll
        if abs(self._target_scroll_y - self._scroll_y) < 0.25:
            self._scroll_y = self._target_scroll_y

        self.update()

    # ------------------------------------------------------------------
    # Qt Events
    # ------------------------------------------------------------------

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._compute_tab_rects()
        if self._active_tab in self._tab_rects:
            rect = self._tab_rects[self._active_tab]
            self._tab_indicator_x = rect.x()
            self._tab_indicator_w = rect.width()
            self._tab_indicator_initialized = True
        self._recompute_scroll_bounds()

    def wheelEvent(self, event) -> None:
        delta_y = event.angleDelta().y()
        if delta_y == 0:
            super().wheelEvent(event)
            return

        self._recompute_scroll_bounds()
        if self._max_scroll <= 0.0:
            event.ignore()
            return

        step_px = -(delta_y / 120.0) * 34.0
        self._target_scroll_y = max(0.0, min(self._max_scroll, self._target_scroll_y + step_px))
        # Also nudge immediate scroll slightly so single-wheel events without tick feel responsive
        self._scroll_y = max(0.0, min(self._max_scroll, self._scroll_y + step_px * 0.35))
        self.update()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        self._update_hover_state(pos)
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hover_tab is not None or self._hover_kind is not None:
            self._hover_tab = None
            self._hover_kind = None
            self._hover_id = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        pos = event.position()
        self._compute_tab_rects()

        # 1. Mini-tab clicks
        for key, rect in self._tab_rects.items():
            if rect.contains(pos):
                self.set_active_tab(key)
                event.accept()
                return

        # 2. Viewport interactive elements
        vp = self._viewport_rect()
        if vp.contains(pos):
            self._refresh_hit_items()
            for rect, kind, target_id in reversed(self._hit_items):
                if rect.contains(pos):
                    if kind == "tool":
                        self._toggle_tool_step(target_id)
                        event.accept()
                        return
                    if kind == "subtask":
                        if target_id in self._expanded_failed_subtasks:
                            self._expanded_failed_subtasks.remove(target_id)
                        else:
                            self._expanded_failed_subtasks.add(target_id)
                        self._recompute_scroll_bounds()
                        self.update()
                        event.accept()
                        return
                    if kind == "pin":
                        self.pin_task_requested.emit(target_id)
                        event.accept()
                        return
                    if kind == "rerun":
                        self.rerun_task_requested.emit(target_id)
                        event.accept()
                        return

        super().mousePressEvent(event)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w = float(self.width())
        h = float(self.height())
        if w < 10.0 or h < 10.0:
            p.end()
            return

        self._compute_tab_rects()
        if not self._tab_indicator_initialized and self._active_tab in self._tab_rects:
            t_rect = self._tab_rects[self._active_tab]
            self._tab_indicator_x = t_rect.x()
            self._tab_indicator_w = t_rect.width()
            self._tab_indicator_initialized = True

        # Outer matte obsidian card shell (10px radius, card_bg fill, 1px card_border)
        card_rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, self.CARD_RADIUS, self.CARD_RADIUS)
        p.fillPath(card_path, self._tokens["card_bg"])

        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(self._tokens["card_border"], 1.0))
        p.drawPath(card_path)

        # Header bar with segmented mini-tabs
        self._draw_header(p, w)

        # Scrollable viewport body
        vp = self._viewport_rect()
        p.save()
        p.setClipRect(vp)
        self._hit_items = []

        if self._active_tab == "subtasks":
            content_h = self._paint_subtasks_tab(p, vp)
        elif self._active_tab == "tools":
            content_h = self._paint_tools_tab(p, vp)
        elif self._active_tab == "context":
            content_h = self._paint_context_tab(p, vp)
        else:
            content_h = self._paint_history_tab(p, vp)

        self._max_scroll = max(0.0, content_h - vp.height())
        if self._scroll_y > self._max_scroll:
            self._scroll_y = self._max_scroll
            self._target_scroll_y = min(self._target_scroll_y, self._max_scroll)

        if self._max_scroll > 1.0:
            self._draw_scrollbar(p, vp, content_h)

        p.restore()
        p.end()

    def _draw_header(self, p: QPainter, width: float) -> None:
        header_rect = QRectF(0.0, 0.0, width, self.HEADER_HEIGHT)

        # Flat full-bleed header bottom hairline (#1F1F1F)
        border_header = self._tokens.get("border_header", self._tokens["card_border"])
        p.setPen(QPen(border_header, 1.0))
        p.drawLine(
            QPointF(1.0, header_rect.bottom()),
            QPointF(width - 1.0, header_rect.bottom()),
        )

        # Sliding crisp 1.5px monochrome underline beneath active tab
        if self._tab_indicator_w > 0.0:
            line_x = self._tab_indicator_x + 6.0
            line_w = max(16.0, self._tab_indicator_w - 12.0)
            line_y = header_rect.bottom() - 0.75
            p.setPen(
                QPen(
                    self._tokens.get("text_wordmark", QColor(229, 229, 229)),
                    1.5,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            p.drawLine(QPointF(line_x, line_y), QPointF(line_x + line_w, line_y))

        # Draw each mini-tab label + optional count badge
        sub_badge = ""
        if self._task is not None and self._task.subtasks:
            done_cnt = sum(1 for s in self._task.subtasks if s.status == SubTaskStatus.DONE)
            sub_badge = f"{done_cnt}/{len(self._task.subtasks)}"

        tools_badge = ""
        if self._task is not None and self._task.tool_steps:
            tools_badge = str(len(self._task.tool_steps))

        badges = {
            "subtasks": sub_badge,
            "tools": tools_badge,
            "context": "",
            "history": "",
        }
        label_keys = {
            "subtasks": ("tab_subtasks", "Sub-tasks"),
            "tools": ("tab_tools", "Tools"),
            "context": ("tab_context", "Context"),
            "history": ("tab_history", "History"),
        }

        fm_tab = QFontMetricsF(self._tab_font)
        fm_badge = QFontMetricsF(self._badge_font)
        section_col = self._tokens.get("section_header", QColor(122, 122, 122))

        for key in TAB_KEYS:
            rect = self._tab_rects.get(key)
            if rect is None:
                continue
            is_active = key == self._active_tab
            is_hover = key == self._hover_tab and not is_active

            s_key, fallback = label_keys[key]
            label = _strip_emojis(self._strings.get(s_key, fallback)) or fallback
            badge = badges[key]

            text_color = (
                self._tokens.get("text_wordmark", QColor(229, 229, 229))
                if is_active
                else (self._tokens.get("text_status", QColor(163, 163, 163)) if is_hover else section_col)
            )

            label_w = fm_tab.horizontalAdvance(label)
            badge_w = (fm_badge.horizontalAdvance(badge) + 8.0) if badge else 0.0
            gap = 5.0 if badge else 0.0
            total_w = label_w + gap + badge_w

            max_label_w = max(20.0, rect.width() - 8.0 - gap - badge_w)
            drawn_label = label
            if label_w > max_label_w:
                drawn_label = fm_tab.elidedText(label, Qt.TextElideMode.ElideRight, max_label_w)
                label_w = fm_tab.horizontalAdvance(drawn_label)
                total_w = label_w + gap + badge_w

            start_x = rect.x() + (rect.width() - total_w) * 0.5
            p.setFont(self._tab_font)
            p.setPen(text_color)
            p.drawText(
                QRectF(start_x, rect.y(), label_w + 1.0, rect.height() - 1.0),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                drawn_label,
            )

            if badge:
                bx = start_x + label_w + gap
                by = rect.y() + (rect.height() - 15.0) * 0.5
                b_rect = QRectF(bx, by, badge_w, 15.0)
                b_path = QPainterPath()
                b_path.addRoundedRect(b_rect, 4.0, 4.0)
                chip_bg = self._tokens.get("chip_bg", QColor(26, 26, 26))
                p.fillPath(b_path, chip_bg)
                p.setPen(QPen(self._tokens["card_border"], 1.0))
                p.drawPath(b_path)
                p.setFont(self._badge_font)
                p.setPen(self._tokens.get("text_status", QColor(163, 163, 163)) if is_active else self._tokens["text_muted"])
                p.drawText(
                    b_rect,
                    int(Qt.AlignmentFlag.AlignCenter),
                    badge,
                )

    # ------------------------------------------------------------------
    # Tab 1: Sub-tasks
    # ------------------------------------------------------------------

    def _paint_subtasks_tab(self, p: QPainter, vp: QRectF) -> float:
        subtasks = self._task.subtasks if self._task is not None else []
        if not subtasks:
            empty_msg = _strip_emojis(self._strings.get("empty_subtasks", "No subtasks yet"))
            self._draw_empty_state(p, vp, empty_msg)
            return vp.height()

        cur_y = vp.top() - self._scroll_y
        row_w = vp.width() - 8.0
        fm_meta = QFontMetricsF(self._meta_font)
        fm_badge = QFontMetricsF(self._badge_font)
        now = time.time()

        for sub in subtasks:
            row_rect = QRectF(vp.left(), cur_y, row_w, self.SUBTASK_ROW_H)
            is_hovered = self._hover_kind == "subtask" and self._hover_id == sub.id
            detail_body = _strip_emojis(sub.detail or sub.audit_reason or sub.result_summary)
            is_expandable = sub.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED) and bool(detail_body)
            is_expanded = is_expandable and (sub.id in self._expanded_failed_subtasks)

            if is_expandable:
                self._hit_items.append((QRectF(row_rect), "subtask", sub.id))

            # Clean borderless checklist row with subtle hover/active/blocked highlight
            if sub.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED) and (is_hovered or is_expanded):
                row_path = QPainterPath()
                row_path.addRoundedRect(row_rect.adjusted(-4.0, -2.0, 2.0, 2.0), self.ROW_RADIUS, self.ROW_RADIUS)
                p.fillPath(row_path, self._tokens["card_hover_bg"])
            elif sub.status == SubTaskStatus.ACTIVE:
                row_path = QPainterPath()
                row_path.addRoundedRect(row_rect.adjusted(-4.0, -2.0, 2.0, 2.0), self.ROW_RADIUS, self.ROW_RADIUS)
                p.fillPath(row_path, _with_alpha(self._tokens.get("chip_bg", QColor(26, 26, 26)), 180))
            elif is_hovered:
                row_path = QPainterPath()
                row_path.addRoundedRect(row_rect.adjusted(-4.0, -2.0, 2.0, 2.0), self.ROW_RADIUS, self.ROW_RADIUS)
                p.fillPath(row_path, _with_alpha(self._tokens["card_hover_bg"], 160))

            # Status icon (12x12 monochrome box flush-left)
            icon_cx = row_rect.left() + 6.0
            icon_cy = row_rect.center().y()
            if sub.status == SubTaskStatus.DONE:
                prog = self._done_pop_progress.get(sub.id, 1.0)
                self._draw_done_checkmark(p, icon_cx, icon_cy, _pop_scale(prog))
            elif sub.status == SubTaskStatus.ACTIVE:
                spinner_col = self._tokens.get("text_wordmark", QColor(229, 229, 229))
                self._draw_spinner(p, icon_cx, icon_cy, 5.2, spinner_col)
            elif sub.status == SubTaskStatus.FAILED:
                self._draw_failed_cross(p, icon_cx, icon_cy)
            elif sub.status == SubTaskStatus.BLOCKED:
                self._draw_blocked_icon(p, icon_cx, icon_cy)
            elif sub.status == SubTaskStatus.SKIPPED:
                self._draw_skipped_icon(p, icon_cx, icon_cy)
            else:
                self._draw_pending_checkbox(p, icon_cx, icon_cy)

            # Right accessories (right-to-left): chevron, audit badge, step timer, subagent badge
            right_cursor = row_rect.right() - 2.0

            if is_expandable:
                chev_x = right_cursor - 6.0
                self._draw_chevron(p, chev_x, icon_cy, 90.0 if is_expanded else 0.0, self._tokens["text_muted"])
                right_cursor -= 16.0

            if sub.audit_passed is not None:
                audit_lbl = "OK" if sub.audit_passed else ("BLK" if sub.status == SubTaskStatus.BLOCKED else "FAIL")
                aw = fm_badge.horizontalAdvance(audit_lbl) + 8.0
                a_rect = QRectF(right_cursor - aw, icon_cy - 7.5, aw, 15.0)
                self._draw_mono_tag(
                    p,
                    a_rect,
                    audit_lbl,
                    highlighted=bool(sub.audit_passed),
                )
                right_cursor = a_rect.left() - 5.0

            # Live timer for ACTIVE or completed duration for DONE/FAILED/BLOCKED
            elapsed_str = ""
            if sub.status == SubTaskStatus.ACTIVE:
                elapsed = max(0.0, (now - sub.started_at) if sub.started_at is not None else self._active_fallback_elapsed)
                elapsed_str = format_elapsed(elapsed)
            elif sub.started_at is not None and sub.finished_at is not None and sub.finished_at >= sub.started_at:
                elapsed_str = format_elapsed(sub.finished_at - sub.started_at)

            if elapsed_str:
                el_w = fm_meta.horizontalAdvance(elapsed_str) + 4.0
                p.setFont(self._meta_font)
                p.setPen(self._tokens["text_muted"])
                p.drawText(
                    QRectF(right_cursor - el_w, row_rect.top(), el_w, row_rect.height()),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    elapsed_str,
                )
                right_cursor -= el_w + 6.0

            subagent_label = _strip_emojis(getattr(sub, "subagent_name", "") or "")
            if subagent_label and (right_cursor - (row_rect.left() + 22.0)) > 110.0:
                sw = min(84.0, fm_badge.horizontalAdvance(subagent_label) + 10.0)
                s_rect = QRectF(right_cursor - sw, icon_cy - 7.5, sw, 15.0)
                self._draw_mono_tag(
                    p,
                    s_rect,
                    subagent_label,
                    highlighted=(sub.status == SubTaskStatus.ACTIVE),
                )
                right_cursor = s_rect.left() - 6.0

            # Title
            title = _strip_emojis(sub.title) or "Step"
            text_left = row_rect.left() + 22.0
            text_w = max(20.0, right_cursor - text_left)
            title_rect = QRectF(text_left, row_rect.top(), text_w, row_rect.height())

            if sub.status == SubTaskStatus.DONE:
                text_color = self._tokens.get("text_body", QColor(212, 212, 212))
            elif sub.status == SubTaskStatus.ACTIVE:
                text_color = self._tokens["text_primary"]
            elif sub.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED):
                text_color = self._tokens.get("text_body", QColor(212, 212, 212))
            elif sub.status == SubTaskStatus.SKIPPED:
                text_color = self._tokens["text_muted"]
            else:
                text_color = self._tokens["text_secondary"]

            draw_inline_chips_text(
                p,
                title_rect,
                title,
                self._row_font,
                self._chip_font,
                text_color,
                self._tokens.get("chip_bg", QColor(26, 26, 26)),
                self._tokens.get("chip_border", self._tokens["card_border"]),
                self._tokens.get("chip_text", QColor(212, 212, 212)),
            )

            cur_y += self.SUBTASK_ROW_H + self.ROW_GAP

            # Optional expanded detail drawer for FAILED / BLOCKED subtask
            if is_expanded:
                audit_line = _strip_emojis(getattr(sub, "audit_reason", "") or "")
                drawer_body = _strip_emojis(sub.detail or sub.result_summary)
                if drawer_body == audit_line:
                    audit_line = ""
                drawer_h = self._measure_drawer_height(
                    f"{drawer_body}\nAudit: {audit_line}".strip() if audit_line else drawer_body,
                    row_w - 24.0,
                )
                drawer_rect = QRectF(vp.left() + 12.0, cur_y, row_w - 16.0, drawer_h)
                self._draw_detail_drawer(
                    p,
                    drawer_rect,
                    drawer_body,
                    accent_color=self._tokens.get("text_status", QColor(163, 163, 163)),
                    audit_line=audit_line,
                )
                cur_y += drawer_h + self.ROW_GAP

        return (cur_y + self._scroll_y) - vp.top()

    # ------------------------------------------------------------------
    # Tab 2: Tools
    # ------------------------------------------------------------------

    def _paint_tools_tab(self, p: QPainter, vp: QRectF) -> float:
        steps = self._task.tool_steps if self._task is not None else []
        if not steps:
            empty_msg = _strip_emojis(self._strings.get("empty_tools", "No tool calls recorded"))
            self._draw_empty_state(p, vp, empty_msg)
            return vp.height()

        cur_y = vp.top() - self._scroll_y
        row_w = vp.width() - 8.0
        fm_verb = QFontMetricsF(self._verb_font)
        fm_row = QFontMetricsF(self._row_font)
        fm_badge = QFontMetricsF(self._badge_font)
        fm_meta = QFontMetricsF(self._meta_font)
        now = time.time()

        for step in steps:
            expandable = self._is_tool_expandable(step)
            row_rect = QRectF(vp.left(), cur_y, row_w, self.TOOL_ROW_H)
            is_hovered = self._hover_kind == "tool" and self._hover_id == step.id
            step_status = (getattr(step, "status", "") or ("done" if step.success else "failed")).strip().lower()
            is_running = step_status == "running"
            is_blocked = step_status == "blocked"

            if expandable:
                self._hit_items.append((QRectF(row_rect), "tool", step.id))

            row_path = QPainterPath()
            row_path.addRoundedRect(row_rect, self.ROW_RADIUS, self.ROW_RADIUS)
            if is_running:
                p.fillPath(row_path, self._tokens["card_hover_bg"])
                p.setPen(QPen(self._tokens.get("border_core", QColor(51, 51, 51)), 1.0))
            elif is_hovered or step.is_expanded:
                p.fillPath(row_path, self._tokens["card_hover_bg"])
                p.setPen(QPen(self._tokens["card_border"], 1.0))
            else:
                p.fillPath(row_path, _with_alpha(self._tokens["tab_active_bg"], 95))
                p.setPen(QPen(self._tokens["card_border"], 1.0))
            p.drawPath(row_path)

            # Right side: chevron + status icon (spinner/check/cross/blocked) + duration + subagent tag
            right_cursor = row_rect.right() - 8.0
            anim = self._tool_expand_anim.get(step.id, 1.0 if step.is_expanded else 0.0)

            if expandable:
                chev_cx = right_cursor - 5.0
                self._draw_chevron(
                    p,
                    chev_cx,
                    row_rect.center().y(),
                    90.0 * anim,
                    self._tokens["text_muted"],
                )
                right_cursor -= 16.0

            status_cx = right_cursor - 7.0
            status_cy = row_rect.center().y()
            if is_running:
                self._draw_spinner(p, status_cx, status_cy, 5.0, self._tokens.get("text_wordmark", QColor(229, 229, 229)))
            elif is_blocked:
                self._draw_blocked_icon(p, status_cx, status_cy)
            elif step.success:
                self._draw_done_checkmark(p, status_cx, status_cy, 0.85)
            else:
                self._draw_failed_cross(p, status_cx, status_cy)
            right_cursor -= 18.0

            dur_val = step.duration_s
            if is_running and getattr(step, "started_at", None) is not None:
                dur_val = max(0.0, now - float(step.started_at))
            if dur_val > 0.0:
                dur_str = format_elapsed(dur_val)
                dur_w = fm_meta.horizontalAdvance(dur_str) + 4.0
                p.setFont(self._meta_font)
                p.setPen(self._tokens["text_muted"])
                p.drawText(
                    QRectF(right_cursor - dur_w, row_rect.top(), dur_w, row_rect.height()),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    dur_str,
                )
                right_cursor -= dur_w + 6.0

            sub_tag = _strip_emojis(getattr(step, "subagent_name", "") or "")
            if sub_tag and (right_cursor - row_rect.left()) > 130.0:
                tw = min(78.0, fm_badge.horizontalAdvance(sub_tag) + 10.0)
                t_rect = QRectF(right_cursor - tw, row_rect.center().y() - 7.5, tw, 15.0)
                self._draw_mono_tag(p, t_rect, sub_tag, highlighted=is_running)
                right_cursor = t_rect.left() - 6.0

            # Left side: Verb (crisp secondary/primary) + file/command pill or inline text
            left_x = row_rect.left() + 10.0
            verb_text = _strip_emojis(step.verb) or "Run"
            p.setFont(self._verb_font)
            p.setPen(self._tokens["text_primary"] if (step.success or is_running) else self._tokens["status_failed"])
            verb_w = fm_verb.horizontalAdvance(verb_text)
            avail_left = max(24.0, right_cursor - left_x)
            drawn_verb = fm_verb.elidedText(verb_text, Qt.TextElideMode.ElideRight, avail_left)
            p.drawText(
                QRectF(left_x, row_rect.top(), avail_left, row_rect.height()),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                drawn_verb,
            )

            detail_text = _strip_emojis(step.detail)
            if detail_text:
                detail_x = left_x + min(verb_w, avail_left) + 7.0
                detail_w = right_cursor - detail_x
                if detail_w > 22.0:
                    kind = classify_chip_kind(detail_text)
                    is_ref = (
                        kind == "cmd"
                        or "/" in detail_text
                        or "\\" in detail_text
                        or "." in detail_text.split()[0]
                    )
                    if is_ref:
                        short_label = smart_short_path(detail_text) if kind == "file" else detail_text
                        fm_chip = QFontMetricsF(self._chip_font)
                        chip_w = min(detail_w, max(44.0, 26.0 + fm_chip.horizontalAdvance(short_label)))
                        chip_h = 19.0
                        chip_rect = QRectF(
                            detail_x,
                            row_rect.center().y() - chip_h * 0.5,
                            chip_w,
                            chip_h,
                        )
                        draw_file_chip(
                            p,
                            chip_rect,
                            short_label,
                            self._chip_font,
                            self._tokens.get("chip_bg", self._tokens["tab_active_bg"]),
                            self._tokens.get("chip_border", self._tokens["card_border"]),
                            self._tokens.get("chip_text", self._tokens["accent_cyan"]),
                            icon_color=self._tokens.get("chip_text", self._tokens["accent_cyan"]),
                            kind=kind,
                            radius=5.0,
                        )
                    else:
                        p.setFont(self._row_font)
                        p.setPen(self._tokens["text_secondary"])
                        elided_detail = fm_row.elidedText(detail_text, Qt.TextElideMode.ElideRight, detail_w)
                        p.drawText(
                            QRectF(detail_x, row_rect.top(), detail_w, row_rect.height()),
                            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                            elided_detail,
                        )

            cur_y += self.TOOL_ROW_H + self.ROW_GAP

            # Expandable dark monospace drawer
            if anim > 0.01 and expandable:
                drawer_body = self._format_tool_drawer_text(step)
                audit_line = _strip_emojis(step.audit_reason)
                if getattr(step, "audit_passed", None) is not None and audit_line:
                    tag = "PASSED" if step.audit_passed else "FAILED"
                    audit_line = f"[{tag}] {audit_line}"
                full_h = self._measure_tool_drawer_height(step, row_w - 30.0)
                cur_h = full_h * anim
                drawer_rect = QRectF(vp.left() + 8.0, cur_y, row_w - 12.0, cur_h)
                if cur_h > 4.0:
                    self._draw_detail_drawer(
                        p,
                        drawer_rect,
                        drawer_body,
                        accent_color=(
                            self._tokens.get("check_done", QColor(163, 163, 163))
                            if step.success
                            else self._tokens["text_muted"]
                        ),
                        audit_line=audit_line,
                    )
                cur_y += cur_h + self.ROW_GAP

        return (cur_y + self._scroll_y) - vp.top()

    # ------------------------------------------------------------------
    # Tab 3: Context
    # ------------------------------------------------------------------

    def _paint_context_tab(self, p: QPainter, vp: QRectF) -> float:
        if self._task is None:
            empty_msg = _strip_emojis(self._strings.get("no_active_task", "Ready for your next command"))
            self._draw_empty_state(p, vp, empty_msg)
            return vp.height()

        ctx: TaskContextInfo = self._task.context or TaskContextInfo()
        cur_y = vp.top() - self._scroll_y
        row_w = vp.width() - 8.0

        target_parts = [
            _strip_emojis(part)
            for part in (ctx.target_app, ctx.target_file)
            if _strip_emojis(part)
        ]
        target_str = " / ".join(target_parts) if target_parts else "-"
        cursor_str = (
            f"({ctx.cursor_x}, {ctx.cursor_y})"
            if ctx.cursor_x is not None and ctx.cursor_y is not None
            else "-"
        )

        rows = [
            ("Active Window", _strip_emojis(ctx.active_window) or "Desktop"),
            ("Target App / File", target_str),
            ("Screen Canvas", _strip_emojis(ctx.screen_resolution) or "1024x576"),
            ("Cursor Target", cursor_str),
        ]

        fm_key = QFontMetricsF(self._meta_font)
        fm_val = QFontMetricsF(self._row_font)

        for key_label, value_text in rows:
            card_rect = QRectF(vp.left(), cur_y, row_w, self.CONTEXT_ROW_H)
            card_path = QPainterPath()
            card_path.addRoundedRect(card_rect, self.ROW_RADIUS, self.ROW_RADIUS)
            p.fillPath(card_path, _with_alpha(self._tokens["tab_active_bg"], 105))
            p.setPen(QPen(self._tokens["card_border"], 1.0))
            p.drawPath(card_path)

            key_w = fm_key.horizontalAdvance(key_label) + 12.0
            p.setFont(self._meta_font)
            p.setPen(self._tokens["text_muted"])
            p.drawText(
                QRectF(card_rect.left() + 10.0, card_rect.top(), key_w, card_rect.height()),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                key_label,
            )

            val_left = card_rect.left() + 10.0 + key_w + 6.0
            val_w = max(24.0, card_rect.right() - 10.0 - val_left)
            if key_label == "Target App / File" and value_text != "-":
                target_file = _strip_emojis(ctx.target_file) if ctx.target_file else ""
                chip_label = smart_short_path(target_file) if target_file else value_text
                fm_chip = QFontMetricsF(self._chip_font)
                chip_w = min(val_w, max(44.0, 26.0 + fm_chip.horizontalAdvance(chip_label)))
                chip_h = 19.0
                chip_rect = QRectF(
                    card_rect.right() - 10.0 - chip_w,
                    card_rect.center().y() - chip_h * 0.5,
                    chip_w,
                    chip_h,
                )
                draw_file_chip(
                    p,
                    chip_rect,
                    chip_label,
                    self._chip_font,
                    self._tokens.get("chip_bg", self._tokens["tab_active_bg"]),
                    self._tokens.get("chip_border", self._tokens["card_border"]),
                    self._tokens.get("chip_text", self._tokens["accent_cyan"]),
                    icon_color=self._tokens.get("chip_text", self._tokens["accent_cyan"]),
                    kind="file",
                    radius=5.0,
                )
            else:
                p.setFont(self._row_font)
                p.setPen(self._tokens["text_primary"])
                elided_val = fm_val.elidedText(value_text, Qt.TextElideMode.ElideMiddle, val_w)
                p.drawText(
                    QRectF(val_left, card_rect.top(), val_w, card_rect.height()),
                    int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                    elided_val,
                )

            cur_y += self.CONTEXT_ROW_H + self.ROW_GAP

        # Screenshot thumbnail preview if screenshot_b64 is decoded
        if self._cached_pixmap is not None and not self._cached_pixmap.isNull():
            cur_y += 2.0
            px_w = max(1, self._cached_pixmap.width())
            px_h = max(1, self._cached_pixmap.height())
            aspect = px_h / float(px_w)
            thumb_h = max(84.0, min(136.0, row_w * aspect))
            frame_rect = QRectF(vp.left(), cur_y, row_w, thumb_h)
            frame_path = QPainterPath()
            frame_path.addRoundedRect(frame_rect, self.ROW_RADIUS, self.ROW_RADIUS)
            p.fillPath(frame_path, self._tokens.get("bg_canvas", QColor(13, 13, 13)))

            p.save()
            p.setClipPath(frame_path)
            scaled = self._cached_pixmap.scaled(
                int(max(1, round(frame_rect.width()))),
                int(max(1, round(frame_rect.height()))),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            draw_x = frame_rect.x() + (frame_rect.width() - scaled.width()) * 0.5
            draw_y = frame_rect.y() + (frame_rect.height() - scaled.height()) * 0.5
            p.drawPixmap(QPointF(draw_x, draw_y), scaled)
            p.restore()

            p.setPen(QPen(self._tokens["card_border"], 1.0))
            p.drawPath(frame_path)
            cur_y += thumb_h + self.ROW_GAP

        return (cur_y + self._scroll_y) - vp.top()

    # ------------------------------------------------------------------
    # Tab 4: History
    # ------------------------------------------------------------------

    def _paint_history_tab(self, p: QPainter, vp: QRectF) -> float:
        if not self._history:
            empty_msg = _strip_emojis(self._strings.get("empty_history", "No previous tasks in session"))
            self._draw_empty_state(p, vp, empty_msg)
            return vp.height()

        cur_y = vp.top() - self._scroll_y
        row_w = vp.width() - 8.0
        fm_row = QFontMetricsF(self._row_font)
        fm_meta = QFontMetricsF(self._meta_font)
        fm_btn = QFontMetricsF(self._badge_font)

        pin_raw = _strip_emojis(self._strings.get("pin_task", "Pin")) or "Pin"
        unpin_raw = _strip_emojis(self._strings.get("unpin_task", "Pinned")) or "Pinned"
        pin_text_base = "Pin" if pin_raw.lower() == "pin task" else pin_raw
        unpin_text_base = "Pinned" if unpin_raw.lower() == "unpin task" else unpin_raw
        rerun_label = _strip_emojis(self._strings.get("rerun_task", "Re-run")) or "Re-run"

        for session in self._history:
            row_rect = QRectF(vp.left(), cur_y, row_w, self.HISTORY_ROW_H)
            is_current = self._task is not None and self._task.task_id == session.task_id

            row_path = QPainterPath()
            row_path.addRoundedRect(row_rect, self.ROW_RADIUS, self.ROW_RADIUS)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if is_current:
                p.fillPath(row_path, self._tokens["tab_active_bg"])
                p.setPen(QPen(self._tokens["card_border"], 1.0))
                p.drawPath(row_path)
            else:
                p.fillPath(row_path, _with_alpha(self._tokens["tab_active_bg"], 95))
                p.setPen(QPen(self._tokens["card_border"], 1.0))
                p.drawPath(row_path)

            # Status dot (strictly monochrome inside History list)
            status_norm = (session.status or "idle").strip().lower()
            if status_norm == "done":
                dot_color = self._tokens.get("check_done", QColor(163, 163, 163))
            elif status_norm == "running":
                dot_color = self._tokens.get("text_wordmark", QColor(229, 229, 229))
            elif status_norm == "failed":
                dot_color = self._tokens["text_muted"]
            else:
                dot_color = self._tokens["text_muted"]

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(dot_color)
            p.drawEllipse(QPointF(row_rect.left() + 13.0, row_rect.center().y()), 3.5, 3.5)
            p.setBrush(Qt.BrushStyle.NoBrush)

            # Action pills on right: [Pin] [Re-run]
            rerun_w = fm_btn.horizontalAdvance(rerun_label) + 22.0
            rerun_rect = QRectF(
                row_rect.right() - rerun_w - 6.0,
                row_rect.center().y() - 10.0,
                rerun_w,
                20.0,
            )

            pin_label = unpin_text_base if session.is_pinned else pin_text_base
            pin_w = fm_btn.horizontalAdvance(pin_label) + 22.0
            pin_rect = QRectF(
                rerun_rect.left() - pin_w - 5.0,
                row_rect.center().y() - 10.0,
                pin_w,
                20.0,
            )

            self._hit_items.append((QRectF(pin_rect), "pin", session.task_id))
            self._hit_items.append((QRectF(rerun_rect), "rerun", session.task_id))

            # Draw Pin pill
            pin_hover = self._hover_kind == "pin" and self._hover_id == session.task_id
            self._draw_action_pill(
                p,
                pin_rect,
                pin_label,
                icon_kind="pin",
                active=session.is_pinned,
                hovered=pin_hover,
            )

            # Draw Re-run pill
            rerun_hover = self._hover_kind == "rerun" and self._hover_id == session.task_id
            self._draw_action_pill(
                p,
                rerun_rect,
                rerun_label,
                icon_kind="rerun",
                active=False,
                hovered=rerun_hover,
            )

            # Completion %
            pct_str = f"{int(round(max(0.0, min(100.0, session.progress_pct))))}%"
            pct_w = fm_meta.horizontalAdvance(pct_str) + 6.0
            pct_rect = QRectF(pin_rect.left() - pct_w - 4.0, row_rect.top(), pct_w, row_rect.height())
            p.setFont(self._meta_font)
            p.setPen(self._tokens["text_muted"])
            p.drawText(
                pct_rect,
                int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                pct_str,
            )

            # Title
            title = _strip_emojis(session.title) or "Untitled Task"
            title_left = row_rect.left() + 24.0
            title_w = max(24.0, pct_rect.left() - 6.0 - title_left)
            p.setFont(self._row_font)
            p.setPen(self._tokens["text_primary"])
            elided = fm_row.elidedText(title, Qt.TextElideMode.ElideRight, title_w)
            p.drawText(
                QRectF(title_left, row_rect.top(), title_w, row_rect.height()),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                elided,
            )

            cur_y += self.HISTORY_ROW_H + self.ROW_GAP

        return (cur_y + self._scroll_y) - vp.top()

    # ------------------------------------------------------------------
    # Vector Icon & Shared Drawing Helpers
    # ------------------------------------------------------------------

    def _draw_empty_state(self, p: QPainter, vp: QRectF, message: str) -> None:
        p.setFont(self._row_font)
        p.setPen(self._tokens["text_muted"])
        p.drawText(
            vp,
            int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
            message,
        )

    def _draw_done_checkmark(self, p: QPainter, cx: float, cy: float, scale: float) -> None:
        check_col = self._tokens.get("check_done", QColor(163, 163, 163))
        p.save()
        p.translate(cx, cy)
        p.scale(scale, scale)

        check_path = QPainterPath()
        check_path.moveTo(-4.4, 0.2)
        check_path.lineTo(-1.3, 3.3)
        check_path.lineTo(4.6, -3.2)
        pen = QPen(check_col, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(check_path)
        p.restore()

    def _draw_spinner(self, p: QPainter, cx: float, cy: float, radius: float, color: QColor) -> None:
        rect = QRectF(cx - radius, cy - radius, radius * 2.0, radius * 2.0)
        p.setPen(QPen(self._tokens.get("border_core", QColor(51, 51, 51)), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(rect)

        pen = QPen(color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        start_angle = int(round(-self._spinner_angle * 16.0))
        span_angle = int(round(-115.0 * 16.0))
        p.drawArc(rect, start_angle, span_angle)

    def _draw_pending_checkbox(self, p: QPainter, cx: float, cy: float) -> None:
        rect = QRectF(cx - 6.0, cy - 6.0, 12.0, 12.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 2.0, 2.0)
        p.setPen(QPen(self._tokens.get("checkbox_border", QColor(102, 102, 102)), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    def _draw_failed_cross(self, p: QPainter, cx: float, cy: float) -> None:
        rect = QRectF(cx - 6.0, cy - 6.0, 12.0, 12.0)
        badge_path = QPainterPath()
        badge_path.addRoundedRect(rect, 2.0, 2.0)
        p.setPen(QPen(self._tokens["text_secondary"], 1.4))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(badge_path)

        pen = QPen(self._tokens.get("text_body", QColor(212, 212, 212)), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(QPointF(cx - 2.6, cy - 2.6), QPointF(cx + 2.6, cy + 2.6))
        p.drawLine(QPointF(cx + 2.6, cy - 2.6), QPointF(cx - 2.6, cy + 2.6))

    def _draw_blocked_icon(self, p: QPainter, cx: float, cy: float) -> None:
        """Draw a monochrome blocked/halted vector icon (rounded square with slash/bar)."""
        rect = QRectF(cx - 6.0, cy - 6.0, 12.0, 12.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 2.5, 2.5)
        p.setPen(QPen(self._tokens["text_status"], 1.4))
        p.setBrush(self._tokens.get("tab_active_bg", QColor(32, 32, 32)))
        p.drawPath(path)
        p.setPen(QPen(self._tokens["text_primary"], 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(cx - 2.8, cy), QPointF(cx + 2.8, cy))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _draw_skipped_icon(self, p: QPainter, cx: float, cy: float) -> None:
        """Draw a monochrome skipped vector icon (muted rounded box with diagonal slash)."""
        rect = QRectF(cx - 6.0, cy - 6.0, 12.0, 12.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 2.0, 2.0)
        p.setPen(QPen(self._tokens["text_muted"], 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setPen(QPen(self._tokens["text_muted"], 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(cx - 2.5, cy + 2.5), QPointF(cx + 2.5, cy - 2.5))

    def _draw_mono_tag(
        self,
        p: QPainter,
        rect: QRectF,
        label: str,
        highlighted: bool = False,
    ) -> None:
        """Draw a compact monochrome monospace tag pill (subagent role or audit badge)."""
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)
        fill = self._tokens["tab_active_bg"] if highlighted else self._tokens.get("chip_bg", QColor(26, 26, 26))
        border = self._tokens.get("border_core", QColor(51, 51, 51)) if highlighted else self._tokens["card_border"]
        fg = self._tokens["text_primary"] if highlighted else self._tokens["text_status"]
        p.fillPath(path, fill)
        p.setPen(QPen(border, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        fm = QFontMetricsF(self._badge_font)
        p.setFont(self._badge_font)
        p.setPen(fg)
        elided = fm.elidedText(label, Qt.TextElideMode.ElideRight, max(8.0, rect.width() - 6.0))
        p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), elided)

    def _draw_chevron(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        rotation_deg: float,
        color: QColor,
    ) -> None:
        p.save()
        p.translate(cx, cy)
        p.rotate(rotation_deg)
        chev = QPainterPath()
        chev.moveTo(-2.0, -3.5)
        chev.lineTo(2.0, 0.0)
        chev.lineTo(-2.0, 3.5)
        pen = QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(chev)
        p.restore()

    def _draw_action_pill(
        self,
        p: QPainter,
        rect: QRectF,
        label: str,
        icon_kind: str,
        active: bool,
        hovered: bool,
    ) -> None:
        path = QPainterPath()
        path.addRoundedRect(rect, 6.0, 6.0)

        if active:
            fill = self._tokens["tab_active_bg"]
            border = _with_alpha(self._tokens.get("accent_neutral", self._tokens["text_primary"]), 100)
            fg = self._tokens["text_primary"]
        elif hovered:
            fill = self._tokens["card_hover_bg"]
            border = self._tokens["input_border"]
            fg = self._tokens["text_primary"]
        else:
            fill = _with_alpha(self._tokens["tab_active_bg"], 150)
            border = self._tokens["card_border"]
            fg = self._tokens["text_secondary"]

        p.fillPath(path, fill)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(border, 1.0))
        p.drawPath(path)

        icon_cx = rect.left() + 9.0
        icon_cy = rect.center().y()
        if icon_kind == "pin":
            self._draw_pin_icon(p, icon_cx, icon_cy, fg, filled=active)
        else:
            self._draw_rerun_icon(p, icon_cx, icon_cy, fg)

        p.setFont(self._badge_font)
        p.setPen(fg)
        p.drawText(
            QRectF(rect.left() + 15.0, rect.top(), rect.width() - 19.0, rect.height()),
            int(Qt.AlignmentFlag.AlignCenter),
            label,
        )

    def _draw_pin_icon(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        color: QColor,
        filled: bool,
    ) -> None:
        p.save()
        p.translate(cx, cy)
        pen = QPen(color, 1.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(color if filled else Qt.BrushStyle.NoBrush)
        head = QPainterPath()
        head.moveTo(-2.5, -3.5)
        head.lineTo(2.5, -3.5)
        head.lineTo(1.8, -0.5)
        head.lineTo(3.2, 1.0)
        head.lineTo(-3.2, 1.0)
        head.lineTo(-1.8, -0.5)
        head.closeSubpath()
        p.drawPath(head)
        p.drawLine(QPointF(0.0, 1.0), QPointF(0.0, 4.0))
        p.restore()

    def _draw_rerun_icon(self, p: QPainter, cx: float, cy: float, color: QColor) -> None:
        p.save()
        p.translate(cx, cy)
        pen = QPen(color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        arc_rect = QRectF(-3.4, -3.4, 6.8, 6.8)
        p.drawArc(arc_rect, 45 * 16, 265 * 16)
        # Arrowhead at top-right
        p.drawLine(QPointF(1.2, -3.3), QPointF(3.3, -3.2))
        p.drawLine(QPointF(3.3, -3.2), QPointF(3.1, -1.1))
        p.restore()

    def _draw_detail_drawer(
        self,
        p: QPainter,
        rect: QRectF,
        body_text: str,
        accent_color: QColor,
        audit_line: str = "",
    ) -> None:
        drawer_path = QPainterPath()
        drawer_path.addRoundedRect(rect, self.ROW_RADIUS, self.ROW_RADIUS)

        # Dark recessed monospace drawer surface (#0D0D0D)
        drawer_bg = self._tokens.get("bg_canvas", QColor(13, 13, 13))
        p.fillPath(drawer_path, drawer_bg)

        p.save()
        p.setClipPath(drawer_path)

        # Subtle monochrome left accent bar
        p.fillRect(QRectF(rect.left(), rect.top(), 2.0, rect.height()), _with_alpha(accent_color, 130))

        inner = QRectF(rect.left() + 10.0, rect.top() + 6.0, max(10.0, rect.width() - 18.0), max(10.0, rect.height() - 12.0))
        p.setFont(self._mono_font)
        p.setPen(self._tokens["text_secondary"])

        combined = body_text or ""
        if audit_line:
            audit_prefix = f"Audit: {audit_line}"
            combined = f"{combined}\n{audit_prefix}" if combined else audit_prefix

        p.drawText(
            inner,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            combined,
        )
        p.restore()

        p.setPen(QPen(self._tokens["card_border"], 1.0))
        p.drawPath(drawer_path)

    def _draw_scrollbar(self, p: QPainter, vp: QRectF, content_h: float) -> None:
        if content_h <= vp.height() or vp.height() <= 0.0:
            return
        track_h = vp.height() - 6.0
        thumb_h = max(20.0, track_h * (vp.height() / content_h))
        scroll_ratio = self._scroll_y / max(1.0, self._max_scroll)
        thumb_y = vp.top() + 3.0 + (track_h - thumb_h) * scroll_ratio
        bar_rect = QRectF(vp.right() - 4.0, thumb_y, 3.0, thumb_h)
        bar_path = QPainterPath()
        bar_path.addRoundedRect(bar_rect, 1.5, 1.5)
        p.fillPath(bar_path, _with_alpha(self._tokens["text_muted"], 110))

    # ------------------------------------------------------------------
    # Layout, Geometry & Cache Helpers
    # ------------------------------------------------------------------

    def _viewport_rect(self) -> QRectF:
        return QRectF(
            self.PAD_X,
            self.HEADER_HEIGHT + self.PAD_Y,
            max(10.0, float(self.width()) - 2.0 * self.PAD_X),
            max(10.0, float(self.height()) - self.HEADER_HEIGHT - 2.0 * self.PAD_Y),
        )

    def _compute_tab_rects(self) -> None:
        w = max(80.0, float(self.width()))
        inner_x = 10.0
        inner_w = w - 20.0

        sub_badge = ""
        if self._task is not None and self._task.subtasks:
            done_cnt = sum(1 for s in self._task.subtasks if s.status == SubTaskStatus.DONE)
            sub_badge = f"{done_cnt}/{len(self._task.subtasks)}"

        tools_badge = ""
        if self._task is not None and self._task.tool_steps:
            tools_badge = str(len(self._task.tool_steps))

        badges = {
            "subtasks": sub_badge,
            "tools": tools_badge,
            "context": "",
            "history": "",
        }
        label_keys = {
            "subtasks": ("tab_subtasks", "Sub-tasks"),
            "tools": ("tab_tools", "Tools"),
            "context": ("tab_context", "Context"),
            "history": ("tab_history", "History"),
        }

        fm_tab = QFontMetricsF(self._tab_font)
        fm_badge = QFontMetricsF(self._badge_font)
        natural_widths: List[float] = []
        for key in TAB_KEYS:
            s_key, fallback = label_keys[key]
            label = _strip_emojis(self._strings.get(s_key, fallback)) or fallback
            badge = badges[key]
            lw = fm_tab.horizontalAdvance(label)
            bw = (fm_badge.horizontalAdvance(badge) + 10.0 + 5.0) if badge else 0.0
            natural_widths.append(lw + bw + 16.0)

        total_nat = sum(natural_widths)
        if total_nat <= 0.0:
            widths = [inner_w / float(len(TAB_KEYS))] * len(TAB_KEYS)
        elif total_nat <= inner_w:
            extra = (inner_w - total_nat) / float(len(TAB_KEYS))
            widths = [nw + extra for nw in natural_widths]
        else:
            scale = inner_w / total_nat
            widths = [nw * scale for nw in natural_widths]

        rects: Dict[str, QRectF] = {}
        cur_x = inner_x
        for key, tab_w in zip(TAB_KEYS, widths):
            rects[key] = QRectF(cur_x, 0.0, tab_w, self.HEADER_HEIGHT)
            cur_x += tab_w
        self._tab_rects = rects

    def _is_tool_expandable(self, step: ToolTraceItem) -> bool:
        return bool(step.has_arrow or step.full_text or step.audit_reason)

    def _format_tool_drawer_text(self, step: ToolTraceItem) -> str:
        text = _strip_emojis(step.full_text)
        if text:
            return text
        return _strip_emojis(step.detail) or _strip_emojis(step.verb)

    def _measure_drawer_height(self, text: str, text_width: float) -> float:
        clean = text or ""
        if not clean:
            return 34.0
        fm = QFontMetricsF(self._mono_font)
        bounds = fm.boundingRect(
            QRectF(0.0, 0.0, max(40.0, text_width), 600.0),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            clean,
        )
        return max(36.0, min(148.0, bounds.height() + 20.0))

    def _measure_tool_drawer_height(self, step: ToolTraceItem, text_width: float) -> float:
        body = self._format_tool_drawer_text(step)
        audit = _strip_emojis(step.audit_reason)
        if audit:
            audit_prefix = f"Audit: {audit}"
            body = f"{body}\n{audit_prefix}" if body else audit_prefix
        return self._measure_drawer_height(body, text_width)

    def _compute_content_height(self) -> float:
        vp = self._viewport_rect()
        row_w = vp.width() - 8.0

        if self._active_tab == "subtasks":
            if self._task is None or not self._task.subtasks:
                return vp.height()
            total = 0.0
            for sub in self._task.subtasks:
                total += self.SUBTASK_ROW_H + self.ROW_GAP
                detail_body = _strip_emojis(sub.detail or sub.audit_reason or sub.result_summary)
                if (
                    sub.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED)
                    and detail_body
                    and sub.id in self._expanded_failed_subtasks
                ):
                    total += self._measure_drawer_height(detail_body, row_w - 24.0) + self.ROW_GAP
            return total

        if self._active_tab == "tools":
            if self._task is None or not self._task.tool_steps:
                return vp.height()
            total = 0.0
            for step in self._task.tool_steps:
                total += self.TOOL_ROW_H + self.ROW_GAP
                anim = self._tool_expand_anim.get(step.id, 1.0 if step.is_expanded else 0.0)
                if anim > 0.01 and self._is_tool_expandable(step):
                    total += self._measure_tool_drawer_height(step, row_w - 20.0) * anim + self.ROW_GAP
            return total

        if self._active_tab == "context":
            if self._task is None:
                return vp.height()
            total = 4.0 * (self.CONTEXT_ROW_H + self.ROW_GAP)
            if self._cached_pixmap is not None and not self._cached_pixmap.isNull():
                px_w = max(1, self._cached_pixmap.width())
                px_h = max(1, self._cached_pixmap.height())
                thumb_h = max(84.0, min(136.0, row_w * (px_h / float(px_w))))
                total += 2.0 + thumb_h + self.ROW_GAP
            return total

        if not self._history:
            return vp.height()
        return len(self._history) * (self.HISTORY_ROW_H + self.ROW_GAP)

    def _recompute_scroll_bounds(self) -> None:
        vp = self._viewport_rect()
        content_h = self._compute_content_height()
        self._max_scroll = max(0.0, content_h - vp.height())
        self._target_scroll_y = max(0.0, min(self._max_scroll, self._target_scroll_y))
        self._scroll_y = max(0.0, min(self._max_scroll, self._scroll_y))

    def _refresh_hit_items(self) -> None:
        """Rebuild interactive hit regions deterministically (even prior to first paint)."""
        vp = self._viewport_rect()
        row_w = vp.width() - 8.0
        cur_y = vp.top() - self._scroll_y
        items: List[Tuple[QRectF, str, str]] = []

        if self._active_tab == "subtasks" and self._task is not None:
            for sub in self._task.subtasks:
                row_rect = QRectF(vp.left(), cur_y, row_w, self.SUBTASK_ROW_H)
                detail_body = _strip_emojis(sub.detail or sub.audit_reason or sub.result_summary)
                is_exp = sub.status in (SubTaskStatus.FAILED, SubTaskStatus.BLOCKED) and bool(detail_body)
                if is_exp:
                    items.append((row_rect, "subtask", sub.id))
                cur_y += self.SUBTASK_ROW_H + self.ROW_GAP
                if is_exp and sub.id in self._expanded_failed_subtasks:
                    cur_y += self._measure_drawer_height(detail_body, row_w - 24.0) + self.ROW_GAP

        elif self._active_tab == "tools" and self._task is not None:
            for step in self._task.tool_steps:
                row_rect = QRectF(vp.left(), cur_y, row_w, self.TOOL_ROW_H)
                if self._is_tool_expandable(step):
                    items.append((row_rect, "tool", step.id))
                cur_y += self.TOOL_ROW_H + self.ROW_GAP
                anim = self._tool_expand_anim.get(step.id, 1.0 if step.is_expanded else 0.0)
                if anim > 0.01 and self._is_tool_expandable(step):
                    cur_y += self._measure_tool_drawer_height(step, row_w - 20.0) * anim + self.ROW_GAP

        elif self._active_tab == "history":
            fm_btn = QFontMetricsF(self._badge_font)
            pin_base = _strip_emojis(self._strings.get("pin_task", "Pin")) or "Pin"
            unpin_base = _strip_emojis(self._strings.get("unpin_task", "Pinned")) or "Pinned"
            rerun_label = _strip_emojis(self._strings.get("rerun_task", "Re-run")) or "Re-run"
            rerun_w = fm_btn.horizontalAdvance(rerun_label) + 22.0

            for session in self._history:
                row_rect = QRectF(vp.left(), cur_y, row_w, self.HISTORY_ROW_H)
                rerun_rect = QRectF(
                    row_rect.right() - rerun_w - 6.0,
                    row_rect.center().y() - 10.0,
                    rerun_w,
                    20.0,
                )
                pin_label = unpin_base if session.is_pinned else pin_base
                pin_w = fm_btn.horizontalAdvance(pin_label) + 22.0
                pin_rect = QRectF(
                    rerun_rect.left() - pin_w - 5.0,
                    row_rect.center().y() - 10.0,
                    pin_w,
                    20.0,
                )
                items.append((pin_rect, "pin", session.task_id))
                items.append((rerun_rect, "rerun", session.task_id))
                cur_y += self.HISTORY_ROW_H + self.ROW_GAP

        self._hit_items = items

    def _toggle_tool_step(self, tool_id: str) -> None:
        if self._task is None:
            return
        for step in self._task.tool_steps:
            if step.id == tool_id:
                step.is_expanded = not step.is_expanded
                if step.id not in self._tool_expand_anim:
                    self._tool_expand_anim[step.id] = 0.0 if step.is_expanded else 1.0
                self.step_expanded_toggled.emit(step.id, step.is_expanded)
                self._recompute_scroll_bounds()
                self.update()
                return

    def _update_hover_state(self, pos: QPointF) -> None:
        self._compute_tab_rects()
        new_tab: Optional[str] = None
        new_kind: Optional[str] = None
        new_id: Optional[str] = None

        for key, rect in self._tab_rects.items():
            if rect.contains(pos):
                new_tab = key
                break

        if new_tab is None and self._viewport_rect().contains(pos):
            self._refresh_hit_items()
            for rect, kind, target_id in reversed(self._hit_items):
                if rect.contains(pos):
                    new_kind = kind
                    new_id = target_id
                    break

        if (new_tab, new_kind, new_id) != (self._hover_tab, self._hover_kind, self._hover_id):
            self._hover_tab = new_tab
            self._hover_kind = new_kind
            self._hover_id = new_id
            pointing = (new_tab is not None) or (new_kind is not None)
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if pointing else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def _update_screenshot_cache(self, b64_str: str) -> None:
        clean = (b64_str or "").strip()
        if clean == self._cached_b64:
            return
        self._cached_b64 = clean
        if not clean:
            self._cached_pixmap = None
            return
        try:
            if "," in clean and clean.startswith("data:image"):
                clean = clean.split(",", 1)[1]
            raw = base64.b64decode(clean, validate=False)
            pix = QPixmap()
            if pix.loadFromData(raw):
                self._cached_pixmap = pix
            else:
                self._cached_pixmap = None
        except Exception:
            self._cached_pixmap = None

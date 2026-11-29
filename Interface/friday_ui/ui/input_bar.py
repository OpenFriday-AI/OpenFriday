"""
TranscriptCard and BottomInputBar widgets for Friday AI Desktop Assistant.

Provides:
- TranscriptCard: Glassmorphic nested transcript bubble with accent speaker
  prefix, wheel-scrollable wrapped text, and a hover-revealed vector Copy pill.
- BottomInputBar: Rounded glass command capsule with animated focus glow,
  backwards-compatible `text_input` QLineEdit, vector Send button, and
  audio-reactive pulsing vector Mic button.
"""

from __future__ import annotations

import html
import math
from typing import Dict, Optional

try:
    from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PyQt6.QtWidgets import (
        QApplication,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    from PySide6.QtCore import (
        QEvent,
        QObject,
        QPointF,
        QRectF,
        QSize,
        Qt,
        QTimer,
        Signal as pyqtSignal,
    )
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PySide6.QtWidgets import (
        QApplication,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

from .ui_chips import format_elapsed, make_mono_font, make_ui_font, tokenize_file_refs


def _default_tokens() -> Dict[str, QColor]:
    """Return fallback OLED monochrome color tokens before ThemeBridge injects them."""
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
        "placeholder": QColor(102, 102, 102),
        "icon_muted": QColor(115, 115, 115),
        "text_muted": QColor(115, 115, 115),
        "section_header": QColor(122, 122, 122),
        "text_secondary": QColor(142, 142, 142),
        "text_status": QColor(163, 163, 163),
        "text_body": QColor(212, 212, 212),
        "text_wordmark": QColor(229, 229, 229),
        "text_primary": QColor(237, 237, 237),
        "chip_bg": QColor(31, 31, 31),
        "chip_border": QColor(42, 42, 42),
        "chip_text": QColor(237, 237, 237),
        "accent_neutral": QColor(229, 229, 229),
        "accent_cyan": QColor(212, 212, 212),
        "accent_violet": QColor(163, 163, 163),
        "status_online": QColor(74, 222, 128),
        "status_listening": QColor(237, 237, 237),
    }


def _lerp(a: float, b: float, t: float) -> float:
    """Linearly interpolate between a and b using clamped factor t."""
    k = max(0.0, min(1.0, t))
    return a + (b - a) * k


def _lerp_color(c1: QColor, c2: QColor, t: float) -> QColor:
    """Linearly interpolate RGBA channels between two QColor instances."""
    k = max(0.0, min(1.0, t))
    return QColor(
        int(round(_lerp(c1.red(), c2.red(), k))),
        int(round(_lerp(c1.green(), c2.green(), k))),
        int(round(_lerp(c1.blue(), c2.blue(), k))),
        int(round(_lerp(c1.alpha(), c2.alpha(), k))),
    )


def _with_alpha(color: QColor, alpha: int) -> QColor:
    """Return a copy of color with alpha clamped to [0, 255]."""
    out = QColor(color)
    out.setAlpha(max(0, min(255, alpha)))
    return out


class _CopyPillButton(QWidget):
    """Subtle top-right floating pill button with vector copy/check glyph."""

    clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._label_copy = "Copy"
        self._label_copied = "Copied"
        self._copied = False
        self._hovered = False
        self._opacity = 0.0
        self._tokens = _default_tokens()

        self._font = make_ui_font(11, QFont.Weight.Medium)

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("Copy transcript")
        self._sync_size()

    def set_labels(self, copy_text: str, copied_text: str) -> None:
        self._label_copy = (copy_text or "Copy").strip() or "Copy"
        self._label_copied = (copied_text or "Copied").strip() or "Copied"
        self._sync_size()
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def set_copied(self, copied: bool) -> None:
        if self._copied != copied:
            self._copied = copied
            self._sync_size()
            self.update()

    def set_opacity(self, opacity: float) -> None:
        clamped = max(0.0, min(1.0, opacity))
        if abs(self._opacity - clamped) > 0.005:
            self._opacity = clamped
            self.setVisible(clamped > 0.02)
            self.update()

    def _current_text(self) -> str:
        return self._label_copied if self._copied else self._label_copy

    def _sync_size(self) -> None:
        self.setFont(self._font)
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self._current_text())
        self.setFixedSize(max(56, text_w + 28), 22)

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
        if self._opacity <= 0.02:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setOpacity(self._opacity)

        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        radius = 6.0

        bg_base = self._tokens.get("card_hover_bg", QColor(28, 28, 28))
        fill = _with_alpha(bg_base, 250 if self._hovered else 235)
        primary = self._tokens.get("text_primary", QColor(237, 237, 237))
        border_base = self._tokens.get("bubble_border", QColor(42, 42, 42))

        if self._copied:
            border_color = QColor(82, 82, 82)
            fg_color = primary
        elif self._hovered:
            border_color = QColor(82, 82, 82)
            fg_color = primary
        else:
            border_color = border_base
            fg_color = self._tokens.get("text_status", QColor(163, 163, 163))

        painter.setBrush(QBrush(fill))
        painter.setPen(QPen(border_color, 1.0))
        painter.drawRoundedRect(rect, radius, radius)

        # Draw crisp vector copy or checkmark icon on the left
        icon_pen = QPen(fg_color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(icon_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        cy = self.height() * 0.5
        if self._copied:
            check = QPainterPath()
            check.moveTo(9.5, cy)
            check.lineTo(12.2, cy + 2.7)
            check.lineTo(17.0, cy - 2.6)
            painter.drawPath(check)
        else:
            painter.drawRoundedRect(QRectF(9.0, cy - 2.6, 5.4, 6.2), 1.2, 1.2)
            back = QPainterPath()
            back.moveTo(11.3, cy - 2.6)
            back.lineTo(11.3, cy - 4.4)
            back.lineTo(16.7, cy - 4.4)
            back.lineTo(16.7, cy + 1.8)
            back.lineTo(14.5, cy + 1.8)
            painter.drawPath(back)

        painter.setFont(self._font)
        painter.setPen(fg_color)
        text_rect = QRectF(20.0, 0.0, self.width() - 26.0, self.height())
        painter.drawText(
            text_rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            self._current_text(),
        )


class TranscriptCard(QWidget):
    """
    OLED monochrome contextual response bubble displaying Friday's assistant response.

    Renders an 8px-radius #161616 container with 1px #2A2A2A border, optional
    activity duration line, wrapped 13px prose with 1.45 line height, wheel
    scrollability, and a hover-revealed monochrome Copy pill.
    """

    CARD_RADIUS = 8.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._strings: Dict[str, str] = {"copy_response": "Copy", "copied": "Copied"}
        self._speaker: str = "Friday"
        self._transcript_text: str = ""
        self._activity_status: str = ""
        self._activity_elapsed_s: float = 0.0
        self._activity_steps: int = 0
        self._is_hovered: bool = False
        self._hover_progress: float = 0.0
        self._copied_remaining: float = 0.0

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setMinimumHeight(68)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Friday transcript")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 11)
        layout.setSpacing(5)

        self._activity_label = QLabel(self)
        self._activity_label.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._activity_label.setFont(make_mono_font(11, QFont.Weight.Normal))
        self._activity_label.setVisible(False)
        layout.addWidget(self._activity_label)

        self._scroll_area = QScrollArea(self)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll_area.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._scroll_area.viewport().setAutoFillBackground(False)
        self._scroll_area.viewport().setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._scroll_area.viewport().installEventFilter(self)

        self._text_label = QLabel(self._scroll_area)
        self._text_label.setWordWrap(True)
        self._text_label.setMargin(0)
        self._text_label.setIndent(0)
        self._text_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._text_label.setTextFormat(Qt.TextFormat.RichText)
        self._text_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._text_label.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._text_label.setStyleSheet("background: transparent;")
        self._text_label.installEventFilter(self)
        self._text_label.setFont(make_ui_font(13, QFont.Weight.Normal))

        self._scroll_area.setWidget(self._text_label)
        layout.addWidget(self._scroll_area, 1)

        self._copy_button = _CopyPillButton(self)
        self._copy_button.setVisible(False)
        self._copy_button.clicked.connect(self.copy_transcript)

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(self._reset_copied_state)

        self._apply_scrollbar_style()
        self._render_transcript_html()
        self._position_copy_button()

    @property
    def transcript_text(self) -> str:
        """Return the current raw transcript text."""
        return self._transcript_text

    def set_transcript(self, text: str, speaker: str = "Friday") -> None:
        """Update the displayed speaker metadata and scrollable wrapped transcript text."""
        self._transcript_text = text or ""
        clean_speaker = (speaker or "Friday").strip().rstrip(":")
        self._speaker = clean_speaker or "Friday"
        self._render_transcript_html()
        self._scroll_area.verticalScrollBar().setValue(0)
        self._text_label.updateGeometry()
        self.updateGeometry()
        if self.parentWidget() is not None:
            self.parentWidget().updateGeometry()
        self.update()

    def set_task_summary(self, status: str = "", elapsed_s: float = 0.0, step_count: int = 0) -> None:
        """Update the muted activity summary line ('Worked for Xs >' / 'Working')."""
        self._activity_status = (status or "").strip().lower()
        self._activity_elapsed_s = max(0.0, float(elapsed_s or 0.0))
        self._activity_steps = max(0, int(step_count or 0))
        self._render_activity_header()
        self.updateGeometry()
        if self.parentWidget() is not None:
            self.parentWidget().updateGeometry()

    def set_strings(self, strings: Dict[str, str]) -> None:
        """Apply localized UI strings for Copy/Copied states."""
        if strings:
            self._strings.update(strings)
        self._copy_button.set_labels(
            self._strings.get("copy_response", "Copy"),
            self._strings.get("copied", "Copied"),
        )
        self._position_copy_button()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        """Apply glassmorphic QColor tokens and refresh rendering."""
        if tokens:
            merged = _default_tokens()
            merged.update(tokens)
            self._tokens = merged
        self._copy_button.set_tokens(self._tokens)
        self._apply_scrollbar_style()
        self._render_activity_header()
        self._render_transcript_html()
        self.update()

    def copy_transcript(self) -> None:
        """Copy raw transcript text to the system clipboard and show Copied feedback."""
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._transcript_text)
        self._copied_remaining = 1.6
        self._hover_progress = max(self._hover_progress, 1.0)
        self._copy_button.set_copied(True)
        self._copy_button.set_opacity(1.0)
        self._position_copy_button()
        self._copy_reset_timer.start(1650)

    def tick(self, dt: float) -> None:
        """Advance smooth Copy pill hover fade and Copied feedback countdown."""
        clamped_dt = max(0.0, min(0.1, float(dt)))
        if clamped_dt <= 0.0:
            return

        if self._copied_remaining > 0.0:
            self._copied_remaining = max(0.0, self._copied_remaining - clamped_dt)
            if self._copied_remaining == 0.0:
                self._reset_copied_state()

        target_hover = 1.0 if (self._is_hovered or self._copied_remaining > 0.0) else 0.0
        if abs(self._hover_progress - target_hover) > 0.005:
            rate = min(1.0, clamped_dt * 12.0)
            self._hover_progress = _lerp(self._hover_progress, target_hover, rate)
            self._copy_button.set_opacity(self._hover_progress)
            self.update()

    def sizeHint(self) -> QSize:
        w = max(240, self.width() if self.width() > 40 else 420)
        vp_w = self._scroll_area.viewport().width()
        inner_w = max(120, (vp_w - 6) if vp_w > 40 else (w - 38))
        text_h = self._text_label.heightForWidth(inner_w)
        if text_h <= 0:
            text_h = self._text_label.sizeHint().height()
        header_h = (max(16, self._activity_label.sizeHint().height()) + 5) if self._activity_label.isVisible() else 0
        max_h = self.maximumHeight() if self.maximumHeight() < 10000 else 168
        desired_h = max(68, min(max_h, int(math.ceil(text_h + header_h + 28))))
        return QSize(w, desired_h)

    def minimumSizeHint(self) -> QSize:
        return QSize(200, 68)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)  # type: ignore[arg-type]
        self._position_copy_button()
        self.updateGeometry()

    def enterEvent(self, event: object) -> None:
        self._set_hovered(True)
        super().enterEvent(event)  # type: ignore[arg-type]

    def leaveEvent(self, event: object) -> None:
        self._set_hovered(False)
        super().leaveEvent(event)  # type: ignore[arg-type]

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (self._scroll_area.viewport(), self._text_label):
            if event.type() == QEvent.Type.Enter:
                self._set_hovered(True)
            elif event.type() == QEvent.Type.Leave and not self.rect().contains(self.mapFromGlobal(self.cursor().pos())):
                self._set_hovered(False)
        return super().eventFilter(watched, event)

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))

        bubble_bg = self._tokens.get("bubble_bg", QColor(22, 22, 22))
        card_hover = self._tokens.get("card_hover_bg", QColor(28, 28, 28))
        fill_color = _lerp_color(bubble_bg, card_hover, self._hover_progress * 0.45)
        border_color = self._tokens.get("bubble_border", QColor(42, 42, 42))

        path = QPainterPath()
        path.addRoundedRect(rect, self.CARD_RADIUS, self.CARD_RADIUS)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(fill_color))
        painter.drawPath(path)

        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(border_color, 1.0))
        painter.drawPath(path)

    def _set_hovered(self, hovered: bool) -> None:
        if self._is_hovered != hovered:
            self._is_hovered = hovered
            if hovered and self._hover_progress < 0.05 and self._transcript_text:
                # Provide immediate visibility when external tick loop is inactive
                self._hover_progress = 1.0
                self._copy_button.set_opacity(1.0)
            elif not hovered and self._copied_remaining <= 0.0:
                self._hover_progress = 0.0
                self._copy_button.set_opacity(0.0)
            self.update()

    def _reset_copied_state(self) -> None:
        self._copied_remaining = 0.0
        self._copy_button.set_copied(False)
        self._position_copy_button()
        if not self._is_hovered:
            self._hover_progress = 0.0
            self._copy_button.set_opacity(0.0)
        self.update()

    def _position_copy_button(self) -> None:
        x = max(8, self.width() - self._copy_button.width() - 8)
        self._copy_button.move(x, 7)
        self._copy_button.raise_()

    def _apply_scrollbar_style(self) -> None:
        muted = self._tokens.get("text_muted", QColor(124, 130, 146))
        thumb_rgba = f"rgba({muted.red()}, {muted.green()}, {muted.blue()}, 90)"
        thumb_hover_rgba = f"rgba({muted.red()}, {muted.green()}, {muted.blue()}, 150)"
        self._scroll_area.setStyleSheet(
            f"""
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QScrollBar:vertical {{
                background: transparent;
                width: 5px;
                margin: 2px 0px 2px 0px;
            }}
            QScrollBar::handle:vertical {{
                background: {thumb_rgba};
                border-radius: 2px;
                min-height: 20px;
            }}
            QScrollBar::handle:vertical:hover {{
                background: {thumb_hover_rgba};
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
            QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
                background: transparent;
                height: 0px;
            }}
            """
        )

    def _render_activity_header(self) -> None:
        status = self._activity_status
        section_col = self._tokens.get("section_header", QColor(122, 122, 122))
        if status == "running":
            step_part = f" · {self._activity_steps} steps" if self._activity_steps > 0 else ""
            time_part = f" ({format_elapsed(self._activity_elapsed_s)})" if self._activity_elapsed_s >= 1.0 else ""
            label_text = f"Working{step_part}{time_part}  >"
        elif status == "done":
            dur = format_elapsed(self._activity_elapsed_s) if self._activity_elapsed_s > 0.0 else "task"
            label_text = f"Worked for {dur}  >" if self._activity_elapsed_s > 0.0 else "Completed  >"
        elif status == "failed":
            dur = format_elapsed(self._activity_elapsed_s) if self._activity_elapsed_s > 0.0 else ""
            label_text = f"Failed after {dur}  >" if dur else "Task failed  >"
        elif status == "blocked":
            label_text = "Blocked by safety policy  >"
        elif status == "cancelled":
            label_text = "Task cancelled  >"
        else:
            self._activity_label.setVisible(False)
            return

        self._activity_label.setStyleSheet(f"color: {section_col.name()}; background: transparent;")
        self._activity_label.setText(label_text)
        self._activity_label.setVisible(True)

    def _render_transcript_html(self) -> None:
        body_col = self._tokens.get("text_body", QColor(212, 212, 212))
        secondary = self._tokens.get("text_secondary", QColor(142, 142, 142))
        chip_bg = self._tokens.get("border_header", QColor(31, 31, 31))
        chip_fg = self._tokens.get("text_primary", QColor(237, 237, 237))

        if not self._transcript_text:
            placeholder = html.escape(self._strings.get("idle_subtitle", "Ask Friday to inspect files or automate a task."))
            content = (
                f'<div style="line-height: 1.45; background: transparent;">'
                f'<span style="color: {secondary.name()};">{placeholder}</span>'
                f"</div>"
            )
            self._text_label.setText(content)
            return

        parts: list[str] = []
        for seg, is_chip, _kind in tokenize_file_refs(self._transcript_text):
            escaped = html.escape(seg).replace("\n", "<br/>")
            if is_chip:
                parts.append(
                    f'<code style="background-color: {chip_bg.name()}; color: {chip_fg.name()}; '
                    f'font-family: \'JetBrains Mono\', Monospace; font-size: 12px;">&nbsp;{escaped}&nbsp;</code>'
                )
            else:
                parts.append(f'<span style="color: {body_col.name()};">{escaped}</span>')

        content = (
            f'<div style="line-height: 1.45; background: transparent;">'
            f'{"".join(parts)}'
            f"</div>"
        )
        self._text_label.setText(content)


class _SendButton(QWidget):
    """16px monochrome outline paper-plane Send button."""

    clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._has_text: bool = False
        self._busy: bool = False
        self._hovered: bool = False
        self._hover_scale: float = 1.0
        self._busy_angle: float = 0.0

        self.setFixedSize(18, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("Send query")

    def set_state(self, has_text: bool, busy: bool) -> None:
        if self._has_text != has_text or self._busy != busy:
            self._has_text = has_text
            self._busy = busy
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if (has_text and not busy)
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def tick(self, dt: float) -> bool:
        target_scale = 1.06 if (self._hovered and not self._busy) else 1.0
        changed = False
        if abs(self._hover_scale - target_scale) > 0.002:
            self._hover_scale = _lerp(self._hover_scale, target_scale, min(1.0, dt * 14.0))
            changed = True
        if self._busy:
            self._busy_angle = (self._busy_angle + dt * 260.0) % 360.0
            changed = True
        if changed:
            self.update()
        return changed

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

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        wordmark = self._tokens.get("text_wordmark", QColor(229, 229, 229))
        icon_muted = self._tokens.get("icon_muted", QColor(115, 115, 115))

        painter.save()
        painter.translate(cx, cy)
        painter.scale(self._hover_scale, self._hover_scale)

        if self._busy:
            ring_rect = QRectF(-6.5, -6.5, 13.0, 13.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self._tokens.get("border_core", QColor(51, 51, 51)), 1.5))
            painter.drawEllipse(ring_rect)

            painter.setPen(QPen(wordmark, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(ring_rect, int(-self._busy_angle * 16), 120 * 16)
            painter.restore()
            return

        icon_color = wordmark if (self._has_text or self._hovered) else icon_muted
        pen = QPen(icon_color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        # 16px monochrome outline paper-plane glyph
        plane = QPainterPath()
        plane.moveTo(6.5, -6.5)
        plane.lineTo(-6.8, -1.2)
        plane.lineTo(-1.0, 1.0)
        plane.lineTo(1.2, 6.8)
        plane.closeSubpath()
        painter.drawPath(plane)
        painter.drawLine(QPointF(-1.0, 1.0), QPointF(6.5, -6.5))

        painter.restore()


class _MicButton(QWidget):
    """16px monochrome outline microphone button with subtle monochrome pulse when listening."""

    clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._listening: bool = False
        self._audio_level: float = 0.0
        self._smooth_level: float = 0.0
        self._pulse_phase: float = 0.0
        self._hovered: bool = False
        self._hover_scale: float = 1.0

        self.setFixedSize(18, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("Toggle voice input")

    def set_listening(self, active: bool, audio_level: float = 0.0) -> None:
        self._listening = bool(active)
        clamped = max(0.0, min(1.0, float(audio_level)))
        self._audio_level = clamped
        if not self._listening:
            self._smooth_level = 0.0
        self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def tick(self, dt: float) -> bool:
        changed = False
        target_scale = 1.06 if self._hovered else 1.0
        if abs(self._hover_scale - target_scale) > 0.002:
            self._hover_scale = _lerp(self._hover_scale, target_scale, min(1.0, dt * 14.0))
            changed = True

        if self._listening:
            self._pulse_phase = (self._pulse_phase + dt * 4.4) % (2.0 * math.pi)
            self._smooth_level = _lerp(self._smooth_level, self._audio_level, min(1.0, dt * 16.0))
            changed = True

        if changed:
            self.update()
        return changed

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

        cx = self.width() * 0.5
        cy = self.height() * 0.5
        icon_muted = self._tokens.get("icon_muted", QColor(115, 115, 115))
        wordmark = self._tokens.get("text_wordmark", QColor(229, 229, 229))
        primary = self._tokens.get("text_primary", QColor(237, 237, 237))

        painter.save()
        painter.translate(cx, cy)

        if self._listening:
            pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
            wave_boost = max(pulse * 0.5, self._smooth_level)
            ring_r = 7.4 + 1.2 * wave_boost
            ring_alpha = int(round(135 - 50 * pulse))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_with_alpha(primary, ring_alpha), 1.1))
            painter.drawEllipse(QRectF(-ring_r, -ring_r, ring_r * 2.0, ring_r * 2.0))

        painter.scale(self._hover_scale, self._hover_scale)
        mic_color = primary if self._listening else (wordmark if self._hovered else icon_muted)
        pen = QPen(mic_color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(QBrush(_with_alpha(primary, 40)) if self._listening else Qt.BrushStyle.NoBrush)

        # 16px monochrome outline microphone capsule
        painter.drawRoundedRect(QRectF(-2.4, -6.2, 4.8, 7.6), 2.4, 2.4)

        # U-shaped cradle arc
        painter.setBrush(Qt.BrushStyle.NoBrush)
        cradle_rect = QRectF(-4.8, -3.4, 9.6, 7.8)
        painter.drawArc(cradle_rect, 195 * 16, 150 * 16)

        # Stem and base
        painter.drawLine(QPointF(0.0, 4.4), QPointF(0.0, 6.8))
        painter.drawLine(QPointF(-2.8, 6.8), QPointF(2.8, 6.8))

        painter.restore()


class _StopButton(QWidget):
    """Compact OLED monochrome Stop button shown in BottomInputBar while a task is running."""

    clicked = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._label: str = "Stop"
        self._hovered: bool = False
        self._font = make_ui_font(11, QFont.Weight.Medium)

        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAccessibleName("Stop task")
        self._sync_size()

    def set_label(self, label: str) -> None:
        cleaned = (label or "Stop").strip() or "Stop"
        if cleaned != self._label:
            self._label = cleaned
            self._sync_size()
            self.update()

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        self._tokens = dict(tokens)
        self.update()

    def _sync_size(self) -> None:
        self.setFont(self._font)
        fm = self.fontMetrics()
        w = max(52, fm.horizontalAdvance(self._label) + 24)
        self.setFixedSize(w, 24)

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
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        fill = (
            self._tokens.get("tab_active_bg", QColor(32, 32, 32))
            if self._hovered
            else self._tokens.get("card_hover_bg", QColor(28, 28, 28))
        )
        border = (
            self._tokens.get("text_muted", QColor(115, 115, 115))
            if self._hovered
            else self._tokens.get("border_core", QColor(51, 51, 51))
        )
        fg = self._tokens.get("text_primary", QColor(237, 237, 237))

        path = QPainterPath()
        path.addRoundedRect(rect, 5.5, 5.5)
        p.fillPath(path, QBrush(fill))
        p.setPen(QPen(border, 1.0))
        p.drawPath(path)

        # Crisp 7x7 monochrome rounded stop square on left
        sq = QRectF(8.0, (self.height() - 7.0) * 0.5, 7.0, 7.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(fg))
        p.drawRoundedRect(sq, 1.4, 1.4)

        p.setFont(self._font)
        p.setPen(fg)
        p.drawText(
            QRectF(18.0, 0.0, self.width() - 22.0, self.height()),
            int(Qt.AlignmentFlag.AlignCenter),
            self._label,
        )


class BottomInputBar(QWidget):
    """
    40px recessed OLED monochrome command composer bar.

    Exposes `text_input` (QLineEdit) for backwards compatibility alongside
    `query_submitted`, `mic_toggled`, `stop_requested`, and `text_changed` signals.
    """

    CAPSULE_RADIUS = 8.0

    query_submitted = pyqtSignal(str)
    mic_toggled = pyqtSignal()
    stop_requested = pyqtSignal()
    text_changed = pyqtSignal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tokens: Dict[str, QColor] = _default_tokens()
        self._strings: Dict[str, str] = {
            "input_placeholder": "Type a command...",
            "stop_task": "Stop",
        }
        self._model_text: str = "Friday · Omni-2B"
        self._listening: bool = False
        self._busy: bool = False
        self._focused: bool = False
        self._focus_glow: float = 0.0

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Friday command input bar")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 10, 0)
        layout.setSpacing(8)

        self.text_input = QLineEdit(self)
        self.text_input.setFrame(False)
        self.text_input.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.text_input.setPlaceholderText(self._strings["input_placeholder"])
        self.text_input.setAccessibleName("Command input field")
        self.text_input.installEventFilter(self)
        self.text_input.setFont(make_ui_font(13, QFont.Weight.Normal))

        action_cluster = QHBoxLayout()
        action_cluster.setContentsMargins(0, 0, 0, 0)
        action_cluster.setSpacing(8)

        self._stop_button = _StopButton(self)
        self._stop_button.setVisible(False)
        self.stop_button = self._stop_button
        self._send_button = _SendButton(self)
        self._mic_button = _MicButton(self)

        action_cluster.addWidget(self._stop_button, 0, Qt.AlignmentFlag.AlignVCenter)
        action_cluster.addWidget(self._send_button, 0, Qt.AlignmentFlag.AlignVCenter)
        action_cluster.addWidget(self._mic_button, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addWidget(self.text_input, 1, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(action_cluster)

        self.text_input.textChanged.connect(self._on_text_changed)
        self.text_input.returnPressed.connect(self._on_submit)
        self._stop_button.clicked.connect(self.stop_requested.emit)
        self._send_button.clicked.connect(self._on_submit)
        self._mic_button.clicked.connect(self.mic_toggled.emit)

        self._apply_input_style()

    def set_model_label(self, label: str) -> None:
        """Retain runtime model metadata on tooltip without expanding the 40px composer."""
        cleaned = (label or "").strip() or "Friday · Omni-2B"
        self._model_text = cleaned
        self.setToolTip(cleaned)

    def set_listening(self, active: bool, audio_level: float = 0.0) -> None:
        """Update voice-listening state and live normalized audio level [0..1]."""
        self._listening = bool(active)
        self._mic_button.set_listening(self._listening, audio_level)
        self.update()

    def set_busy(self, busy: bool) -> None:
        """Toggle busy state (disables submission and shows monochrome Stop control)."""
        self._busy = bool(busy)
        self._send_button.set_state(bool(self.text_input.text().strip()), self._busy)
        self._stop_button.setVisible(self._busy)
        self._send_button.setVisible(not self._busy)
        self.update()

    def set_strings(self, strings: Dict[str, str]) -> None:
        """Apply localized placeholder and UI strings."""
        if strings:
            self._strings.update(strings)
        placeholder = self._strings.get("input_placeholder", "Type a command...")
        self.text_input.setPlaceholderText(placeholder)
        self._stop_button.set_label(self._strings.get("stop_task", "Stop"))

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        """Apply OLED monochrome QColor tokens to the composer, input, and buttons."""
        if tokens:
            merged = _default_tokens()
            merged.update(tokens)
            self._tokens = merged
        self._stop_button.set_tokens(self._tokens)
        self._send_button.set_tokens(self._tokens)
        self._mic_button.set_tokens(self._tokens)
        self._apply_input_style()
        self.update()

    def focus_input(self) -> None:
        """Focus the underlying QLineEdit and activate focus border."""
        self.text_input.setFocus(Qt.FocusReason.OtherFocusReason)
        self._focused = True
        self.update()

    def clear_input(self) -> None:
        """Clear the text input field."""
        self.text_input.clear()

    def tick(self, dt: float) -> None:
        """Advance focus border contrast interpolation and active mic/send animations."""
        clamped_dt = max(0.0, min(0.1, float(dt)))
        if clamped_dt <= 0.0:
            return

        target_glow = 1.0 if (self._focused or self._listening) else 0.0
        needs_repaint = False
        if abs(self._focus_glow - target_glow) > 0.004:
            self._focus_glow = _lerp(self._focus_glow, target_glow, min(1.0, clamped_dt * 12.0))
            needs_repaint = True

        self._send_button.tick(clamped_dt)
        self._mic_button.tick(clamped_dt)

        if needs_repaint:
            self.update()

    def sizeHint(self) -> QSize:
        return QSize(340, 40)

    def minimumSizeHint(self) -> QSize:
        return QSize(220, 40)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.text_input:
            if event.type() == QEvent.Type.FocusIn:
                self._focused = True
                self.update()
            elif event.type() == QEvent.Type.FocusOut:
                self._focused = False
                self.update()
        return super().eventFilter(watched, event)

    def paintEvent(self, _event: object) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        input_bg = self._tokens.get("bg_input", self._tokens.get("input_bg", QColor(17, 17, 17)))
        input_border = self._tokens.get("input_border", QColor(38, 38, 38))

        glow_factor = max(self._focus_glow, 1.0 if (self._focused or self._listening) else 0.0)
        if self._focus_glow > 0.01:
            glow_factor = self._focus_glow

        painter.setBrush(QBrush(input_bg))
        border_target = QColor(115, 115, 115) if self._listening else QColor(74, 74, 74)
        border_color = _lerp_color(input_border, border_target, glow_factor)
        painter.setPen(QPen(border_color, 1.0))
        painter.drawRoundedRect(rect, self.CAPSULE_RADIUS, self.CAPSULE_RADIUS)

    def _on_text_changed(self, text: str) -> None:
        self._send_button.set_state(bool(text.strip()), self._busy)
        self.text_changed.emit(text)

    def _on_submit(self) -> None:
        if self._busy:
            return
        cleaned = self.text_input.text().strip()
        if not cleaned:
            return
        self.query_submitted.emit(cleaned)
        self.text_input.clear()

    def _apply_input_style(self) -> None:
        primary = self._tokens.get("text_primary", QColor(237, 237, 237))
        placeholder = self._tokens.get("placeholder", QColor(102, 102, 102))

        self.text_input.setStyleSheet(
            f"""
            QLineEdit {{
                background: transparent;
                border: none;
                color: {primary.name()};
                selection-background-color: rgba(229, 229, 229, 48);
                selection-color: {primary.name()};
                padding: 0px;
            }}
            """
        )
        palette = self.text_input.palette()
        palette.setColor(palette.ColorRole.PlaceholderText, placeholder)
        palette.setColor(palette.ColorRole.Text, primary)
        self.text_input.setPalette(palette)

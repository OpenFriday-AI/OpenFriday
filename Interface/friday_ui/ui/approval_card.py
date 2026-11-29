"""
Inline OLED monochrome human-in-the-loop (HITL) safety confirmation card
for Friday AI Desktop Assistant.

Renders above BottomInputBar whenever a destructive or high-risk action requires
explicit operator approval. Strictly monochrome, zero-emoji, 60 FPS animated
countdown bar, vector Approve/Deny buttons, Esc-to-deny, and fail-closed timeout.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Optional, Union

try:
    from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetricsF,
        QKeyEvent,
        QMouseEvent,
        QPainter,
        QPainterPath,
        QPaintEvent,
        QPen,
    )
    from PyQt6.QtWidgets import QSizePolicy, QWidget
except ImportError:
    from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal as pyqtSignal
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetricsF,
        QKeyEvent,
        QMouseEvent,
        QPainter,
        QPainterPath,
        QPaintEvent,
        QPen,
    )
    from PySide6.QtWidgets import QSizePolicy, QWidget

from ..core.task_model import ApprovalRequest, _build_approval_request
from .ui_chips import make_mono_font, make_ui_font

_EMOJI_RE = re.compile(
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
    "\U00002300-\U000023FF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F3FB-\U0001F3FF"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


def _strip_emojis(text: str) -> str:
    if not text:
        return ""
    return _EMOJI_RE.sub("", str(text)).strip()


def _default_tokens() -> Dict[str, QColor]:
    return {
        "bg_canvas": QColor(13, 13, 13),
        "bg_input": QColor(17, 17, 17),
        "card_bg": QColor(20, 20, 20),
        "bubble_bg": QColor(22, 22, 22),
        "card_hover_bg": QColor(28, 28, 28),
        "tab_active_bg": QColor(32, 32, 32),
        "border": QColor(38, 38, 38),
        "card_border": QColor(38, 38, 38),
        "bubble_border": QColor(42, 42, 42),
        "border_core": QColor(51, 51, 51),
        "text_muted": QColor(115, 115, 115),
        "text_secondary": QColor(142, 142, 142),
        "text_status": QColor(163, 163, 163),
        "text_body": QColor(212, 212, 212),
        "text_wordmark": QColor(229, 229, 229),
        "text_primary": QColor(237, 237, 237),
        "chip_bg": QColor(26, 26, 26),
        "chip_border": QColor(38, 38, 38),
        "progress_track": QColor(34, 34, 34),
    }


def _default_strings() -> Dict[str, str]:
    return {
        "approval_title": "Confirmation Required",
        "approval_approve": "Approve",
        "approval_deny": "Deny",
        "approval_esc_hint": "Esc to deny",
        "risk_destructive": "DESTRUCTIVE",
        "risk_high": "HIGH RISK",
        "risk_local": "LOCAL",
    }


class ApprovalCard(QWidget):
    """Inline OLED monochrome confirmation card for HITL safety gating."""

    approved = pyqtSignal(str)
    denied = pyqtSignal(str)

    CARD_RADIUS = 8.0
    PAD_X = 14.0
    PAD_Y = 12.0

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Confirmation Required")

        self._tokens: Dict[str, QColor] = _default_tokens()
        self._strings: Dict[str, str] = _default_strings()
        self._request: Optional[ApprovalRequest] = None
        self._remaining_s: float = 0.0
        self._total_s: float = 60.0

        self._hovered_btn: str = ""  # "approve" | "deny" | ""
        self._approve_rect: QRectF = QRectF()
        self._deny_rect: QRectF = QRectF()

        self._title_font = make_ui_font(12, QFont.Weight.DemiBold, letter_spacing_px=0.25)
        self._action_font = make_mono_font(12, QFont.Weight.Medium)
        self._args_font = make_mono_font(11, QFont.Weight.Normal)
        self._reason_font = make_ui_font(11, QFont.Weight.Normal)
        self._badge_font = make_mono_font(10, QFont.Weight.Medium)
        self._btn_font = make_ui_font(12, QFont.Weight.Medium)
        self._hint_font = make_mono_font(10, QFont.Weight.Normal)

        self.setVisible(False)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def active_request(self) -> Optional[ApprovalRequest]:
        """Return the currently active ApprovalRequest, if any."""
        return self._request

    def show_request(self, request: Union[ApprovalRequest, Dict[str, Any]]) -> None:
        """Display an ApprovalRequest and start its fail-closed countdown."""
        req = request if isinstance(request, ApprovalRequest) else _build_approval_request(request)
        self._request = req
        self._total_s = max(1.0, float(req.timeout_s or 60.0))
        self._remaining_s = self._total_s
        self._hovered_btn = ""
        self._update_height()
        self.setVisible(True)
        self.updateGeometry()
        if self.parentWidget() is not None:
            self.parentWidget().updateGeometry()
        self.update()

    def clear_request(self, request_id: Optional[str] = None) -> None:
        """Hide the card and clear the active request (if request_id matches or is None)."""
        if self._request is None:
            self.setVisible(False)
            return
        if request_id is not None and self._request.request_id != request_id:
            return
        self._request = None
        self._remaining_s = 0.0
        self._hovered_btn = ""
        self.setVisible(False)
        self.updateGeometry()
        if self.parentWidget() is not None:
            self.parentWidget().updateGeometry()
        self.update()

    def trigger_approve(self) -> None:
        """Emit approved signal for the active request and hide the card."""
        if self._request is None:
            return
        rid = self._request.request_id
        self.clear_request(rid)
        self.approved.emit(rid)

    def trigger_deny(self) -> None:
        """Emit denied signal (fail-closed) for the active request and hide the card."""
        if self._request is None:
            return
        rid = self._request.request_id
        self.clear_request(rid)
        self.denied.emit(rid)

    def set_tokens(self, tokens: Dict[str, QColor]) -> None:
        merged = _default_tokens()
        for k, v in (tokens or {}).items():
            if isinstance(v, QColor):
                merged[k] = QColor(v)
        self._tokens = merged
        self.update()

    def set_strings(self, strings: Dict[str, str]) -> None:
        merged = _default_strings()
        for k, v in (strings or {}).items():
            if isinstance(v, str):
                cleaned = _strip_emojis(v)
                if cleaned:
                    merged[k] = cleaned
        self._strings = merged
        self._update_height()
        self.update()

    def tick(self, dt: float) -> None:
        """Advance countdown bar at 60 FPS; automatically fail-closed Deny on expiry."""
        if self._request is None or not self.isVisible():
            return
        clamped = max(0.0, min(0.25, float(dt)))
        if clamped <= 0.0:
            return
        self._remaining_s = max(0.0, self._remaining_s - clamped)
        if self._remaining_s <= 0.0:
            self.trigger_deny()
            return
        self.update()

    # ------------------------------------------------------------------
    # Geometry & Formatting Helpers
    # ------------------------------------------------------------------

    def _risk_label(self) -> str:
        if self._request is None:
            return self._strings.get("risk_destructive", "DESTRUCTIVE")
        tier = (self._request.risk_tier or "").strip().lower()
        if "high" in tier or "external" in tier:
            return self._strings.get("risk_high", "HIGH RISK")
        if "destructive" in tier:
            return self._strings.get("risk_destructive", "DESTRUCTIVE")
        return self._strings.get("risk_local", "LOCAL")

    def _formatted_args_text(self) -> str:
        if self._request is None or not self._request.args:
            return ""
        try:
            compact = json.dumps(self._request.args, ensure_ascii=False, default=str)
        except Exception:
            compact = str(self._request.args)
        clean = _strip_emojis(compact)
        if len(clean) > 220:
            clean = clean[:217].rstrip() + "..."
        return clean

    def _measure_args_height(self, inner_w: float) -> float:
        args_txt = self._formatted_args_text()
        if not args_txt:
            return 0.0
        fm = QFontMetricsF(self._args_font)
        bounds = fm.boundingRect(
            QRectF(0.0, 0.0, max(60.0, inner_w - 16.0), 66.0),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            args_txt,
        )
        return max(26.0, min(58.0, bounds.height() + 12.0))

    def _compute_preferred_height(self, width: float) -> int:
        inner_w = max(140.0, width - 2.0 * self.PAD_X)
        top_h = 20.0
        action_h = 22.0
        args_h = self._measure_args_height(inner_w)
        args_block = (6.0 + args_h) if args_h > 0.0 else 0.0
        reason_txt = _strip_emojis(self._request.reason) if self._request else ""
        reason_h = 18.0 if reason_txt else 0.0
        reason_block = (6.0 + reason_h) if reason_h > 0.0 else 0.0
        bar_block = 8.0 + 3.0
        btn_block = 10.0 + 28.0
        total = self.PAD_Y + top_h + 6.0 + action_h + args_block + reason_block + bar_block + btn_block + self.PAD_Y
        return max(122, int(math.ceil(total)))

    def _update_height(self) -> None:
        ref_w = float(self.width()) if self.width() > 60 else 420.0
        self.setFixedHeight(self._compute_preferred_height(ref_w))

    def sizeHint(self) -> QSize:
        ref_w = self.width() if self.width() > 60 else 420
        return QSize(ref_w, self._compute_preferred_height(float(ref_w)))

    def minimumSizeHint(self) -> QSize:
        return QSize(220, 122)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._request is not None:
            self._update_height()

    # ------------------------------------------------------------------
    # Input Events
    # ------------------------------------------------------------------

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        hovered = ""
        if self._approve_rect.contains(pos):
            hovered = "approve"
        elif self._deny_rect.contains(pos):
            hovered = "deny"
        if hovered != self._hovered_btn:
            self._hovered_btn = hovered
            self.setCursor(
                Qt.CursorShape.PointingHandCursor if hovered else Qt.CursorShape.ArrowCursor
            )
            self.update()

    def leaveEvent(self, event) -> None:
        if self._hovered_btn:
            self._hovered_btn = ""
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if self._approve_rect.contains(pos):
                self.trigger_approve()
                event.accept()
                return
            if self._deny_rect.contains(pos):
                self.trigger_deny()
                event.accept()
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape and self._request is not None:
            self.trigger_deny()
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Vector Painting (OLED Monochrome)
    # ------------------------------------------------------------------

    def _draw_shield_icon(self, p: QPainter, cx: float, cy: float, color: QColor) -> None:
        p.save()
        p.translate(cx, cy)
        shield = QPainterPath()
        shield.moveTo(0.0, -5.8)
        shield.lineTo(5.0, -3.8)
        shield.lineTo(4.6, 1.4)
        shield.quadTo(3.2, 4.6, 0.0, 6.0)
        shield.quadTo(-3.2, 4.6, -4.6, 1.4)
        shield.lineTo(-5.0, -3.8)
        shield.closeSubpath()
        p.setPen(QPen(color, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(shield)
        # Inner exclamation line + dot
        p.drawLine(QPointF(0.0, -2.5), QPointF(0.0, 0.9))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(QPointF(0.0, 2.8), 0.9, 0.9)
        p.restore()

    def _draw_check_icon(self, p: QPainter, cx: float, cy: float, color: QColor) -> None:
        p.save()
        p.translate(cx, cy)
        check = QPainterPath()
        check.moveTo(-3.6, 0.2)
        check.lineTo(-1.0, 2.8)
        check.lineTo(3.8, -2.6)
        p.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(check)
        p.restore()

    def _draw_cross_icon(self, p: QPainter, cx: float, cy: float, color: QColor) -> None:
        p.save()
        p.translate(cx, cy)
        p.setPen(QPen(color, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(-2.8, -2.8), QPointF(2.8, 2.8))
        p.drawLine(QPointF(2.8, -2.8), QPointF(-2.8, 2.8))
        p.restore()

    def paintEvent(self, _event: QPaintEvent) -> None:
        if self._request is None:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w = float(self.width())
        h = float(self.height())
        card_rect = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, self.CARD_RADIUS, self.CARD_RADIUS)

        p.fillPath(card_path, QBrush(self._tokens["card_bg"]))
        p.setPen(QPen(self._tokens.get("border_core", QColor(51, 51, 51)), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(card_path)

        inner_left = self.PAD_X
        inner_right = max(inner_left + 80.0, w - self.PAD_X)
        inner_w = inner_right - inner_left
        y = self.PAD_Y

        # 1. Top row: Shield icon + Header + Risk Tier Pill + Countdown
        top_h = 20.0
        self._draw_shield_icon(p, inner_left + 6.5, y + top_h * 0.5, self._tokens["text_primary"])

        rem_str = f"{max(0, int(math.ceil(self._remaining_s)))}s"
        fm_badge = QFontMetricsF(self._badge_font)
        rem_w = fm_badge.horizontalAdvance(rem_str) + 4.0
        right_x = inner_right

        p.setFont(self._badge_font)
        p.setPen(self._tokens["text_muted"])
        p.drawText(
            QRectF(right_x - rem_w, y, rem_w, top_h),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            rem_str,
        )
        right_x -= rem_w + 6.0

        risk_label = self._risk_label()
        risk_w = fm_badge.horizontalAdvance(risk_label) + 12.0
        risk_rect = QRectF(right_x - risk_w, y + 1.5, risk_w, 17.0)
        risk_path = QPainterPath()
        risk_path.addRoundedRect(risk_rect, 4.0, 4.0)
        p.fillPath(risk_path, self._tokens.get("tab_active_bg", QColor(32, 32, 32)))
        p.setPen(QPen(self._tokens.get("border_core", QColor(51, 51, 51)), 1.0))
        p.drawPath(risk_path)
        p.setFont(self._badge_font)
        p.setPen(self._tokens["text_primary"])
        p.drawText(risk_rect, int(Qt.AlignmentFlag.AlignCenter), risk_label)
        right_x = risk_rect.left() - 8.0

        title_text = _strip_emojis(self._strings.get("approval_title", "Confirmation Required")).upper()
        title_left = inner_left + 18.0
        title_w = max(40.0, right_x - title_left)
        p.setFont(self._title_font)
        p.setPen(self._tokens["text_primary"])
        fm_title = QFontMetricsF(self._title_font)
        p.drawText(
            QRectF(title_left, y, title_w, top_h),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            fm_title.elidedText(title_text, Qt.TextElideMode.ElideRight, title_w),
        )
        y += top_h + 6.0

        # 2. Action & Subagent Row
        action_h = 22.0
        ax = inner_left
        sub_name = _strip_emojis(self._request.subagent_name)
        if sub_name:
            pill_w = fm_badge.horizontalAdvance(sub_name) + 12.0
            pill_rect = QRectF(ax, y + 2.0, min(pill_w, inner_w * 0.4), 18.0)
            pill_path = QPainterPath()
            pill_path.addRoundedRect(pill_rect, 4.5, 4.5)
            p.fillPath(pill_path, self._tokens.get("chip_bg", QColor(26, 26, 26)))
            p.setPen(QPen(self._tokens["card_border"], 1.0))
            p.drawPath(pill_path)
            p.setFont(self._badge_font)
            p.setPen(self._tokens["text_body"])
            p.drawText(
                pill_rect,
                int(Qt.AlignmentFlag.AlignCenter),
                fm_badge.elidedText(sub_name, Qt.TextElideMode.ElideRight, pill_rect.width() - 8.0),
            )
            ax = pill_rect.right() + 7.0

        action_name = _strip_emojis(self._request.action) or "action"
        action_w = max(30.0, inner_right - ax)
        fm_action = QFontMetricsF(self._action_font)
        p.setFont(self._action_font)
        p.setPen(self._tokens["text_primary"])
        p.drawText(
            QRectF(ax, y, action_w, action_h),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            fm_action.elidedText(action_name, Qt.TextElideMode.ElideRight, action_w),
        )
        y += action_h

        # 3. Redacted Arguments Box
        args_txt = self._formatted_args_text()
        if args_txt:
            y += 6.0
            args_h = self._measure_args_height(inner_w)
            args_rect = QRectF(inner_left, y, inner_w, args_h)
            args_path = QPainterPath()
            args_path.addRoundedRect(args_rect, 5.0, 5.0)
            p.fillPath(args_path, self._tokens.get("bg_canvas", QColor(13, 13, 13)))
            p.setPen(QPen(self._tokens["card_border"], 1.0))
            p.drawPath(args_path)
            p.save()
            p.setClipPath(args_path)
            p.setFont(self._args_font)
            p.setPen(self._tokens["text_body"])
            p.drawText(
                args_rect.adjusted(8.0, 5.0, -8.0, -5.0),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
                args_txt,
            )
            p.restore()
            y += args_h

        # 4. Reason Line
        reason_txt = _strip_emojis(self._request.reason)
        if reason_txt:
            y += 6.0
            fm_reason = QFontMetricsF(self._reason_font)
            p.setFont(self._reason_font)
            p.setPen(self._tokens["text_status"])
            p.drawText(
                QRectF(inner_left, y, inner_w, 18.0),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                fm_reason.elidedText(reason_txt, Qt.TextElideMode.ElideRight, inner_w),
            )
            y += 18.0

        # 5. Hairline Countdown Bar
        y += 8.0
        track_rect = QRectF(inner_left, y, inner_w, 3.0)
        track_path = QPainterPath()
        track_path.addRoundedRect(track_rect, 1.5, 1.5)
        p.fillPath(track_path, self._tokens.get("progress_track", QColor(34, 34, 34)))

        ratio = max(0.0, min(1.0, self._remaining_s / max(1.0, self._total_s)))
        if ratio > 0.005:
            fill_rect = QRectF(inner_left, y, max(3.0, inner_w * ratio), 3.0)
            fill_path = QPainterPath()
            fill_path.addRoundedRect(fill_rect, 1.5, 1.5)
            p.fillPath(fill_path, self._tokens.get("text_wordmark", QColor(229, 229, 229)))
        y += 3.0 + 10.0

        # 6. Action Buttons Row: Esc hint on left, [Deny] [Approve] on right
        btn_h = 28.0
        fm_btn = QFontMetricsF(self._btn_font)
        approve_lbl = _strip_emojis(self._strings.get("approval_approve", "Approve")) or "Approve"
        deny_lbl = _strip_emojis(self._strings.get("approval_deny", "Deny")) or "Deny"

        approve_w = max(78.0, fm_btn.horizontalAdvance(approve_lbl) + 34.0)
        deny_w = max(68.0, fm_btn.horizontalAdvance(deny_lbl) + 32.0)

        self._approve_rect = QRectF(inner_right - approve_w, y, approve_w, btn_h)
        self._deny_rect = QRectF(self._approve_rect.left() - 8.0 - deny_w, y, deny_w, btn_h)

        # Esc hint
        hint_w = max(0.0, self._deny_rect.left() - 8.0 - inner_left)
        if hint_w > 36.0:
            p.setFont(self._hint_font)
            p.setPen(self._tokens["text_muted"])
            hint_txt = _strip_emojis(self._strings.get("approval_esc_hint", "Esc to deny"))
            p.drawText(
                QRectF(inner_left, y, hint_w, btn_h),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                QFontMetricsF(self._hint_font).elidedText(hint_txt, Qt.TextElideMode.ElideRight, hint_w),
            )

        # Deny Button (secondary monochrome outline)
        deny_path = QPainterPath()
        deny_path.addRoundedRect(self._deny_rect.adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0)
        deny_fill = self._tokens["tab_active_bg"] if self._hovered_btn == "deny" else self._tokens["card_hover_bg"]
        deny_border = self._tokens["text_muted"] if self._hovered_btn == "deny" else self._tokens["border_core"]
        deny_fg = self._tokens["text_primary"] if self._hovered_btn == "deny" else self._tokens["text_body"]
        p.fillPath(deny_path, deny_fill)
        p.setPen(QPen(deny_border, 1.0))
        p.drawPath(deny_path)
        self._draw_cross_icon(p, self._deny_rect.left() + 14.0, self._deny_rect.center().y(), deny_fg)
        p.setFont(self._btn_font)
        p.setPen(deny_fg)
        p.drawText(
            QRectF(self._deny_rect.left() + 22.0, self._deny_rect.top(), self._deny_rect.width() - 28.0, btn_h),
            int(Qt.AlignmentFlag.AlignCenter),
            deny_lbl,
        )

        # Approve Button (high-contrast monochrome inverted primary)
        app_path = QPainterPath()
        app_path.addRoundedRect(self._approve_rect.adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0)
        app_fill = QColor(255, 255, 255) if self._hovered_btn == "approve" else self._tokens["text_wordmark"]
        app_fg = self._tokens["bg_canvas"]
        p.fillPath(app_path, app_fill)
        p.setPen(QPen(self._tokens["text_primary"], 1.0))
        p.drawPath(app_path)
        self._draw_check_icon(p, self._approve_rect.left() + 14.0, self._approve_rect.center().y(), app_fg)
        p.setFont(self._btn_font)
        p.setPen(app_fg)
        p.drawText(
            QRectF(self._approve_rect.left() + 22.0, self._approve_rect.top(), self._approve_rect.width() - 28.0, btn_h),
            int(Qt.AlignmentFlag.AlignCenter),
            approve_lbl,
        )
        p.end()

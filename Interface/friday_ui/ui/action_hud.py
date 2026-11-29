"""
Floating Action HUD Overlay for Friday AI Desktop Assistant.

Displays a click-through status pill and outlines screen points reported by
desktop actions.
"""

import math
import re
from typing import Optional

try:
    from PyQt6.QtCore import (
        Qt, QPoint, QPointF, QRect, QRectF, QSize, QTimer,
        QPropertyAnimation, QEasingCurve
    )
    from PyQt6.QtGui import (
        QPainter, QPainterPath, QColor, QPen, QBrush,
        QConicalGradient, QFont, QFontMetricsF, QGuiApplication, QScreen
    )
    from PyQt6.QtWidgets import QWidget
except ImportError:
    from PySide6.QtCore import (
        Qt, QPoint, QPointF, QRect, QRectF, QSize, QTimer,
        QPropertyAnimation, QEasingCurve
    )
    from PySide6.QtGui import (
        QPainter, QPainterPath, QColor, QPen, QBrush,
        QConicalGradient, QFont, QFontMetricsF, QGuiApplication, QScreen
    )
    from PySide6.QtWidgets import QWidget


from .ui_chips import make_ui_font


_OVERLAY_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
    | Qt.WindowType.WindowDoesNotAcceptFocus
    | Qt.WindowType.WindowTransparentForInput
)

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # Regional indicator symbols
    "\U0001F300-\U0001F5FF"  # Misc Symbols & Pictographs
    "\U0001F600-\U0001F64F"  # Emoticons
    "\U0001F680-\U0001F6FF"  # Transport & Map Symbols
    "\U0001F700-\U0001F77F"  # Alchemical Symbols
    "\U0001F780-\U0001F7FF"  # Geometric Shapes Extended
    "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
    "\U0001F900-\U0001F9FF"  # Supplemental Symbols & Pictographs
    "\U0001FA00-\U0001FA6F"  # Chess Symbols
    "\U0001FA70-\U0001FAFF"  # Symbols & Pictographs Extended-A
    "\U00002600-\U000027BF"  # Misc Symbols & Dingbats
    "\U0000FE00-\U0000FE0F"  # Variation Selectors
    "\U0001F3FB-\U0001F3FF"  # Skin Tone Modifiers
    "\U0000200D"             # Zero Width Joiner
    "]+",
    flags=re.UNICODE,
)


def _strip_emojis(text: str) -> str:
    """Remove Unicode emojis and normalize single-line whitespace."""
    cleaned = _EMOJI_PATTERN.sub("", text or "")
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else "Friday processing..."


def _configure_overlay(widget: QWidget) -> None:
    widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    widget.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


class _TargetHighlight(QWidget):
    """An input-transparent outline centered on the action's screen point."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, _OVERLAY_FLAGS)
        _configure_overlay(self)
        self.setFixedSize(36, 36)
        self.hide()

    def show_at(self, point: QPoint) -> None:
        self.move(point - QPoint(self.width() // 2, self.height() // 2))
        self.show()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        outline = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        painter.setPen(QPen(QColor(145, 178, 255, 45), 4))
        painter.drawEllipse(outline)
        painter.setPen(QPen(QColor("#89aaff"), 1.5))
        painter.drawEllipse(outline)


class ActionHudOverlay(QWidget):
    """Frameless, click-through desktop feedback for live actions."""

    PILL_RADIUS = 8.0
    OUTER_MARGIN = 4
    PILL_HEIGHT = 34
    MIN_WIDTH = 152
    MAX_WIDTH = 340
    DEFAULT_OFFSET_X = 18
    DEFAULT_OFFSET_Y = -42
    SCREEN_CLAMP_MARGIN = 8

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, _OVERLAY_FLAGS)
        _configure_overlay(self)

        self._raw_label: str = "Friday processing..."
        self._display_label: str = self._raw_label
        self._target_highlight = _TargetHighlight(self)
        self._target_point: Optional[QPoint] = None
        self._reduced_motion = False

        self._font = make_ui_font(12, QFont.Weight.Medium)

        # 60 FPS animation state
        self._spinner_angle: float = 0.0
        self._pulse_phase: float = 0.0
        self._opacity: float = 0.0
        self._target_opacity: float = 0.0
        self._has_positioned: bool = False

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_tick)

        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self.hide_hud)

        self._pos_anim = QPropertyAnimation(self, b"pos", self)
        self._pos_anim.setDuration(240)
        self._pos_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        self._update_pill_geometry(self._raw_label)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_reduced_motion(self, enabled: bool) -> None:
        """Apply the motion preference to the current and future HUD states."""
        enabled = bool(enabled)
        if self._reduced_motion == enabled:
            return
        self._reduced_motion = enabled
        if not enabled:
            if self.isVisible():
                self._anim_timer.start()
            return

        if self._pos_anim.state() == QPropertyAnimation.State.Running:
            destination = self._pos_anim.endValue()
            self._pos_anim.stop()
            self.move(destination)
        self._anim_timer.stop()
        self._opacity = self._target_opacity
        if self._opacity <= 0.0:
            self.hide()
        self.update()

    def show_action(
        self,
        label: str,
        screen_x: Optional[int] = None,
        screen_y: Optional[int] = None,
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = True,
        auto_hide_ms: int = 0,
    ) -> None:
        """Show action feedback and outline the target when coordinates are supplied."""
        clean_label = _strip_emojis(label)
        self._update_pill_geometry(clean_label)

        target_pos, self._target_point = self._resolve_action_position(
            screen_x=screen_x,
            screen_y=screen_y,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )

        if auto_hide_ms > 0:
            self._auto_hide_timer.start(auto_hide_ms)
        else:
            self._auto_hide_timer.stop()

        was_hidden = (not self.isVisible()) or (self._opacity <= 0.02)
        self._target_opacity = 1.0
        self._pos_anim.stop()

        if was_hidden or not self._has_positioned or self._reduced_motion:
            self.move(target_pos)
            self._has_positioned = True
        elif target_pos != self.pos():
            self._pos_anim.setStartValue(self.pos())
            self._pos_anim.setEndValue(target_pos)
            self._pos_anim.start()

        if self._reduced_motion:
            self._opacity = 1.0
        elif not self._anim_timer.isActive():
            self._anim_timer.start()
        if not self.isVisible():
            self.show()
        self._sync_target_highlight()
        self.update()

    def hide_hud(self) -> None:
        """Fade out and hide the HUD overlay without blocking."""
        self._auto_hide_timer.stop()
        self._pos_anim.stop()
        self._target_point = None
        self._target_highlight.hide()
        self._target_opacity = 0.0
        if not self.isVisible() or self._reduced_motion:
            self._opacity = 0.0
            self._anim_timer.stop()
            self.hide()
            return
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def hide_immediate(self) -> bool:
        """Synchronously hide the HUD pill and target highlight without fade animation."""
        was_visible = self.isVisible() or self._target_highlight.isVisible()
        self._auto_hide_timer.stop()
        self._pos_anim.stop()
        self._anim_timer.stop()
        self._target_point = None
        self._target_opacity = 0.0
        self._opacity = 0.0
        self._target_highlight.hide()
        self.hide()
        return was_visible

    def map_to_screen(
        self,
        x: int,
        y: int,
        canvas_w: int = 1024,
        canvas_h: int = 576,
    ) -> QPoint:
        """Map model canvas coordinates to primary screen and offset from target."""
        screen_geo, avail_geo = self._get_screen_bounds()
        point = self._map_model_target(x, y, canvas_w, canvas_h, screen_geo)
        return self._offset_and_clamp(point.x(), point.y(), avail_geo)

    # ------------------------------------------------------------------
    # Internal Geometry & Animation Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _map_model_target(x: float, y: float, canvas_w: int, canvas_h: int, screen_geo: QRect) -> QPoint:
        safe_w = max(1, int(canvas_w))
        safe_h = max(1, int(canvas_h))

        norm_x = max(0.0, min(1.0, float(x) / safe_w))
        norm_y = max(0.0, min(1.0, float(y) / safe_h))

        mapped_x = round(screen_geo.left() + norm_x * screen_geo.width())
        mapped_y = round(screen_geo.top() + norm_y * screen_geo.height())
        return QPoint(min(screen_geo.right(), mapped_x), min(screen_geo.bottom(), mapped_y))

    def _get_screen_bounds(self, screen: Optional[QScreen] = None) -> tuple[QRect, QRect]:
        if screen is None:
            screen = QGuiApplication.primaryScreen()

        if screen is None:
            fallback = QRect(0, 0, 1920, 1080)
            return fallback, fallback

        geo = screen.geometry()
        avail = screen.availableGeometry()
        if avail.isEmpty():
            avail = geo
        return geo, avail

    def _offset_and_clamp(self, px: int, py: int, avail_geo: QRect) -> QPoint:
        target_x = px + self.DEFAULT_OFFSET_X
        target_y = py + self.DEFAULT_OFFSET_Y

        margin = self.SCREEN_CLAMP_MARGIN
        min_x = avail_geo.left() + margin
        max_x = max(min_x, avail_geo.right() - self.width() - margin)
        min_y = avail_geo.top() + margin
        max_y = max(min_y, avail_geo.bottom() - self.height() - margin)

        clamped_x = max(min_x, min(max_x, target_x))
        clamped_y = max(min_y, min(max_y, target_y))
        return QPoint(clamped_x, clamped_y)

    def _resolve_action_position(
        self,
        screen_x: Optional[int],
        screen_y: Optional[int],
        canvas_w: int,
        canvas_h: int,
        is_model_coords: bool,
    ) -> tuple[QPoint, Optional[QPoint]]:
        screen_geo, avail_geo = self._get_screen_bounds()

        if (
            screen_x is not None and screen_y is not None
            and not isinstance(screen_x, bool) and not isinstance(screen_y, bool)
        ):
            try:
                x, y = float(screen_x), float(screen_y)
                if math.isfinite(x) and math.isfinite(y):
                    if is_model_coords:
                        point = self._map_model_target(x, y, canvas_w, canvas_h, screen_geo)
                        return self._offset_and_clamp(point.x(), point.y(), avail_geo), point
                    point = QPoint(int(x), int(y))
                    screen = QGuiApplication.screenAt(point)
                    _, bounds = self._get_screen_bounds(screen)
                    return self._offset_and_clamp(point.x(), point.y(), bounds), point if screen else None
            except (TypeError, ValueError, OverflowError):
                pass

        if self._has_positioned and self.isVisible():
            return self._offset_and_clamp(
                self.pos().x() - self.DEFAULT_OFFSET_X,
                self.pos().y() - self.DEFAULT_OFFSET_Y,
                avail_geo,
            ), None

        # Default resting anchor: centered near lower desktop area above dock/taskbar
        default_x = avail_geo.center().x() - (self.width() // 2)
        default_y = avail_geo.bottom() - self.height() - 68
        min_x = avail_geo.left() + self.SCREEN_CLAMP_MARGIN
        max_x = max(min_x, avail_geo.right() - self.width() - self.SCREEN_CLAMP_MARGIN)
        min_y = avail_geo.top() + self.SCREEN_CLAMP_MARGIN
        max_y = max(min_y, avail_geo.bottom() - self.height() - self.SCREEN_CLAMP_MARGIN)
        return QPoint(
            max(min_x, min(max_x, default_x)),
            max(min_y, min(max_y, default_y)),
        ), None

    def _sync_target_highlight(self) -> None:
        # Ordinary Wayland toplevels cannot be positioned at a global point.
        if (
            self.isVisible()
            and self._target_point is not None
            and not QGuiApplication.platformName().startswith("wayland")
        ):
            self._target_highlight.show_at(self._target_point)
        else:
            self._target_highlight.hide()

    def hideEvent(self, event) -> None:
        self._target_point = None
        self._target_highlight.hide()
        self._auto_hide_timer.stop()
        self._anim_timer.stop()
        self._pos_anim.stop()
        self._opacity = self._target_opacity = 0.0
        super().hideEvent(event)

    def _update_pill_geometry(self, clean_label: str) -> None:
        self._raw_label = clean_label
        fm = QFontMetricsF(self._font)

        left_chrome = 38   # Outer margin + spinner zone + gap
        right_chrome = 20  # Right text padding + outer margin
        chrome_w = left_chrome + right_chrome + (self.OUTER_MARGIN * 2)

        text_w = int(math.ceil(fm.horizontalAdvance(clean_label))) + 6
        desired_w = max(self.MIN_WIDTH, min(self.MAX_WIDTH, text_w + chrome_w))
        max_text_w = max(40.0, float(desired_w - chrome_w))
        self._display_label = fm.elidedText(clean_label, Qt.TextElideMode.ElideRight, max_text_w)

        total_h = self.PILL_HEIGHT + (self.OUTER_MARGIN * 2)
        if self.size() != QSize(desired_w, total_h):
            self.resize(desired_w, total_h)

    def _on_tick(self) -> None:
        dt = 0.016
        self._spinner_angle = (self._spinner_angle + 270.0 * dt) % 360.0
        self._pulse_phase = (self._pulse_phase + dt * 3.6) % (2.0 * math.pi)

        fade_speed = 12.0 if self._target_opacity > self._opacity else 9.0
        self._opacity += (self._target_opacity - self._opacity) * min(1.0, dt * fade_speed)

        if self._target_opacity == 0.0 and self._opacity <= 0.01:
            self._opacity = 0.0
            self._anim_timer.stop()
            self.hide()
            return

        self.update()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        if self._opacity <= 0.005:
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setOpacity(max(0.0, min(1.0, self._opacity)))

        m = float(self.OUTER_MARGIN)
        pill_rect = QRectF(m, m, self.width() - 2.0 * m, self.height() - 2.0 * m)

        pill_path = QPainterPath()
        pill_path.addRoundedRect(pill_rect, self.PILL_RADIUS, self.PILL_RADIUS)

        # OLED monochrome HUD surface (#141414 + 1px solid #262626)
        p.fillPath(pill_path, QColor(20, 20, 20, 248))

        p.setPen(QPen(QColor(38, 38, 38), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(pill_path)

        spin_cx = pill_rect.left() + 18.0
        spin_cy = pill_rect.center().y()
        if self._reduced_motion:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#89aaff"))
            p.drawEllipse(QPointF(spin_cx, spin_cy), 3.0, 3.0)
        else:
            self._draw_spinner(p, spin_cx, spin_cy)

        # Crisp single-line status label (#EDEDED)
        text_left = pill_rect.left() + 34.0
        text_rect = QRectF(
            text_left,
            pill_rect.top(),
            max(10.0, pill_rect.right() - text_left - 14.0),
            pill_rect.height(),
        )
        p.setFont(self._font)
        p.setPen(QColor(237, 237, 237))
        p.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._display_label,
        )

    def _draw_spinner(self, p: QPainter, cx: float, cy: float) -> None:
        spin_r = 6.2
        track_rect = QRectF(cx - spin_r, cy - spin_r, spin_r * 2.0, spin_r * 2.0)

        # Faint track (#333333)
        p.setPen(QPen(QColor(51, 51, 51), 1.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(track_rect)

        # Monochrome metallic sweep arc (#E5E5E5 -> #666666)
        conical = QConicalGradient(QPointF(cx, cy), -self._spinner_angle)
        conical.setColorAt(0.0, QColor(229, 229, 229, 245))
        conical.setColorAt(0.45, QColor(142, 142, 142, 190))
        conical.setColorAt(0.75, QColor(102, 102, 102, 0))
        conical.setColorAt(1.0, QColor(229, 229, 229, 0))

        arc_pen = QPen(QBrush(conical), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(arc_pen)
        start_16 = int(round(-self._spinner_angle * 16.0))
        span_16 = int(round(-240.0 * 16.0))
        p.drawArc(track_rect, start_16, span_16)

        pulse = 0.5 + 0.5 * math.sin(self._pulse_phase)
        dot_r = 1.6 + 0.4 * pulse
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(229, 229, 229, int(195 + 50 * pulse)))
        p.drawEllipse(QPointF(cx, cy), dot_r, dot_r)

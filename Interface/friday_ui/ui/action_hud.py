"""
Floating Action HUD & Live Visual Interaction Overlay for OpenFriday.

Provides a click-through OLED-monochrome floating status pill paired with a
virtual-desktop click-through interaction canvas supporting:
- Target bounding rectangles with animated corner brackets and callouts
- Smooth cursor motion trails between consecutive action points
- Expanding click ripples, drag vector paths, and typing focus indicators
- Model-to-physical/logical screen coordinate mapping (integrating with
  `friday_harness.display` when available)
- Subagent action callouts (e.g. `MediaAgent · Click Search`) and direct
  `AgentEvent` handling for Wave 2 desktop wiring.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

try:
    from PyQt6.QtCore import (
        Qt, QPoint, QPointF, QRect, QRectF, QSize, QTimer,
        QPropertyAnimation, QEasingCurve,
    )
    from PyQt6.QtGui import (
        QPainter, QPainterPath, QColor, QPen, QBrush,
        QConicalGradient, QLinearGradient, QFont, QFontMetricsF,
        QGuiApplication, QScreen,
    )
    from PyQt6.QtWidgets import QWidget
except ImportError:
    from PySide6.QtCore import (
        Qt, QPoint, QPointF, QRect, QRectF, QSize, QTimer,
        QPropertyAnimation, QEasingCurve,
    )
    from PySide6.QtGui import (
        QPainter, QPainterPath, QColor, QPen, QBrush,
        QConicalGradient, QLinearGradient, QFont, QFontMetricsF,
        QGuiApplication, QScreen,
    )
    from PySide6.QtWidgets import QWidget

try:
    import friday_harness.display as _friday_display
except Exception:
    _friday_display = None  # type: ignore[assignment]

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

# OLED-Monochrome + Subtle Luminous Accent Tokens
_COLOR_SURFACE = QColor(14, 14, 16, 244)
_COLOR_PILL_BG = QColor(20, 20, 20, 248)
_COLOR_BORDER = QColor(38, 38, 38)
_COLOR_TEXT_PRIMARY = QColor(237, 237, 237)
_COLOR_TEXT_SECONDARY = QColor(161, 161, 170)
_COLOR_ACCENT = QColor("#89AAFF")
_COLOR_ACCENT_VERIFIED = QColor("#4ADE80")
_COLOR_ACCENT_ERROR = QColor("#F87171")
_COLOR_WHITE = QColor(255, 255, 255)


def _strip_emojis(text: str, fallback: str = "Friday processing...") -> str:
    """Remove Unicode emojis and normalize single-line whitespace."""
    cleaned = _EMOJI_PATTERN.sub("", str(text or ""))
    cleaned = " ".join(cleaned.split())
    return cleaned if cleaned else fallback


def format_action_callout(agent: Optional[str], action: str) -> str:
    """
    Format a concise subagent action callout, e.g.:
    `MediaAgent · Click Search` or `GuiAgent · Type "Speak Now"`.
    """
    clean_agent = _strip_emojis(agent or "", fallback="")
    clean_action = _strip_emojis(action or "", fallback="")
    if clean_agent and clean_action:
        # Avoid duplicating prefix if caller already formatted it
        if clean_action.lower().startswith(f"{clean_agent.lower()} ·"):
            return clean_action
        return f"{clean_agent} · {clean_action}"
    if clean_action:
        return clean_action
    if clean_agent:
        return clean_agent
    return "Friday processing..."


def _configure_overlay(widget: QWidget) -> None:
    widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    widget.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError, OverflowError):
        return False


def _default_screen_geometry(screen: Optional[QScreen] = None) -> QRect:
    if screen is None:
        screen = QGuiApplication.primaryScreen()
    if screen is None:
        return QRect(0, 0, 1920, 1080)
    geo = screen.geometry()
    return geo if not geo.isEmpty() else QRect(0, 0, 1920, 1080)


def _virtual_desktop_geometry(screen: Optional[QScreen] = None) -> QRect:
    if screen is None:
        screen = QGuiApplication.primaryScreen()
    if screen is None:
        return QRect(0, 0, 1920, 1080)
    vgeo = screen.virtualGeometry()
    if not vgeo.isEmpty():
        return vgeo
    geo = screen.geometry()
    return geo if not geo.isEmpty() else QRect(0, 0, 1920, 1080)


def map_model_point(
    x: float,
    y: float,
    canvas_w: int = 1024,
    canvas_h: int = 576,
    screen_geo: Optional[QRect] = None,
    display_controller: Optional[Any] = None,
) -> QPoint:
    """
    Map a model-space `(x, y)` coordinate to Qt logical screen coordinates.

    Uses `friday_harness.display.model_to_physical` (or a supplied
    `DisplayController.model_to_physical`) when compatible, translating
    physical desktop pixels cleanly into Qt's logical `screen_geo`, and falls
    back to direct proportional clamping when unavailable.
    """
    geo = screen_geo if (screen_geo is not None and not screen_geo.isEmpty()) else _default_screen_geometry()
    safe_w = max(1, int(canvas_w))
    safe_h = max(1, int(canvas_h))
    fx = float(x)
    fy = float(y)

    # 1. Try supplied DisplayController (or module-level model_to_physical)
    mapper = None
    phys_w = 0
    phys_h = 0
    if display_controller is not None and callable(getattr(display_controller, "model_to_physical", None)):
        mapper = display_controller.model_to_physical
        mod_res = getattr(display_controller, "model_resolution", None)
        phys_res = getattr(display_controller, "physical_resolution", None)
        if isinstance(mod_res, (tuple, list)) and len(mod_res) == 2 and mod_res[0] > 0 and mod_res[1] > 0:
            # Rescale caller canvas to controller's model resolution if different
            fx = (fx / safe_w) * float(mod_res[0])
            fy = (fy / safe_h) * float(mod_res[1])
        if isinstance(phys_res, (tuple, list)) and len(phys_res) == 2:
            phys_w, phys_h = int(phys_res[0]), int(phys_res[1])
    elif _friday_display is not None and callable(getattr(_friday_display, "model_to_physical", None)):
        mapper = _friday_display.model_to_physical

    if mapper is not None:
        try:
            px, py = mapper(int(round(fx)), int(round(fy)))
            if phys_w > 0 and phys_h > 0:
                norm_x = max(0.0, min(1.0, float(px) / max(1.0, float(phys_w))))
                norm_y = max(0.0, min(1.0, float(py) / max(1.0, float(phys_h))))
                mapped_x = round(geo.left() + norm_x * geo.width())
                mapped_y = round(geo.top() + norm_y * geo.height())
                return QPoint(
                    max(geo.left(), min(geo.right(), mapped_x)),
                    max(geo.top(), min(geo.bottom(), mapped_y)),
                )
            return QPoint(
                max(geo.left(), min(geo.right(), geo.left() + int(round(px)))),
                max(geo.top(), min(geo.bottom(), geo.top() + int(round(py)))),
            )
        except Exception:
            pass

    # 2. Safe proportional fallback
    norm_x = max(0.0, min(1.0, float(x) / safe_w))
    norm_y = max(0.0, min(1.0, float(y) / safe_h))
    mapped_x = round(geo.left() + norm_x * geo.width())
    mapped_y = round(geo.top() + norm_y * geo.height())
    return QPoint(
        max(geo.left(), min(geo.right(), mapped_x)),
        max(geo.top(), min(geo.bottom(), mapped_y)),
    )


def map_model_rect(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    canvas_w: int = 1024,
    canvas_h: int = 576,
    screen_geo: Optional[QRect] = None,
    display_controller: Optional[Any] = None,
) -> QRect:
    """Map model-space `(x1, y1, x2, y2)` bounds to a normalized logical `QRect`."""
    p1 = map_model_point(
        x1, y1,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        screen_geo=screen_geo,
        display_controller=display_controller,
    )
    p2 = map_model_point(
        x2, y2,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        screen_geo=screen_geo,
        display_controller=display_controller,
    )
    left = min(p1.x(), p2.x())
    top = min(p1.y(), p2.y())
    width = max(8, abs(p2.x() - p1.x()))
    height = max(8, abs(p2.y() - p1.y()))
    return QRect(left, top, width, height)


# ----------------------------------------------------------------------
# Visual Effect Data Models
# ----------------------------------------------------------------------


@dataclass
class TargetRectEffect:
    """Animated OLED-monochrome target bounding box with corner brackets."""

    rect: QRect
    label: str = ""
    agent: str = ""
    accent: QColor = None  # type: ignore[assignment]
    duration_s: float = 2.4
    elapsed_s: float = 0.0
    opacity: float = 1.0
    fading_out: bool = False
    fade_duration_s: float = 0.42
    fade_elapsed_s: float = 0.0

    def __post_init__(self) -> None:
        if self.accent is None:
            self.accent = QColor(_COLOR_ACCENT)

    @property
    def callout_text(self) -> str:
        if not self.label and not self.agent:
            return ""
        return format_action_callout(self.agent, self.label)


@dataclass
class ClickRippleEffect:
    """Expanding luminous click ripple and center focus dot."""

    center: QPoint
    button: str = "left"
    elapsed_s: float = 0.0
    duration_s: float = 0.65
    max_radius: float = 34.0
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            self.accent = QColor(_COLOR_ACCENT)


@dataclass
class CursorTrailPoint:
    """Single point sample along the animated pointer motion trail."""

    point: QPoint
    age_s: float = 0.0
    max_age_s: float = 1.05


@dataclass
class DragEffect:
    """Animated drag vector path with origin ring, arrowhead, and traveling pulse."""

    start: QPoint
    end: QPoint
    label: str = ""
    elapsed_s: float = 0.0
    duration_s: float = 1.1
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            self.accent = QColor(_COLOR_ACCENT)


@dataclass
class TypingEffect:
    """Focus highlight + blinking monochrome caret & optional text preview."""

    rect: QRect
    text_preview: str = ""
    label: str = ""
    elapsed_s: float = 0.0
    duration_s: float = 1.4
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            self.accent = QColor(_COLOR_ACCENT)


# ----------------------------------------------------------------------
# Click-Through Sub-Overlays
# ----------------------------------------------------------------------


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


class _VisualInteractionCanvas(QWidget):
    """
    Full-screen / virtual-desktop click-through layer rendering spatial visual
    feedback: target bounding boxes, cursor trails, click ripples, drag vectors,
    typing indicators, and floating subagent callouts.
    """

    MAX_TRAIL_POINTS = 18

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, _OVERLAY_FLAGS)
        _configure_overlay(self)
        self._reduced_motion: bool = False
        self._pulse_phase: float = 0.0
        self._callout_font = make_ui_font(11, QFont.Weight.Medium)
        self._mono_font = make_ui_font(11, QFont.Weight.Normal)

        self.target_rects: List[TargetRectEffect] = []
        self.ripples: List[ClickRippleEffect] = []
        self.trail: List[CursorTrailPoint] = []
        self.drags: List[DragEffect] = []
        self.typing_effects: List[TypingEffect] = []

        self.hide()

    def has_active_effects(self) -> bool:
        return bool(
            self.target_rects
            or self.ripples
            or self.trail
            or self.drags
            or self.typing_effects
        )

    def set_reduced_motion(self, enabled: bool) -> None:
        self._reduced_motion = bool(enabled)
        if self._reduced_motion:
            # Collapse transient motion trails when reduced motion is turned on
            self.trail.clear()
        self.update()

    def sync_geometry(self) -> None:
        vgeo = _virtual_desktop_geometry()
        if self.geometry() != vgeo:
            if QGuiApplication.platformName().startswith("wayland"):
                self.resize(vgeo.size())
            else:
                self.setGeometry(vgeo)

    def ensure_visible(self) -> None:
        if not self.has_active_effects():
            return
        self.sync_geometry()
        if not self.isVisible():
            self.show()
        self.update()

    def clear_all(self) -> None:
        self.target_rects.clear()
        self.ripples.clear()
        self.trail.clear()
        self.drags.clear()
        self.typing_effects.clear()
        self.hide()

    def record_trail_point(self, point: QPoint) -> None:
        if self._reduced_motion:
            return
        if self.trail and (self.trail[-1].point - point).manhattanLength() < 4:
            self.trail[-1].age_s = 0.0
            return
        self.trail.append(CursorTrailPoint(point=QPoint(point)))
        if len(self.trail) > self.MAX_TRAIL_POINTS:
            self.trail = self.trail[-self.MAX_TRAIL_POINTS:]

    def add_target_rect(self, effect: TargetRectEffect) -> None:
        # Keep at most 4 simultaneous highlights so screen stays uncluttered
        self.target_rects.append(effect)
        if len(self.target_rects) > 4:
            self.target_rects = self.target_rects[-4:]
        self.ensure_visible()

    def add_ripple(self, effect: ClickRippleEffect) -> None:
        self.ripples.append(effect)
        if len(self.ripples) > 8:
            self.ripples = self.ripples[-8:]
        self.ensure_visible()

    def add_drag(self, effect: DragEffect) -> None:
        self.drags.append(effect)
        if len(self.drags) > 4:
            self.drags = self.drags[-4:]
        self.ensure_visible()

    def add_typing(self, effect: TypingEffect) -> None:
        self.typing_effects.append(effect)
        if len(self.typing_effects) > 4:
            self.typing_effects = self.typing_effects[-4:]
        self.ensure_visible()

    def begin_fade_out(self, fade_s: float = 0.42, accent: Optional[QColor] = None) -> None:
        safe_fade = max(0.08, float(fade_s))
        for item in self.target_rects:
            if not item.fading_out:
                item.fading_out = True
                item.fade_duration_s = safe_fade
                item.fade_elapsed_s = 0.0
            if accent is not None:
                item.accent = QColor(accent)
        if self._reduced_motion:
            self.clear_all()

    def tick(self, dt: float) -> bool:
        """Advance all spatial visual effects by `dt` seconds. Returns True if still active."""
        self._pulse_phase = (self._pulse_phase + dt * 4.2) % (2.0 * math.pi)

        # 1. Target rects
        next_rects: List[TargetRectEffect] = []
        for rect_fx in self.target_rects:
            rect_fx.elapsed_s += dt
            if rect_fx.fading_out:
                rect_fx.fade_elapsed_s += dt
                progress = min(1.0, rect_fx.fade_elapsed_s / max(0.05, rect_fx.fade_duration_s))
                rect_fx.opacity = max(0.0, 1.0 - progress)
                if rect_fx.opacity > 0.01:
                    next_rects.append(rect_fx)
            else:
                if rect_fx.duration_s > 0.0 and rect_fx.elapsed_s >= rect_fx.duration_s:
                    rect_fx.fading_out = True
                    rect_fx.fade_elapsed_s = 0.0
                next_rects.append(rect_fx)
        self.target_rects = next_rects

        # 2. Click ripples
        self.ripples = [
            r for r in self.ripples
            if _advance_effect(r, dt) < r.duration_s
        ]

        # 3. Cursor trail
        next_trail: List[CursorTrailPoint] = []
        for pt in self.trail:
            pt.age_s += dt
            if pt.age_s < pt.max_age_s:
                next_trail.append(pt)
        self.trail = next_trail

        # 4. Drag effects
        self.drags = [
            d for d in self.drags
            if _advance_effect(d, dt) < d.duration_s
        ]

        # 5. Typing effects
        self.typing_effects = [
            t for t in self.typing_effects
            if _advance_effect(t, dt) < t.duration_s
        ]

        active = self.has_active_effects()
        if not active:
            if self.isVisible():
                self.hide()
        else:
            if not self.isVisible():
                self.ensure_visible()
            else:
                self.update()
        return active

    def _to_local_point(self, pt: QPoint) -> QPointF:
        origin = self.geometry().topLeft()
        return QPointF(float(pt.x() - origin.x()), float(pt.y() - origin.y()))

    def _to_local_rect(self, rect: QRect) -> QRectF:
        origin = self.geometry().topLeft()
        return QRectF(
            float(rect.x() - origin.x()),
            float(rect.y() - origin.y()),
            float(rect.width()),
            float(rect.height()),
        )

    def paintEvent(self, _event) -> None:
        if not self.has_active_effects():
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        self._paint_cursor_trail(p)
        for rect_fx in self.target_rects:
            self._paint_target_rect(p, rect_fx)
        for drag_fx in self.drags:
            self._paint_drag(p, drag_fx)
        for typing_fx in self.typing_effects:
            self._paint_typing(p, typing_fx)
        for ripple_fx in self.ripples:
            self._paint_ripple(p, ripple_fx)

    def _paint_cursor_trail(self, p: QPainter) -> None:
        if len(self.trail) < 2:
            return
        for idx in range(1, len(self.trail)):
            prev = self.trail[idx - 1]
            curr = self.trail[idx]
            life = max(0.0, 1.0 - (curr.age_s / max(0.05, curr.max_age_s)))
            if life <= 0.02:
                continue
            p0 = self._to_local_point(prev.point)
            p1 = self._to_local_point(curr.point)

            # Soft outer glow
            glow = QColor(_COLOR_ACCENT)
            glow.setAlpha(int(55 * life))
            p.setPen(QPen(glow, 4.5 * life + 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p0, p1)

            # Crisp inner monochrome filament
            core = QColor(237, 237, 237, int(190 * life))
            p.setPen(QPen(core, 1.6 * life + 0.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p0, p1)

        # Leading pointer dot
        head = self.trail[-1]
        head_life = max(0.0, 1.0 - (head.age_s / max(0.05, head.max_age_s)))
        if head_life > 0.05:
            hp = self._to_local_point(head.point)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(237, 237, 237, int(220 * head_life)))
            p.drawEllipse(hp, 3.0, 3.0)

    def _paint_target_rect(self, p: QPainter, fx: TargetRectEffect) -> None:
        alpha = max(0.0, min(1.0, fx.opacity))
        if alpha <= 0.01:
            return

        r = self._to_local_rect(fx.rect)
        pulse = 0.0 if self._reduced_motion else (0.5 + 0.5 * math.sin(self._pulse_phase))

        p.save()
        p.setOpacity(alpha)

        # Subtle luminous inner tint
        fill_color = QColor(fx.accent)
        fill_color.setAlpha(int(14 + 10 * pulse))
        path = QPainterPath()
        radius = min(8.0, r.width() * 0.25, r.height() * 0.25)
        path.addRoundedRect(r, radius, radius)
        p.fillPath(path, fill_color)

        # Crisp thin monochrome perimeter
        border = QColor(237, 237, 237, int(75 + 35 * pulse))
        p.setPen(QPen(border, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        # Animated luminous corner brackets
        bracket_len = max(6.0, min(18.0, min(r.width(), r.height()) * 0.28))
        bracket_color = QColor(fx.accent)
        bracket_color.setAlpha(int(215 + 40 * pulse))
        bpen = QPen(bracket_color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(bpen)

        left, top, right, bottom = r.left(), r.top(), r.right(), r.bottom()
        # Top-left
        p.drawLine(QPointF(left, top + bracket_len), QPointF(left, top))
        p.drawLine(QPointF(left, top), QPointF(left + bracket_len, top))
        # Top-right
        p.drawLine(QPointF(right - bracket_len, top), QPointF(right, top))
        p.drawLine(QPointF(right, top), QPointF(right, top + bracket_len))
        # Bottom-left
        p.drawLine(QPointF(left, bottom - bracket_len), QPointF(left, bottom))
        p.drawLine(QPointF(left, bottom), QPointF(left + bracket_len, bottom))
        # Bottom-right
        p.drawLine(QPointF(right - bracket_len, bottom), QPointF(right, bottom))
        p.drawLine(QPointF(right, bottom), QPointF(right, bottom - bracket_len))

        # Optional floating subagent callout pill anchored to target rect
        callout = fx.callout_text
        if callout:
            self._paint_callout_badge(p, callout, r.left(), r.top() - 28.0, fx.accent)

        p.restore()

    def _paint_ripple(self, p: QPainter, fx: ClickRippleEffect) -> None:
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        ease = 1.0 - (1.0 - t) ** 3
        fade = max(0.0, 1.0 - t)
        center = self._to_local_point(fx.center)

        p.save()
        # Primary expanding ring
        r1 = 6.0 + (fx.max_radius - 6.0) * ease
        glow = QColor(fx.accent)
        glow.setAlpha(int(85 * fade))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(glow, 4.0 * fade + 1.0))
        p.drawEllipse(center, r1, r1)

        ring = QColor(237, 237, 237, int(235 * fade))
        p.setPen(QPen(ring, 1.5))
        p.drawEllipse(center, r1, r1)

        # Second staggered ring for double-click
        if fx.button == "double" and t > 0.18:
            t2 = min(1.0, (t - 0.18) / 0.82)
            r2 = 4.0 + (fx.max_radius * 0.82) * (1.0 - (1.0 - t2) ** 3)
            fade2 = max(0.0, 1.0 - t2)
            ring2 = QColor(fx.accent)
            ring2.setAlpha(int(210 * fade2))
            p.setPen(QPen(ring2, 1.4))
            p.drawEllipse(center, r2, r2)

        # Crisp center focus dot
        dot_alpha = int(240 * max(0.0, 1.0 - t * 1.3))
        if dot_alpha > 5:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, dot_alpha))
            p.drawEllipse(center, 3.0, 3.0)

        p.restore()

    def _paint_drag(self, p: QPainter, fx: DragEffect) -> None:
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        fade = 1.0 if t < 0.72 else max(0.0, 1.0 - (t - 0.72) / 0.28)
        p0 = self._to_local_point(fx.start)
        p1 = self._to_local_point(fx.end)

        p.save()
        p.setOpacity(fade)

        # Origin ring
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(237, 237, 237, 210), 1.6))
        p.drawEllipse(p0, 5.5, 5.5)

        # Dashed luminous vector line
        line_pen = QPen(QColor(fx.accent), 1.8, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
        p.setPen(line_pen)
        p.drawLine(p0, p1)

        # Arrowhead at destination
        dx = p1.x() - p0.x()
        dy = p1.y() - p0.y()
        dist = math.hypot(dx, dy)
        if dist > 4.0:
            ux, uy = dx / dist, dy / dist
            head_len = 10.0
            wing = 5.0
            left_pt = QPointF(p1.x() - ux * head_len - uy * wing, p1.y() - uy * head_len + ux * wing)
            right_pt = QPointF(p1.x() - ux * head_len + uy * wing, p1.y() - uy * head_len - ux * wing)
            p.setPen(QPen(QColor(237, 237, 237, 230), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p1, left_pt)
            p.drawLine(p1, right_pt)

        # Traveling pulse bead along drag vector
        if not self._reduced_motion:
            bead_t = min(1.0, t * 1.4)
            bx = p0.x() + dx * bead_t
            by = p0.y() + dy * bead_t
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 235))
            p.drawEllipse(QPointF(bx, by), 3.6, 3.6)

        if fx.label:
            mid_x = (p0.x() + p1.x()) * 0.5 - 40.0
            mid_y = min(p0.y(), p1.y()) - 28.0
            self._paint_callout_badge(p, fx.label, mid_x, mid_y, fx.accent)

        p.restore()

    def _paint_typing(self, p: QPainter, fx: TypingEffect) -> None:
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        fade = 1.0 if t < 0.72 else max(0.0, 1.0 - (t - 0.72) / 0.28)
        r = self._to_local_rect(fx.rect)

        p.save()
        p.setOpacity(fade)

        # Subtle focus halo around target field/point
        halo = QColor(fx.accent)
        halo.setAlpha(120)
        p.setBrush(QColor(137, 170, 255, 16))
        p.setPen(QPen(halo, 1.4))
        p.drawRoundedRect(r, 6.0, 6.0)

        # Blinking vertical caret
        caret_visible = True if self._reduced_motion else (int(fx.elapsed_s * 3.5) % 2 == 0)
        if caret_visible:
            cx = r.left() + 8.0
            cy1 = r.top() + 5.0
            cy2 = r.bottom() - 5.0
            if cy2 > cy1 + 2.0:
                p.setPen(QPen(QColor(255, 255, 255, 240), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(cx, cy1), QPointF(cx, cy2))

        badge_text = fx.label or (f'Type "{fx.text_preview}"' if fx.text_preview else "")
        if badge_text:
            self._paint_callout_badge(p, badge_text, r.left(), r.top() - 28.0, fx.accent)

        p.restore()

    def _paint_callout_badge(
        self,
        p: QPainter,
        text: str,
        x: float,
        y: float,
        accent: QColor,
    ) -> None:
        fm = QFontMetricsF(self._callout_font)
        clean = _strip_emojis(text, fallback="")
        if not clean:
            return
        max_text_w = 260.0
        elided = fm.elidedText(clean, Qt.TextElideMode.ElideRight, max_text_w)
        text_w = fm.horizontalAdvance(elided)
        badge_w = text_w + 24.0
        badge_h = 22.0

        # Clamp inside canvas bounds
        clamped_x = max(8.0, min(max(8.0, float(self.width()) - badge_w - 8.0), x))
        clamped_y = max(8.0, min(max(8.0, float(self.height()) - badge_h - 8.0), y))

        badge_rect = QRectF(clamped_x, clamped_y, badge_w, badge_h)
        path = QPainterPath()
        path.addRoundedRect(badge_rect, 6.0, 6.0)

        p.fillPath(path, _COLOR_SURFACE)
        p.setPen(QPen(QColor(46, 46, 52), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        # Tiny luminous indicator dot
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(accent)
        p.drawEllipse(QPointF(badge_rect.left() + 9.0, badge_rect.center().y()), 2.4, 2.4)

        # Crisp label text
        p.setFont(self._callout_font)
        p.setPen(_COLOR_TEXT_PRIMARY)
        text_rect = QRectF(
            badge_rect.left() + 16.0,
            badge_rect.top(),
            badge_rect.width() - 20.0,
            badge_rect.height(),
        )
        p.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


def _advance_effect(effect: Any, dt: float) -> float:
    effect.elapsed_s += dt
    return effect.elapsed_s


# ----------------------------------------------------------------------
# Main ActionHudOverlay Controller & Floating Status Pill
# ----------------------------------------------------------------------


class ActionHudOverlay(QWidget):
    """Frameless, click-through OLED-monochrome desktop feedback for live actions."""

    PILL_RADIUS = 8.0
    OUTER_MARGIN = 4
    PILL_HEIGHT = 34
    MIN_WIDTH = 152
    MAX_WIDTH = 360
    DEFAULT_OFFSET_X = 18
    DEFAULT_OFFSET_Y = -42
    SCREEN_CLAMP_MARGIN = 8

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, _OVERLAY_FLAGS)
        _configure_overlay(self)

        self._raw_label: str = "Friday processing..."
        self._display_label: str = self._raw_label
        self._target_highlight = _TargetHighlight(self)
        self._canvas_layer = _VisualInteractionCanvas(None)
        self._target_point: Optional[QPoint] = None
        self._display_controller: Optional[Any] = None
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
    # Inspection Properties
    # ------------------------------------------------------------------

    @property
    def canvas_overlay(self) -> _VisualInteractionCanvas:
        return self._canvas_layer

    @property
    def active_target_rects(self) -> List[TargetRectEffect]:
        return list(self._canvas_layer.target_rects)

    @property
    def active_ripples(self) -> List[ClickRippleEffect]:
        return list(self._canvas_layer.ripples)

    @property
    def cursor_trail(self) -> List[CursorTrailPoint]:
        return list(self._canvas_layer.trail)

    @property
    def active_drags(self) -> List[DragEffect]:
        return list(self._canvas_layer.drags)

    @property
    def active_typing_effects(self) -> List[TypingEffect]:
        return list(self._canvas_layer.typing_effects)

    # ------------------------------------------------------------------
    # Public API (Backwards Compatible + Live Visual Overlay Extensions)
    # ------------------------------------------------------------------

    @staticmethod
    def format_callout(agent: Optional[str], action: str) -> str:
        """Format a concise subagent action label (e.g. `MediaAgent · Click Search`)."""
        return format_action_callout(agent, action)

    def set_display_controller(self, controller: Optional[Any]) -> None:
        """Attach an optional `friday_harness.display.DisplayController` for coordinate mapping."""
        self._display_controller = controller

    def set_reduced_motion(self, enabled: bool) -> None:
        """Apply the motion preference to the current and future HUD states."""
        enabled = bool(enabled)
        if self._reduced_motion == enabled:
            return
        self._reduced_motion = enabled
        self._canvas_layer.set_reduced_motion(enabled)
        if not enabled:
            if self.isVisible() or self._canvas_layer.has_active_effects():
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

        if self._target_point is not None:
            self._canvas_layer.record_trail_point(self._target_point)
            if self._canvas_layer.has_active_effects():
                self._canvas_layer.ensure_visible()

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
        """Fade out and hide the HUD overlay and spatial canvas without blocking."""
        self._auto_hide_timer.stop()
        self._pos_anim.stop()
        self._target_point = None
        self._target_highlight.hide()
        self._canvas_layer.begin_fade_out(fade_s=0.35)
        self._target_opacity = 0.0
        if (not self.isVisible() and not self._canvas_layer.has_active_effects()) or self._reduced_motion:
            self._opacity = 0.0
            self._anim_timer.stop()
            self._canvas_layer.clear_all()
            self.hide()
            return
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def hide_immediate(self) -> bool:
        """Synchronously hide the HUD pill, target highlight, and interaction canvas."""
        was_visible = (
            self.isVisible()
            or self._target_highlight.isVisible()
            or self._canvas_layer.isVisible()
        )
        self._auto_hide_timer.stop()
        self._pos_anim.stop()
        self._anim_timer.stop()
        self._target_point = None
        self._target_opacity = 0.0
        self._opacity = 0.0
        self._target_highlight.hide()
        self._canvas_layer.clear_all()
        self.hide()
        return was_visible

    def clear_effects(self) -> None:
        """Immediately clear all spatial canvas effects without hiding the pill."""
        self._canvas_layer.clear_all()
        if not self.isVisible():
            self._anim_timer.stop()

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

    def map_model_point(
        self,
        x: float,
        y: float,
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = True,
    ) -> QPoint:
        """Convert model-space or raw screen coordinates into logical Qt screen coordinates."""
        if not is_model_coords:
            return QPoint(int(round(float(x))), int(round(float(y))))
        screen_geo, _ = self._get_screen_bounds()
        return map_model_point(
            x, y,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            screen_geo=screen_geo,
            display_controller=self._display_controller,
        )

    def map_model_rect(
        self,
        rect: Any,
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = True,
    ) -> QRect:
        """Convert a rect/bbox (QRect, 4-tuple `(x1,y1,x2,y2)`, or dict) into logical Qt screen coordinates."""
        x1, y1, x2, y2 = self._coerce_rect_coords(rect)
        if not is_model_coords:
            left = min(int(round(x1)), int(round(x2)))
            top = min(int(round(y1)), int(round(y2)))
            width = max(8, abs(int(round(x2)) - int(round(x1))))
            height = max(8, abs(int(round(y2)) - int(round(y1))))
            return QRect(left, top, width, height)
        screen_geo, _ = self._get_screen_bounds()
        return map_model_rect(
            x1, y1, x2, y2,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            screen_geo=screen_geo,
            display_controller=self._display_controller,
        )

    # ------------------------------------------------------------------
    # Live Visual Spatial Effects API
    # ------------------------------------------------------------------

    def show_target_rect(
        self,
        rect: Any,
        label: str = "",
        agent: str = "",
        *,
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        duration_ms: int = 2400,
        accent: Optional[str] = None,
    ) -> QRect:
        """Highlight a target UI element, active window, or screen region with animated corner brackets."""
        mapped = self.map_model_rect(
            rect,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        accent_color = QColor(accent) if accent else QColor(_COLOR_ACCENT)
        effect = TargetRectEffect(
            rect=mapped,
            label=_strip_emojis(label, fallback="") if label else "",
            agent=_strip_emojis(agent, fallback="") if agent else "",
            accent=accent_color,
            duration_s=max(0.0, float(duration_ms) / 1000.0),
        )
        self._canvas_layer.add_target_rect(effect)
        self._ensure_anim_running()
        return mapped

    def show_click_effect(
        self,
        point: Any,
        *,
        button: str = "left",
        label: str = "",
        agent: str = "",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        duration_ms: int = 650,
    ) -> QPoint:
        """Render an expanding click ripple ring and record the point on the cursor trail."""
        px, py = self._coerce_point_coords(point)
        mapped = self.map_model_point(
            px, py,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        self._canvas_layer.record_trail_point(mapped)
        btn = str(button or "left").strip().lower()
        ripple = ClickRippleEffect(
            center=mapped,
            button=btn,
            duration_s=max(0.15, float(duration_ms) / 1000.0),
            max_radius=38.0 if btn == "double" else 32.0,
        )
        self._canvas_layer.add_ripple(ripple)

        if label or agent:
            callout = format_action_callout(agent, label)
            self.show_action(
                callout,
                screen_x=mapped.x(),
                screen_y=mapped.y(),
                is_model_coords=False,
            )
        self._ensure_anim_running()
        return mapped

    def show_drag_effect(
        self,
        start: Any,
        end: Any,
        *,
        label: str = "",
        agent: str = "",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        duration_ms: int = 1100,
    ) -> Tuple[QPoint, QPoint]:
        """Render an animated drag vector path from `start` to `end` and update cursor trail."""
        sx, sy = self._coerce_point_coords(start)
        ex, ey = self._coerce_point_coords(end)
        mapped_start = self.map_model_point(
            sx, sy,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        mapped_end = self.map_model_point(
            ex, ey,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        self._canvas_layer.record_trail_point(mapped_start)
        self._canvas_layer.record_trail_point(mapped_end)

        callout = format_action_callout(agent, label) if (label or agent) else ""
        effect = DragEffect(
            start=mapped_start,
            end=mapped_end,
            label=callout,
            duration_s=max(0.25, float(duration_ms) / 1000.0),
        )
        self._canvas_layer.add_drag(effect)
        if callout:
            self.show_action(
                callout,
                screen_x=mapped_end.x(),
                screen_y=mapped_end.y(),
                is_model_coords=False,
            )
        self._ensure_anim_running()
        return mapped_start, mapped_end

    def show_typing_effect(
        self,
        point_or_rect: Any,
        text: str = "",
        *,
        label: str = "",
        agent: str = "",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        duration_ms: int = 1400,
    ) -> QRect:
        """Render a typing focus highlight & animated monochrome caret at a point or rect."""
        if self._looks_like_rect(point_or_rect):
            mapped_rect = self.map_model_rect(
                point_or_rect,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
        else:
            px, py = self._coerce_point_coords(point_or_rect)
            mapped_pt = self.map_model_point(
                px, py,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            mapped_rect = QRect(mapped_pt.x() - 18, mapped_pt.y() - 14, 140, 28)

        self._canvas_layer.record_trail_point(mapped_rect.center())
        clean_preview = _strip_emojis(text, fallback="")[:32] if text else ""
        callout = format_action_callout(
            agent,
            label or (f'Type "{clean_preview}"' if clean_preview else "Type text"),
        )
        effect = TypingEffect(
            rect=mapped_rect,
            text_preview=clean_preview,
            label=callout,
            duration_s=max(0.3, float(duration_ms) / 1000.0),
        )
        self._canvas_layer.add_typing(effect)
        self.show_action(
            callout,
            screen_x=mapped_rect.center().x(),
            screen_y=mapped_rect.center().y(),
            is_model_coords=False,
        )
        self._ensure_anim_running()
        return mapped_rect

    def show_action_feedback(
        self,
        *,
        action: str,
        agent: str = "",
        label: str = "",
        point: Optional[Any] = None,
        end_point: Optional[Any] = None,
        rect: Optional[Any] = None,
        text: str = "",
        button: str = "left",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = True,
        auto_hide_ms: int = 0,
    ) -> None:
        """Unified high-level feedback helper combining pill status and spatial canvas effects."""
        act = str(action or "").strip().lower()
        callout = format_action_callout(agent, label or action)

        if rect is not None:
            self.show_target_rect(
                rect,
                label=label or action,
                agent=agent,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )

        if act in ("drag", "mouse_drag", "drag_and_drop") and point is not None and end_point is not None:
            self.show_drag_effect(
                point,
                end_point,
                label=label or "Drag",
                agent=agent,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            if auto_hide_ms > 0:
                self._auto_hide_timer.start(auto_hide_ms)
            return

        if act in ("type", "type_text", "write", "keyboard_type", "input_text") and (rect is not None or point is not None):
            self.show_typing_effect(
                rect if rect is not None else point,
                text=text,
                label=label,
                agent=agent,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            if auto_hide_ms > 0:
                self._auto_hide_timer.start(auto_hide_ms)
            return

        if act in ("click", "left_click", "right_click", "double_click", "mouse_click", "gui_click") and point is not None:
            inferred_btn = "double" if "double" in act else ("right" if "right" in act else button)
            self.show_click_effect(
                point,
                button=inferred_btn,
                label=label or action,
                agent=agent,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            if auto_hide_ms > 0:
                self._auto_hide_timer.start(auto_hide_ms)
            return

        # Default: show HUD pill (with mapped coordinates if provided)
        sx = sy = None
        if point is not None:
            sx, sy = self._coerce_point_coords(point)
        elif rect is not None:
            mapped_r = self.map_model_rect(
                rect,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            self.show_action(
                callout,
                screen_x=mapped_r.center().x(),
                screen_y=mapped_r.center().y(),
                is_model_coords=False,
                auto_hide_ms=auto_hide_ms,
            )
            return

        self.show_action(
            callout,
            screen_x=int(round(sx)) if sx is not None else None,
            screen_y=int(round(sy)) if sy is not None else None,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
            auto_hide_ms=auto_hide_ms,
        )

    def complete_action_feedback(self, fade_ms: int = 450, verified: Optional[bool] = None) -> None:
        """Smoothly fade out active target highlights once an action completes or verifies."""
        accent = None
        if verified is True:
            accent = _COLOR_ACCENT_VERIFIED
        elif verified is False:
            accent = _COLOR_ACCENT_ERROR
        self._canvas_layer.begin_fade_out(fade_s=max(0.08, float(fade_ms) / 1000.0), accent=accent)
        if self._canvas_layer.has_active_effects():
            self._ensure_anim_running()

    def handle_agent_event(self, event: Any) -> bool:
        """
        Drive the live visual overlay directly from a `friday_harness.events.AgentEvent`
        (or its serialized `dict` form).

        Returns True when the event triggered an overlay update, False otherwise.
        """
        ev_dict = self._normalize_event(event)
        if not ev_dict:
            return False

        ev_type = str(ev_dict.get("event_type") or "").strip().lower()
        payload = ev_dict.get("payload") if isinstance(ev_dict.get("payload"), dict) else {}
        overlay_meta = payload.get("overlay") if isinstance(payload.get("overlay"), dict) else {}
        agent = str(
            overlay_meta.get("subagent")
            or payload.get("subagent")
            or ev_dict.get("subagent_name")
            or ev_dict.get("subagent_role")
            or payload.get("agent")
            or ""
        ).strip()

        if ev_type == "task_finished":
            self.hide_hud()
            return True

        if ev_type in ("tool_finished", "audit_result"):
            passed = payload.get("audit_passed")
            if passed is None:
                passed = payload.get("passed")
            if passed is None:
                passed = payload.get("success")
            verified = bool(passed) if passed is not None else None
            self.complete_action_feedback(fade_ms=420, verified=verified)
            return True

        if ev_type == "subagent_started":
            title = str(payload.get("title") or "").strip()
            if title or agent:
                self.show_action(format_action_callout(agent, title or "Starting"))
                return True
            return False

        if ev_type != "tool_started":
            return False

        tool_name = str(
            overlay_meta.get("action_name")
            or payload.get("action_name")
            or payload.get("tool")
            or payload.get("action")
            or ""
        ).strip()
        args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
        if not tool_name:
            return False

        canvas_size = overlay_meta.get("canvas_size") or payload.get("canvas_size")
        if isinstance(canvas_size, Mapping):
            canvas_w = int(canvas_size.get("width") or 1024)
            canvas_h = int(canvas_size.get("height") or 576)
        elif isinstance(canvas_size, (list, tuple)) and len(canvas_size) == 2:
            canvas_w = int(canvas_size[0] or 1024)
            canvas_h = int(canvas_size[1] or 576)
        else:
            canvas_w = int(args.get("canvas_w") or payload.get("canvas_w") or 1024)
            canvas_h = int(args.get("canvas_h") or payload.get("canvas_h") or 576)

        coord_space = str(
            overlay_meta.get("coordinate_space") or payload.get("coordinate_space") or ""
        ).strip().lower()
        if coord_space == "physical":
            is_model_coords = False
        elif coord_space == "model":
            is_model_coords = True
        else:
            is_model_coords = bool(
                args.get("is_model_coords", payload.get("is_model_coords", True))
            )

        # Extract optional spatial targets from structured overlay metadata, args, or payload
        rect = (
            overlay_meta.get("target_rect")
            or payload.get("target_rect")
            or args.get("rect")
            or args.get("bbox")
            or args.get("bounds")
            or payload.get("rect")
            or payload.get("bbox")
        )
        point = (
            self._extract_point_from_mapping(overlay_meta)
            or self._extract_point_from_mapping(payload)
            or self._extract_point_from_mapping(args)
        )
        if point is None:
            raw_tp = overlay_meta.get("target_point") or payload.get("target_point")
            if isinstance(raw_tp, Mapping) and _is_finite_number(raw_tp.get("x")) and _is_finite_number(raw_tp.get("y")):
                point = (float(raw_tp["x"]), float(raw_tp["y"]))
            elif isinstance(raw_tp, (list, tuple)) and len(raw_tp) == 2 and _is_finite_number(raw_tp[0]) and _is_finite_number(raw_tp[1]):
                point = (float(raw_tp[0]), float(raw_tp[1]))
        end_point = (
            self._extract_end_point_from_mapping(overlay_meta)
            or self._extract_end_point_from_mapping(payload)
            or self._extract_end_point_from_mapping(args)
        )
        if end_point is None:
            raw_ep = overlay_meta.get("end_point") or payload.get("end_point")
            if isinstance(raw_ep, Mapping) and _is_finite_number(raw_ep.get("x")) and _is_finite_number(raw_ep.get("y")):
                end_point = (float(raw_ep["x"]), float(raw_ep["y"]))
            elif isinstance(raw_ep, (list, tuple)) and len(raw_ep) == 2 and _is_finite_number(raw_ep[0]) and _is_finite_number(raw_ep[1]):
                end_point = (float(raw_ep[0]), float(raw_ep[1]))
        text_val = str(args.get("text") or args.get("query") or args.get("content") or "").strip()
        target_label = str(
            overlay_meta.get("label")
            or args.get("target")
            or args.get("label")
            or args.get("element")
            or payload.get("label")
            or ""
        ).strip()

        overlay_label = str(overlay_meta.get("label") or "").strip()
        if overlay_label:
            # Strip duplicate leading "<agent> · " if already formatted by build_overlay_metadata
            prefix = f"{agent} · " if agent else ""
            human_action = overlay_label[len(prefix):] if prefix and overlay_label.startswith(prefix) else overlay_label
        else:
            human_action = self._humanize_tool_action(tool_name, target_label=target_label, text_val=text_val)
        self.show_action_feedback(
            action=tool_name,
            agent=agent,
            label=human_action,
            point=point,
            end_point=end_point,
            rect=rect,
            text=text_val,
            button=str(args.get("button") or "left"),
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        return True

    # ------------------------------------------------------------------
    # Internal Geometry, Parsing & Animation Helpers
    # ------------------------------------------------------------------

    def _ensure_anim_running(self) -> None:
        if not self._reduced_motion and not self._anim_timer.isActive():
            self._anim_timer.start()

    @staticmethod
    def _normalize_event(event: Any) -> Dict[str, Any]:
        if isinstance(event, dict):
            return event
        if hasattr(event, "to_dict") and callable(event.to_dict):
            try:
                data = event.to_dict()
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        # Fallback for simple namespace / dataclass objects
        ev_type = getattr(event, "event_type", None)
        if ev_type is None:
            return {}
        return {
            "event_type": getattr(ev_type, "value", ev_type),
            "subagent_name": getattr(event, "subagent_name", None),
            "subagent_role": getattr(event, "subagent_role", None),
            "payload": getattr(event, "payload", {}) or {},
        }

    @staticmethod
    def _extract_point_from_mapping(mapping: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
        if not isinstance(mapping, Mapping):
            return None
        for xk, yk in (("x", "y"), ("screen_x", "screen_y"), ("start_x", "start_y"), ("from_x", "from_y")):
            xv = mapping.get(xk)
            yv = mapping.get(yk)
            if _is_finite_number(xv) and _is_finite_number(yv):
                return float(xv), float(yv)
        pt = mapping.get("point") or mapping.get("position") or mapping.get("coords")
        if isinstance(pt, (list, tuple)) and len(pt) == 2 and _is_finite_number(pt[0]) and _is_finite_number(pt[1]):
            return float(pt[0]), float(pt[1])
        return None

    @staticmethod
    def _extract_end_point_from_mapping(mapping: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
        if not isinstance(mapping, Mapping):
            return None
        for xk, yk in (("end_x", "end_y"), ("to_x", "to_y"), ("target_x", "target_y")):
            xv = mapping.get(xk)
            yv = mapping.get(yk)
            if _is_finite_number(xv) and _is_finite_number(yv):
                return float(xv), float(yv)
        pt = mapping.get("end_point") or mapping.get("to_point")
        if isinstance(pt, (list, tuple)) and len(pt) == 2 and _is_finite_number(pt[0]) and _is_finite_number(pt[1]):
            return float(pt[0]), float(pt[1])
        return None

    @staticmethod
    def _humanize_tool_action(tool_name: str, target_label: str = "", text_val: str = "") -> str:
        norm = str(tool_name or "").strip().lower()
        clean_target = _strip_emojis(target_label, fallback="")
        clean_text = _strip_emojis(text_val, fallback="")[:28]

        if "double_click" in norm:
            return f"Double Click {clean_target}".strip()
        if "right_click" in norm:
            return f"Right Click {clean_target}".strip()
        if "click" in norm:
            return f"Click {clean_target}".strip()
        if "drag" in norm:
            return f"Drag {clean_target}".strip()
        if any(k in norm for k in ("type", "write", "input_text")):
            if clean_text:
                return f'Type "{clean_text}"'
            return f"Type {clean_target}".strip()
        pretty = " ".join(part.capitalize() for part in norm.replace("-", "_").split("_") if part)
        if clean_target:
            return f"{pretty} {clean_target}".strip()
        return pretty or "Action"

    @staticmethod
    def _looks_like_rect(value: Any) -> bool:
        if isinstance(value, (QRect, QRectF)):
            return True
        if isinstance(value, (list, tuple)) and len(value) == 4:
            return True
        if isinstance(value, Mapping):
            return any(k in value for k in ("x1", "x2", "width", "w", "right"))
        return False

    @staticmethod
    def _coerce_point_coords(point: Any) -> Tuple[float, float]:
        if isinstance(point, (QPoint, QPointF)):
            return float(point.x()), float(point.y())
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            return float(point[0]), float(point[1])
        if isinstance(point, Mapping):
            return float(point.get("x", 0.0)), float(point.get("y", 0.0))
        raise TypeError(f"Unsupported point coordinate value: {point!r}")

    @staticmethod
    def _coerce_rect_coords(rect: Any) -> Tuple[float, float, float, float]:
        if isinstance(rect, QRect):
            return float(rect.left()), float(rect.top()), float(rect.left() + rect.width()), float(rect.top() + rect.height())
        if isinstance(rect, QRectF):
            return float(rect.left()), float(rect.top()), float(rect.right()), float(rect.bottom())
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            return float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        if isinstance(rect, Mapping):
            if all(k in rect for k in ("x1", "y1", "x2", "y2")):
                return float(rect["x1"]), float(rect["y1"]), float(rect["x2"]), float(rect["y2"])
            x = float(rect.get("x", rect.get("left", 0.0)))
            y = float(rect.get("y", rect.get("top", 0.0)))
            w = float(rect.get("width", rect.get("w", 0.0)))
            h = float(rect.get("height", rect.get("h", 0.0)))
            return x, y, x + w, y + h
        raise TypeError(f"Unsupported rect value: {rect!r}")

    def _map_model_target(self, x: float, y: float, canvas_w: int, canvas_h: int, screen_geo: QRect) -> QPoint:
        return map_model_point(
            x,
            y,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            screen_geo=screen_geo,
            display_controller=self._display_controller,
        )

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
        self._canvas_layer.clear_all()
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

        canvas_active = self._canvas_layer.tick(dt)

        fade_speed = 12.0 if self._target_opacity > self._opacity else 9.0
        self._opacity += (self._target_opacity - self._opacity) * min(1.0, dt * fade_speed)

        if self._target_opacity == 0.0 and self._opacity <= 0.01:
            self._opacity = 0.0
            if self.isVisible():
                self.hide()
            if not canvas_active:
                self._anim_timer.stop()
            return

        if not self.isVisible() and not canvas_active:
            self._anim_timer.stop()
            return

        if self.isVisible():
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
        p.fillPath(pill_path, _COLOR_PILL_BG)

        p.setPen(QPen(_COLOR_BORDER, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(pill_path)

        spin_cx = pill_rect.left() + 18.0
        spin_cy = pill_rect.center().y()
        if self._reduced_motion:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_COLOR_ACCENT)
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
        p.setPen(_COLOR_TEXT_PRIMARY)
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

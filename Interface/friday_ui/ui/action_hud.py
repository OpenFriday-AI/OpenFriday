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
        QGuiApplication, QScreen, QCursor,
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
        QGuiApplication, QScreen, QCursor,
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

# High-Contrast OLED + Universal Light/Dark Accent Tokens
_COLOR_SURFACE = QColor(14, 15, 19, 246)
_COLOR_PILL_BG = QColor(18, 19, 23, 248)
_COLOR_BORDER = QColor(48, 52, 62)
_COLOR_CONTRAST_SHADOW = QColor(8, 10, 14, 215)
_COLOR_TEXT_PRIMARY = QColor(242, 244, 248)
_COLOR_TEXT_SECONDARY = QColor(172, 176, 188)
_COLOR_ACCENT = QColor("#60A5FA")
_COLOR_ACCENT_DOUBLE = QColor("#38BDF8")
_COLOR_ACCENT_RIGHT = QColor("#F59E0B")
_COLOR_ACCENT_DRAG = QColor("#818CF8")
_COLOR_ACCENT_SCROLL = QColor("#34D399")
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
    """Expanding high-contrast click ripple, center pin, and optional action tag."""

    center: QPoint
    button: str = "left"
    elapsed_s: float = 0.0
    duration_s: float = 0.85
    max_radius: float = 42.0
    tag: str = ""
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            btn = str(self.button or "left").strip().lower()
            if btn == "right":
                self.accent = QColor(_COLOR_ACCENT_RIGHT)
            elif btn == "double":
                self.accent = QColor(_COLOR_ACCENT_DOUBLE)
            else:
                self.accent = QColor(_COLOR_ACCENT)
        if not self.tag:
            btn = str(self.button or "left").strip().lower()
            if btn == "double":
                self.tag = "2x"
            elif btn == "right":
                self.tag = "Right-click"


@dataclass
class AimPreviewEffect:
    """Converging pre-click aim reticle guiding the user's eye before a click lands."""

    center: QPoint
    label: str = ""
    button: str = "left"
    elapsed_s: float = 0.0
    duration_s: float = 0.45
    start_radius: float = 40.0
    end_radius: float = 11.0
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            btn = str(self.button or "left").strip().lower()
            if btn == "right":
                self.accent = QColor(_COLOR_ACCENT_RIGHT)
            elif btn == "double":
                self.accent = QColor(_COLOR_ACCENT_DOUBLE)
            else:
                self.accent = QColor(_COLOR_ACCENT)


@dataclass
class ScrollEffect:
    """Animated directional scroll chevrons rendered near the live cursor."""

    center: QPoint
    direction: str = "down"
    label: str = ""
    elapsed_s: float = 0.0
    duration_s: float = 0.95
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            self.accent = QColor(_COLOR_ACCENT_SCROLL)


@dataclass
class HotkeyEffect:
    """Floating tactile on-screen keycap badge for shortcuts and key presses."""

    keys: List[str]
    label: str = ""
    elapsed_s: float = 0.0
    duration_s: float = 1.45
    accent: QColor = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.accent is None:
            self.accent = QColor(_COLOR_ACCENT)


@dataclass
class LiveCursorBeacon:
    """Real-time spring-smoothed pointer halo + compact tag showing where Friday's cursor is."""

    active: bool = False
    current_pos: Optional[QPointF] = None
    target_pos: Optional[QPointF] = None
    state: str = "hovering"
    action_tag: str = ""
    opacity: float = 0.0
    press_pulse: float = 0.0
    idle_s: float = 0.0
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
    Full-screen / virtual-desktop click-through layer rendering high-contrast spatial
    visual feedback: live cursor beacon, pre-click aim reticles, target bounding boxes,
    cursor trails, distinct click ripples, drag vectors, scroll chevrons, typing
    indicators, tactile keycap HUDs, ambient active-control border, and callouts.
    """

    MAX_TRAIL_POINTS = 22

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, _OVERLAY_FLAGS)
        _configure_overlay(self)
        self._reduced_motion: bool = False
        self._pulse_phase: float = 0.0
        self._callout_font = make_ui_font(11, QFont.Weight.Medium)
        self._badge_font = make_ui_font(10, QFont.Weight.DemiBold)
        self._keycap_font = make_ui_font(12, QFont.Weight.DemiBold)
        self._mono_font = make_ui_font(11, QFont.Weight.Normal)

        self.target_rects: List[TargetRectEffect] = []
        self.ripples: List[ClickRippleEffect] = []
        self.aim_previews: List[AimPreviewEffect] = []
        self.trail: List[CursorTrailPoint] = []
        self.drags: List[DragEffect] = []
        self.typing_effects: List[TypingEffect] = []
        self.scrolls: List[ScrollEffect] = []
        self.hotkeys: List[HotkeyEffect] = []
        self.vector_overlays: List[VectorOverlayEffect] = []
        self.cursor_beacon: LiveCursorBeacon = LiveCursorBeacon()

        self.control_active: bool = False
        self.edge_glow_enabled: bool = True
        self.cursor_beacon_enabled: bool = True
        self.capture_muted: bool = False
        self.wayland_banner_text: str = ""
        self._edge_opacity: float = 0.0

        self.hide()

    def has_active_effects(self) -> bool:
        return bool(
            self.target_rects
            or self.ripples
            or self.aim_previews
            or self.trail
            or self.drags
            or self.typing_effects
            or self.scrolls
            or self.hotkeys
            or self.vector_overlays
            or (self.cursor_beacon_enabled and self.cursor_beacon.active and self.cursor_beacon.opacity > 0.01)
            or (self.control_active and (self.edge_glow_enabled or bool(self.wayland_banner_text)))
            or self._edge_opacity > 0.01
        )

    def set_reduced_motion(self, enabled: bool) -> None:
        self._reduced_motion = bool(enabled)
        if self._reduced_motion:
            # Collapse transient motion trails when reduced motion is turned on
            self.trail.clear()
            self.aim_previews.clear()
        self.update()

    def set_capture_muted(self, muted: bool) -> None:
        """Temporarily hide canvas during screen capture without wiping active cues."""
        muted = bool(muted)
        if self.capture_muted == muted:
            return
        self.capture_muted = muted
        if muted:
            if self.isVisible():
                self.hide()
        else:
            if self.has_active_effects():
                self.ensure_visible()

    def set_control_active(self, active: bool) -> None:
        self.control_active = bool(active)
        if self.control_active:
            if not self.capture_muted:
                self.ensure_visible()
        else:
            self.wayland_banner_text = ""
            self.cursor_beacon.active = False

    def sync_geometry(self) -> None:
        vgeo = _virtual_desktop_geometry()
        if self.geometry() != vgeo:
            if QGuiApplication.platformName().startswith("wayland"):
                self.resize(vgeo.size())
            else:
                self.setGeometry(vgeo)

    def ensure_visible(self) -> None:
        if self.capture_muted or not self.has_active_effects():
            return
        self.sync_geometry()
        if not self.isVisible():
            self.show()
        self.update()

    def clear_all(self) -> None:
        self.target_rects.clear()
        self.ripples.clear()
        self.aim_previews.clear()
        self.trail.clear()
        self.drags.clear()
        self.typing_effects.clear()
        self.scrolls.clear()
        self.hotkeys.clear()
        self.vector_overlays.clear()
        self.cursor_beacon.active = False
        self.cursor_beacon.opacity = 0.0
        self.cursor_beacon.current_pos = None
        self.cursor_beacon.target_pos = None
        self.cursor_beacon.action_tag = ""
        self.control_active = False
        self.wayland_banner_text = ""
        self._edge_opacity = 0.0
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

    def update_cursor(
        self,
        point: QPoint,
        *,
        state: str = "moving",
        action_tag: str = "",
        record_trail: bool = True,
    ) -> None:
        if not self.cursor_beacon_enabled:
            return
        pt_f = QPointF(float(point.x()), float(point.y()))
        beacon = self.cursor_beacon
        beacon.active = True
        beacon.target_pos = pt_f
        if beacon.current_pos is None or self._reduced_motion:
            beacon.current_pos = QPointF(pt_f)
        beacon.state = str(state or "moving").strip().lower()
        if action_tag:
            beacon.action_tag = _strip_emojis(action_tag, fallback="")[:28]
        elif beacon.state == "moving":
            beacon.action_tag = "Moving"
        elif beacon.state == "clicking":
            beacon.action_tag = "Clicking"
        elif beacon.state == "dragging":
            beacon.action_tag = "Dragging"
        elif beacon.state == "scrolling":
            beacon.action_tag = "Scrolling"
        elif beacon.state == "typing":
            beacon.action_tag = "Typing"
        beacon.opacity = max(beacon.opacity, 0.95)
        beacon.idle_s = 0.0
        if beacon.state == "clicking":
            beacon.press_pulse = 1.0
        if beacon.state == "dragging":
            beacon.accent = QColor(_COLOR_ACCENT_DRAG)
        elif beacon.state == "scrolling":
            beacon.accent = QColor(_COLOR_ACCENT_SCROLL)
        else:
            beacon.accent = QColor(_COLOR_ACCENT)
        if record_trail and beacon.state in ("moving", "dragging"):
            self.record_trail_point(point)
        self.ensure_visible()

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

    def add_aim_preview(self, effect: AimPreviewEffect) -> None:
        if self._reduced_motion:
            return
        self.aim_previews.append(effect)
        if len(self.aim_previews) > 4:
            self.aim_previews = self.aim_previews[-4:]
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

    def add_scroll(self, effect: ScrollEffect) -> None:
        # Replace previous scroll cue so rapid wheel ticks stay crisp and clean
        self.scrolls = [effect]
        self.ensure_visible()

    def add_hotkey(self, effect: HotkeyEffect) -> None:
        self.hotkeys = [effect]
        self.ensure_visible()

    def clear_vector_overlays(self) -> None:
        self.vector_overlays.clear()
        if not self.has_active_effects() and self.isVisible():
            self.hide()
        else:
            self.update()

    def add_vector_overlay(self, payload: Mapping[str, Any]) -> None:
        if bool(payload.get("clear", False)):
            self.vector_overlays.clear()
        raw_frames = payload.get("frames")
        raw_prims = payload.get("primitives")
        frames: List[List[Dict[str, Any]]] = []
        if isinstance(raw_frames, list) and raw_frames:
            for frame in raw_frames:
                if isinstance(frame, list):
                    frames.append([dict(p) for p in frame if isinstance(p, Mapping)])
        elif isinstance(raw_prims, list) and raw_prims:
            frames.append([dict(p) for p in raw_prims if isinstance(p, Mapping)])
        if not frames:
            self.update()
            return
        ttl_ms = max(250, min(30000, int(payload.get("ttl_ms", 3000) or 3000)))
        fps = max(1.0, min(15.0, float(payload.get("fps", 4.0) or 4.0)))
        self.vector_overlays.append(
            VectorOverlayEffect(frames=frames, fps=fps, duration_s=ttl_ms / 1000.0)
        )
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

        # 2. Click ripples & pre-click aim reticles
        self.ripples = [
            r for r in self.ripples
            if _advance_effect(r, dt) < r.duration_s
        ]
        self.aim_previews = [
            a for a in self.aim_previews
            if _advance_effect(a, dt) < a.duration_s
        ]

        # 3. Cursor trail
        next_trail: List[CursorTrailPoint] = []
        for pt in self.trail:
            pt.age_s += dt
            if pt.age_s < pt.max_age_s:
                next_trail.append(pt)
        self.trail = next_trail

        # 4. Drag, typing, scroll, and hotkey effects
        self.drags = [
            d for d in self.drags
            if _advance_effect(d, dt) < d.duration_s
        ]
        self.typing_effects = [
            t for t in self.typing_effects
            if _advance_effect(t, dt) < t.duration_s
        ]
        self.scrolls = [
            s for s in self.scrolls
            if _advance_effect(s, dt) < s.duration_s
        ]
        self.hotkeys = [
            h for h in self.hotkeys
            if _advance_effect(h, dt) < h.duration_s
        ]
        self.vector_overlays = [
            v for v in self.vector_overlays
            if _advance_effect(v, dt) < v.duration_s
        ]

        # 5. Live cursor beacon spring smoothing & idle fade
        beacon = self.cursor_beacon
        if beacon.active:
            if beacon.press_pulse > 0.0:
                beacon.press_pulse = max(0.0, beacon.press_pulse - dt * 5.0)
            # Non-Wayland fallback: keep live cursor synced with real pointer while Friday is active
            if (
                self.control_active
                and not QGuiApplication.platformName().startswith(("wayland", "offscreen"))
                and beacon.idle_s > 0.25
            ):
                try:
                    gpos = QCursor.pos()
                    beacon.target_pos = QPointF(float(gpos.x()), float(gpos.y()))
                except Exception:
                    pass
            if beacon.target_pos is not None:
                if beacon.current_pos is None or self._reduced_motion:
                    beacon.current_pos = QPointF(beacon.target_pos)
                else:
                    lerp = min(1.0, dt * 22.0)
                    nx = beacon.current_pos.x() + (beacon.target_pos.x() - beacon.current_pos.x()) * lerp
                    ny = beacon.current_pos.y() + (beacon.target_pos.y() - beacon.current_pos.y()) * lerp
                    beacon.current_pos = QPointF(nx, ny)
            beacon.idle_s += dt
            if self.control_active:
                beacon.opacity = min(1.0, beacon.opacity + dt * 7.0)
            else:
                # Auto-fade smoothly when no full task session is holding control
                if beacon.idle_s > 1.8:
                    beacon.opacity = max(0.0, beacon.opacity - dt * 2.5)
                    if beacon.opacity <= 0.01:
                        beacon.active = False
                        beacon.opacity = 0.0
        elif beacon.opacity > 0.0:
            beacon.opacity = max(0.0, beacon.opacity - dt * 5.0)

        # 6. Ambient screen-edge glow fade
        target_edge = 1.0 if (self.control_active and self.edge_glow_enabled) else 0.0
        self._edge_opacity += (target_edge - self._edge_opacity) * min(1.0, dt * 7.0)
        if target_edge == 0.0 and self._edge_opacity <= 0.01:
            self._edge_opacity = 0.0

        active = self.has_active_effects()
        if self.capture_muted or not active:
            if self.isVisible():
                self.hide()
        else:
            if not self.isVisible():
                self.ensure_visible()
            else:
                self.update()
        return active

    def _to_local_point(self, pt: Union[QPoint, QPointF]) -> QPointF:
        origin = self.geometry().topLeft()
        return QPointF(float(pt.x()) - float(origin.x()), float(pt.y()) - float(origin.y()))

    def _to_local_rect(self, rect: QRect) -> QRectF:
        origin = self.geometry().topLeft()
        return QRectF(
            float(rect.x() - origin.x()),
            float(rect.y() - origin.y()),
            float(rect.width()),
            float(rect.height()),
        )

    def paintEvent(self, _event) -> None:
        if self.capture_muted or not self.has_active_effects():
            return

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        if self._edge_opacity > 0.01:
            self._paint_edge_glow(p)
        self._paint_cursor_trail(p)
        for rect_fx in self.target_rects:
            self._paint_target_rect(p, rect_fx)
        for drag_fx in self.drags:
            self._paint_drag(p, drag_fx)
        for typing_fx in self.typing_effects:
            self._paint_typing(p, typing_fx)
        for aim_fx in self.aim_previews:
            self._paint_aim_preview(p, aim_fx)
        for ripple_fx in self.ripples:
            self._paint_ripple(p, ripple_fx)
        for scroll_fx in self.scrolls:
            self._paint_scroll(p, scroll_fx)
        if self.cursor_beacon_enabled and self.cursor_beacon.opacity > 0.01 and self.cursor_beacon.current_pos is not None:
            self._paint_cursor_beacon(p)
        for hotkey_fx in self.hotkeys:
            self._paint_hotkey(p, hotkey_fx)
        for vec_fx in self.vector_overlays:
            self._paint_vector_overlay(p, vec_fx)
        if self.wayland_banner_text and QGuiApplication.platformName().startswith("wayland"):
            self._paint_wayland_banner(p)

    def _paint_vector_overlay(self, p: QPainter, fx: VectorOverlayEffect) -> None:
        primitives = fx.current_primitives()
        if not primitives:
            return
        w = max(1.0, float(self.width()))
        h = max(1.0, float(self.height()))
        fade_tail = max(0.0, min(1.0, (fx.duration_s - fx.elapsed_s) / 0.35))

        def _nx(val: Any) -> float:
            return max(0.0, min(1000.0, float(val))) * w / 1000.0

        def _ny(val: Any) -> float:
            return max(0.0, min(1000.0, float(val))) * h / 1000.0

        p.save()
        p.setOpacity(fade_tail)
        for prim in primitives:
            kind = str(prim.get("type") or "").strip().lower()
            color = QColor(str(prim.get("color") or "#60A5FA"))
            if not color.isValid():
                color = QColor(_COLOR_ACCENT)
            stroke = max(1.0, min(16.0, float(prim.get("stroke_width", 3.0) or 3.0)))
            pen = QPen(color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)

            if kind == "circle" and _is_finite_number(prim.get("x")) and _is_finite_number(prim.get("y")):
                cx, cy = _nx(prim["x"]), _ny(prim["y"])
                r = max(4.0, float(prim.get("r", 25.0) or 25.0) * min(w, h) / 1000.0)
                p.drawEllipse(QPointF(cx, cy), r, r)
            elif kind == "rect" and all(_is_finite_number(prim.get(k)) for k in ("x", "y", "w", "h")):
                rx, ry = _nx(prim["x"]), _ny(prim["y"])
                rw, rh = max(2.0, _nx(prim["w"])), max(2.0, _ny(prim["h"]))
                p.drawRoundedRect(QRectF(rx, ry, rw, rh), 6.0, 6.0)
            elif kind == "arrow" and all(_is_finite_number(prim.get(k)) for k in ("x1", "y1", "x2", "y2")):
                x1, y1 = _nx(prim["x1"]), _ny(prim["y1"])
                x2, y2 = _nx(prim["x2"]), _ny(prim["y2"])
                p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
                ang = math.atan2(y2 - y1, x2 - x1)
                head = 12.0
                p.drawLine(
                    QPointF(x2, y2),
                    QPointF(x2 - head * math.cos(ang - 0.5), y2 - head * math.sin(ang - 0.5)),
                )
                p.drawLine(
                    QPointF(x2, y2),
                    QPointF(x2 - head * math.cos(ang + 0.5), y2 - head * math.sin(ang + 0.5)),
                )
            elif kind == "path":
                pts = prim.get("points")
                if isinstance(pts, list) and len(pts) >= 2:
                    path = QPainterPath()
                    started = False
                    for pt in pts:
                        if isinstance(pt, (list, tuple)) and len(pt) >= 2 and _is_finite_number(pt[0]) and _is_finite_number(pt[1]):
                            qp = QPointF(_nx(pt[0]), _ny(pt[1]))
                            if not started:
                                path.moveTo(qp)
                                started = True
                            else:
                                path.lineTo(qp)
                    if started:
                        p.drawPath(path)
            elif kind == "text" and _is_finite_number(prim.get("x")) and _is_finite_number(prim.get("y")):
                label = _strip_emojis(str(prim.get("text") or prim.get("label") or ""), fallback="")
                if label:
                    tx, ty = _nx(prim["x"]), _ny(prim["y"])
                    p.setFont(self._callout_font)
                    p.drawText(QPointF(tx, ty), label)
        p.restore()

    def _paint_edge_glow(self, p: QPainter) -> None:
        """Subtle luminous perimeter frame signaling that Friday is actively driving the desktop."""
        pulse = 0.0 if self._reduced_motion else (0.5 + 0.5 * math.sin(self._pulse_phase * 0.6))
        alpha = max(0.0, min(1.0, self._edge_opacity))
        p.save()
        p.setOpacity(alpha)
        p.setBrush(Qt.BrushStyle.NoBrush)

        w, h = float(self.width()), float(self.height())
        outer = QColor(_COLOR_ACCENT)
        outer.setAlpha(int(34 + 18 * pulse))
        p.setPen(QPen(outer, 10.0))
        p.drawRect(QRectF(5.0, 5.0, max(1.0, w - 10.0), max(1.0, h - 10.0)))

        inner = QColor(_COLOR_ACCENT)
        inner.setAlpha(int(120 + 45 * pulse))
        p.setPen(QPen(inner, 2.0))
        p.drawRect(QRectF(1.0, 1.0, max(1.0, w - 2.0), max(1.0, h - 2.0)))
        p.restore()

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

            # Dark contrast backing for light backgrounds
            shadow = QColor(_COLOR_CONTRAST_SHADOW)
            shadow.setAlpha(int(115 * life))
            p.setPen(QPen(shadow, 5.8 * life + 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p0, p1)

            # Luminous accent glow
            glow = QColor(_COLOR_ACCENT)
            glow.setAlpha(int(130 * life))
            p.setPen(QPen(glow, 3.8 * life + 1.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p0, p1)

            # Crisp white inner filament
            core = QColor(255, 255, 255, int(225 * life))
            p.setPen(QPen(core, 1.6 * life + 0.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p0, p1)

    def _paint_cursor_beacon(self, p: QPainter) -> None:
        """High-contrast live cursor halo + crosshair ticks + compact 'Friday' tag."""
        beacon = self.cursor_beacon
        if beacon.current_pos is None:
            return
        center = self._to_local_point(beacon.current_pos)
        pulse = 0.0 if self._reduced_motion else (0.5 + 0.5 * math.sin(self._pulse_phase))
        press_scale = 1.0 - 0.24 * beacon.press_pulse
        radius = (15.5 + 1.8 * pulse) * press_scale

        p.save()
        p.setOpacity(max(0.0, min(1.0, beacon.opacity)))

        # Soft tinted interior fill so the ring reads as a clear spotlight
        fill = QColor(beacon.accent)
        fill.setAlpha(int(36 + 24 * beacon.press_pulse))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(fill)
        p.drawEllipse(center, radius, radius)

        # Dual-stroke ring: dark contrast halo + crisp bright accent
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 5.0))
        p.drawEllipse(center, radius, radius)

        ring_col = QColor(beacon.accent)
        ring_col.setAlpha(248)
        p.setPen(QPen(ring_col, 2.4))
        p.drawEllipse(center, radius, radius)

        # Four crisp N/E/S/W ticks pointing at the exact cursor hotspot
        tick_inner = radius + 2.5
        tick_outer = radius + 6.5
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            a = QPointF(center.x() + dx * tick_inner, center.y() + dy * tick_inner)
            b = QPointF(center.x() + dx * tick_outer, center.y() + dy * tick_outer)
            p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 3.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(a, b)
            p.setPen(QPen(_COLOR_WHITE, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(a, b)

        # Exact hotspot dot (dual-stroke)
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 1.8))
        p.setBrush(_COLOR_WHITE)
        p.drawEllipse(center, 2.8, 2.8)

        # Compact floating "Friday" badge tucked cleanly bottom-right of cursor
        tag_text = f"Friday · {beacon.action_tag}" if beacon.action_tag else "Friday"
        self._paint_callout_badge(
            p,
            tag_text,
            center.x() + radius + 10.0,
            center.y() + radius + 6.0,
            beacon.accent,
        )
        p.restore()

    def _paint_target_rect(self, p: QPainter, fx: TargetRectEffect) -> None:
        alpha = max(0.0, min(1.0, fx.opacity))
        if alpha <= 0.01:
            return

        r = self._to_local_rect(fx.rect)
        pulse = 0.0 if self._reduced_motion else (0.5 + 0.5 * math.sin(self._pulse_phase))

        p.save()
        p.setOpacity(alpha)

        # Luminous inner tint
        fill_color = QColor(fx.accent)
        fill_color.setAlpha(int(24 + 14 * pulse))
        path = QPainterPath()
        radius = min(8.0, r.width() * 0.25, r.height() * 0.25)
        path.addRoundedRect(r, radius, radius)
        p.fillPath(path, fill_color)

        # Dual-stroke perimeter (dark outer + bright accent inner)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(8, 10, 14, int(155 + 30 * pulse)), 3.2))
        p.drawPath(path)

        border = QColor(fx.accent)
        border.setAlpha(int(175 + 45 * pulse))
        p.setPen(QPen(border, 1.5))
        p.drawPath(path)

        # High-contrast animated corner brackets
        bracket_len = max(8.0, min(20.0, min(r.width(), r.height()) * 0.30))
        left, top, right, bottom = r.left(), r.top(), r.right(), r.bottom()
        corners = (
            (QPointF(left, top + bracket_len), QPointF(left, top), QPointF(left + bracket_len, top)),
            (QPointF(right - bracket_len, top), QPointF(right, top), QPointF(right, top + bracket_len)),
            (QPointF(left, bottom - bracket_len), QPointF(left, bottom), QPointF(left + bracket_len, bottom)),
            (QPointF(right - bracket_len, bottom), QPointF(right, bottom), QPointF(right, bottom - bracket_len)),
        )
        # Shadow pass
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b, c in corners:
            p.drawLine(a, b)
            p.drawLine(b, c)
        # Bright pass
        bracket_color = QColor(fx.accent)
        bracket_color.setAlpha(int(230 + 25 * pulse))
        p.setPen(QPen(bracket_color, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for a, b, c in corners:
            p.drawLine(a, b)
            p.drawLine(b, c)

        # Floating callout pill anchored above target rect (flips below if near top edge)
        callout = fx.callout_text
        if callout:
            badge_y = r.top() - 28.0 if r.top() >= 36.0 else r.bottom() + 6.0
            self._paint_callout_badge(p, callout, r.left(), badge_y, fx.accent)

        p.restore()

    def _paint_aim_preview(self, p: QPainter, fx: AimPreviewEffect) -> None:
        """Converging pre-click aim reticle guiding the eye to the exact click target."""
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        ease = 1.0 - (1.0 - t) ** 2
        radius = fx.start_radius + (fx.end_radius - fx.start_radius) * ease
        alpha = min(1.0, t * 4.0) * (1.0 if t < 0.8 else max(0.0, 1.0 - (t - 0.8) / 0.2))
        center = self._to_local_point(fx.center)

        p.save()
        p.setOpacity(alpha)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # Dual-stroke contracting dashed reticle
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 4.6, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        p.drawEllipse(center, radius, radius)

        p.setPen(QPen(fx.accent, 2.2, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        p.drawEllipse(center, radius, radius)

        # Bright center target pip
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 2.0))
        p.setBrush(_COLOR_WHITE)
        p.drawEllipse(center, 3.2, 3.2)

        if fx.label:
            self._paint_callout_badge(p, fx.label, center.x() + 18.0, center.y() - 30.0, fx.accent)
        p.restore()

    def _paint_ripple(self, p: QPainter, fx: ClickRippleEffect) -> None:
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        ease = 1.0 - (1.0 - t) ** 3
        fade = max(0.0, 1.0 - t)
        center = self._to_local_point(fx.center)

        p.save()
        # Primary expanding ring with high-contrast dark halo
        r1 = 7.0 + (fx.max_radius - 7.0) * ease
        p.setBrush(Qt.BrushStyle.NoBrush)

        shadow = QColor(_COLOR_CONTRAST_SHADOW)
        shadow.setAlpha(int(170 * fade))
        p.setPen(QPen(shadow, 6.0 * fade + 2.2))
        p.drawEllipse(center, r1, r1)

        accent_ring = QColor(fx.accent)
        accent_ring.setAlpha(int(245 * fade))
        p.setPen(QPen(accent_ring, 3.0 * fade + 1.4))
        p.drawEllipse(center, r1, r1)

        inner_white = QColor(255, 255, 255, int(235 * fade))
        p.setPen(QPen(inner_white, 1.2))
        p.drawEllipse(center, max(2.0, r1 - 1.2), max(2.0, r1 - 1.2))

        # Second staggered ring for double-click
        if fx.button == "double" and t > 0.16:
            t2 = min(1.0, (t - 0.16) / 0.84)
            r2 = 5.0 + (fx.max_radius * 0.85) * (1.0 - (1.0 - t2) ** 3)
            fade2 = max(0.0, 1.0 - t2)
            sh2 = QColor(_COLOR_CONTRAST_SHADOW)
            sh2.setAlpha(int(155 * fade2))
            p.setPen(QPen(sh2, 4.6 * fade2 + 1.6))
            p.drawEllipse(center, r2, r2)
            ring2 = QColor(fx.accent)
            ring2.setAlpha(int(240 * fade2))
            p.setPen(QPen(ring2, 2.2))
            p.drawEllipse(center, r2, r2)

        # Lingering click pin dot so the user sees the exact spot even as the cursor leaves
        pin_fade = 1.0 if t < 0.55 else max(0.0, 1.0 - (t - 0.55) / 0.45)
        if pin_fade > 0.04:
            p.setPen(QPen(QColor(8, 10, 14, int(220 * pin_fade)), 2.2))
            p.setBrush(QColor(fx.accent.red(), fx.accent.green(), fx.accent.blue(), int(245 * pin_fade)))
            p.drawEllipse(center, 4.5, 4.5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, int(245 * pin_fade)))
            p.drawEllipse(center, 2.0, 2.0)

        # Mini pill tag for right-click / double-click distinction
        if fx.tag and pin_fade > 0.08:
            p.setOpacity(pin_fade)
            self._paint_callout_badge(p, fx.tag, center.x() + 16.0, center.y() - 28.0, fx.accent)

        p.restore()

    def _paint_drag(self, p: QPainter, fx: DragEffect) -> None:
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        fade = 1.0 if t < 0.72 else max(0.0, 1.0 - (t - 0.72) / 0.28)
        p0 = self._to_local_point(fx.start)
        p1 = self._to_local_point(fx.end)

        p.save()
        p.setOpacity(fade)

        # Origin pin (dual-stroke)
        p.setBrush(QColor(fx.accent))
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 2.6))
        p.drawEllipse(p0, 6.0, 6.0)
        p.setBrush(_COLOR_WHITE)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(p0, 2.5, 2.5)

        # Dashed high-contrast vector line
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 4.8, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(p0, p1)
        p.setPen(QPen(QColor(fx.accent), 2.4, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(p0, p1)

        # Destination ring + arrowhead
        dx = p1.x() - p0.x()
        dy = p1.y() - p0.y()
        dist = math.hypot(dx, dy)
        if dist > 4.0:
            ux, uy = dx / dist, dy / dist
            head_len = 12.0
            wing = 6.0
            left_pt = QPointF(p1.x() - ux * head_len - uy * wing, p1.y() - uy * head_len + ux * wing)
            right_pt = QPointF(p1.x() - ux * head_len + uy * wing, p1.y() - uy * head_len - ux * wing)
            p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 4.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p1, left_pt)
            p.drawLine(p1, right_pt)
            p.setPen(QPen(_COLOR_WHITE, 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawLine(p1, left_pt)
            p.drawLine(p1, right_pt)

        # Traveling pulse bead along drag vector
        if not self._reduced_motion:
            bead_t = min(1.0, t * 1.4)
            bx = p0.x() + dx * bead_t
            by = p0.y() + dy * bead_t
            p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 2.2))
            p.setBrush(_COLOR_WHITE)
            p.drawEllipse(QPointF(bx, by), 4.2, 4.2)

        if fx.label:
            mid_x = (p0.x() + p1.x()) * 0.5 - 40.0
            mid_y = min(p0.y(), p1.y()) - 30.0
            self._paint_callout_badge(p, fx.label, mid_x, mid_y, fx.accent)

        p.restore()

    def _paint_typing(self, p: QPainter, fx: TypingEffect) -> None:
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        fade = 1.0 if t < 0.72 else max(0.0, 1.0 - (t - 0.72) / 0.28)
        r = self._to_local_rect(fx.rect)

        p.save()
        p.setOpacity(fade)

        # High-contrast focus halo around target field/point
        fill = QColor(fx.accent)
        fill.setAlpha(24)
        p.setBrush(fill)
        p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 3.6))
        p.drawRoundedRect(r, 6.0, 6.0)

        halo = QColor(fx.accent)
        halo.setAlpha(215)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(halo, 1.8))
        p.drawRoundedRect(r, 6.0, 6.0)

        # Blinking vertical caret (dual-stroke)
        caret_visible = True if self._reduced_motion else (int(fx.elapsed_s * 3.5) % 2 == 0)
        if caret_visible:
            cx = r.left() + 8.0
            cy1 = r.top() + 5.0
            cy2 = r.bottom() - 5.0
            if cy2 > cy1 + 2.0:
                p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(cx, cy1), QPointF(cx, cy2))
                p.setPen(QPen(_COLOR_WHITE, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(cx, cy1), QPointF(cx, cy2))

        badge_text = fx.label or (f'Typing "{fx.text_preview}"' if fx.text_preview else "")
        if badge_text:
            badge_y = r.top() - 28.0 if r.top() >= 36.0 else r.bottom() + 6.0
            self._paint_callout_badge(p, badge_text, r.left(), badge_y, fx.accent)

        p.restore()

    def _paint_scroll(self, p: QPainter, fx: ScrollEffect) -> None:
        """Animated directional chevrons indicating scroll up or scroll down at the cursor."""
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        fade = 1.0 if t < 0.68 else max(0.0, 1.0 - (t - 0.68) / 0.32)
        center = self._to_local_point(fx.center)
        is_up = str(fx.direction).lower() == "up"
        sign = -1.0 if is_up else 1.0
        drift = 0.0 if self._reduced_motion else (t * 14.0 * sign)

        p.save()
        p.setOpacity(fade)

        # Draw 2 stacked high-contrast chevrons
        for idx in range(2):
            cy = center.y() + (idx * 9.0 - 4.5) * sign + drift
            left = QPointF(center.x() - 9.0, cy - 5.0 * sign)
            apex = QPointF(center.x(), cy + 3.0 * sign)
            right = QPointF(center.x() + 9.0, cy - 5.0 * sign)

            p.setPen(QPen(_COLOR_CONTRAST_SHADOW, 5.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawLine(left, apex)
            p.drawLine(apex, right)

            c = QColor(fx.accent)
            c.setAlpha(245 if idx == 1 else 190)
            p.setPen(QPen(c, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawLine(left, apex)
            p.drawLine(apex, right)

        label = fx.label or ("Scrolling up" if is_up else "Scrolling down")
        self._paint_callout_badge(p, label, center.x() + 18.0, center.y() - 12.0, fx.accent)
        p.restore()

    def _paint_hotkey(self, p: QPainter, fx: HotkeyEffect) -> None:
        """Floating tactile keycaps anchored cleanly near bottom-center of the primary display."""
        if not fx.keys:
            return
        t = max(0.0, min(1.0, fx.elapsed_s / max(0.05, fx.duration_s)))
        fade = min(1.0, t * 7.0) * (1.0 if t < 0.72 else max(0.0, 1.0 - (t - 0.72) / 0.28))

        p.save()
        p.setOpacity(fade)
        p.setFont(self._keycap_font)
        fm = QFontMetricsF(self._keycap_font)

        key_h = 32.0
        pad_x = 12.0
        plus_w = 18.0
        widths = [max(32.0, fm.horizontalAdvance(k) + pad_x * 2.0) for k in fx.keys]
        total_w = sum(widths) + plus_w * max(0, len(fx.keys) - 1)
        box_pad_x = 14.0
        box_pad_y = 8.0
        tray_w = total_w + box_pad_x * 2.0
        tray_h = key_h + box_pad_y * 2.0

        # Anchor centered above the bottom taskbar on the primary screen
        primary = _default_screen_geometry()
        local_primary = self._to_local_rect(primary)
        tray_x = local_primary.center().x() - tray_w * 0.5
        tray_y = local_primary.bottom() - tray_h - 86.0
        tray_x = max(12.0, min(max(12.0, float(self.width()) - tray_w - 12.0), tray_x))
        tray_y = max(12.0, min(max(12.0, float(self.height()) - tray_h - 12.0), tray_y))

        tray_rect = QRectF(tray_x, tray_y, tray_w, tray_h)
        tray_path = QPainterPath()
        tray_path.addRoundedRect(tray_rect, 11.0, 11.0)
        p.fillPath(tray_path, QColor(12, 13, 17, 236))
        p.setPen(QPen(QColor(72, 78, 94, 210), 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(tray_path)

        cur_x = tray_x + box_pad_x
        key_y = tray_y + box_pad_y
        for idx, (k_txt, kw) in enumerate(zip(fx.keys, widths)):
            if idx > 0:
                plus_rect = QRectF(cur_x, key_y, plus_w, key_h)
                p.setPen(_COLOR_TEXT_SECONDARY)
                p.drawText(plus_rect, Qt.AlignmentFlag.AlignCenter, "+")
                cur_x += plus_w

            k_rect = QRectF(cur_x, key_y, kw, key_h)
            k_path = QPainterPath()
            k_path.addRoundedRect(k_rect, 7.0, 7.0)
            p.fillPath(k_path, QColor(32, 35, 44, 250))
            p.setPen(QPen(QColor(110, 120, 142, 220), 1.2))
            p.drawPath(k_path)

            # Subtle bottom keycap bevel line
            p.setPen(QPen(QColor(8, 10, 14, 180), 2.0))
            p.drawLine(QPointF(cur_x + 4.0, key_y + key_h - 1.5), QPointF(cur_x + kw - 4.0, key_y + key_h - 1.5))

            p.setPen(_COLOR_TEXT_PRIMARY)
            p.drawText(k_rect, Qt.AlignmentFlag.AlignCenter, k_txt)
            cur_x += kw

        p.restore()

    def _paint_wayland_banner(self, p: QPainter) -> None:
        """Wayland-safe compact top-center status pill rendered directly inside the canvas."""
        text = _strip_emojis(self.wayland_banner_text, fallback="")
        if not text:
            return
        fm = QFontMetricsF(self._callout_font)
        full_text = f"{text}  ·  Esc to stop"
        elided = fm.elidedText(full_text, Qt.TextElideMode.ElideRight, 380.0)
        pill_w = fm.horizontalAdvance(elided) + 34.0
        pill_h = 30.0
        primary = _default_screen_geometry()
        local_primary = self._to_local_rect(primary)
        px = local_primary.center().x() - pill_w * 0.5
        py = local_primary.top() + 14.0
        px = max(12.0, min(max(12.0, float(self.width()) - pill_w - 12.0), px))

        rect = QRectF(px, py, pill_w, pill_h)
        path = QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        p.save()
        p.fillPath(path, _COLOR_PILL_BG)
        p.setPen(QPen(QColor(96, 165, 250, 180), 1.2))
        p.drawPath(path)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_COLOR_ACCENT)
        p.drawEllipse(QPointF(rect.left() + 13.0, rect.center().y()), 3.5, 3.5)

        p.setFont(self._callout_font)
        p.setPen(_COLOR_TEXT_PRIMARY)
        p.drawText(
            QRectF(rect.left() + 24.0, rect.top(), rect.width() - 32.0, rect.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided,
        )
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
        max_text_w = 270.0
        elided = fm.elidedText(clean, Qt.TextElideMode.ElideRight, max_text_w)
        text_w = fm.horizontalAdvance(elided)
        badge_w = text_w + 26.0
        badge_h = 24.0

        # Clamp inside canvas bounds
        clamped_x = max(8.0, min(max(8.0, float(self.width()) - badge_w - 8.0), x))
        clamped_y = max(8.0, min(max(8.0, float(self.height()) - badge_h - 8.0), y))

        badge_rect = QRectF(clamped_x, clamped_y, badge_w, badge_h)
        path = QPainterPath()
        path.addRoundedRect(badge_rect, 7.0, 7.0)

        # Subtle outer shadow ring for high legibility on white surfaces
        p.fillPath(path, _COLOR_SURFACE)
        p.setPen(QPen(QColor(84, 92, 110, 210), 1.1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        # Luminous indicator dot
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(accent)
        p.drawEllipse(QPointF(badge_rect.left() + 10.0, badge_rect.center().y()), 2.8, 2.8)

        # Crisp label text
        p.setFont(self._callout_font)
        p.setPen(_COLOR_TEXT_PRIMARY)
        text_rect = QRectF(
            badge_rect.left() + 18.0,
            badge_rect.top(),
            badge_rect.width() - 22.0,
            badge_rect.height(),
        )
        p.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided)


@dataclass
class VectorOverlayEffect:
    """Click-through vector primitives and optional multi-frame keyframe animation in 0-1000 space."""

    frames: List[List[Dict[str, Any]]]
    fps: float = 4.0
    duration_s: float = 3.0
    elapsed_s: float = 0.0

    def current_primitives(self) -> List[Dict[str, Any]]:
        if not self.frames:
            return []
        if len(self.frames) == 1:
            return self.frames[0]
        rate = max(1.0, min(15.0, float(self.fps)))
        idx = int(self.elapsed_s * rate) % len(self.frames)
        return self.frames[idx]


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
        self._capture_muted = False
        self._muted_restore_pill = False
        self._muted_restore_target = False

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

    @property
    def active_aim_previews(self) -> List[AimPreviewEffect]:
        return list(self._canvas_layer.aim_previews)

    @property
    def active_scrolls(self) -> List[ScrollEffect]:
        return list(self._canvas_layer.scrolls)

    @property
    def active_hotkeys(self) -> List[HotkeyEffect]:
        return list(self._canvas_layer.hotkeys)

    @property
    def live_cursor_beacon(self) -> LiveCursorBeacon:
        return self._canvas_layer.cursor_beacon

    @property
    def is_capture_muted(self) -> bool:
        return self._capture_muted

    @property
    def is_control_active(self) -> bool:
        return self._canvas_layer.control_active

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

    def set_cursor_beacon_enabled(self, enabled: bool) -> None:
        """Enable or disable the live floating cursor halo."""
        self._canvas_layer.cursor_beacon_enabled = bool(enabled)
        if not enabled:
            self._canvas_layer.cursor_beacon.active = False
            self._canvas_layer.cursor_beacon.opacity = 0.0
        self._canvas_layer.update()

    def set_edge_glow_enabled(self, enabled: bool) -> None:
        """Enable or disable the subtle screen-edge active control glow."""
        self._canvas_layer.edge_glow_enabled = bool(enabled)
        if not enabled:
            self._canvas_layer._edge_opacity = 0.0
        self._canvas_layer.update()

    def set_control_active(self, active: bool, banner_text: str = "") -> None:
        """Mark whether Friday is actively driving the desktop (drives edge glow & live cursor persistence)."""
        self._canvas_layer.set_control_active(active)
        if active:
            if banner_text:
                self._canvas_layer.wayland_banner_text = _strip_emojis(banner_text, fallback="")
            self._ensure_anim_running()
        else:
            self._canvas_layer.wayland_banner_text = ""

    def set_capture_muted(self, muted: bool) -> bool:
        """
        Temporarily hide the overlay during a screenshot capture frame WITHOUT
        clearing active ripples, target rects, or the live cursor beacon.
        Returns True if any overlay surface was visible when muted.
        """
        muted = bool(muted)
        if self._capture_muted == muted:
            return False
        if muted:
            was_visible = (
                self.isVisible()
                or self._target_highlight.isVisible()
                or self._canvas_layer.isVisible()
            )
            self._muted_restore_pill = self.isVisible() and self._target_opacity > 0.01
            self._muted_restore_target = self._target_highlight.isVisible()
            self._capture_muted = True
            self._canvas_layer.set_capture_muted(True)
            self._target_highlight.hide()
            if self.isVisible():
                self.hide()
            return was_visible

        self._capture_muted = False
        self._canvas_layer.set_capture_muted(False)
        if self._muted_restore_pill and self._target_opacity > 0.01:
            if not self.isVisible():
                self.show()
            if self._muted_restore_target:
                self._sync_target_highlight()
        self._muted_restore_pill = False
        self._muted_restore_target = False
        if self.isVisible() or self._canvas_layer.has_active_effects():
            self._ensure_anim_running()
        return False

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
        if self._canvas_layer.control_active:
            self._canvas_layer.wayland_banner_text = clean_label
        if self._capture_muted:
            self._muted_restore_pill = True
            self._muted_restore_target = self._target_point is not None
            return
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
        self._muted_restore_pill = False
        self._muted_restore_target = False
        self._canvas_layer.set_control_active(False)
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
        self._capture_muted = False
        self._muted_restore_pill = False
        self._muted_restore_target = False
        self._canvas_layer.capture_muted = False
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

    def update_cursor_position(
        self,
        point: Any,
        *,
        state: str = "moving",
        action_tag: str = "",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        record_trail: bool = True,
    ) -> QPoint:
        """Update the live cursor beacon to follow Friday's real-time pointer."""
        px, py = self._coerce_point_coords(point)
        mapped = self.map_model_point(
            px, py,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        self._canvas_layer.update_cursor(
            mapped,
            state=state,
            action_tag=action_tag,
            record_trail=record_trail,
        )
        self._ensure_anim_running()
        return mapped

    def show_aim_effect(
        self,
        point: Any,
        *,
        button: str = "left",
        label: str = "",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        duration_ms: int = 420,
    ) -> QPoint:
        """Render a converging pre-click aim reticle guiding the eye to the upcoming target."""
        px, py = self._coerce_point_coords(point)
        mapped = self.map_model_point(
            px, py,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        aim = AimPreviewEffect(
            center=mapped,
            label=_strip_emojis(label, fallback="") if label else "",
            button=str(button or "left").strip().lower(),
            duration_s=max(0.12, float(duration_ms) / 1000.0),
        )
        self._canvas_layer.add_aim_preview(aim)
        self._ensure_anim_running()
        return mapped

    def show_scroll_effect(
        self,
        direction: str = "down",
        *,
        point: Optional[Any] = None,
        label: str = "",
        agent: str = "",
        canvas_w: int = 1024,
        canvas_h: int = 576,
        is_model_coords: bool = False,
        duration_ms: int = 950,
    ) -> QPoint:
        """Render animated directional scroll chevrons near the current cursor."""
        if point is not None:
            px, py = self._coerce_point_coords(point)
            mapped = self.map_model_point(
                px, py,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
        elif self._canvas_layer.cursor_beacon.current_pos is not None:
            cp = self._canvas_layer.cursor_beacon.current_pos
            mapped = QPoint(int(round(cp.x())), int(round(cp.y())))
        else:
            screen_geo, _ = self._get_screen_bounds()
            mapped = screen_geo.center()

        dir_norm = "up" if str(direction or "").strip().lower() == "up" else "down"
        clean_label = _strip_emojis(label, fallback="") if label else ("Scrolling up" if dir_norm == "up" else "Scrolling down")
        effect = ScrollEffect(
            center=mapped,
            direction=dir_norm,
            label=clean_label,
            duration_s=max(0.25, float(duration_ms) / 1000.0),
        )
        self._canvas_layer.add_scroll(effect)
        self._canvas_layer.update_cursor(mapped, state="scrolling", action_tag=clean_label, record_trail=False)
        callout = format_action_callout(agent, clean_label) if (agent or clean_label) else clean_label
        self.show_action(
            callout,
            screen_x=mapped.x(),
            screen_y=mapped.y(),
            is_model_coords=False,
        )
        self._ensure_anim_running()
        return mapped

    def show_hotkey_effect(
        self,
        keys: Sequence[str],
        *,
        label: str = "",
        agent: str = "",
        duration_ms: int = 1450,
    ) -> List[str]:
        """Render tactile floating keycaps (e.g., Ctrl + L, Enter) at the bottom-center."""
        clean_keys = [_strip_emojis(str(k), fallback="") for k in keys if str(k or "").strip()]
        clean_keys = [k for k in clean_keys if k][:5]
        if not clean_keys:
            return []
        plain = _strip_emojis(label, fallback="") if label else f"Pressing {' + '.join(clean_keys)}"
        effect = HotkeyEffect(
            keys=clean_keys,
            label=plain,
            duration_s=max(0.35, float(duration_ms) / 1000.0),
        )
        self._canvas_layer.add_hotkey(effect)
        callout = format_action_callout(agent, plain)
        self.show_action(callout)
        self._ensure_anim_running()
        return clean_keys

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
        duration_ms: int = 850,
    ) -> QPoint:
        """Render an expanding high-contrast click ripple ring and record the point on the cursor trail."""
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
            max_radius=46.0 if btn == "double" else 40.0,
        )
        self._canvas_layer.add_ripple(ripple)
        if self._canvas_layer.control_active:
            click_tag = "Double-clicking" if btn == "double" else ("Right-clicking" if btn == "right" else "Clicking")
            self._canvas_layer.update_cursor(mapped, state="clicking", action_tag=click_tag, record_trail=False)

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
        keys: Optional[Sequence[str]] = None,
        scroll_direction: str = "",
        show_aim: bool = False,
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

        if act in ("drag", "mouse_drag", "drag_and_drop", "drag_to") and point is not None and end_point is not None:
            self.show_drag_effect(
                point,
                end_point,
                label=label or "Dragging",
                agent=agent,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            if auto_hide_ms > 0:
                self._auto_hide_timer.start(auto_hide_ms)
            return

        if act in ("scroll", "scroll_up", "scroll_down"):
            direction = scroll_direction or ("up" if act == "scroll_up" else "down")
            self.show_scroll_effect(
                direction,
                point=point,
                label=label,
                agent=agent,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            if auto_hide_ms > 0:
                self._auto_hide_timer.start(auto_hide_ms)
            return

        if act in ("hotkey", "press", "press_key", "key", "shortcut") and keys:
            self.show_hotkey_effect(
                keys,
                label=label,
                agent=agent,
            )
            if auto_hide_ms > 0:
                self._auto_hide_timer.start(auto_hide_ms)
            return

        if act in ("type", "type_text", "type_into_element", "write", "keyboard_type", "input_text") and (rect is not None or point is not None):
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

        if act in (
            "click", "left_click", "right_click", "double_click", "middle_click",
            "click_at", "click_element", "double_click_element", "mouse_click", "gui_click",
        ) and point is not None:
            inferred_btn = "double" if "double" in act else ("right" if "right" in act else ("middle" if "middle" in act else button))
            if show_aim:
                self.show_aim_effect(
                    point,
                    button=inferred_btn,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    is_model_coords=is_model_coords,
                )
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

        if act in ("move", "move_mouse", "mouse_move", "hover") and point is not None:
            mapped = self.update_cursor_position(
                point,
                state="moving",
                action_tag=label or "Moving",
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                is_model_coords=is_model_coords,
            )
            self.show_action(
                callout,
                screen_x=mapped.x(),
                screen_y=mapped.y(),
                is_model_coords=False,
                auto_hide_ms=auto_hide_ms,
            )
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

        if ev_type == "cursor_moved":
            pt = self._extract_point_from_mapping(payload)
            if pt is None:
                return False
            space = str(payload.get("coordinate_space") or "physical").strip().lower()
            is_model = space == "model"
            state = str(payload.get("state") or "moving").strip().lower()
            tag = str(payload.get("label") or payload.get("action_tag") or "").strip()
            self.update_cursor_position(
                pt,
                state=state,
                action_tag=tag,
                is_model_coords=is_model,
                record_trail=(state in ("moving", "dragging")),
            )
            return True

        if ev_type == "hud_highlight":
            pt = self._extract_point_from_mapping(payload)
            if pt is None:
                return False
            label = str(payload.get("label") or "").strip() or "Look here"
            self.show_action_feedback(
                action="highlight",
                agent=agent or "Friday",
                label=label,
                point=pt,
                show_aim=True,
                is_model_coords=False,
                auto_hide_ms=3200,
            )
            return True

        if ev_type in ("hud_draw_overlay", "hud.draw_overlay"):
            self.show_vector_overlay(payload)
            return True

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
            self.complete_action_feedback(fade_ms=650, verified=verified)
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
        if args.get("sensitive"):
            text_val = ""
        target_label = str(
            overlay_meta.get("element_name")
            or overlay_meta.get("plain_label")
            or overlay_meta.get("label")
            or args.get("target")
            or args.get("label")
            or args.get("element")
            or payload.get("label")
            or ""
        ).strip()

        overlay_label = str(overlay_meta.get("label") or "").strip()
        plain_label = str(overlay_meta.get("plain_label") or "").strip()
        if plain_label:
            human_action = plain_label
        elif overlay_label:
            # Strip duplicate leading "<agent> · " if already formatted by build_overlay_metadata
            prefix = f"{agent} · " if agent else ""
            human_action = overlay_label[len(prefix):] if prefix and overlay_label.startswith(prefix) else overlay_label
        else:
            human_action = self._humanize_tool_action(tool_name, target_label=target_label, text_val=text_val)

        # Extract scroll direction and keycaps if present
        scroll_direction = str(overlay_meta.get("direction") or "").strip().lower()
        if not scroll_direction:
            raw_clicks = overlay_meta.get("scroll_delta", args.get("clicks", args.get("delta")))
            if _is_finite_number(raw_clicks):
                scroll_direction = "up" if float(raw_clicks) >= 0 else "down"

        raw_keys = overlay_meta.get("keys")
        if raw_keys is None:
            raw_keys = args.get("keys") or args.get("key") or args.get("combo")
        keys_list: Optional[List[str]] = None
        if isinstance(raw_keys, (list, tuple)):
            keys_list = [str(k).strip() for k in raw_keys if str(k or "").strip()]
        elif isinstance(raw_keys, str) and raw_keys.strip():
            keys_list = [p.strip() for p in re.split(r"[+\s,]+", raw_keys.strip()) if p.strip()]

        btn = str(overlay_meta.get("button") or args.get("button") or "left")

        # Mark desktop control active on interactive GUI actions so live cursor & border stay crisp
        action_kind = str(overlay_meta.get("action_kind") or "").strip().lower()
        if action_kind in ("click", "double_click", "right_click", "middle_click", "move", "drag", "scroll", "type", "hotkey"):
            self._canvas_layer.set_control_active(True)
            self._canvas_layer.wayland_banner_text = human_action

        self.show_action_feedback(
            action=tool_name,
            agent=agent,
            label=human_action,
            point=point,
            end_point=end_point,
            rect=rect,
            text=text_val,
            button=btn,
            keys=keys_list,
            scroll_direction=scroll_direction,
            show_aim=True,
            canvas_w=canvas_w,
            canvas_h=canvas_h,
            is_model_coords=is_model_coords,
        )
        return True

    # ------------------------------------------------------------------
    # Internal Geometry, Parsing & Animation Helpers
    # ------------------------------------------------------------------

    def show_vector_overlay(self, payload: Mapping[str, Any]) -> None:
        """Render temporary click-through vector annotations or keyframe animations."""
        self.canvas_overlay.add_vector_overlay(payload)
        self._ensure_anim_running()

    def clear_vector_overlays(self) -> None:
        self.canvas_overlay.clear_vector_overlays()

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
        if not self._capture_muted:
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

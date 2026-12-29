"""
Detached Friday Mode UI — Energetic Synth-Wave Silhouette, Unified Capsule & Answer Bubbles
===========================================================================================
Runs on the exact same persistent runtime, `AcousticWave`, conversation context,
active tasks, and `ActionHudOverlay` as `DesktopAssistantWindow` (Docked Sidebar).

Visual composition (top to bottom):
1. Stacked floating dark OLED answer bubbles (`FridayAnswerBubbleStack`)
   — streams live replies, splits trailing follow-up questions into a compact
   secondary bubble, auto-fades 12 s after completion (paused on hover).
2. Unified `_OrbCapsuleStage`:
   - Hero 84×84 animated **Energetic Synth-Wave Silhouette** (`SynthWaveOrbWidget`)
     with organic harmonic lobes, WaveStyle-matched translucent luminous gradient,
     live `AcousticWave` rings (`hero_mode=False`), and subtle 4-point Friday star core.
   - Sleek 34px dark OLED capsule nested directly beneath the orb (`-12px` overlap)
     with two-tone live action/status text, custom QPainter `StopCircleButton`,
     and 1-click Sidebar return glyph.
3. Compact floating Approval card (shown only when a high-risk action needs consent).

Failure contract (`TECHNICAL_ARCHITECTURE.md` Section 4.1):
- If the control UI or `ActionHudOverlay` fails to initialize or crashes,
  unattended execution is immediately disabled (`unattended_allowed = False`).
"""

from __future__ import annotations

import html
import logging
import math
from typing import Any, Callable, List, Optional, Tuple

try:
    from PyQt6.QtCore import (
        QElapsedTimer,
        QPoint,
        QPointF,
        QRect,
        QRectF,
        QSize,
        Qt,
        QTimer,
        pyqtSignal,
    )
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QGuiApplication,
        QPainter,
        QPainterPath,
        QPen,
        QRadialGradient,
    )
    from PyQt6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QLabel,
        QLayout,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    from PySide6.QtCore import (
        QElapsedTimer,
        QPoint,
        QPointF,
        QRect,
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
        QGuiApplication,
        QPainter,
        QPainterPath,
        QPen,
        QRadialGradient,
    )
    from PySide6.QtWidgets import (
        QFrame,
        QHBoxLayout,
        QLabel,
        QLayout,
        QPushButton,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )

from ..core.state import AssistantState
from .acoustic_wave import AcousticWave, WaveStyle
from .desktop_theme import icon
from .ui_chips import make_ui_font

logger = logging.getLogger("FridayModeUI")

_PILL_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
)

_PHASE_TO_STATE = {
    "idle": AssistantState.IDLE,
    "listening": AssistantState.LISTENING,
    "prefilling": AssistantState.LISTENING,
    "generating": AssistantState.THINKING,
    "thinking": AssistantState.THINKING,
    "speaking": AssistantState.SPEAKING,
    "paused": AssistantState.IDLE,
    "interrupted": AssistantState.IDLE,
    "degraded": AssistantState.IDLE,
}

# (core_rgb, mid_rgb, rim_rgb, glow_rgb) per WaveStyle — deep translucent core so
# live AcousticWave filaments glow with crisp OLED contrast inside the silhouette.
_STYLE_SILHOUETTE_PALETTES: dict[WaveStyle, Tuple[Tuple[int, int, int], ...]] = {
    WaveStyle.WHISPER: (
        (22, 20, 36),
        (78, 72, 134),
        (188, 182, 245),
        (166, 160, 238),
    ),
    WaveStyle.CHROMATIC: (
        (12, 24, 44),
        (36, 108, 182),
        (128, 218, 255),
        (82, 188, 255),
    ),
    WaveStyle.HARMONIC: (
        (20, 16, 38),
        (92, 54, 152),
        (194, 146, 255),
        (164, 118, 252),
    ),
    WaveStyle.BRAIDED: (
        (16, 20, 42),
        (64, 88, 174),
        (164, 186, 255),
        (132, 162, 255),
    ),
}

_PHASE_LABELS = {
    "idle": "Paused",
    "listening": "Listening",
    "prefilling": "Listening",
    "generating": "Thinking",
    "thinking": "Thinking",
    "speaking": "Speaking",
    "paused": "Paused",
    "interrupted": "Paused",
    "degraded": "Safe Mode",
}

DEFAULT_BUBBLE_AUTOFADE_MS = 12_000


def split_answer_bubbles(text: str, *, max_chars: int = 720) -> List[str]:
    """
    Split an assistant reply into 1–2 sleek floating OLED bubbles.

    When a multi-line/multi-paragraph answer ends with a concise follow-up
    question (e.g. `"What should I enter?"`), separates that trailing question
    into its own compact secondary bubble right beneath the main bubble.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + "…"

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    if len(paragraphs) >= 2:
        tail = paragraphs[-1]
        if len(tail) <= 120 and (tail.endswith("?") or len(paragraphs) == 2 and len(tail) <= 90):
            head = "\n\n".join(paragraphs[:-1]).strip()
            if head:
                return [head, tail]
        return ["\n\n".join(paragraphs)]

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if len(lines) >= 2 and lines[-1].endswith("?") and len(lines[-1]) <= 110:
        head = "\n".join(lines[:-1]).strip()
        if head:
            return [head, lines[-1]]

    return [cleaned]


class StopCircleButton(QPushButton):
    """
    Razor-sharp custom-painted circular white Play / Pause / Stop button:
    - Paused mode (`"play"`): optically centered dark rounded play triangle.
    - Listening mode (`"pause"`): centered dark vertical pause bars.
    - Active task/speaking mode (`"stop"`): centered dark rounded square.
    Zero font or subpixel fringing on any DPI.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("fridayStopBtn")
        self.setToolTip("Resume listening")
        self.setFixedSize(22, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFlat(True)
        self._hovered = False
        self._mode: str = "play"  # "play" | "pause" | "stop"

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        raw = str(mode).strip().lower()
        norm = raw if raw in ("play", "pause", "stop") else "stop"
        if norm != self._mode:
            self._mode = norm
            tooltips = {
                "play": "Resume listening",
                "pause": "Pause listening",
                "stop": "Stop active task",
            }
            self.setToolTip(tooltips[norm])
            self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        r = min(self.width(), self.height()) * 0.5 - 0.5

        bg = QColor("#FFFFFF") if self._hovered else QColor("#F2F4F8")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawEllipse(QPointF(cx, cy), r, r)

        painter.setBrush(QColor("#141519"))
        if self._mode == "play":
            # Optically centered right-pointing triangle (+0.8px X offset for visual balance)
            tri = QPainterPath()
            left_x = cx - 2.6
            right_x = cx + 4.2
            half_h = 4.1
            tri.moveTo(left_x, cy - half_h)
            tri.lineTo(right_x, cy)
            tri.lineTo(left_x, cy + half_h)
            tri.closeSubpath()
            painter.drawPath(tri)
        elif self._mode == "pause":
            bar_w = 2.4
            bar_h = 8.2
            gap = 2.4
            painter.drawRoundedRect(
                QRectF(cx - gap * 0.5 - bar_w, cy - bar_h * 0.5, bar_w, bar_h),
                1.0,
                1.0,
            )
            painter.drawRoundedRect(
                QRectF(cx + gap * 0.5, cy - bar_h * 0.5, bar_w, bar_h),
                1.0,
                1.0,
            )
        else:
            sq = 7.4
            painter.drawRoundedRect(
                QRectF(cx - sq * 0.5, cy - sq * 0.5, sq, sq),
                1.8,
                1.8,
            )
        painter.end()


def _build_energetic_silhouette(
    cx: float,
    cy: float,
    base_r: float,
    phase_t: float,
    activity: float,
    energy: float,
    samples: int = 200,
) -> QPainterPath:
    """
    Build a smooth organic 6/7-lobe synth-wave silhouette contour whose
    undulation breathes gently when idle and ripples energetically when active.
    """
    lobe_amp_primary = base_r * (0.075 + 0.045 * activity + 0.035 * min(1.0, energy))
    lobe_amp_secondary = base_r * (0.028 + 0.022 * activity)
    path = QPainterPath()
    for i in range(samples):
        theta = (i * math.tau) / samples
        w1 = math.sin(theta * 6.0 + phase_t * 1.35)
        w2 = math.cos(theta * 3.0 - phase_t * 0.95)
        w3 = math.sin(theta * 9.0 + phase_t * 1.9) * 0.25
        r = base_r + lobe_amp_primary * w1 + lobe_amp_secondary * (w2 + w3)
        px = cx + math.cos(theta) * r
        py = cy + math.sin(theta) * r
        if i == 0:
            path.moveTo(px, py)
        else:
            path.lineTo(px, py)
    path.closeSubpath()
    return path


class SynthWaveOrbWidget(QWidget):
    """
    Iconic 84×84 animated floating energetic synth-wave silhouette backed by
    Friday's shared `AcousticWave`. Clicking triggers voice/barge-in; dragging
    moves the floating window.
    """

    clicked = pyqtSignal()
    drag_delta = pyqtSignal(QPoint)

    ORB_EXTENT = 84

    def __init__(
        self,
        wave: Optional[AcousticWave] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("fridaySynthOrb")
        self.setFixedSize(self.ORB_EXTENT, self.ORB_EXTENT)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Speak or interrupt Friday (drag to move)")

        self._wave = wave if wave is not None else AcousticWave()
        self._phase = "listening"
        self._reduced_motion = False
        self._hovered = False
        self._press_global: Optional[QPoint] = None
        self._last_global: Optional[QPoint] = None
        self._dragging = False

        self._clock = QElapsedTimer()
        self._clock.start()
        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS
        self._timer.timeout.connect(self._tick)

    @property
    def wave(self) -> AcousticWave:
        return self._wave

    def set_phase(self, phase: str) -> None:
        self._phase = str(phase or "idle").strip().lower()
        target_state = _PHASE_TO_STATE.get(self._phase, AssistantState.IDLE)
        self._wave.set_state(target_state)
        if self._phase in ("listening", "speaking", "generating", "thinking"):
            self._wave.activity = max(self._wave.activity, 0.78)
            self._wave.pulse_energy(1.8)
        self.update()

    def set_reduced_motion(self, enabled: bool) -> None:
        self._reduced_motion = bool(enabled)
        if self._reduced_motion:
            self._timer.stop()
        elif self.isVisible():
            self._clock.restart()
            self._timer.start()
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._reduced_motion:
            self._clock.restart()
            self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self) -> None:
        dt = max(0.001, min(0.05, self._clock.restart() / 1000.0))
        self._wave.update(dt)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = float(self.width())
        h = float(self.height())
        cx, cy = w * 0.5, h * 0.5
        base_r = min(w, h) * 0.34

        phase_t = 0.0 if self._reduced_motion else self._wave.time
        if self._phase in ("paused", "interrupted"):
            activity = 0.16
            energy = 0.0
        else:
            activity = 0.35 if self._reduced_motion else max(0.24, self._wave.activity)
            energy = 0.0 if self._reduced_motion else (
                self._wave.audio_level * 0.8 + self._wave.energy_pulse * 0.12
            )

        core_rgb, mid_rgb, rim_rgb, glow_rgb = _STYLE_SILHOUETTE_PALETTES.get(
            self._wave.style, _STYLE_SILHOUETTE_PALETTES[WaveStyle.HARMONIC]
        )
        if self._phase in ("interrupted", "paused"):
            mid_rgb, rim_rgb, glow_rgb = (248, 134, 134), (220, 72, 92), (248, 113, 113)
        elif self._phase == "degraded":
            mid_rgb, rim_rgb, glow_rgb = (252, 200, 104), (235, 146, 38), (245, 158, 11)

        # 1. Soft radial ambient glow behind the organic silhouette
        glow_r = base_r * 1.44
        glow_alpha = int((112 if self._hovered else 86) + 36 * activity)
        aura = QRadialGradient(cx, cy, glow_r)
        aura.setColorAt(0.25, QColor(*glow_rgb, min(165, glow_alpha)))
        aura.setColorAt(0.72, QColor(*rim_rgb, int(glow_alpha * 0.32)))
        aura.setColorAt(1.0, QColor(*glow_rgb, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(aura))
        painter.drawEllipse(QPointF(cx, cy), glow_r, glow_r)

        # 2. Energetic organic multi-lobed silhouette with deep translucent core
        # so the luminous AcousticWave rings pop with crisp high contrast.
        silhouette = _build_energetic_silhouette(cx, cy, base_r, phase_t, activity, energy)
        body_grad = QRadialGradient(cx, cy, base_r * 1.18)
        body_grad.setColorAt(0.0, QColor(*core_rgb, 240))
        body_grad.setColorAt(0.58, QColor(*mid_rgb, 224))
        body_grad.setColorAt(0.92, QColor(*rim_rgb, 212))
        body_grad.setColorAt(1.0, QColor(*rim_rgb, 185))
        painter.setBrush(QBrush(body_grad))
        painter.setPen(QPen(QColor(*rim_rgb, 225 if self._hovered else 185), 1.35))
        painter.drawPath(silhouette)

        # 3. Live AcousticWave rings/ribbons dancing cleanly inside the silhouette
        painter.save()
        painter.setClipPath(silhouette)
        wave_pad = (min(w, h) - base_r * 2.38) * 0.5
        wave_rect = QRectF(wave_pad, wave_pad, w - wave_pad * 2.0, h - wave_pad * 2.0)
        self._wave.render_in_rect(
            painter,
            wave_rect,
            hero_mode=False,
            light_surface=False,
            reduced_motion=self._reduced_motion,
        )
        painter.restore()
        painter.end()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self._wave.set_pointer(0.0, 0.0, False)
        self.update()
        super().leaveEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        dx = pos.x() - self.width() * 0.5
        dy = pos.y() - self.height() * 0.5
        self._wave.set_pointer(math.atan2(dy, dx), math.hypot(dx, dy), True)

        if self._press_global is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            gp = event.globalPosition().toPoint()
            if not self._dragging and (gp - self._press_global).manhattanLength() > 5:
                self._dragging = True
            if self._dragging and self._last_global is not None:
                self.drag_delta.emit(gp - self._last_global)
                self._last_global = gp
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            gp = event.globalPosition().toPoint()
            self._press_global = gp
            self._last_global = gp
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_drag = self._dragging
            self._press_global = None
            self._last_global = None
            self._dragging = False
            if not was_drag:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _OrbCapsuleStage(QWidget):
    """
    Unified container that floats the energetic SynthWaveOrbWidget cleanly above
    the dark OLED status capsule (`GAP_PX = 2`) so rotating wave lobes never
    clip into the capsule border or controls while the ambient glow visually
    bridges the two into one cohesive silhouette.
    """

    GAP_PX = 2

    def __init__(
        self,
        orb: SynthWaveOrbWidget,
        capsule: QFrame,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._orb = orb
        self._capsule = capsule
        self._orb.setParent(self)
        self._capsule.setParent(self)
        self._orb.raise_()
        self.sync_geometry()

    def sizeHint(self) -> QSize:
        self._capsule.adjustSize()
        cap_sz = self._capsule.sizeHint()
        cap_h = max(self._capsule.minimumHeight(), cap_sz.height(), 36)
        orb_sz = self._orb.size()
        width = max(orb_sz.width(), cap_sz.width()) + 6
        height = orb_sz.height() + self.GAP_PX + cap_h + 4
        return QSize(width, height)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def sync_geometry(self) -> None:
        self._capsule.adjustSize()
        cap_sz = self._capsule.sizeHint()
        cap_h = max(self._capsule.minimumHeight(), cap_sz.height(), 36)
        orb_sz = self._orb.size()
        total_w = max(orb_sz.width(), cap_sz.width()) + 6
        total_h = orb_sz.height() + self.GAP_PX + cap_h + 4
        self.setFixedSize(total_w, total_h)

        orb_x = (total_w - orb_sz.width()) // 2
        self._orb.setGeometry(orb_x, 0, orb_sz.width(), orb_sz.height())

        cap_x = (total_w - cap_sz.width()) // 2
        cap_y = orb_sz.height() + self.GAP_PX
        self._capsule.setGeometry(cap_x, cap_y, cap_sz.width(), cap_h)
        self._orb.raise_()


class FridayAnswerBubbleStack(QWidget):
    """
    Stacked floating dark OLED text answer bubbles shown above the Friday Mode orb.
    Auto-fades 12 seconds after completion, pausing while hovered and dismissing on click.
    """

    dismissed = pyqtSignal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        autofade_ms: int = DEFAULT_BUBBLE_AUTOFADE_MS,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("fridayAnswerBubbleStack")
        self.setMaximumWidth(352)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self._autofade_ms = max(500, int(autofade_ms))
        self._streaming = False
        self._hovered = False
        self._bubbles: List[QFrame] = []
        self._text: str = ""

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 4)
        self._layout.setSpacing(6)

        self._fade_timer = QTimer(self)
        self._fade_timer.setSingleShot(True)
        self._fade_timer.timeout.connect(self._on_autofade)
        self.hide()

    @property
    def bubble_texts(self) -> List[str]:
        out: List[str] = []
        for frame in self._bubbles:
            lbl = frame.findChild(QLabel)
            if lbl is not None:
                out.append(lbl.text())
        return out

    def set_answer_text(self, text: str, *, streaming: bool = False) -> None:
        chunks = split_answer_bubbles(text)
        if not chunks:
            self.clear_answer()
            return

        self._text = text
        self._streaming = bool(streaming)
        self._sync_bubbles(chunks)
        if self.isHidden():
            self.show()

        if self._streaming:
            self._fade_timer.stop()
        elif not self._hovered:
            self._fade_timer.start(self._autofade_ms)

    def clear_answer(self) -> None:
        self._fade_timer.stop()
        self._text = ""
        self._streaming = False
        self._clear_widgets()
        self.hide()

    def _clear_widgets(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self._bubbles.clear()

    def _make_bubble(self, chunk: str) -> QFrame:
        bubble = QFrame(self)
        bubble.setObjectName("fridayAnswerBubble")
        bubble.setCursor(Qt.CursorShape.PointingHandCursor)
        bubble.setToolTip("Click to dismiss")
        bubble.setStyleSheet(
            "QFrame#fridayAnswerBubble {"
            "  background-color: rgba(21, 22, 27, 246);"
            "  border: 1px solid rgba(255, 255, 255, 24);"
            "  border-radius: 18px;"
            "}"
            "QFrame#fridayAnswerBubble QLabel {"
            "  color: #F2F4F8;"
            "  background: transparent;"
            "  border: none;"
            "}"
        )

        bl = QVBoxLayout(bubble)
        bl.setContentsMargins(16, 12, 16, 12)
        bl.setSpacing(0)

        lbl = QLabel(chunk, bubble)
        lbl.setTextFormat(Qt.TextFormat.PlainText)
        lbl.setWordWrap(True)
        lbl.setFont(make_ui_font(12, QFont.Weight.Normal))
        lbl.setMaximumWidth(316)
        lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bl.addWidget(lbl)
        return bubble

    def _sync_bubbles(self, chunks: List[str]) -> None:
        """Update existing bubble labels in-place to avoid widget flicker while streaming."""
        # Trim excess bubbles if chunk count decreased
        while len(self._bubbles) > len(chunks):
            old = self._bubbles.pop()
            self._layout.removeWidget(old)
            old.hide()
            old.deleteLater()

        # Update existing bubbles in-place and append any new bubbles
        for idx, chunk in enumerate(chunks):
            if idx < len(self._bubbles):
                bubble = self._bubbles[idx]
                lbl = bubble.findChild(QLabel)
                if lbl is not None and lbl.text() != chunk:
                    lbl.setText(chunk)
                    lbl.updateGeometry()
                    bubble.updateGeometry()
            else:
                bubble = self._make_bubble(chunk)
                self._layout.addWidget(bubble, 0, Qt.AlignmentFlag.AlignLeft)
                self._bubbles.append(bubble)

        self._layout.activate()
        self.updateGeometry()

    def _on_autofade(self) -> None:
        if not self._streaming and not self._hovered:
            self.clear_answer()
            self.dismissed.emit()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self._fade_timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        if self.isVisible() and not self._streaming:
            self._fade_timer.start(self._autofade_ms)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clear_answer()
            self.dismissed.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class FridayModePill(QWidget):
    """
    Detached Skydive-style floating Friday Mode surface:
    - Stacked floating dark OLED answer bubbles (`FridayAnswerBubbleStack`)
    - Unified `_OrbCapsuleStage` (energetic synth-wave silhouette overlapping sleek capsule)
    - Compact floating Approval bar when a high-risk action needs consent
    """

    expand_sidebar_requested = pyqtSignal()
    voice_barge_in_requested = pyqtSignal()
    emergency_stop_requested = pyqtSignal()
    resume_requested = pyqtSignal()
    approval_decided = pyqtSignal(str, bool)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        wave: Optional[AcousticWave] = None,
        autofade_ms: int = DEFAULT_BUBBLE_AUTOFADE_MS,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("fridayModePill")
        self.setWindowTitle("Friday Mode")
        self.setWindowFlags(_PILL_FLAGS)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        self._drag_origin: Optional[QPoint] = None
        self._active_approval_id: Optional[str] = None
        self._phase: str = "listening"
        self._anchored_once: bool = False
        self._anchor_bottom_center: Optional[QPoint] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)
        root.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom)

        # 1. Stacked floating dark OLED text answer bubbles (above the orb)
        self._bubble_stack = FridayAnswerBubbleStack(self, autofade_ms=autofade_ms)
        self._bubble_stack.dismissed.connect(self._relayout_preserve_bottom)
        root.addWidget(self._bubble_stack, 0, Qt.AlignmentFlag.AlignHCenter)

        # 2. Energetic Synth-Wave Silhouette + Sleek OLED Capsule overlapped as one unit
        self._orb_widget = SynthWaveOrbWidget(wave=wave, parent=self)
        self._orb_widget.clicked.connect(self.voice_barge_in_requested.emit)
        self._orb_widget.drag_delta.connect(self._on_orb_drag)

        self._capsule = QFrame(self)
        self._capsule.setObjectName("fridayModeCapsule")
        self._capsule.setFixedHeight(34)
        self._capsule.setStyleSheet(
            "QFrame#fridayModeCapsule {"
            "  background-color: rgba(18, 19, 24, 246);"
            "  border: 1px solid rgba(255, 255, 255, 26);"
            "  border-radius: 17px;"
            "}"
            "QLabel#fridayModeStatus {"
            "  color: #F2F4F8;"
            "  background: transparent;"
            "  border: none;"
            "}"
            "QPushButton#fridayExpandBtn {"
            "  background-color: transparent;"
            "  border: none;"
            "  border-radius: 11px;"
            "}"
            "QPushButton#fridayExpandBtn:hover {"
            "  background-color: rgba(255, 255, 255, 22);"
            "}"
        )

        cap_layout = QHBoxLayout(self._capsule)
        cap_layout.setContentsMargins(14, 0, 8, 0)
        cap_layout.setSpacing(8)

        self._status_label = QLabel("Listening", self._capsule)
        self._status_label.setObjectName("fridayModeStatus")
        self._status_label.setTextFormat(Qt.TextFormat.RichText)
        self._status_label.setFont(make_ui_font(11, QFont.Weight.Medium))
        cap_layout.addWidget(self._status_label)

        self._stop_btn = StopCircleButton(self._capsule)
        self._stop_btn.set_mode("pause")
        self._stop_btn.clicked.connect(self._on_stop_or_resume_clicked)
        cap_layout.addWidget(self._stop_btn)

        self._expand_btn = QPushButton(self._capsule)
        self._expand_btn.setObjectName("fridayExpandBtn")
        self._expand_btn.setToolTip("Return to Docked Sidebar")
        self._expand_btn.setFixedSize(22, 22)
        self._expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._expand_btn.setIcon(icon("sidebar", "#9DA5B4", 13))
        self._expand_btn.setIconSize(QSize(13, 13))
        self._expand_btn.clicked.connect(self.expand_sidebar_requested.emit)
        cap_layout.addWidget(self._expand_btn)

        self._stage = _OrbCapsuleStage(self._orb_widget, self._capsule, parent=self)
        root.addWidget(self._stage, 0, Qt.AlignmentFlag.AlignHCenter)

        # 3. Compact floating Approval strip (hidden until approval required)
        self._approval_bar = QFrame(self)
        self._approval_bar.setObjectName("fridayApprovalBar")
        self._approval_bar.setStyleSheet(
            "QFrame#fridayApprovalBar {"
            "  background-color: rgba(21, 22, 28, 246);"
            "  border: 1px solid rgba(245, 158, 11, 165);"
            "  border-radius: 16px;"
            "}"
            "QFrame#fridayApprovalBar QLabel { color: #FDE68A; background: transparent; border: none; }"
            "QPushButton { padding: 4px 11px; border-radius: 10px; color: #F8FAFC; border: none; }"
            "QPushButton#fridayApproveBtn { background-color: #16A34A; }"
            "QPushButton#fridayApproveBtn:hover { background-color: #22C55E; }"
            "QPushButton#fridayDenyBtn { background-color: #DC2626; }"
            "QPushButton#fridayDenyBtn:hover { background-color: #EF4444; }"
        )
        apr_layout = QHBoxLayout(self._approval_bar)
        apr_layout.setContentsMargins(12, 8, 10, 8)
        apr_layout.setSpacing(6)

        self._approval_label = QLabel("", self._approval_bar)
        self._approval_label.setObjectName("fridayApprovalLabel")
        self._approval_label.setFont(make_ui_font(11, QFont.Weight.Medium))
        self._approval_label.setWordWrap(True)
        self._approval_label.setMaximumWidth(220)
        apr_layout.addWidget(self._approval_label, 1)

        self._approve_btn = QPushButton("Approve", self._approval_bar)
        self._approve_btn.setObjectName("fridayApproveBtn")
        self._approve_btn.setFont(make_ui_font(11, QFont.Weight.Medium))
        self._approve_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._approve_btn.clicked.connect(self._on_approve_clicked)
        apr_layout.addWidget(self._approve_btn)

        self._deny_btn = QPushButton("Deny", self._approval_bar)
        self._deny_btn.setObjectName("fridayDenyBtn")
        self._deny_btn.setFont(make_ui_font(11, QFont.Weight.Medium))
        self._deny_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._deny_btn.clicked.connect(self._on_deny_clicked)
        apr_layout.addWidget(self._deny_btn)

        self._approval_bar.hide()
        root.addWidget(self._approval_bar, 0, Qt.AlignmentFlag.AlignHCenter)
        self.adjustSize()

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def active_approval_id(self) -> Optional[str]:
        return self._active_approval_id

    @property
    def orb_widget(self) -> SynthWaveOrbWidget:
        return self._orb_widget

    @property
    def bubble_stack(self) -> FridayAnswerBubbleStack:
        return self._bubble_stack

    def set_reduced_motion(self, enabled: bool) -> None:
        self._orb_widget.set_reduced_motion(enabled)

    def set_phase(self, phase: str, detail: Optional[str] = None) -> None:
        self._phase = str(phase or "paused").strip().lower()
        text = detail if detail else _PHASE_LABELS.get(self._phase, self._phase.title())
        self._status_label.setText(html.escape(text))
        if self._phase in ("paused", "interrupted", "idle"):
            btn_mode = "play"
        elif self._phase in ("listening", "prefilling"):
            btn_mode = "pause"
        else:
            btn_mode = "stop"
        self._stop_btn.set_mode(btn_mode)
        self._orb_widget.set_phase(self._phase)
        self._stage.sync_geometry()
        self._relayout_preserve_bottom()

    def _on_stop_or_resume_clicked(self) -> None:
        if self._phase in ("paused", "interrupted", "idle"):
            self.resume_requested.emit()
        else:
            self.emergency_stop_requested.emit()

    def set_action_caption(self, primary: str, secondary: str = "") -> None:
        """
        Render a crisp two-tone live action caption inside the capsule, e.g.
        `set_action_caption("Close browser", "tabs")` -> **Close browser** tabs.
        """
        p = html.escape(str(primary or "").strip())
        s = html.escape(str(secondary or "").strip())
        if not p and not s:
            return
        if s:
            self._status_label.setText(f'<b>{p}</b> <span style="color:#9CA3AF;">{s}</span>')
        else:
            self._status_label.setText(f"<b>{p}</b>")
        self._stage.sync_geometry()
        self._relayout_preserve_bottom()

    def set_answer_text(self, text: str, *, streaming: bool = False) -> None:
        """Display or stream Friday's text answer in stacked floating OLED bubbles."""
        self._bubble_stack.set_answer_text(text, streaming=streaming)
        self._relayout_preserve_bottom()

    def clear_answer(self) -> None:
        self._bubble_stack.clear_answer()
        self._relayout_preserve_bottom()

    def show_approval(self, approval_id: str, summary: str) -> None:
        self._active_approval_id = approval_id
        self._approval_label.setText(summary)
        self._approval_bar.show()
        self._relayout_preserve_bottom()

    def clear_approval(self) -> None:
        self._active_approval_id = None
        self._approval_label.setText("")
        self._approval_bar.hide()
        self._relayout_preserve_bottom()

    def _on_approve_clicked(self) -> None:
        aid = self._active_approval_id
        if aid:
            self.clear_approval()
            self.approval_decided.emit(aid, True)

    def _on_deny_clicked(self) -> None:
        aid = self._active_approval_id
        if aid:
            self.clear_approval()
            self.approval_decided.emit(aid, False)

    def _anchor_default_position(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        if avail.isEmpty():
            return
        self._stage.sync_geometry()
        if self.layout() is not None:
            self.layout().activate()
        sz = self.sizeHint()
        w, h = max(1, sz.width()), max(1, sz.height())
        x = max(avail.left() + 12, avail.right() - w - 32)
        y = max(avail.top() + 12, avail.bottom() - h - 36)
        self._anchor_bottom_center = QPoint(x + w // 2, y + h)
        self._anchored_once = True
        self.setGeometry(x, y, w, h)

    def _relayout_preserve_bottom(self) -> None:
        """
        Keep the orb + capsule pixel-locked to `_anchor_bottom_center` while
        bubbles expand/collapse upward using a single atomic `setGeometry()`.
        """
        self._stage.sync_geometry()
        if self.layout() is not None:
            self.layout().activate()
        sz = self.sizeHint()
        w, h = max(1, sz.width()), max(1, sz.height())
        if not self._anchored_once or self._anchor_bottom_center is None:
            if self.size() != QSize(w, h):
                self.resize(w, h)
            return

        anchor = self._anchor_bottom_center
        new_x = anchor.x() - w // 2
        new_y = anchor.y() - h
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail: QRect = screen.availableGeometry()
            if not avail.isEmpty():
                new_x = max(avail.left() + 8, min(avail.right() - w - 8, new_x))
                new_y = max(avail.top() + 8, min(avail.bottom() - h - 8, new_y))

        target = QRect(new_x, new_y, w, h)
        if target != self.geometry():
            self.setGeometry(target)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._anchored_once:
            self._anchor_default_position()

    def _sync_anchor_from_current_geometry(self) -> None:
        self._anchor_bottom_center = QPoint(self.x() + self.width() // 2, self.y() + self.height())
        self._anchored_once = True

    def _on_orb_drag(self, delta: QPoint) -> None:
        self.move(self.pos() + delta)
        self._sync_anchor_from_current_geometry()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_origin is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_origin)
            self._sync_anchor_from_current_geometry()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


class FridayModeController:
    """
    Coordinates the Detached Friday Mode pill, shared `AcousticWave`,
    `ActionHudOverlay`, and `DesktopAssistantWindow`.

    Enforces the HUD/Control UI failure contract: any failure creating or
    updating the control UI or HUD immediately disables unattended execution.
    """

    def __init__(
        self,
        *,
        wave: Optional[AcousticWave] = None,
        pill_factory: Optional[Callable[[], FridayModePill]] = None,
        hud_overlay: Optional[Any] = None,
        on_unattended_disabled: Optional[Callable[[str], None]] = None,
        telemetry_collector: Optional[Any] = None,
    ) -> None:
        self._wave = wave
        self._pill_factory = pill_factory or (lambda: FridayModePill(wave=self._wave))
        self._hud_overlay = hud_overlay
        self._on_unattended_disabled = on_unattended_disabled
        self._telemetry = telemetry_collector
        self.pill: Optional[FridayModePill] = None
        self.active: bool = False
        self.unattended_allowed: bool = True
        self.last_ui_error: Optional[str] = None

    def _disable_unattended(self, reason: str) -> None:
        self.unattended_allowed = False
        self.last_ui_error = reason
        logger.error("Friday Mode UI/HUD failure — disabling unattended execution: %s", reason)
        if self._on_unattended_disabled is not None:
            try:
                self._on_unattended_disabled(reason)
            except Exception:
                pass

    def enter(self, *, reduced_motion: bool = False) -> bool:
        """Activate Detached Friday Mode without dropping runtime state."""
        try:
            if self.pill is None:
                self.pill = self._pill_factory()
            self.pill.set_reduced_motion(reduced_motion)
            self.pill.set_phase("listening")
            self.pill.show()
            self.active = True
            if self._telemetry is not None:
                try:
                    self._telemetry.record_runtime_health(mode="friday_mode")
                except Exception:
                    pass
            return True
        except Exception as exc:
            self.active = False
            self._disable_unattended(f"FridayModePill init/show failed: {exc}")
            return False

    def exit(self) -> None:
        """Return to Docked Sidebar mode while keeping all runtime/task state intact."""
        self.active = False
        if self._telemetry is not None:
            try:
                self._telemetry.record_runtime_health(mode="docked")
            except Exception:
                pass
        if self.pill is not None:
            try:
                self.pill.hide()
            except Exception as exc:
                self._disable_unattended(f"FridayModePill hide failed: {exc}")

    def set_phase(self, phase: str, detail: Optional[str] = None) -> None:
        if self.active and self.pill is not None:
            try:
                self.pill.set_phase(phase, detail=detail)
            except Exception as exc:
                self._disable_unattended(f"FridayModePill phase update failed: {exc}")

    def set_action_caption(self, primary: str, secondary: str = "") -> None:
        if self.active and self.pill is not None:
            try:
                self.pill.set_action_caption(primary, secondary)
            except Exception as exc:
                self._disable_unattended(f"FridayModePill caption update failed: {exc}")

    def set_answer_text(self, text: str, *, streaming: bool = False) -> None:
        if self.active and self.pill is not None:
            try:
                self.pill.set_answer_text(text, streaming=streaming)
            except Exception as exc:
                self._disable_unattended(f"FridayModePill answer bubble update failed: {exc}")

    def clear_answer(self) -> None:
        if self.pill is not None:
            try:
                self.pill.clear_answer()
            except Exception:
                pass

    def update_from_hud_event(self, event: Any) -> bool:
        """Forward a runtime/agent event to ActionHudOverlay; disable unattended mode on failure."""
        if self._hud_overlay is None:
            return True
        try:
            if hasattr(self._hud_overlay, "handle_agent_event"):
                self._hud_overlay.handle_agent_event(event)
            return True
        except Exception as exc:
            self._disable_unattended(f"ActionHudOverlay failed: {exc}")
            return False

"""Unified sculptural synth-wave engine shared across Docked Mode, Friday Mode, and Settings.

All four presets share the clean, balanced 6-lobe silhouette, single concentric
inner harmonic ring, luminous core, and velvety OLED depth of
`io.friday.assistant.svg`, with centered radial shading (no uneven bright
hotspots) and zero distracting radar rings.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
import math

try:
    from PyQt6.QtCore import QPointF, QRectF, Qt
    from PyQt6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
except ImportError:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient

from ..core.state import AssistantState


class WaveStyle(IntEnum):
    # Canonical 1..4 style identifiers (keep legacy member names as aliases for compatibility).
    WHISPER = 1
    CHROMATIC = 2
    HARMONIC = 3
    BRAIDED = 4

    OBSIDIAN = 1
    NEBULA = 2
    ARCTIC = 3
    CHAMPAGNE = 4


WAVE_STYLE_NAMES: dict[WaveStyle, str] = {
    WaveStyle.OBSIDIAN: "Obsidian",
    WaveStyle.NEBULA: "Nebula",
    WaveStyle.ARCTIC: "Arctic",
    WaveStyle.CHAMPAGNE: "Champagne",
}

WAVE_STYLE_SUBTITLES: dict[WaveStyle, str] = {
    WaveStyle.OBSIDIAN: "Monochrome · Silver",
    WaveStyle.NEBULA: "Obsidian · Violet",
    WaveStyle.ARCTIC: "Obsidian · Ice",
    WaveStyle.CHAMPAGNE: "Obsidian · Warm Gold",
}


_IDLE_SPEEDS = (0.38, 0.36, 0.40, 0.34)
_ACTIVE_SPEEDS = (1.05, 1.00, 1.12, 0.96)
_STATE_ACTIVITY = {
    AssistantState.IDLE: 0.0,
    AssistantState.THINKING: 0.5,
    AssistantState.SPEAKING: 0.78,
    AssistantState.LISTENING: 1.0,
}


@dataclass(frozen=True)
class _SilhouettePalette:
    core: tuple[int, int, int]
    mid: tuple[int, int, int]
    edge: tuple[int, int, int]
    rim_top: tuple[int, int, int]
    rim_bottom: tuple[int, int, int]
    glow: tuple[int, int, int]
    ring: tuple[int, int, int]
    dot: tuple[int, int, int]


_PALETTES: dict[WaveStyle, _SilhouettePalette] = {
    # 1. Pure OLED obsidian & brushed silver (io.friday.assistant.svg aesthetic)
    WaveStyle.OBSIDIAN: _SilhouettePalette(
        core=(16, 18, 24),
        mid=(42, 46, 56),
        edge=(72, 78, 92),
        rim_top=(218, 224, 236),
        rim_bottom=(162, 170, 186),
        glow=(168, 178, 198),
        ring=(198, 206, 220),
        dot=(238, 241, 248),
    ),
    # 2. Velvety obsidian & soft violet
    WaveStyle.NEBULA: _SilhouettePalette(
        core=(22, 16, 38),
        mid=(66, 42, 112),
        edge=(108, 74, 174),
        rim_top=(216, 190, 250),
        rim_bottom=(154, 114, 228),
        glow=(148, 108, 232),
        ring=(202, 174, 244),
        dot=(242, 234, 252),
    ),
    # 3. Velvety midnight & glacial blue
    WaveStyle.ARCTIC: _SilhouettePalette(
        core=(13, 24, 42),
        mid=(30, 74, 124),
        edge=(56, 118, 182),
        rim_top=(192, 228, 250),
        rim_bottom=(116, 182, 228),
        glow=(98, 174, 232),
        ring=(172, 214, 244),
        dot=(234, 246, 254),
    ),
    # 4. Deep espresso-obsidian & warm brushed champagne
    WaveStyle.CHAMPAGNE: _SilhouettePalette(
        core=(24, 20, 16),
        mid=(72, 58, 42),
        edge=(116, 94, 68),
        rim_top=(234, 214, 182),
        rim_bottom=(176, 146, 106),
        glow=(196, 166, 122),
        ring=(218, 196, 162),
        dot=(248, 240, 226),
    ),
}

_STATUS_OVERRIDES: dict[str, _SilhouettePalette] = {
    "paused": _SilhouettePalette(
        core=(28, 15, 20),
        mid=(96, 38, 52),
        edge=(144, 56, 74),
        rim_top=(240, 166, 174),
        rim_bottom=(198, 86, 104),
        glow=(216, 98, 114),
        ring=(232, 148, 158),
        dot=(250, 224, 228),
    ),
    "interrupted": _SilhouettePalette(
        core=(28, 15, 20),
        mid=(96, 38, 52),
        edge=(144, 56, 74),
        rim_top=(240, 166, 174),
        rim_bottom=(198, 86, 104),
        glow=(216, 98, 114),
        ring=(232, 148, 158),
        dot=(250, 224, 228),
    ),
    "degraded": _SilhouettePalette(
        core=(28, 20, 11),
        mid=(110, 72, 24),
        edge=(156, 102, 34),
        rim_top=(246, 208, 138),
        rim_bottom=(208, 138, 48),
        glow=(222, 148, 42),
        ring=(238, 190, 106),
        dot=(252, 238, 206),
    ),
}


def _lerp(start: float, end: float, t: float) -> float:
    return start + (end - start) * t


@lru_cache(maxsize=8)
def _circle_samples(count: int) -> tuple[tuple[float, float, float], ...]:
    angles = (index * math.tau / count for index in range(count))
    return tuple((theta, math.cos(theta), math.sin(theta)) for theta in angles)


def _closed_path(points: Iterable[tuple[float, float]]) -> QPainterPath:
    pts = iter(points)
    path = QPainterPath(QPointF(*next(pts)))
    for x, y in pts:
        path.lineTo(x, y)
    path.closeSubpath()
    return path


def _cursor_influence(theta: float, pointer_angle: float | None, falloff: float) -> float:
    if pointer_angle is None:
        return 0.0
    difference = abs(math.remainder(theta - pointer_angle, math.tau))
    return max(0.0, 1.0 - difference / falloff)


def build_silhouette_path(
    cx: float,
    cy: float,
    base_r: float,
    phase_t: float,
    activity: float,
    energy: float,
    *,
    pointer_angle: float | None = None,
    samples: int = 180,
) -> QPainterPath:
    """Build a balanced, symmetrical 6-lobe organic Friday silhouette inspired by io.friday.assistant.svg."""
    lobe_primary = base_r * (0.068 + 0.022 * activity + 0.020 * min(1.0, energy))
    lobe_breath = base_r * (0.010 * activity * math.sin(phase_t * 2.0))
    hover_amp = base_r * (0.020 + 0.014 * activity)
    pts: list[tuple[float, float]] = []
    # Offset by -pi/2 so a primary lobe crest aligns cleanly at 12 o'clock when idle.
    for theta, cos_t, sin_t in _circle_samples(samples):
        shifted = theta + math.pi * 0.5
        w1 = math.cos(shifted * 6.0 + phase_t * 0.90)
        hover = _cursor_influence(theta, pointer_angle, 1.15) * hover_amp
        r = base_r + lobe_breath + lobe_primary * w1 + hover
        pts.append((cx + cos_t * r, cy + sin_t * r))
    return _closed_path(pts)


class AcousticWave:
    """Keep the selected synth-wave preset and animation phase shared across the entire UI."""

    def __init__(self, style: WaveStyle = WaveStyle.OBSIDIAN):
        self.style = WaveStyle(style)
        self.state = AssistantState.IDLE
        self.audio_level = 0.0
        self._smoothed_audio = 0.0
        self.energy_pulse = 0.0
        self.activity = 0.0
        self.time = 0.0
        self.show_badge = False
        self._pointer_angle: float | None = None

    def set_show_badge(self, enabled: bool) -> None:
        self.show_badge = bool(enabled)

    def set_wave_style(self, style: int | WaveStyle) -> None:
        if isinstance(style, int):
            self.style = WaveStyle(max(1, min(4, style)))

    def set_state(self, state: AssistantState) -> None:
        self.state = state
        if state is not AssistantState.LISTENING:
            self.audio_level = 0.0

    def set_audio_level(self, level: float) -> None:
        if not math.isfinite(level):
            level = 0.0
        self.audio_level = max(0.0, min(1.0, float(level)))

    def pulse_energy(self, amount: float = 2.4) -> None:
        if not math.isfinite(amount) or amount <= 0.0:
            return
        self.energy_pulse = min(self.energy_pulse + float(amount), 4.5)

    def set_pointer(self, angle: float, _distance: float, is_hovering: bool) -> None:
        self._pointer_angle = angle if (is_hovering and math.isfinite(angle)) else None

    def update(self, dt: float) -> None:
        if not math.isfinite(dt):
            dt = 0.0
        dt = max(0.0, min(dt, 0.05))
        target_activity = _STATE_ACTIVITY.get(self.state, 0.0)
        self.activity = _lerp(self.activity, target_activity, 1.0 - math.exp(-dt * 4.5))
        if abs(self.activity - target_activity) < 1e-4:
            self.activity = target_activity

        audio_rate = 18.0 if self.audio_level > self._smoothed_audio else 7.0
        self._smoothed_audio = _lerp(self._smoothed_audio, self.audio_level, 1.0 - math.exp(-dt * audio_rate))
        if self._smoothed_audio < 1e-4 and self.audio_level == 0.0:
            self._smoothed_audio = 0.0

        index = int(self.style) - 1
        speed = _lerp(_IDLE_SPEEDS[index], _ACTIVE_SPEEDS[index], self.activity)
        self.time += dt * speed
        if self.time > 1_000_000.0:
            self.time = math.fmod(self.time, math.tau * 1000.0)

        self.energy_pulse *= 0.94 ** (dt * 60.0)
        if self.energy_pulse < 1e-4:
            self.energy_pulse = 0.0

    def render_in_rect(
        self,
        painter: QPainter,
        rect: QRectF,
        hero_mode: bool = False,
        *,
        light_surface: bool = False,
        reduced_motion: bool = False,
        hovered: bool = False,
        tint_override: str | None = None,
        style_override: WaveStyle | int | None = None,
    ) -> None:
        extent = min(rect.width(), rect.height())
        if extent <= 1.0:
            return

        active_style = (
            WaveStyle(max(1, min(4, int(style_override))))
            if style_override is not None
            else self.style
        )
        override_key = str(tint_override or "").strip().lower()
        palette = _STATUS_OVERRIDES.get(override_key) or _PALETTES.get(
            active_style, _PALETTES[WaveStyle.OBSIDIAN]
        )

        if override_key in ("paused", "interrupted"):
            activity = 0.14
            energy = 0.0
        else:
            activity = _STATE_ACTIVITY.get(self.state, 0.0) if reduced_motion else self.activity
            effective_audio = max(self._smoothed_audio, self.audio_level * 0.5)
            energy = 0.0 if reduced_motion else min(1.0, effective_audio * 0.85 + self.energy_pulse * 0.12)

        phase = 0.0 if reduced_motion else self.time
        pointer = None if reduced_motion else self._pointer_angle

        cx = rect.center().x()
        cy = rect.center().y()
        base_r = extent * (0.335 if not light_surface else 0.305)

        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

            # On light surfaces, seat the orb inside a crisp obsidian medallion matching io.friday.assistant.svg.
            if light_surface:
                medallion_r = extent * 0.46
                med_grad = QLinearGradient(cx, cy - medallion_r, cx, cy + medallion_r)
                med_grad.setColorAt(0.0, QColor(25, 26, 31))
                med_grad.setColorAt(0.6, QColor(14, 15, 19))
                med_grad.setColorAt(1.0, QColor(7, 8, 10))
                painter.setBrush(QBrush(med_grad))
                painter.setPen(QPen(QColor(255, 255, 255, 36), max(1.0, extent * 0.014)))
                painter.drawEllipse(QPointF(cx, cy), medallion_r, medallion_r)

            # 1. Soft, evenly centered ambient halo behind the organic silhouette
            glow_r = base_r * (1.38 if not light_surface else 1.24)
            glow_alpha = int((68 if hovered else 46) + 34 * activity + 18 * energy)
            aura = QRadialGradient(cx, cy, glow_r)
            aura.setColorAt(0.28, QColor(*palette.glow, min(125, glow_alpha)))
            aura.setColorAt(0.72, QColor(*palette.edge, int(glow_alpha * 0.25)))
            aura.setColorAt(1.0, QColor(*palette.glow, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(aura))
            painter.drawEllipse(QPointF(cx, cy), glow_r, glow_r)

            # 2. Centered, evenly shaded velvety 6-lobe body (zero uneven bright corner hotspots)
            silhouette = build_silhouette_path(
                cx, cy, base_r, phase, activity, energy, pointer_angle=pointer
            )
            body_grad = QRadialGradient(cx, cy, base_r * 1.10)
            body_grad.setColorAt(0.0, QColor(*palette.core, 245))
            body_grad.setColorAt(0.62, QColor(*palette.mid, 236))
            body_grad.setColorAt(1.0, QColor(*palette.edge, 224))
            painter.setBrush(QBrush(body_grad))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(silhouette)

            # 3. Clean, balanced sculptural interior (single concentric ring + calm luminous core)
            painter.save()
            painter.setClipPath(silhouette)

            # Subtle centered depth sheen inside the ring
            inner_glow_r = base_r * 0.72
            inner_glow = QRadialGradient(cx, cy, inner_glow_r)
            inner_glow.setColorAt(0.0, QColor(*palette.ring, int(28 + 26 * activity + 14 * energy)))
            inner_glow.setColorAt(0.65, QColor(*palette.mid, 12))
            inner_glow.setColorAt(1.0, QColor(*palette.core, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(inner_glow))
            painter.drawEllipse(QPointF(cx, cy), inner_glow_r, inner_glow_r)

            # Clean concentric inner harmonic ring — always symmetrical
            ring_r = base_r * _lerp(0.55, 0.59, activity) + base_r * 0.024 * energy
            ring_wobble = base_r * (0.005 * activity + 0.008 * energy)
            ring_pts = [
                (
                    cx + cos_t * (ring_r + math.cos(theta * 6.0 - phase * 1.1) * ring_wobble),
                    cy + sin_t * (ring_r + math.cos(theta * 6.0 - phase * 1.1) * ring_wobble),
                )
                for theta, cos_t, sin_t in _circle_samples(120)
            ]
            ring_grad = QLinearGradient(cx, cy - ring_r, cx, cy + ring_r)
            ring_grad.setColorAt(0.0, QColor(*palette.ring, int(196 + 24 * activity)))
            ring_grad.setColorAt(1.0, QColor(*palette.rim_bottom, int(154 + 28 * activity)))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QBrush(ring_grad), max(1.1, base_r * 0.064)))
            painter.drawPath(_closed_path(ring_pts))

            # Clean luminous center acoustic core (gentle halo, never blown out)
            dot_r = base_r * (_lerp(0.20, 0.235, activity) + 0.026 * energy)
            core_halo = QRadialGradient(cx, cy, dot_r * 1.75)
            core_halo.setColorAt(0.0, QColor(*palette.dot, int(130 + 50 * activity)))
            core_halo.setColorAt(0.55, QColor(*palette.ring, int(36 + 30 * activity)))
            core_halo.setColorAt(1.0, QColor(*palette.ring, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(core_halo))
            painter.drawEllipse(QPointF(cx, cy), dot_r * 1.75, dot_r * 1.75)
            painter.setBrush(QColor(*palette.dot, 238))
            painter.drawEllipse(QPointF(cx, cy), dot_r, dot_r)
            painter.restore()

            # 4. Crisp, even outer 6-lobe rim stroke (gentle vertical sheen, zero harsh hotspots)
            stroke_w = max(1.3, base_r * 0.068)
            rim_grad = QLinearGradient(cx, cy - base_r, cx, cy + base_r)
            rim_alpha_top = 224 if hovered else 206
            rim_alpha_bot = 188 if hovered else 174
            rim_grad.setColorAt(0.0, QColor(*palette.rim_top, rim_alpha_top))
            rim_grad.setColorAt(1.0, QColor(*palette.rim_bottom, rim_alpha_bot))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(
                QPen(
                    QBrush(rim_grad),
                    stroke_w,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawPath(silhouette)
        finally:
            painter.restore()

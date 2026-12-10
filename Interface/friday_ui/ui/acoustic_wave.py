"""Native Qt port of the four circular synth waves in synth-waves.html."""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
import math

try:
    from PyQt6.QtCore import QPointF, QRectF, Qt
    from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QRadialGradient
except ImportError:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QRadialGradient

from ..core.state import AssistantState


class WaveStyle(IntEnum):
    WHISPER = 1
    CHROMATIC = 2
    HARMONIC = 3
    BRAIDED = 4


WAVE_STYLE_NAMES = {
    WaveStyle.WHISPER: "Pearl & Lilac",
    WaveStyle.CHROMATIC: "Chromatic Ribbons",
    WaveStyle.HARMONIC: "Acoustic Ripples",
    WaveStyle.BRAIDED: "Omni Braid",
}


_REFERENCE_SIZE = 420.0
_IDLE_SPEEDS = (0.55, 0.50, 0.24, 0.35)
_ACTIVE_SPEEDS = (1.25, 1.30, 0.55, 1.15)
_STATE_ACTIVITY = {
    AssistantState.IDLE: 0.0,
    AssistantState.THINKING: 0.5,
    AssistantState.SPEAKING: 0.78,
    AssistantState.LISTENING: 1.0,
}


@dataclass(frozen=True)
class _Ribbon:
    stroke: tuple[int, int, int, float]
    fill: tuple[int, int, int, float]
    harmonic: int
    modulation: int
    speed: float
    phase: float
    width: float


_CHROMATIC = (
    _Ribbon((0, 225, 255, .72), (0, 140, 255, .10), 3, 2, 1.5, 0.0, 2.3),
    _Ribbon((255, 30, 140, .68), (220, 10, 80, .10), 4, 3, -1.3, 1.6, 2.0),
    _Ribbon((30, 240, 170, .60), (10, 180, 120, .09), 5, 2, 1.7, 3.2, 1.7),
    _Ribbon((255, 255, 255, .90), (255, 240, 180, .14), 2, 1, -1.1, 4.8, 2.6),
)
_BRAIDED = (
    _Ribbon((0, 220, 255, .72), (0, 180, 255, .11), 2, 1, .75, 0.0, 1.3),
    _Ribbon((245, 60, 150, .70), (245, 30, 130, .11), 3, 1, -.65, math.pi * .5, 1.3),
    _Ribbon((168, 85, 247, .85), (140, 60, 255, .14), 3, 2, .85, math.pi, 1.3),
    _Ribbon((235, 215, 140, .62), (235, 195, 90, .09), 2, 1, -.80, math.pi * 1.5, 1.3),
    _Ribbon((255, 255, 255, .88), (255, 255, 255, .16), 4, 2, .95, math.pi * .25, 1.8),
)


def _lerp(start: float, end: float, activity: float) -> float:
    return start + (end - start) * activity


def _color(rgba: tuple[int, int, int, float], opacity: float = 1.0) -> QColor:
    red, green, blue, alpha = rgba
    return QColor(red, green, blue, round(255 * min(1.0, max(0.0, alpha * opacity))))


@lru_cache(maxsize=8)
def _circle_samples(count: int) -> tuple[tuple[float, float, float], ...]:
    angles = (index * math.tau / count for index in range(count))
    return tuple((theta, math.cos(theta), math.sin(theta)) for theta in angles)


def _closed_path(points: Iterable[tuple[float, float]]) -> QPainterPath:
    points = iter(points)
    path = QPainterPath(QPointF(*next(points)))
    for x, y in points:
        path.lineTo(x, y)
    path.closeSubpath()
    return path


def _radial(inner: float, outer: float, stops: tuple[tuple[float, QColor], ...]) -> QBrush:
    safe_outer = max(1e-3, outer)
    gradient = QRadialGradient(0.0, 0.0, safe_outer)
    inner_ratio = max(0.0, min(1.0, inner / safe_outer))
    for fraction, shade in stops:
        gradient.setColorAt(_lerp(inner_ratio, 1.0, fraction), shade)
    return QBrush(gradient)


def _cursor_influence(theta: float, pointer_angle: float | None, falloff: float) -> float:
    if pointer_angle is None:
        return 0.0
    difference = abs(math.remainder(theta - pointer_angle, math.tau))
    return max(0.0, 1.0 - difference / falloff)


class AcousticWave:
    """Keep the selected modality and its animation phase shared across the UI."""

    def __init__(self, style: WaveStyle = WaveStyle.HARMONIC):
        self.style = WaveStyle(style)
        self.state = AssistantState.IDLE
        self.audio_level = 0.0
        self._smoothed_audio = 0.0
        self.energy_pulse = 0.0
        self.activity = 0.0
        self.time = 0.0
        self.show_badge = True
        self._pointer_angle: float | None = None

    def set_show_badge(self, enabled: bool) -> None:
        self.show_badge = enabled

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

        index = self.style - 1
        speed = _lerp(_IDLE_SPEEDS[index], _ACTIVE_SPEEDS[index], self.activity)
        self.time += dt * speed
        if self.time > 1_000_000.0:
            self.time = math.fmod(self.time, math.tau * 1000.0)

        self.energy_pulse *= 0.94 ** (dt * 60.0)
        if self.energy_pulse < 1e-4:
            self.energy_pulse = 0.0

    def render_in_rect(
        self, painter: QPainter, rect: QRectF, hero_mode: bool = False, *,
        light_surface: bool = False, reduced_motion: bool = False,
    ) -> None:
        scale = min(rect.width(), rect.height()) / _REFERENCE_SIZE
        if scale <= 0.0:
            return
        activity = _STATE_ACTIVITY.get(self.state, 0.0) if reduced_motion else self.activity
        effective_audio = max(self._smoothed_audio, self.audio_level * 0.5)
        energy = effective_audio * 0.16 + self.energy_pulse * 0.025
        amplitude_scale = 1.0 if reduced_motion else 1.0 + min(0.24, energy)
        min_width = 0.55 / scale
        phase = 0.0 if reduced_motion else self.time
        pointer = None if reduced_motion else self._pointer_angle
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(rect.center())
            painter.scale(scale, scale)
            if light_surface:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#040308"))
                painter.drawEllipse(QPointF(), 193, 193)
            if self.style == WaveStyle.WHISPER:
                self._render_filaments(painter, phase, activity, amplitude_scale, min_width, pointer)
            elif self.style == WaveStyle.HARMONIC:
                self._render_ripples(painter, phase, activity, amplitude_scale, min_width, pointer)
            else:
                self._render_ribbons(painter, phase, activity, amplitude_scale, min_width, pointer)
            if hero_mode and self.show_badge:
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
                painter.setPen(QColor("#f2f3f5"))
                painter.drawText(QRectF(-40, -40, 80, 80), Qt.AlignmentFlag.AlignCenter, "AI")
        finally:
            painter.restore()

    def _render_filaments(
        self, p: QPainter, time: float, activity: float, energy: float, min_width: float, pointer: float | None,
    ) -> None:
        radius = 210 * (0.60 + activity * 0.03)
        glow = _lerp(0.95, 1.35, activity)
        outer = radius * 1.35
        p.fillRect(QRectF(-outer, -outer, outer * 2, outer * 2), _radial(radius * .3, outer, (
            (0.0, _color((238, 230, 247, .10), glow)),
            (0.6, _color((179, 178, 238, .05), glow)),
            (1.0, QColor(Qt.GlobalColor.transparent)),
        )))
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        amplitude = _lerp(3.2, 8.5, activity) * energy
        spacing = _lerp(9.5, 12.0, activity)
        samples = _circle_samples(160)
        for index in range(8):
            offset = index - 3.5
            ring_radius = radius + offset * spacing
            opacity = (1 - abs(offset) / 5) * .78 * glow
            angle = time * (1.0 + index * .12) * (-1 if index % 2 else 1)
            harmonic = 3 + index % 3
            points = []
            for theta, x, y in samples:
                wave = math.sin(theta * harmonic + angle) * math.cos(theta * 2 - time * .65)
                lift = _cursor_influence(theta, pointer, 1.2) * _lerp(2.0, 4.0, activity)
                r = ring_radius + wave * (amplitude + lift)
                points.append((x * r, y * r))
            shade = (206, 199, 241, opacity * .85) if index % 2 else (244, 240, 255, opacity)
            width = 2.2 if index in (3, 4) else 1.15
            p.strokePath(_closed_path(points), QPen(_color(shade), max(min_width, width)))

    def _render_ripples(
        self, p: QPainter, time: float, activity: float, energy: float, min_width: float, pointer: float | None,
    ) -> None:
        radius = 210 * (0.60 + activity * 0.015)
        glow = _lerp(.72, 1.05, activity)
        amplitude = _lerp(1.4, 5.2, activity) * energy
        spread = _lerp(.24, .38, activity)
        start = _lerp(.84, .79, activity)
        samples = _circle_samples(160)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        for index in range(6):
            expansion = (time * .85 + index / 6) % 1
            ripple_radius = radius * (start + expansion * spread)
            fade = math.sin(expansion * math.pi) * .72 * glow
            points = []
            for theta, x, y in samples:
                calm = math.sin(theta * 5 + time * 1.4) * math.cos(theta * 3 - time * .9)
                active = math.sin(theta * 6 + time * 1.8) * math.cos(theta * 3 - time * 1.1)
                lift = _cursor_influence(theta, pointer, 1.1) * _lerp(1.2, 2.4, activity)
                r = ripple_radius + _lerp(calm, active, activity) * (amplitude * (1 - expansion * .4) + lift)
                points.append((x * r, y * r))
            shade = (168, 85, 247, fade * .9) if index % 2 else (235, 64, 180, fade)
            width = _lerp(1.85, 2.15, activity) - expansion
            p.strokePath(_closed_path(points), QPen(_color(shade), max(min_width, width)))

    def _render_ribbons(
        self, p: QPainter, time: float, activity: float, energy: float, min_width: float, pointer: float | None,
    ) -> None:
        braided = self.style == WaveStyle.BRAIDED
        radius = 210 * (0.60 + activity * (0.035 if braided else 0.03))
        amplitude = (_lerp(4.8, 21.0, activity) if braided else _lerp(8.5, 22.0, activity)) * energy
        half_width = _lerp(5.0, 8.5, activity) if braided else _lerp(6.5, 10.0, activity)
        opacity = _lerp(.68 if braided else .75, 1.05, activity)
        modulation = time * (.35 if braided else .7)
        falloff = 1.3 if braided else 1.4
        hover_lift = _lerp(1.8, 4.5, activity) if braided else _lerp(2.5, 5.0, activity)
        samples = _circle_samples(200 if braided else 180)
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
        for ribbon in (_BRAIDED if braided else _CHROMATIC):
            outer_points, inner_points = [], []
            angle = time * ribbon.speed + ribbon.phase
            mod_angle = modulation + ribbon.phase * .5
            for theta, x, y in samples:
                twist = math.sin(theta * ribbon.harmonic + angle) * math.cos(theta * ribbon.modulation + mod_angle)
                displacement = twist * (amplitude + _cursor_influence(theta, pointer, falloff) * hover_lift)
                outer_radius = radius + displacement + half_width
                inner_radius = radius + displacement * .45 - half_width
                outer_points.append((x * outer_radius, y * outer_radius))
                inner_points.append((x * inner_radius, y * inner_radius))
            outline = _closed_path(outer_points)
            band = QPainterPath(outline)
            band.addPath(_closed_path(reversed(inner_points)))
            stroke = _color(ribbon.stroke, opacity)
            fill = _color(ribbon.fill, opacity)
            brush = QBrush(fill) if braided else _radial(radius * .7, radius * 1.35, (
                (0.0, fill), (0.6, stroke), (1.0, QColor(Qt.GlobalColor.transparent)),
            ))
            p.fillPath(band, brush)
            width = ribbon.width + (activity * (.7 if ribbon.width == 1.8 else .5) if braided else 0.0)
            p.strokePath(outline, QPen(stroke, max(min_width, width)))
        if braided:
            outer = radius * .9
            p.fillRect(QRectF(-outer, -outer, outer * 2, outer * 2), _radial(radius * .1, outer, (
                (0.0, _color((245, 240, 255, _lerp(.18, .48, activity)))),
                (0.45, _color((168, 85, 247, _lerp(.12, .28, activity)))),
                (1.0, QColor(Qt.GlobalColor.transparent)),
            )))

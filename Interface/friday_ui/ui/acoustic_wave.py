"""
Volumetric AI Assistant Circular Siri Waveform Engine
Implements 4 distinct acoustic & optical circular wave modalities based on polar harmonics:
r(θ) = R_base + ∑ A_k · sin(n_k · θ + φ_k)

Dynamic UX Intensity & Radius Lifecycle:
- At Start (Rest / Idle): Minimum intensity (0.38) and minimum radius orb (0.48x)
- Working (Thinking): Exactly halfway between rest and talking (radius 0.74x, intensity 0.69x)
- Talking (Listening / Speaking): Full radius orb (1.0x to 1.25x) and high intensity, dynamically reactive to user voice!
"""

import math
from enum import IntEnum
from typing import Optional

try:
    from PyQt6.QtCore import Qt, QPointF, QRectF
    from PyQt6.QtGui import (
        QPainter, QPainterPath, QColor, QPen, QBrush,
        QLinearGradient, QRadialGradient, QFont
    )
except ImportError:
    from PySide6.QtCore import Qt, QPointF, QRectF
    from PySide6.QtGui import (
        QPainter, QPainterPath, QColor, QPen, QBrush,
        QLinearGradient, QRadialGradient, QFont
    )

from ..core.state import AssistantState


class WaveStyle(IntEnum):
    WHISPER = 1      # 1: Text - Concentric Whispering Lilac Filaments (av-0)
    CHROMATIC = 2    # 2: Vision - Additive Chromatic Caustic Ribbon Orb (av-1)
    HARMONIC = 3     # 3: Audio - Acoustic Diaphragm Sonar Wave Orb (av-2) - DEFAULT
    BRAIDED = 4      # 4: Omni - Grand Unified Braided Chromatic Ring Matrix (av-3)


class AcousticWave:
    """Volumetric Circular Siri Synth Wave Visualizer for Friday."""

    def __init__(self, style: WaveStyle = WaveStyle.HARMONIC):
        self.style: WaveStyle = style
        self.state: AssistantState = AssistantState.IDLE
        self.time: float = 0.0

        # Dynamic state parameters (Idle = minimum at start, Thinking = halfway, Talking = maximum)
        self.target_radius_scale: float = 0.48
        self.current_radius_scale: float = 0.48
        self.target_intensity: float = 0.38
        self.current_intensity: float = 0.38
        self.target_amplitude: float = 0.35
        self.current_amplitude: float = 0.35
        self.target_speed: float = 0.65
        self.current_speed: float = 0.65
        self.target_freq_mul: float = 0.80
        self.current_freq_mul: float = 0.80
        self.audio_level: float = 0.0
        self.energy_pulse: float = 0.0

        # Pointer interaction & hover microanimation
        self.pointer_angle: float = 0.0
        self.pointer_dist: float = 0.0
        self.is_hovering: bool = False
        self.target_hover_scale: float = 1.0
        self.hover_scale: float = 1.0

        # Hero AI emblem & state-driven outer ambient halo
        self.show_badge: bool = True
        self.target_halo_boost: float = 0.25
        self.current_halo_boost: float = 0.25

    def set_show_badge(self, enabled: bool) -> None:
        """Toggle the centered AI emblem inside hero-sized orb cores."""
        self.show_badge = bool(enabled)

    def set_wave_style(self, style: int | WaveStyle) -> None:
        if isinstance(style, int):
            if style <= 1:
                self.style = WaveStyle.WHISPER
            elif style == 2:
                self.style = WaveStyle.CHROMATIC
            elif style == 3:
                self.style = WaveStyle.HARMONIC
            else:
                self.style = WaveStyle.BRAIDED
        else:
            self.style = style

    def set_state(self, state: AssistantState) -> None:
        self.state = state
        if state == AssistantState.IDLE:
            # Rest at start: minimum intensity, minimum radius orb, calm slow breathing
            self.target_radius_scale = 0.48
            self.target_intensity = 0.38
            self.target_amplitude = 0.35
            self.target_speed = 0.65
            self.target_freq_mul = 0.80
            self.target_halo_boost = 0.25
        elif state == AssistantState.THINKING:
            # Working / Processing: halfway between rest and talking!
            self.target_radius_scale = 0.74  # (0.48 + 1.00) / 2 = 0.74
            self.target_intensity = 0.69    # (0.38 + 1.00) / 2 = 0.69
            self.target_amplitude = 0.75    # (0.35 + 1.15) / 2 = 0.75
            self.target_speed = 1.35
            self.target_freq_mul = 1.15
            self.target_halo_boost = 0.68
        elif state == AssistantState.LISTENING:
            # User talking: maximum radius orb, high intensity, responsive to voice
            self.target_radius_scale = 1.00
            self.target_intensity = 1.00
            self.target_amplitude = 1.20
            self.target_speed = 2.20
            self.target_freq_mul = 1.50
            self.target_halo_boost = 0.95
        elif state == AssistantState.SPEAKING:
            # Assistant responding: expanded radius orb, high intensity vocal modulation
            self.target_radius_scale = 1.05
            self.target_intensity = 1.05
            self.target_amplitude = 1.25
            self.target_speed = 2.00
            self.target_freq_mul = 1.40
            self.target_halo_boost = 1.00

    def set_audio_level(self, level: float) -> None:
        self.audio_level = max(0.0, min(1.0, level))

    def pulse_energy(self, amount: float = 2.4) -> None:
        self.energy_pulse = min(self.energy_pulse + amount, 4.5)

    def set_pointer(self, angle: float, dist: float, is_hovering: bool) -> None:
        self.pointer_angle = angle
        self.pointer_dist = dist
        self.is_hovering = is_hovering
        self.target_hover_scale = 1.07 if is_hovering else 1.0

    @staticmethod
    def angle_diff(a: float, b: float) -> float:
        d = abs(a - b) % (2.0 * math.pi)
        if d > math.pi:
            d = 2.0 * math.pi - d
        return d

    def update(self, dt: float) -> None:
        # When user speaks, expand radius and intensity dynamically with audio level & speech pulse
        effective_radius_target = self.target_radius_scale + (self.audio_level * 0.32) + (self.energy_pulse * 0.08)
        effective_intensity_target = self.target_intensity + (self.audio_level * 0.25) + (self.energy_pulse * 0.05)
        effective_amp_target = self.target_amplitude + (self.audio_level * 1.5) + (self.energy_pulse * 0.35)
        self.target_hover_scale = 1.07 if self.is_hovering else 1.0

        clamp_dt_radius = max(0.0, min(1.0, dt * 7.0))
        clamp_dt_intensity = max(0.0, min(1.0, dt * 6.0))
        clamp_dt_amp = max(0.0, min(1.0, dt * 8.0))
        clamp_dt_spd = max(0.0, min(1.0, dt * 5.0))
        clamp_dt_frq = max(0.0, min(1.0, dt * 5.0))
        clamp_dt_hover = max(0.0, min(1.0, dt * 10.0))
        clamp_dt_halo = max(0.0, min(1.0, dt * 5.5))

        self.current_radius_scale += (effective_radius_target - self.current_radius_scale) * clamp_dt_radius
        self.current_intensity += (effective_intensity_target - self.current_intensity) * clamp_dt_intensity
        self.current_amplitude += (effective_amp_target - self.current_amplitude) * clamp_dt_amp
        self.current_speed += (self.target_speed - self.current_speed) * clamp_dt_spd
        self.current_freq_mul += (self.target_freq_mul - self.current_freq_mul) * clamp_dt_frq
        self.hover_scale += (self.target_hover_scale - self.hover_scale) * clamp_dt_hover
        self.current_halo_boost += (self.target_halo_boost - self.current_halo_boost) * clamp_dt_halo

        self.time += dt * self.current_speed

        if self.energy_pulse > 0.01:
            self.energy_pulse *= math.pow(0.94, dt * 60.0)
        else:
            self.energy_pulse = 0.0

    def render(self, p: QPainter, width: int, height: int, hero_mode: Optional[bool] = None) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx = width * 0.50
        cy = (height + 42.0) * 0.50
        max_r = min(width * 0.16, (height - 42.0) * 0.32)
        if max_r < 25.0:
            max_r = 25.0

        base_r = max_r * self.current_radius_scale * self.hover_scale
        is_hero = hero_mode if hero_mode is not None else (base_r >= 24.0)
        self._render_wave_layers(p, cx, cy, base_r, is_hero=is_hero)

        p.restore()

    def render_in_rect(self, p: QPainter, rect: QRectF, hero_mode: Optional[bool] = None) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        cx = rect.center().x()
        cy = rect.center().y()
        min_dim = min(rect.width(), rect.height())

        if min_dim >= 96.0:
            hero_r_frac = 0.24 + max(0.0, self.current_radius_scale - 0.48) * 0.095
            base_r = min(min_dim * hero_r_frac * self.hover_scale, min_dim * 0.29)
            is_hero = hero_mode if hero_mode is not None else True
        else:
            max_r = min_dim * 0.38
            if max_r < 15.0:
                max_r = 15.0
            base_r = max_r * self.current_radius_scale * self.hover_scale
            # Keep compact pill rendering clean even during high-amplitude listening
            is_hero = hero_mode if hero_mode is not None else False

        self._render_wave_layers(p, cx, cy, base_r, is_hero=is_hero)
        p.restore()

    def _render_wave_layers(self, p: QPainter, cx: float, cy: float, base_r: float, is_hero: bool) -> None:
        self._render_outer_halo(p, cx, cy, base_r)

        if self.style == WaveStyle.WHISPER:
            self._render_whisper(p, cx, cy, base_r)
        elif self.style == WaveStyle.CHROMATIC:
            self._render_chromatic(p, cx, cy, base_r)
        elif self.style == WaveStyle.HARMONIC:
            self._render_harmonic(p, cx, cy, base_r)
        elif self.style == WaveStyle.BRAIDED:
            self._render_braided(p, cx, cy, base_r)

        self._render_center_core(p, cx, cy, base_r, hero_mode=is_hero)

    def _render_outer_halo(self, p: QPainter, cx: float, cy: float, base_r: float) -> None:
        """Draw a subtle, restrained radial aura behind the orb."""
        energy_lift = min(0.32, self.audio_level * 0.22 + self.energy_pulse * 0.05)
        boost = min(1.25, self.current_halo_boost + energy_lift)
        halo_r = base_r * (1.62 + 0.18 * boost)

        alpha_core = max(10, min(48, int(12.0 + 26.0 * boost)))
        alpha_mid = max(6, min(28, int(7.0 + 16.0 * boost)))

        aura = QRadialGradient(cx, cy, halo_r)
        aura.setColorAt(0.0, QColor(148, 178, 232, alpha_core))
        aura.setColorAt(0.48, QColor(120, 134, 198, alpha_mid))
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(aura)
        p.drawEllipse(QPointF(cx, cy), halo_r, halo_r)

    # =========================================================================
    # 1. WHISPER: "reads" (Text / av-0)
    # Delicate concentric gossamer lilac & pearl-white filament rings
    # =========================================================================
    def _render_whisper(self, p: QPainter, cx: float, cy: float, base_r: float) -> None:
        glow_alpha1 = max(5, min(45, int(38.0 * self.current_intensity)))
        glow_alpha2 = max(2, min(20, int(16.0 * self.current_intensity)))

        radial = QRadialGradient(cx, cy, base_r * 1.35)
        radial.setColorAt(0.0, QColor(238, 230, 247, glow_alpha1))
        radial.setColorAt(0.55, QColor(179, 178, 238, glow_alpha2))
        radial.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(radial)
        p.drawEllipse(QPointF(cx, cy), base_r * 1.35, base_r * 1.35)

        ring_count = 8
        points = 120
        total_energy = self.energy_pulse + self.audio_level * 2.5
        base_amp = (1.5 + total_energy * 6.5) * self.current_amplitude * self.current_radius_scale
        ring_spacing = min(2.8 + 2.0 * self.current_radius_scale, base_r * 0.14)

        for i in range(ring_count):
            offset = i - (ring_count - 1) / 2.0  # -3.5 to +3.5
            ring_rad = max(4.0, base_r + offset * ring_spacing)
            opacity = (1.0 - abs(offset) / 5.0) * 0.85
            alpha = max(10, min(255, int(opacity * 255.0 * self.current_intensity)))

            harmonic = 3 + (i % 3)
            ring_speed = (1.0 if i % 2 == 0 else -1.0) * (1.1 + i * 0.15) * self.current_speed
            lw = (2.0 if (i == 3 or i == 4) else 1.1) * (0.7 + 0.3 * self.current_intensity)

            stroke_col = (
                QColor(244, 240, 255, alpha) if i % 2 == 0
                else QColor(206, 199, 241, int(alpha * 0.85))
            )

            path = QPainterPath()
            for j in range(points + 1):
                theta = (j / points) * 2.0 * math.pi

                wave = math.sin(theta * harmonic + self.time * ring_speed) * \
                       math.cos(theta * 2.0 - self.time * 0.7)

                cursor_dist = (
                    max(0.0, 1.0 - self.angle_diff(theta, self.pointer_angle) / 1.2)
                    if self.is_hovering else 0.0
                )

                amp = min(base_amp + cursor_dist * (5.0 * self.current_radius_scale), base_r * 0.35)
                r = ring_rad + wave * amp

                px = cx + math.cos(theta) * r
                py = cy + math.sin(theta) * r

                if j == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)

            path.closeSubpath()
            p.setPen(QPen(stroke_col, lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)

    # =========================================================================
    # 2. CHROMATIC: "sees" (Vision / av-1)
    # Additive Iridescent Chromatic Caustic Ribbon Orb
    # =========================================================================
    def _render_chromatic(self, p: QPainter, cx: float, cy: float, base_r: float) -> None:
        lobes = [
            {"c": QColor(0, 225, 255), "n": 3, "spd": 1.8, "lw": 2.4, "ph": 0.0},
            {"c": QColor(255, 30, 140), "n": 4, "spd": -1.5, "lw": 2.2, "ph": 1.6},
            {"c": QColor(30, 240, 170), "n": 5, "spd": 2.1, "lw": 1.8, "ph": 3.2},
            {"c": QColor(255, 255, 255), "n": 2, "spd": -1.2, "lw": 2.6, "ph": 4.8},
        ]

        points = 120
        total_energy = self.energy_pulse + self.audio_level * 2.5
        max_amp = (2.5 + total_energy * 8.5) * self.current_amplitude * self.current_radius_scale
        delta = (2.2 + 2.0 * self.current_radius_scale)

        for lobe in lobes:
            ribbon_path = QPainterPath()
            outer_path = QPainterPath()

            # Outer boundary (forward)
            for j in range(points + 1):
                theta = (j / points) * 2.0 * math.pi
                p_val = theta * lobe["n"] + self.time * lobe["spd"] * self.current_speed + lobe["ph"]
                wave = math.sin(p_val) * math.cos(p_val * 0.5 + self.time * 0.8)

                cursor_dist = (
                    max(0.0, 1.0 - self.angle_diff(theta, self.pointer_angle) / 1.4)
                    if self.is_hovering else 0.0
                )

                amp = min((max_amp + cursor_dist * (6.0 * self.current_radius_scale)) * self.current_freq_mul, base_r * 0.52)
                r_outer = base_r + wave * amp + delta

                px = cx + math.cos(theta) * r_outer
                py = cy + math.sin(theta) * r_outer

                if j == 0:
                    ribbon_path.moveTo(px, py)
                    outer_path.moveTo(px, py)
                else:
                    ribbon_path.lineTo(px, py)
                    outer_path.lineTo(px, py)

            # Inner boundary (backward)
            for j in range(points, -1, -1):
                theta = (j / points) * 2.0 * math.pi
                p_val = theta * lobe["n"] + self.time * lobe["spd"] * self.current_speed + lobe["ph"]
                wave = math.sin(p_val) * math.cos(p_val * 0.5 + self.time * 0.8)

                cursor_dist = (
                    max(0.0, 1.0 - self.angle_diff(theta, self.pointer_angle) / 1.4)
                    if self.is_hovering else 0.0
                )

                amp = min((max_amp + cursor_dist * (6.0 * self.current_radius_scale)) * self.current_freq_mul, base_r * 0.52)
                r_inner = max(3.0, base_r + wave * amp * 0.45 - delta)

                px = cx + math.cos(theta) * r_inner
                py = cy + math.sin(theta) * r_inner

                ribbon_path.lineTo(px, py)

            ribbon_path.closeSubpath()
            outer_path.closeSubpath()

            # Translucent fill
            fill_col = QColor(lobe["c"])
            fill_col.setAlpha(max(8, min(70, int(38.0 * self.current_intensity))))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill_col)
            p.drawPath(ribbon_path)

            # Edge stroke
            stroke_col = QColor(lobe["c"])
            stroke_col.setAlpha(max(40, min(255, int(225.0 * self.current_intensity))))
            lw = lobe["lw"] * (0.7 + 0.3 * self.current_intensity)
            p.setPen(QPen(stroke_col, lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(outer_path)

    # =========================================================================
    # 3. HARMONIC: "speaks" (Audio / av-2) - DEFAULT
    # Luminous Cyan-Cobalt-Violet Volumetric Standing Wave Orb
    # =========================================================================
    def _render_harmonic(self, p: QPainter, cx: float, cy: float, base_r: float) -> None:
        intensity = max(0.58, self.current_intensity)
        c_alpha1 = max(28, min(110, int(82.0 * intensity)))
        c_alpha2 = max(14, min(64, int(44.0 * intensity)))

        cushion = QRadialGradient(cx, cy, base_r * 1.32)
        cushion.setColorAt(0.0, QColor(147, 197, 253, int(c_alpha1 * 0.55)))
        cushion.setColorAt(0.55, QColor(129, 140, 248, int(c_alpha2 * 0.55)))
        cushion.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(cushion)
        p.drawEllipse(QPointF(cx, cy), base_r * 1.32, base_r * 1.32)

        # Refined silver / slate-blue / soft-indigo orbital wave bands
        bands = [
            {"c": QColor(228, 230, 238), "n": 5, "spd": 1.30, "ph": 0.0, "base": 1.00, "lw": 1.55},
            {"c": QColor(147, 197, 253), "n": 6, "spd": -1.08, "ph": 1.3, "base": 1.04, "lw": 1.45},
            {"c": QColor(167, 139, 250), "n": 4, "spd": 0.90, "ph": 2.5, "base": 1.08, "lw": 1.35},
            {"c": QColor(161, 161, 170), "n": 3, "spd": -0.76, "ph": 4.2, "base": 0.96, "lw": 1.25},
        ]

        points = 128
        total_energy = self.energy_pulse + self.audio_level * 2.5
        total_amp = min(
            (3.4 + total_energy * 8.0) * max(0.55, self.current_amplitude) * max(0.72, self.current_radius_scale),
            base_r * 0.38,
        )

        for idx, band in enumerate(bands):
            wave_path = QPainterPath()
            outer_r = base_r * band["base"]
            for j in range(points + 1):
                theta = (j / points) * 2.0 * math.pi
                harmonic = (
                    math.sin(theta * band["n"] + self.time * band["spd"] * self.current_speed + band["ph"]) * 0.68
                    + math.cos(theta * (band["n"] - 2) - self.time * (band["spd"] * 0.8) + band["ph"]) * 0.32
                )

                cursor_dist = (
                    max(0.0, 1.0 - self.angle_diff(theta, self.pointer_angle) / 1.15)
                    if self.is_hovering else 0.0
                )

                delta = harmonic * total_amp + cursor_dist * (5.0 * max(0.7, self.current_radius_scale))
                rad = max(4.0, outer_r + delta)

                px = cx + math.cos(theta) * rad
                py = cy + math.sin(theta) * rad

                if j == 0:
                    wave_path.moveTo(px, py)
                else:
                    wave_path.lineTo(px, py)

            wave_path.closeSubpath()

            # Translucent volumetric ribbon fill
            fill_col = QColor(band["c"])
            fill_col.setAlpha(max(14, min(52, int((26.0 - idx * 2.5) * intensity))))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill_col)
            p.drawPath(wave_path)

            # Soft outer glow stroke
            glow_col = QColor(band["c"])
            glow_col.setAlpha(max(30, min(95, int(62.0 * intensity))))
            p.setPen(QPen(glow_col, band["lw"] + 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(wave_path)

            # Crisp luminous filament core
            stroke_col = QColor(band["c"])
            stroke_col.setAlpha(max(120, min(245, int(205.0 * intensity))))
            lw = max(0.9, band["lw"] * (0.78 + 0.25 * intensity))
            p.setPen(QPen(stroke_col, lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPath(wave_path)

    # =========================================================================
    # 4. BRAIDED: "experiences" (Omni / av-3)
    # Grand Unified Braided Chromatic Ring Matrix
    # =========================================================================
    def _render_braided(self, p: QPainter, cx: float, cy: float, base_r: float) -> None:
        core_alpha1 = max(20, min(140, int(120.0 * self.current_intensity)))
        core_alpha2 = max(10, min(65, int(55.0 * self.current_intensity)))

        core = QRadialGradient(cx, cy, base_r * 0.85)
        core.setColorAt(0.0, QColor(255, 255, 255, core_alpha1))
        core.setColorAt(0.40, QColor(180, 110, 255, core_alpha2))
        core.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(core)
        p.drawEllipse(QPointF(cx, cy), base_r * 0.85, base_r * 0.85)

        strands = [
            {"c": QColor(0, 230, 255), "harm": 3, "spd": 1.9, "ph": 0.0},
            {"c": QColor(255, 45, 140), "harm": 4, "spd": -1.7, "ph": math.pi * 0.5},
            {"c": QColor(168, 85, 247), "harm": 5, "spd": 2.2, "ph": math.pi},
            {"c": QColor(255, 235, 120), "harm": 3, "spd": -2.1, "ph": math.pi * 1.5},
            {"c": QColor(255, 255, 255), "harm": 6, "spd": 2.8, "ph": math.pi * 0.25},
        ]

        points = 140
        total_energy = self.energy_pulse + self.audio_level * 2.5
        max_amp = (2.8 + total_energy * 9.0) * self.current_amplitude * self.current_radius_scale
        delta = (2.0 + 1.8 * self.current_radius_scale)

        for s in strands:
            strand_path = QPainterPath()
            outer_path = QPainterPath()

            # Outer boundary (forward)
            for j in range(points + 1):
                theta = (j / points) * 2.0 * math.pi
                p_val = theta * s["harm"] + self.time * s["spd"] * self.current_speed + s["ph"]
                twist = math.sin(p_val) * math.sin(p_val * 0.5 + self.time * 0.6)

                cursor_dist = (
                    max(0.0, 1.0 - self.angle_diff(theta, self.pointer_angle) / 1.3)
                    if self.is_hovering else 0.0
                )

                amp = min((max_amp + cursor_dist * (5.5 * self.current_radius_scale)) * self.current_freq_mul, base_r * 0.52)
                r_outer = base_r + twist * amp + delta

                px = cx + math.cos(theta) * r_outer
                py = cy + math.sin(theta) * r_outer

                if j == 0:
                    strand_path.moveTo(px, py)
                    outer_path.moveTo(px, py)
                else:
                    strand_path.lineTo(px, py)
                    outer_path.lineTo(px, py)

            # Inner boundary (backward)
            for j in range(points, -1, -1):
                theta = (j / points) * 2.0 * math.pi
                p_val = theta * s["harm"] + self.time * s["spd"] * self.current_speed + s["ph"]
                twist = math.sin(p_val) * math.sin(p_val * 0.5 + self.time * 0.6)

                cursor_dist = (
                    max(0.0, 1.0 - self.angle_diff(theta, self.pointer_angle) / 1.3)
                    if self.is_hovering else 0.0
                )

                amp = min((max_amp + cursor_dist * (5.5 * self.current_radius_scale)) * self.current_freq_mul, base_r * 0.52)
                r_inner = max(3.0, base_r + twist * amp * 0.45 - delta)

                px = cx + math.cos(theta) * r_inner
                py = cy + math.sin(theta) * r_inner

                strand_path.lineTo(px, py)

            strand_path.closeSubpath()
            outer_path.closeSubpath()

            # Translucent ribbon fill
            fill_col = QColor(s["c"])
            fill_col.setAlpha(max(8, min(70, int(38.0 * self.current_intensity))))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fill_col)
            p.drawPath(strand_path)

            # Filament line
            lw = (2.0 if s["c"] == QColor(255, 255, 255) else 1.4) * (0.7 + 0.3 * self.current_intensity)
            stroke_col = QColor(s["c"])
            stroke_col.setAlpha(max(40, min(255, int(230.0 * self.current_intensity))))
            p.setPen(QPen(stroke_col, lw, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(outer_path)

    # =========================================================================
    # Center Core Emblem: Floating mascot avatar orb with radiant spark
    # Scales dynamically from compact resting bead to glowing bloom
    # =========================================================================
    def _render_center_core(
        self,
        p: QPainter,
        cx: float,
        cy: float,
        base_r: float,
        hero_mode: Optional[bool] = None,
    ) -> None:
        bob = math.sin(self.time * 2.2) * (1.0 + 0.8 * self.current_radius_scale)
        core_y = cy + bob

        if self.style == WaveStyle.WHISPER:
            accent_color = QColor(206, 199, 241)
        elif self.style == WaveStyle.CHROMATIC:
            accent_color = QColor(46, 232, 255)
        elif self.style == WaveStyle.HARMONIC:
            accent_color = QColor(56, 224, 255)
        else:
            accent_color = QColor(156, 122, 255)

        # 1. Central radiant core flare
        flare_radius = base_r * (0.36 + 0.10 * self.current_intensity)
        flare_alpha1 = max(30, min(200, int(150.0 * self.current_intensity)))
        flare_alpha2 = max(15, min(90, int(70.0 * self.current_intensity)))

        flare = QRadialGradient(cx, core_y, flare_radius)
        flare.setColorAt(0.0, QColor(255, 255, 255, flare_alpha1))
        flare.setColorAt(0.55, QColor(accent_color.red(), accent_color.green(), accent_color.blue(), flare_alpha2))
        flare.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(flare)
        p.drawEllipse(QPointF(cx, core_y), flare_radius, flare_radius)

        is_hero = hero_mode if hero_mode is not None else (base_r >= 24.0)

        if is_hero and self.show_badge:
            # 2a. Minimalist matte obsidian core sphere + clean 4-point spark glyph
            badge_r = max(12.0, min(base_r * 0.54, 22.0)) * (0.97 + 0.03 * self.hover_scale)
            if self.state == AssistantState.LISTENING:
                badge_r += math.sin(self.time * 5.0) * (0.8 + self.audio_level * 1.2)

            core_fill = QRadialGradient(cx - badge_r * 0.22, core_y - badge_r * 0.26, badge_r * 1.3)
            core_fill.setColorAt(0.0, QColor(42, 43, 50, 245))
            core_fill.setColorAt(0.65, QColor(24, 24, 29, 250))
            core_fill.setColorAt(1.0, QColor(16, 16, 20, 252))

            border_alpha = max(85, min(190, int(110.0 + 60.0 * min(1.0, self.current_intensity))))
            ring_grad = QLinearGradient(cx - badge_r, core_y - badge_r, cx + badge_r, core_y + badge_r)
            ring_grad.setColorAt(0.0, QColor(228, 228, 236, border_alpha))
            ring_grad.setColorAt(0.5, QColor(147, 197, 253, int(border_alpha * 0.85)))
            ring_grad.setColorAt(1.0, QColor(167, 139, 250, int(border_alpha * 0.75)))

            p.setPen(QPen(QBrush(ring_grad), 1.25))
            p.setBrush(core_fill)
            p.drawEllipse(QPointF(cx, core_y), badge_r, badge_r)

            # Crisp 4-point vector spark emblem
            sr = badge_r * 0.44
            ir = sr * 0.24
            spark = QPainterPath()
            spark.moveTo(cx, core_y - sr)
            spark.quadTo(cx + ir * 0.4, core_y - ir * 0.4, cx + sr, core_y)
            spark.quadTo(cx + ir * 0.4, core_y + ir * 0.4, cx, core_y + sr)
            spark.quadTo(cx - ir * 0.4, core_y + ir * 0.4, cx - sr, core_y)
            spark.quadTo(cx - ir * 0.4, core_y - ir * 0.4, cx, core_y - sr)
            spark.closeSubpath()

            glyph_alpha = max(210, min(255, int(215.0 + 35.0 * min(1.0, self.current_intensity))))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(238, 238, 244, glyph_alpha))
            p.drawPath(spark)
        else:
            # 2b. Compact translucent mascot halo ring
            inner_ring_r = 5.5 + 4.5 * self.current_radius_scale
            if self.state == AssistantState.LISTENING:
                inner_ring_r += math.sin(self.time * 5.0) * (1.2 + self.audio_level * 1.5)
            ring_border_alpha = max(20, min(120, int(90.0 * self.current_intensity)))
            ring_fill_alpha = max(5, min(40, int(25.0 * self.current_intensity)))

            p.setPen(QPen(QColor(255, 255, 255, ring_border_alpha), 1.0))
            p.setBrush(QColor(255, 255, 255, ring_fill_alpha))
            p.drawEllipse(QPointF(cx, core_y), inner_ring_r, inner_ring_r)

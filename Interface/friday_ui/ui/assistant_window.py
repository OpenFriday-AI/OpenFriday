"""
AssistantWindow: Right-docked glassmorphic Friday AI Desktop Assistant sidebar.
- Vertical right-docked or floating translucent sidebar with collapse-to-orb pill
- 60 FPS animated AcousticWave hero/mini orb and child widget tick loop
- TaskManager integration with PinnableTaskTabs, CurrentTaskCard, HarnessCard,
  TranscriptCard, BottomInputBar, SettingsPopover, and ActionHudOverlay
- Cross-platform dragging (Wayland startSystemMove() + manual fallback)
- Backwards-compatible HarnessBlock/HarnessStepItem and D-Bus/socket IPC handlers
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

try:
    from PyQt6.QtCore import (
        QEasingCurve,
        QPoint,
        QPointF,
        QPropertyAnimation,
        QRect,
        QRectF,
        QSize,
        Qt,
        QThread,
        QTimer,
        pyqtSignal,
    )
    from PyQt6.QtGui import (
        QColor,
        QFont,
        QFontMetricsF,
        QGuiApplication,
        QKeyEvent,
        QMouseEvent,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PyQt6.QtWidgets import QMenu, QSizePolicy, QVBoxLayout, QWidget
except ImportError:
    from PySide6.QtCore import (
        QEasingCurve,
        QPoint,
        QPointF,
        QPropertyAnimation,
        QRect,
        QRectF,
        QSize,
        Qt,
        QThread,
        QTimer,
        Signal as pyqtSignal,
    )
    from PySide6.QtGui import (
        QColor,
        QFont,
        QFontMetricsF,
        QGuiApplication,
        QKeyEvent,
        QMouseEvent,
        QPainter,
        QPainterPath,
        QPen,
    )
    from PySide6.QtWidgets import QMenu, QSizePolicy, QVBoxLayout, QWidget

from ..core.config import ConfigManager
from ..core.i18n import get_strings, resolve_language
from ..core.state import AssistantState
from ..core.task_model import (
    ApprovalRequest,
    SubTaskStatus,
    TaskManager,
    _build_approval_request,
    _sanitize_stream_text,
)
from ..core.workers import HarnessExecutionWorker
from .acoustic_wave import AcousticWave, WaveStyle
from .action_hud import ActionHudOverlay
from .approval_card import ApprovalCard
from .harness_card import HarnessCard
from .input_bar import BottomInputBar, TranscriptCard
from .settings_popover import SettingsPopover
from .task_tabs import CurrentTaskCard, PinnableTaskTabs
from .theme_bridge import ThemeBridge
from .ui_chips import make_mono_font, make_ui_font


@dataclass
class HarnessStepItem:
    verb: str = ""
    detail: str = ""
    has_arrow: bool = False
    is_expanded: bool = False
    full_text: str = ""
    success: bool = True
    rect: Optional[QRectF] = None


@dataclass
class HarnessBlock:
    user_query: str = ""
    agent_text: str = ""
    steps: List[HarnessStepItem] = field(default_factory=list)
    tool_code: str = ""
    tool_output: str = ""
    tool_success: bool = True
    has_harness: bool = False


def _platform_font_family() -> str:
    sys_os = platform.system()
    if sys_os == "Darwin":
        return ".AppleSystemUIFont"
    if sys_os == "Windows":
        return "Segoe UI"
    return "Inter"


def _strip_thought_blocks(raw_text: str) -> tuple[str, str]:
    """Extract internal <thought>/<think> text without leaking it into visible text."""
    if not raw_text:
        return "", ""
    m_t = re.search(r"<(?:thought|think)>([\s\S]*?)(?:</(?:thought|think)>|$)", raw_text)
    thought = m_t.group(1).strip() if m_t else ""
    without = re.sub(r"<(?:thought|think)>[\s\S]*?(?:</(?:thought|think)>|$)", "", raw_text).strip()
    return thought, without


def _with_alpha(color: QColor, alpha: int) -> QColor:
    out = QColor(color)
    out.setAlpha(max(0, min(255, alpha)))
    return out


class AssistantWindow(QWidget):
    """Right-docked OLED monochrome sidebar and collapse-to-orb pill for Friday."""

    SIDEBAR_WIDTH = 460
    COLLAPSED_WIDTH = 206
    COLLAPSED_HEIGHT = 60
    PILL_EDGE_MARGIN = 16
    EDGE_MARGIN = 0
    LEFT_SEAM_WIDTH = 5
    PANEL_RADIUS = 8.0
    PILL_RADIUS = 10.0
    HEADER_HEIGHT = 48
    HERO_STAGE_HEIGHT = 148
    HERO_ORB_SIZE = 156
    TOP_SECTION_HEIGHT = HEADER_HEIGHT + HERO_STAGE_HEIGHT

    _harness_event = pyqtSignal(object, object, tuple)
    _harness_exited = pyqtSignal(object, object)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        config_manager: Optional[ConfigManager] = None,
    ) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )

        # Core state, configuration, localization, and task orchestration
        self.config_manager: ConfigManager = config_manager or ConfigManager(parent=self)
        self.config = self.config_manager.config
        self.task_manager = TaskManager(parent=self)
        self._external_task_ids: Dict[str, str] = {}
        self._active_lang: str = resolve_language(self.config.language)
        self._strings: Dict[str, str] = get_strings(self._active_lang)

        # Backwards-compatible state attributes
        self.header_text: str = self._strings.get("idle_greeting", "How can I help you?")
        self.body_text: str = ""
        self.harness: HarnessBlock = HarnessBlock()
        self.input_mode: bool = False
        self.audio_worker = None
        self._harness_thread: Optional[QThread] = None
        self._harness_worker: Optional[HarnessExecutionWorker] = None
        self._retiring_runs: List[tuple] = []
        self._stealth_hidden: bool = False
        self._stealth_was_visible: bool = False
        self._harness_event.connect(self._dispatch_harness_event, Qt.ConnectionType.QueuedConnection)
        self._harness_exited.connect(self._on_harness_thread_finished, Qt.ConnectionType.QueuedConnection)
        self._approval_callbacks: Dict[str, Callable[[bool], None]] = {}
        self._worker_stream_buffer: str = ""
        self._worker_emitted_agent_events: bool = False
        self._idle_reset_timer = QTimer(self)
        self._idle_reset_timer.setSingleShot(True)
        self._idle_reset_timer.timeout.connect(self._return_to_idle_after_reply)

        # Collapse, hover, and drag states
        self._collapsed: bool = False
        self._geom_anim: Optional[QPropertyAnimation] = None
        self._expanded_rect: Optional[QRect] = None
        self._floating_rect: Optional[QRect] = None
        self._tracked_screen = None
        self._connected_window_handle = None
        self._app_screen_signals_connected: bool = False
        self._shutting_down: bool = False
        self._is_dragging: bool = False
        self._drag_moved: bool = False
        self._drag_pos: QPoint = QPoint()
        self._drag_press_global: QPoint = QPoint()
        self._hovered_btn: str = ""
        self._is_wave_hovered: bool = False
        self._status_key: str = "status_online"
        self._status_pulse_phase: float = 0.0

        # Header & hero hit regions
        self._gear_rect: QRectF = QRectF()
        self._collapse_rect: QRectF = QRectF()
        self._close_rect: QRectF = QRectF()
        self._hero_wave_rect: QRectF = QRectF()

        # Window surface & sizing
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Friday Assistant")
        self.setAccessibleDescription("Friday AI Desktop Assistant sidebar")

        expanded_w = self._compute_sidebar_width()
        expanded_h = self._compute_expanded_height()
        self.setMinimumSize(self.COLLAPSED_WIDTH, self.COLLAPSED_HEIGHT)
        self.setMaximumSize(560, 4096)
        self.resize(expanded_w, expanded_h)

        # Acoustic orb & theme tokens
        self.wave = AcousticWave(WaveStyle(self.config.wave_style))
        self.wave.set_show_badge(self.config.show_orb_badge)
        self.theme_bridge = ThemeBridge(self)
        self._tokens: Dict[str, QColor] = self.theme_bridge.get_sidebar_tokens(
            self.config.glass_opacity
        )

        # Fonts (DPI-consistent pixel sizes)
        self._brand_font = make_ui_font(13, QFont.Weight.DemiBold, letter_spacing_px=0.78)
        self._badge_font = make_mono_font(10, QFont.Weight.Medium)
        self._status_font = make_ui_font(12, QFont.Weight.Normal)
        self._pill_title_font = make_ui_font(12, QFont.Weight.DemiBold, letter_spacing_px=0.6)
        self._pill_sub_font = make_mono_font(11, QFont.Weight.Normal)

        # Embedded UI hierarchy
        self._build_layout()
        self.text_input = self.input_bar.text_input  # Backwards-compatible alias

        # Floating overlays
        self.action_hud = ActionHudOverlay()
        self.settings_popover = SettingsPopover(self)

        # Connect signals
        self._connect_signals()

        # Apply theme, localization, and initial position
        self._apply_theme_tokens()
        self._apply_localization()
        self.settings_popover.sync_from_config(self.config)
        self._sync_task_views()
        self._layout_header_rects()
        self._restore_initial_geometry()
        self._sync_screen_watchers()

        # 60 FPS animation loop
        self.last_frame_time = time.perf_counter()
        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self.on_animation_tick)
        self.anim_timer.start(16)

    # ------------------------------------------------------------------
    # Properties & Construction Helpers
    # ------------------------------------------------------------------

    @property
    def is_collapsed(self) -> bool:
        """Return whether the sidebar is currently collapsed into the floating orb pill."""
        return self._collapsed

    def _content_left_offset(self) -> int:
        if not self._collapsed and self.config.dock_mode == "right":
            return self.LEFT_SEAM_WIDTH
        return 0

    def _sync_root_margins(self) -> None:
        if hasattr(self, "_root_layout"):
            self._root_layout.setContentsMargins(self._content_left_offset(), 0, 0, 0)

    def _build_layout(self) -> None:
        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(self._content_left_offset(), 0, 0, 0)
        self._root_layout.setSpacing(0)

        self._top_spacer = QWidget(self)
        self._top_spacer.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._top_spacer.setFixedHeight(self.TOP_SECTION_HEIGHT)
        self._top_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._root_layout.addWidget(self._top_spacer)

        self._body_widget = QWidget(self)
        self._body_widget.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        body_layout = QVBoxLayout(self._body_widget)
        body_layout.setContentsMargins(16, 4, 16, 16)
        body_layout.setSpacing(12)

        self.task_tabs = PinnableTaskTabs(self._body_widget)
        self.current_task_card = CurrentTaskCard(self._body_widget)
        self.harness_card = HarnessCard(self._body_widget)

        bottom_stack = QWidget(self._body_widget)
        bottom_stack.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        bottom_layout = QVBoxLayout(bottom_stack)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(8)

        self.transcript_card = TranscriptCard(bottom_stack)
        self.transcript_card.setMaximumHeight(168)
        self.approval_card = ApprovalCard(bottom_stack)
        self.input_bar = BottomInputBar(bottom_stack)

        bottom_layout.addWidget(self.transcript_card, 0)
        bottom_layout.addWidget(self.approval_card, 0)
        bottom_layout.addWidget(self.input_bar, 0)

        body_layout.addWidget(self.task_tabs, 0)
        body_layout.addWidget(self.current_task_card, 0)
        body_layout.addWidget(self.harness_card, 1)
        body_layout.addWidget(bottom_stack, 0)

        self._root_layout.addWidget(self._body_widget, 1)

    def _connect_signals(self) -> None:
        self.theme_bridge.theme_changed.connect(self._on_theme_changed)
        self.config_manager.config_changed.connect(self._on_config_changed)

        # TaskManager -> Widgets
        self.task_manager.tasks_changed.connect(self._sync_task_views)
        self.task_manager.active_task_changed.connect(self._on_active_task_changed)
        self.task_manager.task_updated.connect(self._on_task_updated)

        # Task Tabs & Current Task Card
        self.task_tabs.task_selected.connect(self.task_manager.select_task)
        self.task_tabs.task_pin_toggled.connect(self.task_manager.toggle_pin)
        self.task_tabs.task_closed.connect(self.task_manager.remove_task)
        self.task_tabs.new_task_requested.connect(self._on_new_task_requested)
        self.current_task_card.pin_toggled.connect(self._on_current_pin_toggled)

        # Harness Card
        self.harness_card.rerun_task_requested.connect(self._on_rerun_task_requested)
        self.harness_card.pin_task_requested.connect(self.task_manager.toggle_pin)

        # Approval Card
        self.approval_card.approved.connect(lambda rid: self._resolve_active_approval(rid, True))
        self.approval_card.denied.connect(lambda rid: self._resolve_active_approval(rid, False))

        # Input Bar
        self.input_bar.query_submitted.connect(self.handle_external_query)
        self.input_bar.mic_toggled.connect(self._toggle_listening)
        self.input_bar.stop_requested.connect(self.cancel_active_task)
        self.input_bar.text_changed.connect(self._on_input_text_changed)

        # Settings Popover
        self.settings_popover.wave_style_selected.connect(self.set_wave_style)
        self.settings_popover.language_selected.connect(self._on_language_selected)
        self.settings_popover.dock_mode_selected.connect(self._on_dock_mode_selected)
        self.settings_popover.snap_right_requested.connect(self.snap_to_right)
        self.settings_popover.collapse_requested.connect(self.toggle_collapsed)
        self.settings_popover.opacity_changed.connect(self._on_opacity_changed)
        self.settings_popover.hud_toggled.connect(self._on_hud_toggled)

    # ------------------------------------------------------------------
    # Screen Geometry, Docking & Collapse Pill
    # ------------------------------------------------------------------

    def _target_screen(self):
        screen = None
        if self.isVisible():
            screen = QGuiApplication.screenAt(self.frameGeometry().center())
            if screen is None:
                screen = QGuiApplication.screenAt(self.geometry().center())
        if screen is None:
            handle = self.windowHandle()
            if handle is not None:
                screen = handle.screen()
        if screen is None and hasattr(self, "screen"):
            try:
                screen = self.screen()
            except Exception:
                screen = None
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        return screen

    def _available_screen_rect(self) -> QRect:
        screen = self._target_screen()
        if screen is None:
            return QRect(0, 0, 1920, 1080)
        avail = screen.availableGeometry()
        return avail if not avail.isEmpty() else screen.geometry()

    def _sync_screen_watchers(self) -> None:
        if self._shutting_down:
            return
        app = QGuiApplication.instance()
        if app is not None and not self._app_screen_signals_connected:
            for sig_name in ("screenRemoved", "primaryScreenChanged"):
                sig = getattr(app, sig_name, None)
                if sig is not None:
                    try:
                        sig.connect(self._on_screen_geometry_changed)
                    except Exception:
                        pass
            self._app_screen_signals_connected = True

        handle = self.windowHandle()
        if handle is not self._connected_window_handle:
            if self._connected_window_handle is not None:
                try:
                    self._connected_window_handle.screenChanged.disconnect(self._on_window_screen_changed)
                except (RuntimeError, TypeError):
                    pass
            self._connected_window_handle = handle
            if handle is not None:
                try:
                    handle.screenChanged.connect(self._on_window_screen_changed)
                except (RuntimeError, TypeError):
                    pass

        screen = self._target_screen()
        if screen is not self._tracked_screen:
            if self._tracked_screen is not None:
                for sig_name in ("geometryChanged", "availableGeometryChanged"):
                    sig = getattr(self._tracked_screen, sig_name, None)
                    if sig is not None:
                        try:
                            sig.disconnect(self._on_screen_geometry_changed)
                        except (RuntimeError, TypeError):
                            pass
            self._tracked_screen = screen
            if screen is not None:
                for sig_name in ("geometryChanged", "availableGeometryChanged"):
                    sig = getattr(screen, sig_name, None)
                    if sig is not None:
                        try:
                            sig.connect(self._on_screen_geometry_changed)
                        except (RuntimeError, TypeError):
                            pass

    def _disconnect_screen_watchers(self) -> None:
        if self._connected_window_handle is not None:
            try:
                self._connected_window_handle.screenChanged.disconnect(self._on_window_screen_changed)
            except (RuntimeError, TypeError):
                pass
            self._connected_window_handle = None
        if self._tracked_screen is not None:
            for sig_name in ("geometryChanged", "availableGeometryChanged"):
                sig = getattr(self._tracked_screen, sig_name, None)
                if sig is not None:
                    try:
                        sig.disconnect(self._on_screen_geometry_changed)
                    except (RuntimeError, TypeError):
                        pass
            self._tracked_screen = None
        if self._app_screen_signals_connected:
            app = QGuiApplication.instance()
            if app is not None:
                for sig_name in ("screenRemoved", "primaryScreenChanged"):
                    sig = getattr(app, sig_name, None)
                    if sig is not None:
                        try:
                            sig.disconnect(self._on_screen_geometry_changed)
                        except (RuntimeError, TypeError):
                            pass
            self._app_screen_signals_connected = False

    def _on_window_screen_changed(self, _screen=None) -> None:
        if self._shutting_down:
            return
        self._sync_screen_watchers()
        self._on_screen_geometry_changed()

    def _on_screen_geometry_changed(self, *_args) -> None:
        if self._shutting_down or self._geom_anim is not None:
            return
        self._sync_screen_watchers()
        if self.config.dock_mode == "right":
            self.snap_to_right(persist=False)
            return
        avail = self._available_screen_rect()
        if avail.isEmpty():
            return
        current = self.geometry()
        clamped = self._clamp_floating_rect(current, avail)
        if clamped != current:
            self.setGeometry(clamped)
            if not self._collapsed:
                self._floating_rect = QRect(clamped)
                self._expanded_rect = QRect(clamped)
            self._layout_header_rects()
            self.update()

    @staticmethod
    def _clamp_floating_rect(rect: QRect, avail: QRect) -> QRect:
        if avail.isEmpty():
            return QRect(rect)
        w = max(1, min(avail.width(), rect.width()))
        h = max(1, min(avail.height(), rect.height()))
        max_x = avail.x() + avail.width() - w
        max_y = avail.y() + avail.height() - h
        x = max(avail.x(), min(max_x, rect.x()))
        y = max(avail.y(), min(max_y, rect.y()))
        return QRect(x, y, w, h)

    def _compute_sidebar_width(self) -> int:
        avail = self._available_screen_rect()
        if avail.width() >= 1200:
            width = max(380, min(520, int(avail.width() * 0.24)))
        else:
            width = self.SIDEBAR_WIDTH
        return min(width, max(1, avail.width()))

    def _compute_expanded_height(self) -> int:
        avail = self._available_screen_rect()
        if avail.isEmpty():
            return 740
        if self.config.dock_mode == "right":
            return max(1, avail.height())
        return min(avail.height(), min(920, max(360, int(avail.height() * 0.86))))

    def _is_point_on_any_screen(self, x: int, y: int) -> bool:
        screens = QGuiApplication.screens()
        if not screens:
            return False
        probe = QRect(x, y, self._compute_sidebar_width(), 120)
        for scr in screens:
            avail = scr.availableGeometry()
            if avail.isEmpty():
                avail = scr.geometry()
            if avail.intersects(probe):
                return True
        return False

    def _restore_initial_geometry(self) -> None:
        cfg = self.config
        if (
            cfg.dock_mode == "floating"
            and cfg.floating_x is not None
            and cfg.floating_y is not None
            and self._is_point_on_any_screen(cfg.floating_x, cfg.floating_y)
        ):
            self.move(cfg.floating_x, cfg.floating_y)
            avail = self._available_screen_rect()
            clamped = self._clamp_floating_rect(self.geometry(), avail)
            self.setGeometry(clamped)
            self._floating_rect = QRect(clamped)
            self._expanded_rect = QRect(clamped)
        else:
            self.snap_to_right(persist=False)

        if cfg.collapsed:
            self.set_collapsed(True, animate=False, persist=False)

    def snap_to_right(self, persist: bool = True) -> None:
        """Dock the sidebar flush along the right edge of the active screen."""
        if not self._collapsed and self.config.dock_mode == "floating" and self.width() > 0 and self.height() > 0:
            self._floating_rect = QRect(self.geometry())
        if persist and self.config.dock_mode != "right":
            self.config_manager.update(dock_mode="right")
        avail = self._available_screen_rect()
        if self._collapsed:
            w = min(self.COLLAPSED_WIDTH, max(1, avail.width()))
            h = min(self.COLLAPSED_HEIGHT, max(1, avail.height()))
            margin_x = min(self.PILL_EDGE_MARGIN, max(0, avail.width() - w))
            x = max(avail.x(), avail.x() + avail.width() - w - margin_x)
            y = avail.y() + max(0, (avail.height() - h) // 2)
            y = max(avail.y(), min(avail.y() + avail.height() - h, y))
            self.setGeometry(x, y, w, h)
        else:
            w = self._compute_sidebar_width()
            h = self._compute_expanded_height()
            if self.minimumWidth() > w:
                self.setMinimumWidth(w)
            if self.minimumHeight() > h:
                self.setMinimumHeight(h)
            x = max(avail.x(), avail.x() + avail.width() - w)
            y = avail.y()
            self.setGeometry(x, y, w, h)
            self._expanded_rect = QRect(x, y, w, h)

        self._sync_root_margins()
        self._layout_header_rects()
        self.update()

    def toggle_collapsed(self) -> None:
        """Toggle between full monochrome sidebar and compact right-edge orb pill."""
        self.set_collapsed(not self._collapsed, animate=True)

    def set_collapsed(
        self,
        collapsed: bool,
        animate: bool = True,
        persist: bool = True,
    ) -> None:
        """Collapse into or expand from the compact floating orb pill."""
        target_state = bool(collapsed)
        if target_state == self._collapsed:
            return

        if self._geom_anim is not None:
            self._geom_anim.stop()
            self._geom_anim.deleteLater()
            self._geom_anim = None

        if self.settings_popover.isVisible():
            self.settings_popover.hide_animated()

        avail = self._available_screen_rect()

        if target_state:
            self._expanded_rect = QRect(self.geometry())
            if self.config.dock_mode == "floating":
                self._floating_rect = QRect(self._expanded_rect)
            self._collapsed = True
            self._top_spacer.hide()
            self._body_widget.hide()
            self._sync_root_margins()

            pill_w = min(self.COLLAPSED_WIDTH, max(1, avail.width()))
            pill_h = min(self.COLLAPSED_HEIGHT, max(1, avail.height()))
            margin_x = min(self.PILL_EDGE_MARGIN, max(0, avail.width() - pill_w))
            pill_x = max(avail.x(), avail.x() + avail.width() - pill_w - margin_x)
            center_y = self._expanded_rect.center().y()
            margin_y = min(12, max(0, (avail.height() - pill_h) // 2))
            pill_y = max(
                avail.y() + margin_y,
                min(
                    avail.y() + avail.height() - pill_h - margin_y,
                    center_y - pill_h // 2,
                ),
            )
            target_rect = QRect(pill_x, pill_y, pill_w, pill_h)
        else:
            self._collapsed = False
            exp_w = self._compute_sidebar_width()
            exp_h = self._compute_expanded_height()

            source_rect = self._floating_rect if self._floating_rect is not None else self._expanded_rect
            if self.config.dock_mode == "floating" and source_rect is not None and not source_rect.isEmpty():
                target_rect = self._clamp_floating_rect(source_rect, avail)
            else:
                exp_x = max(avail.x(), avail.x() + avail.width() - exp_w)
                exp_y = avail.y()
                target_rect = QRect(exp_x, exp_y, exp_w, exp_h)

            if self.minimumWidth() > target_rect.width():
                self.setMinimumWidth(target_rect.width())
            if self.minimumHeight() > target_rect.height():
                self.setMinimumHeight(target_rect.height())
            self._sync_root_margins()

        if not animate or not self.isVisible():
            self.setGeometry(target_rect)
            if not self._collapsed:
                self._top_spacer.show()
                self._body_widget.show()
            self._sync_root_margins()
            self._layout_header_rects()
            self.update()
        else:
            anim = QPropertyAnimation(self, b"geometry", self)
            anim.setDuration(220)
            anim.setEasingCurve(QEasingCurve.Type.OutCubic)
            anim.setStartValue(self.geometry())
            anim.setEndValue(target_rect)
            anim.finished.connect(self._on_collapse_anim_finished)
            self._geom_anim = anim
            anim.start()

        if persist:
            self.config_manager.update(collapsed=self._collapsed)

    def _on_collapse_anim_finished(self) -> None:
        animation = self._geom_anim
        self._geom_anim = None
        if animation is not None:
            animation.deleteLater()
        if not self._collapsed:
            self._top_spacer.show()
            self._body_widget.show()
            self._sync_root_margins()
            self._layout_header_rects()
        self.update()

    # ------------------------------------------------------------------
    # Theme & Localization
    # ------------------------------------------------------------------

    def _on_theme_changed(self, _is_dark: bool, _accent: QColor) -> None:
        self._apply_theme_tokens()

    def _on_config_changed(self, cfg) -> None:
        self.config = cfg
        self.wave.set_wave_style(cfg.wave_style)
        self.wave.set_show_badge(cfg.show_orb_badge)
        self.settings_popover.sync_from_config(cfg)
        self._sync_root_margins()
        self._apply_theme_tokens()
        self._apply_localization()

    def _apply_theme_tokens(self) -> None:
        self._tokens = self.theme_bridge.get_sidebar_tokens(self.config.glass_opacity)
        self.task_tabs.set_tokens(self._tokens)
        self.current_task_card.set_tokens(self._tokens)
        self.harness_card.set_tokens(self._tokens)
        self.transcript_card.set_tokens(self._tokens)
        self.approval_card.set_tokens(self._tokens)
        self.input_bar.set_tokens(self._tokens)
        self.settings_popover.set_tokens(self._tokens)
        self.update()

    def _apply_localization(self, query_hint: str = "") -> None:
        lang = resolve_language(self.config.language, query_hint=query_hint)
        self._active_lang = lang
        self._strings = get_strings(lang)

        self.task_tabs.set_strings(self._strings)
        self.current_task_card.set_strings(self._strings)
        self.harness_card.set_strings(self._strings)
        self.transcript_card.set_strings(self._strings)
        self.approval_card.set_strings(self._strings)
        self.input_bar.set_strings(self._strings)
        self.settings_popover.set_strings(self._strings)

        if self.wave.state == AssistantState.IDLE:
            self.header_text = self._strings.get("idle_greeting", "How can I help you?")
            if not self.body_text and not self.task_manager.get_active_task():
                self.transcript_card.set_transcript(self.header_text, speaker="Friday")

        self.update()

    # ------------------------------------------------------------------
    # Backwards-Compatible Public API
    # ------------------------------------------------------------------

    def set_audio_worker(self, worker) -> None:
        self.audio_worker = worker
        self.settings_popover.set_diagnostics(
            "D-Bus / Socket",
            "Omni-2B",
            worker is not None,
        )
        self.input_bar.set_model_label("Friday · Omni-2B" if worker is not None else "Friday · Ready")

    def set_wave_style(self, style: int | WaveStyle) -> None:
        self.wave.set_wave_style(style)
        style_int = int(self.wave.style)
        if self.config.wave_style != style_int:
            self.config_manager.update(wave_style=style_int)
        else:
            self.settings_popover.sync_from_config(self.config)
        self.update()

    def get_wave_style(self) -> int:
        return int(self.wave.style)

    def present(self) -> None:
        """Make the sidebar visible, restoring it if the window manager minimized it."""
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()

    def focus_input(self) -> None:
        """Expand if collapsed and focus the bottom command input field."""
        if self._collapsed:
            self.set_collapsed(False, animate=False)
        self.input_mode = True
        self.input_bar.focus_input()

    def on_audio_amplitude(self, level: float) -> None:
        """Handle live microphone RMS amplitude updates from AudioCaptureWorker."""
        clamped = max(0.0, min(1.0, float(level)))
        self.wave.set_audio_level(clamped)
        self.input_bar.set_listening(self.wave.state == AssistantState.LISTENING, clamped)

    def on_speech_detected(self) -> None:
        """Provide crisp visual pulse when VAD detects speech onset."""
        self.wave.pulse_energy(1.4)
        self.input_bar.set_listening(self.wave.state == AssistantState.LISTENING, max(0.35, self.wave.audio_level))

    def set_state(self, state: AssistantState) -> None:
        self.wave.set_state(state)
        is_listening = state == AssistantState.LISTENING
        is_busy = state in (AssistantState.THINKING, AssistantState.SPEAKING)

        if state == AssistantState.LISTENING:
            self._status_key = "status_listening"
            self.header_text = f"{self._strings.get('status_listening', 'Listening')}..."
            if getattr(self, "audio_worker", None):
                self.audio_worker.set_listening(True)
        elif state == AssistantState.THINKING:
            self._status_key = "status_thinking"
            self.header_text = f"{self._strings.get('status_thinking', 'Thinking')}..."
            if getattr(self, "audio_worker", None):
                self.audio_worker.set_listening(False)
        elif state == AssistantState.SPEAKING:
            self._status_key = "status_speaking"
            self.header_text = f"{self._strings.get('status_speaking', 'Responding')}..."
            if getattr(self, "audio_worker", None):
                self.audio_worker.set_listening(False)
        else:
            self._status_key = "status_online"
            self.header_text = self._strings.get("idle_greeting", "How can I help you?")
            if getattr(self, "audio_worker", None):
                self.audio_worker.set_listening(False)

        self.input_bar.set_listening(is_listening, self.wave.audio_level if is_listening else 0.0)
        self.input_bar.set_busy(is_busy)
        self.update()

    def set_assistant_text(self, text: str) -> None:
        from friday_harness.action_parser import ActionParser

        clean_text = ActionParser.strip_emojis(text)
        status_phrases = (
            "Escuchando...",
            "Escuchando tu voz...",
            "Pensando...",
            "Procesando tu solicitud...",
            "¿En qué te puedo ayudar?",
            "Listening...",
            "Thinking...",
            "How can I help you?",
        )
        if clean_text in status_phrases:
            self.header_text = clean_text
            self.body_text = ""
            self.clear_harness()
            self.transcript_card.set_transcript(clean_text, speaker="Friday")
        elif "```" in clean_text:
            start = clean_text.find("```")
            end = clean_text.find("```", start + 3)
            if end > start:
                explanation = clean_text[:start].strip()
                code_sec = clean_text[start + 3 : end].strip()
                if code_sec.startswith("python"):
                    code_sec = code_sec[6:].strip()
                rem = clean_text[end + 3 :].strip()
                self.set_harness_state(
                    "Voice Command",
                    explanation if explanation else "Executing computer action...",
                    code_sec,
                    rem if rem else "Running...",
                    True,
                )
                return
            self.body_text = clean_text
            self.transcript_card.set_transcript(clean_text, speaker="Friday")
        else:
            self.body_text = clean_text
            self.clear_harness()
            self.transcript_card.set_transcript(clean_text, speaker="Friday")
        self.update()

    def set_streaming_text(self, text: str) -> None:
        """Update live streaming transcript text without clearing harness steps or subtasks."""
        visible = _sanitize_stream_text(text or "")
        if not visible:
            return
        self.body_text = visible
        active = self.task_manager.get_active_task()
        if active is not None:
            active.transcript = visible
        self.transcript_card.set_transcript(visible, speaker="Friday")
        self.update()

    def add_harness_step(
        self,
        verb: str,
        detail: str,
        has_arrow: bool = False,
        full_text: str = "",
        success: bool = True,
    ) -> None:
        from friday_harness.action_parser import ActionParser

        step = HarnessStepItem(
            verb=ActionParser.strip_emojis(verb).strip(),
            detail=ActionParser.strip_emojis(detail).strip(),
            has_arrow=has_arrow,
            is_expanded=False,
            full_text=ActionParser.strip_emojis(full_text).strip(),
            success=success,
        )
        self.harness.steps.append(step)
        self.harness.has_harness = True

        active = self.task_manager.get_active_task()
        if active is None:
            active = self.task_manager.create_task(self.harness.user_query or "Session Task")
        self.task_manager.add_tool_trace(
            active.task_id,
            verb=step.verb,
            detail=step.detail,
            full_text=step.full_text,
            has_arrow=step.has_arrow,
            success=step.success,
        )
        self.update()

    def set_harness_state(
        self,
        user_query: str,
        agent_text: str,
        tool_code: str = "",
        tool_output: str = "",
        success: bool = True,
    ) -> None:
        from friday_harness.action_parser import ActionParser

        clean_query = ActionParser.strip_emojis(user_query).strip()
        raw_agent = ActionParser.strip_emojis(agent_text).strip()
        clean_code = ActionParser.strip_emojis(tool_code).strip()
        clean_out = ActionParser.strip_emojis(tool_output).strip()

        if self.config.language == "auto" and clean_query:
            self._apply_localization(query_hint=clean_query)

        # Strip <thought>/<think> blocks so internal monologue never leaks to UI text
        thought_extracted, without_thought = _strip_thought_blocks(raw_agent)
        clean_agent = ActionParser.strip_code_blocks(without_thought) if without_thought else ""

        steps: List[HarnessStepItem] = []

        is_placeholder_thought = bool(
            clean_agent
            and any(w in clean_agent.lower() for w in ("pensando", "analyz", "analizando"))
        )
        if thought_extracted or is_placeholder_thought:
            thought_detail = thought_extracted if thought_extracted.startswith("for ") else "for 2s"
            steps.append(
                HarnessStepItem(
                    verb="Thought",
                    detail=thought_detail,
                    has_arrow=True,
                    full_text=thought_extracted or clean_agent,
                    success=True,
                )
            )
            if is_placeholder_thought:
                clean_agent = ""

        if clean_code:
            for code_line in clean_code.splitlines():
                line = code_line.strip()
                if not line:
                    continue
                if "open_app" in line:
                    m_app = re.search(r"open_app\(['\"]([^'\"]+)['\"]\)", line)
                    app_name = m_app.group(1) if m_app else "app"
                    steps.append(
                        HarnessStepItem(
                            verb="Ran",
                            detail=f"computer.open_app('{app_name}')",
                            has_arrow=False,
                            success=success,
                        )
                    )
                elif "run.sh" in line or "shell" in line or line.startswith(">_"):
                    cmd_label = line.replace("computer.shell", "").strip("()\"'")
                    steps.append(
                        HarnessStepItem(
                            verb="Ran",
                            detail=f">_ {cmd_label}",
                            has_arrow=True,
                            full_text=clean_out,
                            success=success,
                        )
                    )
                elif "read_file" in line or "find_files" in line or "cat" in line:
                    file_label = line.replace("read_file", "").replace("computer.", "").strip("()\"'")
                    steps.append(
                        HarnessStepItem(
                            verb="Analyzed",
                            detail=f">_ {file_label}",
                            has_arrow=False,
                            success=success,
                        )
                    )
                else:
                    steps.append(
                        HarnessStepItem(
                            verb="Ran",
                            detail=line,
                            has_arrow=bool(clean_out),
                            full_text=clean_out,
                            success=success,
                        )
                    )

        self.harness = HarnessBlock(
            user_query=clean_query,
            agent_text=clean_agent,
            steps=steps,
            tool_code=clean_code,
            tool_output=clean_out,
            tool_success=success,
            has_harness=True,
        )
        self.body_text = ""

        # Sync into TaskManager without wiping prior tool traces on the same task
        active = self.task_manager.get_active_task()
        if active is None or (clean_query and active.user_query and active.user_query != clean_query):
            active = self.task_manager.create_task(query=clean_query)

        if clean_query and not active.user_query:
            active.user_query = clean_query

        if not self._worker_emitted_agent_events:
            for idx, step in enumerate(steps):
                if step.verb == "Thought":
                    trace_key = f"thought-{active.task_id}"
                else:
                    matching = next(
                        (
                            t
                            for t in reversed(active.tool_steps)
                            if t.verb == step.verb and t.detail == step.detail
                        ),
                        None,
                    )
                    if matching is not None and (
                        matching.status == "running"
                        or "ejecutando" in (matching.full_text or "").lower()
                        or "executing" in (matching.full_text or "").lower()
                    ):
                        trace_key = matching.trace_id or matching.id
                    else:
                        trace_key = f"step-{active.task_id}-{len(active.tool_steps) + idx}-{uuid.uuid4().hex[:4]}"

                self.task_manager.upsert_tool_trace(
                    active.task_id,
                    trace_id=trace_key,
                    verb=step.verb,
                    detail=step.detail,
                    full_text=step.full_text,
                    has_arrow=step.has_arrow,
                    success=step.success,
                    status="done" if step.success else "failed",
                    emit_signal=False,
                )

        payload: Dict[str, Any] = {
            "user_query": clean_query or active.user_query,
        }
        if clean_agent:
            payload["transcript"] = clean_agent
        if not success:
            payload["status"] = "failed"

        self.task_manager.update_active_from_payload(payload)
        if clean_agent:
            self.transcript_card.set_transcript(clean_agent, speaker="Friday")
        self.update()

    def clear_harness(self) -> None:
        self.harness = HarnessBlock()
        self.update()

    # ------------------------------------------------------------------
    # JSON IPC Handlers (for D-Bus & Local Socket)
    # ------------------------------------------------------------------

    def apply_task_update_json(self, payload_json: str) -> None:
        """Parse task JSON payload, update TaskManager, and refresh sidebar widgets."""
        raw = (payload_json or "").strip() or "{}"
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        self._apply_task_payload(data)

    def apply_hud_update_json(self, payload_json: str) -> None:
        """Parse HUD JSON payload and display or hide ActionHudOverlay."""
        raw = (payload_json or "").strip() or "{}"
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        self._apply_hud_payload(data)

    def apply_agent_event_json(self, payload_json: str) -> None:
        """Parse typed AgentEvent JSON from IPC and apply it to TaskManager & UI."""
        raw = (payload_json or "").strip() or "{}"
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return
        if not isinstance(data, dict):
            return
        self.apply_agent_event(data)

    def apply_agent_event(self, event_dict: Dict[str, Any]) -> None:
        """Apply a typed AgentEvent dictionary across both Path A (IPC) and Path B (Worker)."""
        if not isinstance(event_dict, dict):
            return

        ev_type = str(event_dict.get("event_type") or "").strip().lower()
        payload = event_dict.get("payload") if isinstance(event_dict.get("payload"), dict) else {}

        # Fast-path high-frequency live cursor updates directly to ActionHudOverlay
        if ev_type == "cursor_moved":
            if self.config.hud_enabled and hasattr(self.action_hud, "handle_agent_event"):
                self.action_hud.handle_agent_event(event_dict)
            return

        if self.config.language == "auto" and ev_type in ("task_started", "plan_created"):
            hint = str(payload.get("objective") or payload.get("user_query") or "")
            if hint:
                self._apply_localization(query_hint=hint)

        task = self.task_manager.apply_agent_event(event_dict)
        if task is None:
            return

        if ev_type in ("task_started", "plan_created", "subagent_started", "tool_started", "audit_result"):
            self._idle_reset_timer.stop()
            if self.wave.state != AssistantState.THINKING:
                self.set_state(AssistantState.THINKING)
            self.input_bar.set_busy(True)
            if self.config.hud_enabled and ev_type == "tool_started" and (
                isinstance(payload.get("overlay"), dict)
                or payload.get("target_point") is not None
                or payload.get("target_rect") is not None
            ):
                if hasattr(self.action_hud, "handle_agent_event"):
                    self.action_hud.handle_agent_event(event_dict)
            elif self.config.hud_enabled and ev_type == "audit_result" and hasattr(self.action_hud, "handle_agent_event"):
                if self.action_hud.isVisible() or getattr(self.action_hud, "canvas_overlay", None) and self.action_hud.canvas_overlay.isVisible():
                    self.action_hud.handle_agent_event(event_dict)
        elif ev_type == "tool_finished":
            if self.config.hud_enabled and hasattr(self.action_hud, "handle_agent_event"):
                if self.action_hud.isVisible() or getattr(self.action_hud, "canvas_overlay", None) and self.action_hud.canvas_overlay.isVisible():
                    self.action_hud.handle_agent_event(event_dict)
        elif ev_type == "token_delta":
            if task.transcript:
                self.transcript_card.set_transcript(task.transcript, speaker="Friday")
        elif ev_type == "approval_requested":
            self._status_key = "status_approval"
            self.input_bar.set_busy(True)
        elif ev_type == "approval_resolved":
            approved = bool(payload.get("approved", False))
            if approved:
                self._status_key = "status_thinking"
            else:
                self._status_key = "status_blocked"
        elif ev_type == "task_finished":
            self.action_hud.hide_hud()
            self._end_stealth_hide(activate=False)
            self.approval_card.clear_request()
            if task.status == "cancelled":
                self._status_key = "status_cancelled"
                self.set_state(AssistantState.IDLE)
                self.input_bar.set_busy(False)
            elif task.status == "blocked":
                self._status_key = "status_blocked"
                self.set_state(AssistantState.IDLE)
                self.input_bar.set_busy(False)
            else:
                self.set_state(AssistantState.SPEAKING)
                self.input_bar.set_busy(False)
                self._idle_reset_timer.start(4500)

        self._sync_task_views()

    def request_human_approval(
        self,
        payload: Dict[str, Any],
        respond_cb: Callable[[bool], None],
    ) -> str:
        """
        Display the inline OLED ApprovalCard for an interactive HITL confirmation
        request (used by both Path A QLocalServer CONFIRM_REQUEST and Path B Worker).
        Strictly fail-closed on timeout, Esc, cancel, or window close.
        """
        active = self.task_manager.get_active_task()
        req: ApprovalRequest = _build_approval_request(
            payload,
            default_task_id=active.task_id if active is not None else "",
        )

        # Fail-closed resolve any superseded pending approval
        if self._approval_callbacks:
            for old_rid in list(self._approval_callbacks.keys()):
                if old_rid != req.request_id:
                    self._resolve_active_approval(old_rid, False)

        self._approval_callbacks[req.request_id] = respond_cb

        if active is not None:
            active.pending_approval = req
            active.phase = "awaiting_approval"

        if self._collapsed:
            self.set_collapsed(False, animate=False)

        self._status_key = "status_approval"
        self.approval_card.show_request(req)
        self._sync_task_views()
        return req.request_id

    def cancel_pending_approval(self, request_id: Optional[str] = None) -> None:
        """Fail-closed dismiss one or all pending HITL approval requests."""
        if request_id is not None:
            self._resolve_active_approval(request_id, False)
            return
        for rid in list(self._approval_callbacks.keys()):
            self._resolve_active_approval(rid, False)
        self.approval_card.clear_request()

    def _resolve_active_approval(self, request_id: str, approved: bool) -> None:
        cb = self._approval_callbacks.pop(request_id, None)
        self.approval_card.clear_request(request_id)
        active = self.task_manager.get_active_task()
        if active is not None and active.pending_approval is not None:
            if active.pending_approval.request_id == request_id or not request_id:
                active.pending_approval = None
                if not approved and active.phase == "awaiting_approval":
                    active.phase = "blocked"
        if cb is not None:
            try:
                cb(bool(approved))
            except Exception:
                pass
        self._sync_task_views()

    def cancel_active_task(self) -> None:
        """Cancel the active in-process worker/task and fail-closed any pending approval."""
        self.cancel_pending_approval()
        worker = getattr(self, "_harness_worker", None)
        if worker is not None:
            try:
                worker.cancel()
            except Exception:
                pass

        active = self.task_manager.get_active_task()
        if active is not None and active.status in ("running", "active", "working"):
            active.status = "cancelled"
            active.phase = "cancelled"
            active.active_subagent_role = ""
            active.active_subagent_name = ""
            active.active_step_id = ""
            active.pending_approval = None
            for sub in active.subtasks:
                if sub.status == SubTaskStatus.ACTIVE:
                    sub.status = SubTaskStatus.FAILED
                    sub.finished_at = time.time()
                    if not sub.detail:
                        sub.detail = "Cancelled by user."
            for step in active.tool_steps:
                if step.status == "running":
                    step.status = "failed"
                    step.success = False
            active.recompute_progress()

        self.action_hud.hide_hud()
        self._end_stealth_hide(activate=False)
        self.input_bar.set_busy(False)
        self.set_state(AssistantState.IDLE)
        self._sync_task_views()

    def _apply_task_payload(self, data: Dict[str, Any]) -> None:
        from friday_harness.action_parser import ActionParser

        cleaned = dict(data)
        query_text = str(cleaned.get("user_query") or cleaned.get("query") or "")
        if query_text:
            query_text = ActionParser.strip_emojis(query_text).strip()
            cleaned["user_query"] = query_text
            if self.config.language == "auto":
                self._apply_localization(query_hint=query_text)

        if "title" in cleaned and cleaned["title"]:
            cleaned["title"] = ActionParser.strip_emojis(str(cleaned["title"])).strip()

        if "transcript" in cleaned and cleaned["transcript"] is not None:
            _, without_thought = _strip_thought_blocks(str(cleaned["transcript"]))
            cleaned["transcript"] = ActionParser.strip_emojis(without_thought).strip()

        if "active_window" in cleaned and "context" not in cleaned:
            cleaned["context"] = {"active_window": str(cleaned["active_window"])}

        req_task_id = str(cleaned.get("task_id") or "").strip()
        if req_task_id:
            mapped_id = self._external_task_ids.get(req_task_id)
            if mapped_id and self.task_manager.get_task(mapped_id) is not None:
                self.task_manager.select_task(mapped_id)
            elif self.task_manager.get_task(req_task_id) is not None:
                self.task_manager.select_task(req_task_id)
            else:
                created = self.task_manager.create_task(
                    query=query_text,
                    title=str(cleaned.get("title") or ""),
                )
                self._external_task_ids[req_task_id] = created.task_id

        self.task_manager.update_active_from_payload(cleaned)
        self._sync_task_views()

    def _apply_hud_payload(self, data: Dict[str, Any]) -> None:
        if not self.config.hud_enabled or not bool(data.get("visible", False)):
            self.action_hud.hide_hud()
            return

        from friday_harness.action_parser import ActionParser

        raw_label = str(data.get("label") or self._strings.get("hud_processing", "Friday processing..."))
        clean_label = ActionParser.strip_emojis(raw_label) or self._strings.get("hud_processing", "Friday processing...")
        self.action_hud.show_action(
            label=clean_label,
            screen_x=data.get("x"),
            screen_y=data.get("y"),
            canvas_w=data.get("canvas_w") or 1024,
            canvas_h=data.get("canvas_h") or 576,
            is_model_coords=bool(data.get("is_model_coords", True)),
        )

    # ------------------------------------------------------------------
    # Query Execution & Background Worker Signals
    # ------------------------------------------------------------------

    def handle_external_query(self, query: str) -> None:
        from friday_harness.action_parser import ActionParser

        clean = ActionParser.strip_emojis(query).strip()
        if not clean:
            return

        self._idle_reset_timer.stop()
        if self._collapsed:
            self.set_collapsed(False, animate=True)

        if self.config.language == "auto":
            self._apply_localization(query_hint=clean)

        if getattr(self, "audio_worker", None):
            self.audio_worker.set_listening(False)

        self.input_mode = False
        self.text_input.clear()
        self.text_input.clearFocus()
        self.setFocus()

        self.set_state(AssistantState.THINKING)
        task = self.task_manager.create_task(query=clean)
        self.task_manager.update_active_from_payload(
            {
                "status": "running",
                "phase": "planning",
                "subtasks": [{"title": clean, "status": "active"}],
                "progress_pct": 5,
            }
        )
        self._worker_stream_buffer = ""
        self._worker_emitted_agent_events = False
        self.set_harness_state(clean, "", "", "", True)

        self._start_harness_worker(clean, task.task_id)

    def _new_harness_worker(self, query: str, task_id: str) -> HarnessExecutionWorker:
        return HarnessExecutionWorker(query, task_id=task_id)

    def _start_harness_worker(self, query: str, task_id: str) -> None:
        self._retire_active_worker()
        thread = QThread()
        worker = self._new_harness_worker(query, task_id)
        worker.moveToThread(thread)

        self._harness_thread = thread
        self._harness_worker = worker

        # Track this run's task_id so worker updates route into the created TaskSession
        self._active_worker_task_id = task_id

        handlers = [
            (worker.agent_event_emitted, self._on_worker_agent_event),
            (worker.token_emitted, self._on_worker_token_emitted),
            (worker.approval_requested, self._on_worker_approval_requested),
            (worker.task_initialized, self._on_worker_task_initialized),
            (worker.subtask_updated, self._on_worker_subtask_updated),
            (worker.context_updated, self._on_worker_context_updated),
            (worker.hud_hint, self._apply_hud_payload),
            (worker.harness_step_ready, self._on_worker_harness_step_ready),
            (worker.state_changed, self._on_worker_state_changed),
            (worker.execution_complete, self._on_harness_complete),
        ]
        ui_vis_sig = getattr(worker, "ui_visibility_requested", None)
        if ui_vis_sig is not None:
            handlers.append((ui_vis_sig, self._on_worker_ui_visibility_requested))
        capture_mute_sig = getattr(worker, "capture_mute_requested", None)
        if capture_mute_sig is not None:
            handlers.append((capture_mute_sig, self._on_worker_capture_mute_requested))
        display_sig = getattr(worker, "display_controller_ready", None)
        if display_sig is not None:
            handlers.append((display_sig, self._on_worker_display_controller_ready))
        for signal, handler in handlers:
            signal.connect(
                lambda *args, handler=handler: self._harness_event.emit(thread, handler, args),
                Qt.ConnectionType.DirectConnection,
            )

        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(
            lambda: self._harness_exited.emit(thread, worker), Qt.ConnectionType.DirectConnection,
        )

        thread.started.connect(worker.run)
        thread.start()

    def _dispatch_harness_event(self, thread: QThread, handler: Callable, args: tuple) -> None:
        """Deliver on the GUI thread and ignore results from superseded runs."""
        if not self._shutting_down and self._harness_thread is thread:
            handler(*args)
            return
        for item in args:
            if hasattr(item, "set") and callable(item.set):
                try:
                    item.set()
                except Exception:
                    pass

    @staticmethod
    def _capture_settle_ms() -> int:
        """Compositor settle delay after hiding Friday before screenshot capture."""
        platform_name = ""
        try:
            platform_name = (QGuiApplication.platformName() or "").lower()
        except Exception:
            pass
        if platform_name in ("offscreen", "minimal"):
            return 0
        raw = os.environ.get("FRIDAY_CAPTURE_SETTLE_MS", "").strip()
        if raw.isdigit():
            return max(0, min(1000, int(raw)))
        return 150

    def _end_stealth_hide(self, *, activate: bool = False) -> None:
        """Restore Friday window visibility after a stealth capture or visual GUI step."""
        if not self._stealth_hidden:
            return
        should_restore = self._stealth_was_visible and not getattr(self, "_shutting_down", False)
        self._stealth_hidden = False
        self._stealth_was_visible = False
        if should_restore:
            self.show()
            if activate:
                self.raise_()
                self.activateWindow()

    def _on_worker_display_controller_ready(self, display_controller: Any) -> None:
        """Bind the worker's DisplayController to ActionHudOverlay for exact DPI/model mapping."""
        if hasattr(self.action_hud, "set_display_controller"):
            self.action_hud.set_display_controller(display_controller)

    def _on_worker_capture_mute_requested(self, muted: bool, ack: Any) -> None:
        """Temporarily mute or restore the overlay canvas for clean screenshots without clearing cues."""
        def _signal_ack() -> None:
            if ack is not None and hasattr(ack, "set"):
                try:
                    ack.set()
                except Exception:
                    pass

        try:
            if muted:
                was_vis = (
                    self.action_hud.set_capture_muted(True)
                    if hasattr(self.action_hud, "set_capture_muted")
                    else False
                )
                if was_vis:
                    try:
                        QGuiApplication.sync()
                    except Exception:
                        pass
                    settle_ms = min(50, self._capture_settle_ms())
                    if settle_ms > 0:
                        QTimer.singleShot(settle_ms, _signal_ack)
                        return
                _signal_ack()
            else:
                if hasattr(self.action_hud, "set_capture_muted"):
                    self.action_hud.set_capture_muted(False)
                _signal_ack()
        except Exception:
            _signal_ack()

    def _on_worker_ui_visibility_requested(self, hidden: bool, ack: Any) -> None:
        """Temporarily hide or restore Friday's sidebar window while keeping visual cues active."""
        def _signal_ack() -> None:
            if ack is not None and hasattr(ack, "set"):
                try:
                    ack.set()
                except Exception:
                    pass

        try:
            if hidden:
                if self.config.hud_enabled and hasattr(self.action_hud, "set_control_active"):
                    self.action_hud.set_control_active(True, banner_text="Friday is working on your screen")
                if not self._stealth_hidden:
                    self._stealth_was_visible = self.isVisible()
                    self._stealth_hidden = True
                    if self._stealth_was_visible:
                        self.hide()
                        try:
                            QGuiApplication.sync()
                        except Exception:
                            pass
                        settle_ms = self._capture_settle_ms()
                        if settle_ms > 0:
                            QTimer.singleShot(settle_ms, _signal_ack)
                            return
                    _signal_ack()
                    return
                _signal_ack()
            else:
                if hasattr(self.action_hud, "set_control_active"):
                    self.action_hud.set_control_active(False)
                self._end_stealth_hide(activate=False)
                _signal_ack()
        except Exception:
            _signal_ack()

    def _retire_active_worker(self) -> None:
        """Retire the run without disconnecting signals from a live worker object."""
        old_worker = getattr(self, "_harness_worker", None)
        old_thread = getattr(self, "_harness_thread", None)
        self._harness_worker = None
        self._harness_thread = None

        if old_thread is not None:
            if not any(pair[0] is old_thread for pair in self._retiring_runs):
                self._retiring_runs.append((old_thread, old_worker))
            if old_worker is not None:
                try:
                    old_worker.cancel()
                except Exception:
                    pass
            try:
                old_thread.quit()
            except RuntimeError:
                pass

    def _on_harness_thread_finished(
        self,
        thread: QThread,
        worker: Optional[HarnessExecutionWorker],
    ) -> None:
        """Clear dangling references when a worker QThread exits and schedule safe deletion."""
        if getattr(self, "_harness_thread", None) is thread:
            self._harness_thread = None
        if getattr(self, "_harness_worker", None) is worker:
            self._harness_worker = None
        try:
            if thread.isRunning():
                if not thread.wait(500):
                    if not any(pair[0] is thread for pair in self._retiring_runs):
                        self._retiring_runs.append((thread, worker))
                    if not self._shutting_down:
                        QTimer.singleShot(50, lambda t=thread, w=worker: self._on_harness_thread_finished(t, w))
                    return
        except RuntimeError:
            pass
        self._retiring_runs = [
            pair for pair in self._retiring_runs if pair[0] is not thread
        ]
        if getattr(self, "_harness_thread", None) is None:
            self._end_stealth_hide(activate=False)
        try:
            thread.deleteLater()
        except RuntimeError:
            pass

    def shutdown_workers(self, timeout_ms: int = 1500) -> None:
        """Cancel and wait for active/retiring harness threads before application exit."""
        self._shutting_down = True
        self._stealth_hidden = False
        self._stealth_was_visible = False
        self._idle_reset_timer.stop()
        self.anim_timer.stop()
        if self._geom_anim is not None:
            self._geom_anim.stop()
            self._geom_anim.deleteLater()
            self._geom_anim = None
        self._disconnect_screen_watchers()
        self.cancel_pending_approval()
        self._retire_active_worker()
        runs = list(self._retiring_runs)
        self._retiring_runs.clear()
        for thread, worker in runs:
            if worker is not None:
                try:
                    worker.cancel()
                except Exception:
                    pass
            try:
                thread.quit()
                if not thread.wait(timeout_ms):
                    # Explicit application exit must not destroy a still-running QThread.
                    thread.wait()
                thread.deleteLater()
            except RuntimeError:
                pass

    def _on_worker_agent_event(self, event_dict: Dict[str, Any]) -> None:
        self._worker_emitted_agent_events = True
        self.apply_agent_event(event_dict)

    def _select_worker_task(self) -> None:
        task_id = getattr(self, "_active_worker_task_id", None)
        if task_id is not None:
            self.task_manager.select_task(task_id)

    def _on_worker_harness_step_ready(self, *args) -> None:
        self._select_worker_task()
        self.set_harness_state(*args)

    def _on_worker_token_emitted(self, token: str) -> None:
        if not token or self._worker_emitted_agent_events:
            return
        self._select_worker_task()
        self._worker_stream_buffer += token
        self.set_streaming_text(self._worker_stream_buffer)

    def _on_worker_approval_requested(self, payload: Dict[str, Any]) -> None:
        self._select_worker_task()
        worker = self._harness_worker
        req_id = str(payload.get("request_id") or "")

        def _respond(approved: bool, rid: str = req_id, w=worker) -> None:
            if w is not None:
                w.resolve_approval(rid, approved)

        self.request_human_approval(payload, _respond)

    def _on_worker_task_initialized(self, payload: Dict[str, Any]) -> None:
        ext_id = str(payload.get("task_id") or "").strip()
        if ext_id and getattr(self, "_active_worker_task_id", None):
            self._external_task_ids[ext_id] = self._active_worker_task_id
            self.task_manager.bind_external_task_id(ext_id, self._active_worker_task_id)
        if self._worker_emitted_agent_events:
            return
        merged = dict(payload)
        merged["status"] = "running"
        self._apply_task_payload(merged)

    def _on_worker_subtask_updated(self, payload: Dict[str, Any]) -> None:
        if self._worker_emitted_agent_events:
            return
        merged = dict(payload)
        subtasks = merged.get("subtasks") or []
        if subtasks and all(str(s.get("status", "")).lower() in ("done", "failed") for s in subtasks):
            merged["status"] = "failed" if any(str(s.get("status", "")).lower() == "failed" for s in subtasks) else "done"
        self._apply_task_payload(merged)

    def _on_worker_context_updated(self, payload: Dict[str, Any]) -> None:
        self._select_worker_task()
        self.task_manager.update_active_from_payload({"context": dict(payload)})
        self._sync_task_views()

    def _on_worker_state_changed(self, state_str: str) -> None:
        mapping = {
            "idle": AssistantState.IDLE,
            "listening": AssistantState.LISTENING,
            "thinking": AssistantState.THINKING,
            "speaking": AssistantState.SPEAKING,
        }
        target_state = mapping.get(state_str.lower(), AssistantState.SPEAKING)
        self.set_state(target_state)

    def _on_harness_complete(self, summary: str) -> None:
        from friday_harness.action_parser import ActionParser

        self._select_worker_task()
        clean_summary = ActionParser.strip_emojis(summary).strip()
        _, without_thought = _strip_thought_blocks(clean_summary)
        final_summary = ActionParser.strip_emojis(without_thought).strip()

        self.action_hud.hide_hud()
        self._end_stealth_hide(activate=False)
        self.approval_card.clear_request()

        active = self.task_manager.get_active_task()
        if active is not None:
            if active.status in ("blocked", "cancelled"):
                self.set_state(AssistantState.IDLE)
                self.input_bar.set_busy(False)
                if final_summary:
                    active.transcript = final_summary
                    self.transcript_card.set_transcript(final_summary, speaker="Friday")
                self._sync_task_views()
                return

            new_status = "failed" if final_summary.lower().startswith("error:") else (
                active.status if active.status in ("done", "failed") else "done"
            )
            update_payload: Dict[str, Any] = {
                "status": new_status,
                "phase": "failed" if new_status == "failed" else "completed",
                "progress_pct": 100.0 if new_status == "done" else active.progress_pct,
            }
            if final_summary:
                update_payload["transcript"] = final_summary
            self.task_manager.update_active_from_payload(update_payload)
            if final_summary:
                self.transcript_card.set_transcript(final_summary, speaker="Friday")

        self.set_state(AssistantState.SPEAKING)
        self.input_bar.set_busy(False)
        self._idle_reset_timer.start(4500)

    def _return_to_idle_after_reply(self) -> None:
        if self.wave.state == AssistantState.SPEAKING:
            self.set_state(AssistantState.IDLE)

    # ------------------------------------------------------------------
    # Child Widget Signal Handlers
    # ------------------------------------------------------------------

    def _sync_task_views(self) -> None:
        tabs = self.task_manager.list_tabs()
        active = self.task_manager.get_active_task()
        active_id = active.task_id if active else None

        self.task_tabs.set_tasks(tabs, active_id)
        # Keep the reference's clean orb -> Current Task silhouette unless multiple or pinned tasks exist
        show_tab_strip = len(tabs) > 1 or any(t.is_pinned for t in tabs)
        self.task_tabs.setVisible(show_tab_strip)
        self.current_task_card.set_task(active)
        self.harness_card.set_task(active)
        self.harness_card.set_history(tabs)

        if active is not None and (active.subtasks or active.tool_steps or active.transcript):
            elapsed_s = float(getattr(active, "elapsed_s", 0.0) or 0.0)
            if elapsed_s <= 0.0 and active.tool_steps:
                elapsed_s = sum(max(0.0, s.duration_s) for s in active.tool_steps)
            self.transcript_card.set_task_summary(
                active.status,
                elapsed_s=elapsed_s,
                step_count=len(active.tool_steps),
            )
        else:
            self.transcript_card.set_task_summary("", 0.0, 0)

        if active is not None and active.transcript:
            self.transcript_card.set_transcript(active.transcript, speaker="Friday")
        elif self.body_text:
            self.transcript_card.set_transcript(self.body_text, speaker="Friday")
        else:
            self.transcript_card.set_transcript(self.header_text, speaker="Friday")

        self.update()

    def _on_active_task_changed(self, _task_id: str) -> None:
        self._sync_task_views()

    def _on_task_updated(self, _task_id: str) -> None:
        self._sync_task_views()

    def _on_new_task_requested(self) -> None:
        self.task_manager.create_task("", title="")
        self.clear_harness()
        self.input_bar.focus_input()

    def _on_current_pin_toggled(self) -> None:
        active = self.task_manager.get_active_task()
        if active is not None:
            self.task_manager.toggle_pin(active.task_id)

    def _on_rerun_task_requested(self, task_id: str) -> None:
        task = self.task_manager.get_task(task_id)
        if task is not None and task.user_query:
            self.handle_external_query(task.user_query)

    def _on_input_text_changed(self, text: str) -> None:
        self.input_mode = bool(text) or self.text_input.hasFocus()

    def _on_language_selected(self, lang: str) -> None:
        self.config_manager.update(language=lang)
        self._apply_localization()

    def _on_dock_mode_selected(self, mode: str) -> None:
        if mode == "right":
            if not self._collapsed and self.config.dock_mode == "floating" and self.width() > 0 and self.height() > 0:
                self._floating_rect = QRect(self.geometry())
            self.config_manager.update(dock_mode="right")
            self.snap_to_right(persist=False)
        else:
            self.config_manager.update(dock_mode=mode)
            if not self._collapsed and self._floating_rect is not None and not self._floating_rect.isEmpty():
                target = self._clamp_floating_rect(self._floating_rect, self._available_screen_rect())
                self.setGeometry(target)
                self._expanded_rect = QRect(target)
            self._sync_root_margins()
            self._layout_header_rects()
            self.update()

    def _on_opacity_changed(self, opacity: float) -> None:
        self.config_manager.update(glass_opacity=opacity)
        self._apply_theme_tokens()

    def _on_hud_toggled(self, enabled: bool) -> None:
        self.config_manager.update(hud_enabled=enabled)
        if not enabled:
            self.action_hud.hide_hud()
        self._end_stealth_hide(activate=False)

    def _toggle_listening(self) -> None:
        if self.wave.state in (AssistantState.THINKING, AssistantState.SPEAKING):
            return
        self.wave.pulse_energy(2.4)
        if self.wave.state == AssistantState.IDLE:
            self.set_state(AssistantState.LISTENING)
        else:
            self.set_state(AssistantState.IDLE)

    def _toggle_settings_popover(self) -> None:
        if self._collapsed:
            self.set_collapsed(False, animate=False)
        self.settings_popover.sync_from_config(self.config)
        self.settings_popover.set_diagnostics(
            "D-Bus / Socket",
            "Omni-2B",
            self.audio_worker is not None,
        )
        self._layout_header_rects()
        self.settings_popover.toggle_animated(self._gear_rect.toRect())
        self.settings_popover.raise_()

    # ------------------------------------------------------------------
    # 60 FPS Animation Loop
    # ------------------------------------------------------------------

    def on_animation_tick(self) -> None:
        now = time.perf_counter()
        dt = now - self.last_frame_time
        self.last_frame_time = now
        if dt > 0.1 or dt <= 0.0:
            dt = 0.016

        self.wave.update(dt)
        self._status_pulse_phase = (self._status_pulse_phase + dt * 3.8) % (2.0 * math.pi)

        if not self._collapsed:
            self.task_tabs.tick(dt)
            self.current_task_card.tick(dt)
            self.harness_card.tick(dt)
            self.transcript_card.tick(dt)
            self.approval_card.tick(dt)
            self.input_bar.tick(dt)

        self.update()

    # ------------------------------------------------------------------
    # Hit Testing & Geometry Helpers
    # ------------------------------------------------------------------

    def _layout_header_rects(self) -> None:
        content_left = float(self._content_left_offset())
        w = float(self.width())
        canvas_w = max(40.0, w - content_left)

        gear_size = 28.0
        gear_top = (self.HEADER_HEIGHT - gear_size) * 0.5
        self._gear_rect = QRectF(w - 38.0, gear_top, gear_size, gear_size)
        self._collapse_rect = QRectF()
        self._close_rect = QRectF()

        hero_size = 136.0
        self._hero_wave_rect = QRectF(
            content_left + (canvas_w - hero_size) * 0.5,
            float(self.HEADER_HEIGHT) + (float(self.HERO_STAGE_HEIGHT) - hero_size) * 0.5,
            hero_size,
            hero_size,
        )

    def is_close_button_hit(self, pos: QPoint) -> bool:
        return not self._collapsed and self._close_rect.contains(QPointF(pos))

    def is_wave_hit(self, pos: QPoint) -> bool:
        if self._collapsed:
            return QRectF(10.0, 8.0, 44.0, 44.0).contains(QPointF(pos))
        c = self._hero_wave_rect.center()
        dx = pos.x() - c.x()
        dy = pos.y() - c.y()
        hit_r = 62.0
        return (dx * dx + dy * dy) <= (hit_r * hit_r)

    def _header_btn_at(self, pos: QPoint) -> str:
        if self._collapsed:
            return ""
        pt = QPointF(pos)
        if self._close_rect.contains(pt):
            return "close"
        if self._collapse_rect.contains(pt):
            return "collapse"
        if self._gear_rect.contains(pt):
            return "gear"
        return ""

    # ------------------------------------------------------------------
    # Mouse, Keyboard, Context Menu & Lifecycle Events
    # ------------------------------------------------------------------

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_screen_watchers()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if not self._collapsed and self.config.dock_mode == "floating" and self._geom_anim is None:
            self._floating_rect = QRect(self.geometry())
        self._layout_header_rects()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return

        pos = event.position().toPoint()

        if self._collapsed:
            self._is_dragging = True
            self._drag_moved = False
            self._drag_press_global = event.globalPosition().toPoint()
            self._drag_pos = self._drag_press_global - self.frameGeometry().topLeft()
            event.accept()
            return

        if self.settings_popover.isVisible():
            if not self.settings_popover.geometry().contains(pos) and not self._gear_rect.contains(QPointF(pos)):
                self.settings_popover.hide_animated()

        btn = self._header_btn_at(pos)
        if btn == "close":
            self.hide()
            return
        if btn == "collapse":
            self.toggle_collapsed()
            return
        if btn == "gear":
            self._toggle_settings_popover()
            return

        if self.is_wave_hit(pos):
            self._toggle_listening()
            return

        # Allow window drag from header / top hero zone outside controls
        if pos.y() <= self.TOP_SECTION_HEIGHT:
            platform_name = ""
            try:
                platform_name = QGuiApplication.platformName().lower()
            except Exception:
                pass
            if "wayland" in platform_name and self.windowHandle():
                if self.windowHandle().startSystemMove():
                    self.config_manager.update(dock_mode="floating")
                    event.accept()
                    return

            self._is_dragging = True
            self._drag_moved = False
            self._drag_press_global = event.globalPosition().toPoint()
            self._drag_pos = self._drag_press_global - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._is_dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            global_pt = event.globalPosition().toPoint()
            if (global_pt - self._drag_press_global).manhattanLength() >= 4:
                self._drag_moved = True
                self.move(global_pt - self._drag_pos)
            event.accept()
            return

        pos = event.position().toPoint()
        if self._collapsed:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            c = QPointF(32.0, 30.0)
            dist = math.hypot(pos.x() - c.x(), pos.y() - c.y())
            if dist < 36.0:
                self.wave.set_pointer(math.atan2(pos.y() - c.y(), pos.x() - c.x()), min(dist / 20.0, 1.5), True)
            else:
                self.wave.set_pointer(0.0, 0.0, False)
            return

        btn = self._header_btn_at(pos)
        wave_hov = self.is_wave_hit(pos)
        if btn != self._hovered_btn or wave_hov != self._is_wave_hovered:
            self._hovered_btn = btn
            self._is_wave_hovered = wave_hov
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if (btn or wave_hov)
                else Qt.CursorShape.ArrowCursor
            )
            self.update()

        c = self._hero_wave_rect.center()
        dx = pos.x() - c.x()
        dy = pos.y() - c.y()
        dist = math.hypot(dx, dy)
        if dist < 74.0:
            self.wave.set_pointer(math.atan2(dy, dx), min(dist / 42.0, 1.5), True)
        else:
            self.wave.set_pointer(0.0, 0.0, False)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return

        was_dragging = self._is_dragging
        moved = self._drag_moved
        self._is_dragging = False
        self._drag_moved = False

        if self._collapsed:
            if was_dragging and not moved:
                self.set_collapsed(False, animate=True)
            elif moved:
                self.config_manager.update(
                    dock_mode="floating",
                    floating_x=self.x(),
                    floating_y=self.y(),
                )
            event.accept()
            return

        if was_dragging and moved:
            self._expanded_rect = QRect(self.geometry())
            self._floating_rect = QRect(self._expanded_rect)
            self.config_manager.update(
                dock_mode="floating",
                floating_x=self.x(),
                floating_y=self.y(),
            )
            event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        input_focused = self.text_input.hasFocus()

        if (mods & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_Comma:
            self._toggle_settings_popover()
            return

        if key == Qt.Key.Key_Escape:
            if self.approval_card.isVisible():
                self.approval_card.trigger_deny()
            elif self.settings_popover.isVisible():
                self.settings_popover.hide_animated()
            elif input_focused or self.input_mode:
                self.input_mode = False
                self.text_input.clearFocus()
                self.setFocus()
            else:
                self.hide()
            return

        if not input_focused and not self.input_mode:
            if key == Qt.Key.Key_Space:
                self._toggle_listening()
                return
            if key == Qt.Key.Key_T:
                self.focus_input()
                return
            if key in (Qt.Key.Key_1, Qt.Key.Key_2, Qt.Key.Key_3, Qt.Key.Key_4):
                self.set_wave_style(key - Qt.Key.Key_0)
                return
            if key == Qt.Key.Key_W:
                self.set_wave_style((int(self.wave.style) % 4) + 1)
                return

        super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #141414;
                color: #EDEDED;
                border: 1px solid #262626;
                border-radius: 8px;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 14px;
                border-radius: 5px;
            }
            QMenu::item:selected {
                background-color: #202020;
            }
            QMenu::separator {
                height: 1px;
                background: #1F1F1F;
                margin: 4px 6px;
            }
            """
        )

        waves = [
            (1, "1. Whisper Filaments (Text)"),
            (2, "2. Chromatic Ribbon (Vision)"),
            (3, "3. Harmonic Resonant (Audio - Default)"),
            (4, "4. Multi-Harmonic Braided (Omni)"),
        ]
        for idx, name in waves:
            prefix = "* " if int(self.wave.style) == idx else "  "
            action = menu.addAction(f"{prefix}{name}")
            action.triggered.connect(lambda _checked=False, s=idx: self.set_wave_style(s))

        menu.addSeparator()
        collapse_label = "Expand Sidebar" if self._collapsed else "Collapse to Pill"
        act_collapse = menu.addAction(collapse_label)
        act_collapse.triggered.connect(self.toggle_collapsed)

        act_snap = menu.addAction(self._strings.get("settings_snap_right", "Snap to Right"))
        act_snap.triggered.connect(lambda: self.snap_to_right(persist=True))

        act_settings = menu.addAction(self._strings.get("settings_title", "Interface Settings"))
        act_settings.triggered.connect(self._toggle_settings_popover)

        menu.exec(event.globalPos())

    def closeEvent(self, event) -> None:
        event.ignore()
        self._stealth_hidden = False
        self._stealth_was_visible = False
        self.cancel_pending_approval()
        self.action_hud.hide_hud()
        self.hide()

    def leaveEvent(self, event) -> None:
        if self._hovered_btn or self._is_wave_hovered:
            self._hovered_btn = ""
            self._is_wave_hovered = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        self.wave.set_pointer(0.0, 0.0, False)
        super().leaveEvent(event)

    # ------------------------------------------------------------------
    # Painting (OLED Monochrome Docked Sidebar & Collapsed Orb Pill)
    # ------------------------------------------------------------------

    def _current_status_color(self) -> QColor:
        return self._tokens.get("status_online", QColor(74, 222, 128))

    def _current_status_label(self) -> str:
        active = self.task_manager.get_active_task()
        if (
            self.wave.state == AssistantState.IDLE
            and active is not None
            and active.status in ("running", "active", "working")
        ):
            return self._strings.get("status_working", "Working")
        return self._strings.get(self._status_key, "Online")

    def _draw_status_dot(self, p: QPainter, cx: float, cy: float, color: QColor) -> None:
        dot_col = QColor(color)
        if self.wave.state != AssistantState.IDLE:
            pulse = 0.5 + 0.5 * math.sin(self._status_pulse_phase)
            dot_col.setAlpha(int(round(195 + 60 * pulse)))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot_col)
        p.drawEllipse(QPointF(cx, cy), 3.0, 3.0)

    def _draw_glass_shell(self, p: QPainter, rect: QRectF, radius: float) -> None:
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        p.fillPath(path, self._tokens.get("bg_canvas", self._tokens["bg_top"]))
        p.setPen(QPen(self._tokens["border"], 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    def _draw_docked_shell(self, p: QPainter) -> None:
        w = float(self.width())
        h = float(self.height())
        if self.config.dock_mode == "right":
            p.fillRect(QRectF(0.0, 0.0, w, h), self._tokens.get("bg_canvas", self._tokens["bg_top"]))
            gutter = self._tokens.get("bg_gutter", QColor(10, 10, 10))
            divider = self._tokens.get("border", QColor(38, 38, 38))
            p.fillRect(QRectF(0.0, 0.0, 2.0, h), gutter)
            p.fillRect(QRectF(2.0, 0.0, 1.0, h), divider)
            p.fillRect(QRectF(3.0, 0.0, 2.0, h), gutter)
        else:
            panel_rect = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))
            self._draw_glass_shell(p, panel_rect, self.PANEL_RADIUS)

    def _draw_header_button_bg(self, p: QPainter, rect: QRectF, hovered: bool) -> None:
        if hovered:
            p.setBrush(self._tokens["card_hover_bg"])
            p.setPen(QPen(self._tokens["card_border"], 1.0))
            p.drawRoundedRect(rect, 6.0, 6.0)

    def _draw_gear_icon(self, p: QPainter, rect: QRectF, color: QColor) -> None:
        cx, cy = rect.center().x(), rect.center().y()
        pen = QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # 16px stroke-based cogwheel silhouette
        cog = QPainterPath()
        r_in = 5.0
        r_out = 7.2
        teeth = 8
        for i in range(teeth):
            a = i * (2.0 * math.pi / teeth)
            pts = (
                (a - 0.24, r_in),
                (a - 0.13, r_out),
                (a + 0.13, r_out),
                (a + 0.24, r_in),
            )
            for ang, rad in pts:
                px = cx + math.cos(ang) * rad
                py = cy + math.sin(ang) * rad
                if i == 0 and ang == pts[0][0]:
                    cog.moveTo(px, py)
                else:
                    cog.lineTo(px, py)
        cog.closeSubpath()
        p.drawPath(cog)
        p.drawEllipse(QPointF(cx, cy), 2.2, 2.2)

    def _draw_collapse_icon(self, p: QPainter, rect: QRectF, color: QColor) -> None:
        cx, cy = rect.center().x(), rect.center().y()
        p.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        chev = QPainterPath()
        chev.moveTo(cx - 3.8, cy - 3.2)
        chev.lineTo(cx - 0.3, cy)
        chev.lineTo(cx - 3.8, cy + 3.2)
        p.drawPath(chev)
        p.drawLine(QPointF(cx + 2.8, cy - 4.0), QPointF(cx + 2.8, cy + 4.0))

    def _draw_close_icon(self, p: QPainter, rect: QRectF, color: QColor) -> None:
        cx, cy = rect.center().x(), rect.center().y()
        p.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        d = 3.5
        p.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
        p.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))

    def _paint_header_and_hero(self, p: QPainter) -> None:
        self._layout_header_rects()

        content_left = float(self._content_left_offset())
        w = float(self.width())
        header_h = float(self.HEADER_HEIGHT)

        # Full-bleed 1px bottom border (#1F1F1F)
        border_header = self._tokens.get("border_header", QColor(31, 31, 31))
        p.setPen(QPen(border_header, 1.0))
        p.drawLine(QPointF(content_left, header_h - 0.5), QPointF(w, header_h - 0.5))

        # 1. Left: uppercase wordmark anchored flush-left in #E5E5E5
        brand = self._strings.get("brand", "FRIDAY.AI").upper()
        p.setFont(self._brand_font)
        p.setPen(self._tokens.get("text_wordmark", QColor(229, 229, 229)))
        p.drawText(
            QRectF(content_left + 16.0, 0.0, max(80.0, w - content_left - 150.0), header_h),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            brand,
        )

        # 2. Right cluster: 6px #4ADE80 dot + 12px status label + 16px gear icon
        hov_gear = self._hovered_btn == "gear"
        self._draw_header_button_bg(p, self._gear_rect, hov_gear)
        gear_color = (
            self._tokens.get("text_wordmark", QColor(229, 229, 229))
            if hov_gear
            else self._tokens.get("icon_muted", QColor(115, 115, 115))
        )
        self._draw_gear_icon(p, self._gear_rect, gear_color)

        gear_icon_left = self._gear_rect.center().x() - 8.0
        status_right = gear_icon_left - 14.0
        status_color = self._current_status_color()
        status_label = self._current_status_label()

        p.setFont(self._status_font)
        fm_status = QFontMetricsF(self._status_font)
        label_w = min(92.0, fm_status.horizontalAdvance(status_label) + 2.0)
        label_left = status_right - label_w
        dot_cx = label_left - 9.0

        self._draw_status_dot(p, dot_cx, header_h * 0.5, status_color)

        status_ink = (
            self._tokens.get("text_body", QColor(212, 212, 212))
            if self.wave.state != AssistantState.IDLE
            else self._tokens.get("text_status", QColor(163, 163, 163))
        )
        elided_status = fm_status.elidedText(status_label, Qt.TextElideMode.ElideRight, label_w)
        p.setPen(status_ink)
        p.drawText(
            QRectF(label_left, 0.0, label_w, header_h),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            elided_status,
        )

        # 3. Hero AcousticWave orb centered in #0D0D0D stage
        p.save()
        p.setClipRect(QRectF(content_left, header_h, max(1.0, w - content_left), float(self.HERO_STAGE_HEIGHT)))
        self.wave.render_in_rect(p, self._hero_wave_rect, hero_mode=True)
        p.restore()

    def _paint_collapsed_pill(self, p: QPainter) -> None:
        pill_rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        self._draw_glass_shell(p, pill_rect, self.PILL_RADIUS)

        # The compact orb shares the selected synth wave with the sidebar.
        orb_rect = QRectF(10.0, (self.height() - 44.0) * 0.5, 44.0, 44.0)
        self.wave.render_in_rect(
            p, orb_rect, light_surface=not self.theme_bridge.is_dark, reduced_motion=self.config.reduced_motion,
        )

        text_x = 60.0
        text_w = max(20.0, self.width() - text_x - 14.0)

        # Top row: FRIDAY.AI + #4ADE80 telemetry dot
        brand = self._strings.get("brand", "FRIDAY.AI").upper()
        p.setFont(self._pill_title_font)
        p.setPen(self._tokens.get("text_wordmark", QColor(229, 229, 229)))
        title_rect = QRectF(text_x, 12.0, text_w - 14.0, 18.0)
        p.drawText(title_rect, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), brand)

        status_color = self._current_status_color()
        self._draw_status_dot(p, self.width() - 18.0, 21.0, status_color)

        # Bottom row: active task % if running, otherwise status text
        active = self.task_manager.get_active_task()
        status_label = self._current_status_label()
        if active is not None and active.status in ("running", "active", "working"):
            pct = int(round(max(0.0, min(100.0, active.progress_pct))))
            sub_text = f"{status_label} {pct}%"
        else:
            sub_text = status_label

        p.setFont(self._pill_sub_font)
        p.setPen(self._tokens.get("text_secondary", QColor(142, 142, 142)))
        fm_sub = QFontMetricsF(self._pill_sub_font)
        elided_sub = fm_sub.elidedText(sub_text, Qt.TextElideMode.ElideRight, text_w)
        p.drawText(
            QRectF(text_x, 30.0, text_w, 18.0),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            elided_sub,
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        if self._collapsed:
            self._paint_collapsed_pill(painter)
            return

        self._draw_docked_shell(painter)
        self._paint_header_and_hero(painter)

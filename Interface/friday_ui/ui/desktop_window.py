"""Production Friday desktop window backed by the shared agent controller."""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from PyQt6.QtCore import QEvent, QLocale, QRect, Qt, QTimer, QUrl, pyqtSignal, pyqtSlot
    from PyQt6.QtGui import QDesktopServices
    from PyQt6.QtWidgets import QFileDialog, QMenu, QSizeGrip, QWidget
except ImportError:
    from PySide6.QtCore import QEvent, QLocale, QRect, Qt, QTimer, QUrl, Signal as pyqtSignal, Slot as pyqtSlot
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QFileDialog, QMenu, QSizeGrip, QWidget

from ..core.config import ConfigManager
from ..core.conversation_history import (
    Conversation, Exchange, MAX_CONVERSATIONS, MAX_TURNS, TERMINAL_STATUSES,
    format_relative_time, load_history, save_history,
)
from ..core.native_response import visible_reply
from ..core.request_context import (
    ATTACHMENT_EXTENSIONS,
    probe_screen_capture_permission,
    screen_capture_unavailable_reason,
)
from ..core.runtime_bridge import RuntimeBridge
from ..core.state import AssistantState
from ..core.task_model import ApprovalRequest, TaskSession, _sanitize_stream_text
from ..core.workers import HarnessExecutionWorker
from ..core.xdg import XDGPaths
from .acoustic_wave import WAVE_STYLE_NAMES
from .assistant_window import AssistantWindow
from .desktop_view import ApprovalView, DesktopView, HistoryEntry, MessageView, StepView, TaskView
from .friday_mode import FridayModeController
from friday_harness.runtime.flags import resolve_runtime_engine

_RUNNING_STATUSES = frozenset({"active", "running", "working"})
_STEP_STATES = {"active": "current", "running": "current", "blocked": "failed"}
_DISPLAY_STATUSES = {
    "done": "Completed", "failed": "Failed", "blocked": "Blocked",
    "cancelled": "Stopped", "interrupted": "Interrupted",
}
_DOWNLOADS_PROMPT = (
    "List the invoice files in my Downloads folder and suggest which files belong together. "
    "Only read file names. Do not move, rename, create, or delete any files."
)


class _InvisibleSizeGrip(QSizeGrip):
    def paintEvent(self, _event) -> None:
        """Keep native corner resizing without drawing a handle over the footer."""


class _ResizeEdge(QWidget):
    """Invisible perimeter strip/corner for native multi-edge window resizing."""

    def __init__(self, parent: QWidget, edges: Qt.Edge, cursor: Qt.CursorShape) -> None:
        super().__init__(parent)
        self._edges = edges
        self._manual_drag = False
        self._drag_origin = None
        self._start_geo = None
        self.setCursor(cursor)
        self.setMouseTracking(True)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        win = self.window()
        handle = win.windowHandle()
        if handle is not None and hasattr(handle, "startSystemResize"):
            if handle.startSystemResize(self._edges):
                event.accept()
                return
        # Fallback manual resize for platforms without startSystemResize
        self._manual_drag = True
        self._drag_origin = event.globalPosition().toPoint()
        self._start_geo = win.geometry()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._manual_drag or self._drag_origin is None or self._start_geo is None:
            super().mouseMoveEvent(event)
            return
        delta = event.globalPosition().toPoint() - self._drag_origin
        geo = self._start_geo
        win = self.window()
        min_w = max(320, win.minimumWidth())
        min_h = max(360, win.minimumHeight())
        left, top, right, bottom = geo.left(), geo.top(), geo.right(), geo.bottom()
        if self._edges & Qt.Edge.LeftEdge:
            left = min(right - min_w + 1, left + delta.x())
        if self._edges & Qt.Edge.RightEdge:
            right = max(left + min_w - 1, right + delta.x())
        if self._edges & Qt.Edge.TopEdge:
            top = min(bottom - min_h + 1, top + delta.y())
        if self._edges & Qt.Edge.BottomEdge:
            bottom = max(top + min_h - 1, bottom + delta.y())
        win.setGeometry(left, top, right - left + 1, bottom - top + 1)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if self._manual_drag and event.button() == Qt.MouseButton.LeftButton:
            self._manual_drag = False
            self._drag_origin = None
            self._start_geo = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


class DesktopAssistantWindow(AssistantWindow):
    """Own the conversation surface while sharing the agent, IPC, and pill lifecycle."""

    SIDEBAR_WIDTH = DesktopView.SIDEBAR_WIDTH
    LEFT_SEAM_WIDTH = 0
    _screen_probe_done = pyqtSignal(bool, str, bool)
    _permissions_report_done = pyqtSignal(object)
    _permissions_fix_done = pyqtSignal(bool, str)

    def __init__(
        self,
        parent: QWidget | None = None,
        config_manager: ConfigManager | None = None,
        history_path: Path | None = None,
        runtime_bridge: RuntimeBridge | None = None,
    ) -> None:
        self.desktop: DesktopView | None = None
        self._runtime_bridge: RuntimeBridge | None = None
        self._owns_runtime_bridge: bool = False
        self._runtime_bridge_slots: list[tuple[Any, Any]] = []
        self._runtime_active_task_id: str | None = None
        self._runtime_stream_buffer: str = ""
        self._friday_mode_task_ids: set[str] = set()
        self._friday_active_task_id: str | None = None
        self._friday_stream_buffer: str = ""
        self._friday_stopped_task: str | None = None
        self._friday_audio_io_mode: str = "stt_fallback"
        self._friday_has_active_aec: bool = False
        self._friday_native_audio_active: bool = False
        self._runtime_recovered: list[dict[str, Any]] = []
        self._runtime_degraded: list[dict[str, Any]] = []
        self._resize_grip: QSizeGrip | None = None
        self._resize_edges: dict[str, _ResizeEdge] = {}
        super().__init__(parent, config_manager)
        self.setWindowTitle("Friday")
        if runtime_bridge is not None:
            self.set_runtime_bridge(runtime_bridge)
        self.setMinimumSize(1, 1)

        self._history_path = (
            Path(history_path) if history_path is not None
            else XDGPaths.get_state_dir() / "conversations.json"
        )
        self._conversations = load_history(self._history_path)
        self._conversation_id: str | None = None
        self._task_owners: dict[str, tuple[Conversation, Exchange]] = {}
        self._deleted_task_ids: set[str] = set()
        self._history_dirty = False
        self._history_visible = False
        self._attachments: tuple[str, ...] = ()
        self._share_screen = False
        self._voice_draft = False
        self._speech_engine = None
        self._standalone_text = ""
        self._next_turn: Exchange | None = None
        self._stopped_task: str | None = None
        self._approval_owner: str | None = None
        self._approval_id: str | None = None
        self._approval_deadline = 0.0
        self._desktop_theme: str | None = None
        self._history_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="FridayHistory")
        self._write_future = None
        self._shutting_down = False
        self._telemetry_collector = None
        self._telemetry_client = None
        try:
            from friday_harness.telemetry import (
                RuntimeTelemetryCollector,
                TelemetryClient,
                TelemetryConfig,
            )

            self._telemetry_collector = RuntimeTelemetryCollector(tool_profile="core")
            cfg = self.config
            t_cfg = TelemetryConfig(
                endpoint=getattr(cfg, "telemetry_endpoint", ""),
                share_crashes=bool(getattr(cfg, "telemetry_share_crashes", False)),
                share_usage=bool(getattr(cfg, "telemetry_share_usage", False)),
                share_conversations=bool(getattr(cfg, "telemetry_share_conversations", False)),
                install_id=getattr(cfg, "telemetry_install_id", ""),
            )

            def _persist_install_id(new_id: str) -> None:
                try:
                    self.config_manager.update(telemetry_install_id=new_id)
                except Exception:
                    pass

            self._telemetry_client = TelemetryClient(
                t_cfg, on_install_id_generated=_persist_install_id
            )
        except Exception:
            self._telemetry_collector = None
            self._telemetry_client = None

        self._friday_mode_user_paused = False
        self._friday_mode_recent_highlight = False
        self._friday_capture_error_retries = 0
        self._friday_mode = FridayModeController(
            wave=self.wave,
            hud_overlay=getattr(self, "action_hud", None),
            on_unattended_disabled=self._on_friday_mode_ui_failed,
            telemetry_collector=self._telemetry_collector,
        )

        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(24)
        self._render_timer.timeout.connect(self._render_conversation)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(300)
        self._save_timer.timeout.connect(self._persist_history)
        self._approval_timeout = QTimer(self)
        self._approval_timeout.setSingleShot(True)
        self._approval_timeout.timeout.connect(self._expire_approval)
        self._position_save_timer = QTimer(self)
        self._position_save_timer.setSingleShot(True)
        self._position_save_timer.setInterval(350)
        self._position_save_timer.timeout.connect(self._save_window_position)
        self._probe_timer = QTimer(self)
        self._probe_timer.setSingleShot(True)
        self._probe_timer.setInterval(250)
        self._probe_timer.timeout.connect(lambda: self._verify_screen_permission_async(silent_on_ok=True))

        # Keep the old controls for legacy controller methods and IPC, off the
        # native layout and out of the focus chain.
        for legacy in (self._top_spacer, self._body_widget):
            self._root_layout.removeWidget(legacy)
            legacy.hide()
        self.desktop = DesktopView(self, wave=self.wave)
        self._root_layout.addWidget(self.desktop, 1)
        self.desktop.setVisible(not self.is_collapsed)
        self._resize_grip = _InvisibleSizeGrip(self)
        self._resize_grip.setAccessibleName(self.tr("Resize floating sidebar"))
        self._resize_edges = {
            "left": _ResizeEdge(self, Qt.Edge.LeftEdge, Qt.CursorShape.SizeHorCursor),
            "right": _ResizeEdge(self, Qt.Edge.RightEdge, Qt.CursorShape.SizeHorCursor),
            "top": _ResizeEdge(self, Qt.Edge.TopEdge, Qt.CursorShape.SizeVerCursor),
            "bottom": _ResizeEdge(self, Qt.Edge.BottomEdge, Qt.CursorShape.SizeVerCursor),
            "top_left": _ResizeEdge(self, Qt.Edge.TopEdge | Qt.Edge.LeftEdge, Qt.CursorShape.SizeFDiagCursor),
            "top_right": _ResizeEdge(self, Qt.Edge.TopEdge | Qt.Edge.RightEdge, Qt.CursorShape.SizeBDiagCursor),
            "bottom_left": _ResizeEdge(self, Qt.Edge.BottomEdge | Qt.Edge.LeftEdge, Qt.CursorShape.SizeBDiagCursor),
            "bottom_right": _ResizeEdge(self, Qt.Edge.BottomEdge | Qt.Edge.RightEdge, Qt.CursorShape.SizeFDiagCursor),
        }
        self._position_resize_grip()
        self._sync_resize_grip()
        self._connect_desktop()
        self._screen_probe_done.connect(self._on_screen_probe_done)
        self._permissions_report_done.connect(self._on_permissions_report_done)
        self._permissions_fix_done.connect(self._on_permissions_fix_done)
        self._sync_desktop_preferences()
        if self.config.screen_context_always_on and self._screen_context_available:
            self._set_screen_sharing(True)
            self._probe_timer.start()
        self._refresh_permissions_async()
        self._render_conversation()
        self._update_pill_animation()

        header = self.desktop.findChild(QWidget, "desktopHeader")
        header.installEventFilter(self)

    def _connect_desktop(self) -> None:
        view = self.desktop
        view.new_requested.connect(self._new_conversation)
        view.history_requested.connect(self._toggle_history)
        view.back_requested.connect(self._toggle_history)
        view.conversation_requested.connect(self._open_conversation)
        view.conversation_delete_requested.connect(self._delete_conversation)
        view.close_requested.connect(self.close)
        view.voice_requested.connect(self._request_voice)
        view.attachment_requested.connect(self._select_attachments)
        view.attachment_removed.connect(self._remove_attachment)
        view.screen_changed.connect(self._set_screen_sharing)
        view.setting_changed.connect(self._update_preference)
        view.screen_permission_check_requested.connect(
            lambda: self._verify_screen_permission_async(silent_on_ok=False)
        )
        view.permissions_refresh_requested.connect(self._refresh_permissions_async)
        view.permission_action_requested.connect(self._handle_permission_action)
        view.permissions_banner_dismissed.connect(self._dismiss_permissions_banner)
        view.open_logs_folder_requested.connect(self._open_logs_folder)
        view.submitted.connect(self._submit)
        view.stop_requested.connect(self.cancel_active_task)
        view.suggestion_requested.connect(self._suggestion)
        view.approval_decided.connect(self._resolve_active_approval)
        view.task_action.connect(self._task_action)
        view.friday_mode_requested.connect(self.toggle_friday_mode)

    @property
    def is_friday_mode(self) -> bool:
        return self._friday_mode.active

    @property
    def friday_mode_controller(self) -> FridayModeController:
        return self._friday_mode

    def _on_friday_mode_ui_failed(self, _reason: str) -> None:
        # Disable unattended execution immediately if control UI/HUD fails
        if self._harness_worker is not None and hasattr(self._harness_worker, "cancel"):
            try:
                self._harness_worker.cancel()
            except Exception:
                pass

    def _is_friday_task(self, task_id: str | None) -> bool:
        tid = str(task_id or "").strip()
        return bool(tid and tid in self._friday_mode_task_ids)

    def enter_friday_mode(self) -> bool:
        """Switch from Docked Sidebar to Detached Friday Mode with an isolated session."""
        ok = self._friday_mode.enter(reduced_motion=bool(self.config.reduced_motion))
        if not ok:
            return False
        self._friday_mode_user_paused = False
        self._friday_mode_recent_highlight = False
        self._friday_capture_error_retries = 0
        self._friday_stream_buffer = ""
        self._friday_stopped_task = None
        if self.audio_worker is not None:
            if hasattr(self.audio_worker, "set_continuous_mode"):
                self.audio_worker.set_continuous_mode(True)
            if hasattr(self.audio_worker, "preload_async"):
                self.audio_worker.preload_async()
        pill = self._friday_mode.pill
        if pill is not None and not getattr(pill, "_desktop_wired", False):
            pill.expand_sidebar_requested.connect(self.exit_friday_mode)
            pill.voice_barge_in_requested.connect(self._on_friday_mode_orb_clicked)
            pill.emergency_stop_requested.connect(self._on_friday_mode_emergency_stop)
            pill.resume_requested.connect(self._on_friday_mode_resume)
            pill.approval_decided.connect(self._resolve_active_approval)
            pill._desktop_wired = True  # type: ignore[attr-defined]
        if pill is not None and self._approval_id is not None:
            pill.show_approval(self._approval_id, self.tr("Action requires your approval"))
        if not self._is_running():
            # Always start Friday Mode actively listening (mic on + Listening pill + Pause button).
            self.set_state(AssistantState.LISTENING)
        self._notify_runtime_friday_output_mode(self.config.friday_output_mode)
        self._notify_runtime_ui_mode("friday_mode")
        self.hide()
        return True

    def exit_friday_mode(self) -> None:
        """Return from Detached Friday Mode to Docked Sidebar without leaking Friday Mode turns."""
        self._friday_mode_user_paused = False
        self._friday_mode_recent_highlight = False
        self._friday_stream_buffer = ""
        self._idle_reset_timer.stop()
        self._stop_speech()
        self.action_hud.hide_hud()

        if self._approval_id is not None and (
            self._is_friday_task(self._approval_owner) or self._approval_owner is None
        ):
            self.cancel_pending_approval(self._approval_id)

        if self._friday_active_task_id is not None:
            self._friday_stopped_task = self._friday_active_task_id
            self._friday_active_task_id = None
            bridge = self._runtime_bridge
            if bridge is not None and not self._shutting_down:
                try:
                    bridge.stop("friday_mode.exit")
                except Exception:
                    pass

        if self.audio_worker is not None:
            if hasattr(self.audio_worker, "set_muted"):
                self.audio_worker.set_muted(False)
            if hasattr(self.audio_worker, "set_continuous_mode"):
                self.audio_worker.set_continuous_mode(False)
        if self.wave.state in (AssistantState.LISTENING, AssistantState.SPEAKING) or (
            self.wave.state == AssistantState.THINKING and not self._is_running()
        ):
            self.set_state(AssistantState.IDLE)
        self._friday_mode.exit()
        self.show()
        self.raise_()
        self._render_conversation()
        self._notify_runtime_ui_mode("docked")

    def _notify_runtime_ui_mode(self, ui_mode: str) -> None:
        bridge = self._runtime_bridge
        if bridge is not None and not self._shutting_down:
            try:
                bridge.set_ui_mode(ui_mode)
            except Exception:
                pass

    def _notify_runtime_friday_output_mode(self, output_mode: str) -> None:
        bridge = self._runtime_bridge
        if bridge is not None and not self._shutting_down:
            try:
                bridge.set_friday_output_mode(output_mode)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Shared persistent runtime bridge
    # ------------------------------------------------------------------

    def runtime_bridge(self) -> RuntimeBridge | None:
        return self._runtime_bridge

    def _runtime_engine(self) -> str:
        return resolve_runtime_engine(getattr(self.config, "runtime_engine", "runtime"))

    def _runtime_enabled(self) -> bool:
        return self._runtime_engine() == "runtime"

    def set_runtime_bridge(self, bridge: RuntimeBridge | None) -> None:
        """Bind this window to the shared runtime bridge (idempotent)."""
        if bridge is self._runtime_bridge:
            return
        for sig, slot in self._runtime_bridge_slots:
            try:
                sig.disconnect(slot)
            except Exception:
                pass
        if self._runtime_bridge is not None and hasattr(self._runtime_bridge, "set_capture_mute_callback"):
            try:
                self._runtime_bridge.set_capture_mute_callback(None)
            except Exception:
                pass
        self._runtime_bridge_slots = []
        self._runtime_bridge = bridge
        if bridge is None:
            return
        if hasattr(bridge, "set_capture_mute_callback") and hasattr(self, "action_hud"):
            try:
                bridge.set_capture_mute_callback(self._set_hud_capture_muted_safe)
            except Exception:
                pass
        connections = (
            (bridge.token_delta, self._on_runtime_token),
            (bridge.answer_complete, self._on_runtime_answer),
            (bridge.agent_event, self._on_runtime_agent_event),
            (bridge.approval_requested, self._on_runtime_approval_requested),
            (bridge.state_changed, self._on_runtime_state_changed),
            (bridge.degraded, self._on_runtime_degraded),
            (bridge.runtime_error, self._on_runtime_error),
            (bridge.recovered_tasks, self._on_runtime_recovered),
            (bridge.audio_chunk, self._on_runtime_audio_chunk),
        )
        for sig, slot in connections:
            try:
                sig.connect(slot)
                self._runtime_bridge_slots.append((sig, slot))
            except Exception:
                pass

    def _ensure_runtime_bridge(self) -> RuntimeBridge | None:
        if self._runtime_bridge is not None:
            return self._runtime_bridge
        if not self._runtime_enabled():
            return None
        try:
            bridge = RuntimeBridge(
                telemetry_collector=self._telemetry_collector,
                telemetry_client=self._telemetry_client,
                excluded_apps=getattr(self.config, "excluded_apps", ()),
            )
        except Exception:
            return None
        self._owns_runtime_bridge = True
        self.set_runtime_bridge(bridge)
        return bridge

    def _start_runtime_turn(self, query: str, task_id: str, exchange: Exchange) -> bool:
        bridge = self._ensure_runtime_bridge()
        if bridge is None:
            return False
        if not getattr(bridge, "is_started", False):
            try:
                bridge.start()
            except Exception:
                pass
        self._runtime_active_task_id = task_id
        self._runtime_stream_buffer = ""
        self._active_worker_task_id = task_id
        self._stopped_task = None
        self.set_state(AssistantState.THINKING)
        self.input_bar.set_busy(True)
        self.sync_task_views() if hasattr(self, "sync_task_views") else self._sync_task_views()
        metadata = {
            "task_id": task_id,
            "ui_mode": "docked",
            "include_screen": bool(getattr(exchange, "include_screen", False)),
            "attachments": list(getattr(exchange, "attachments", ()) or ()),
        }
        speech_out = bool(getattr(exchange, "speak_reply", False))
        try:
            bridge.submit_text_request(
                query,
                task_id=task_id,
                metadata=metadata,
                request_speech_out=speech_out,
            )
        except Exception:
            return False
        return True

    def _set_hud_capture_muted_safe(self, muted: bool) -> None:
        """Thread-safe HUD capture mute hook with bounded Qt ack so screenshots never race the overlay."""
        hud = getattr(self, "action_hud", None)
        if hud is None or not hasattr(hud, "set_capture_muted"):
            return
        try:
            try:
                from PyQt6.QtCore import QThread, QTimer
                from PyQt6.QtWidgets import QApplication
            except ImportError:
                from PySide6.QtCore import QThread, QTimer
                from PySide6.QtWidgets import QApplication

            app = QApplication.instance()
            if app is None or QThread.currentThread() is app.thread():
                hud.set_capture_muted(bool(muted))
                return

            done = threading.Event()

            def _apply(m: bool = bool(muted)) -> None:
                try:
                    hud.set_capture_muted(m)
                finally:
                    done.set()

            QTimer.singleShot(0, hud, _apply)
            done.wait(timeout=0.06)
        except Exception:
            # Never mutate Qt HUD widgets directly from a background worker thread.
            return

    def _submit_friday_mode(self, query: str) -> bool:
        """Submit or live-steer an isolated Friday Mode utterance without touching Docked tasks."""
        cleaned = str(query or "").strip()
        if not cleaned:
            return False
        bridge = self._ensure_runtime_bridge()
        if bridge is None:
            return False
        # If a Friday Mode loop is already running, steer it live instead of dropping the utterance!
        if self._friday_active_task_id is not None and hasattr(bridge, "steer_friday_mode"):
            try:
                if bridge.steer_friday_mode(cleaned, interrupt=True):
                    self._friday_mode_user_paused = False
                    self._friday_stream_buffer = ""
                    # Set THINKING phase before applying the two-tone caption so it isn't wiped.
                    self.set_state(AssistantState.THINKING)
                    self._friday_mode.set_action_caption("Switching", cleaned[:24])
                    return True
            except Exception:
                pass
        if self._is_running():
            return False
        if not getattr(bridge, "is_started", False):
            try:
                bridge.start()
            except Exception:
                pass
        task_id = f"friday-{uuid.uuid4().hex[:10]}"
        self._friday_mode_task_ids.add(task_id)
        self._friday_active_task_id = task_id
        self._friday_stream_buffer = ""
        self._friday_stopped_task = None
        self._idle_reset_timer.stop()
        self._stop_speech()
        self.set_state(AssistantState.THINKING)
        metadata = {
            "task_id": task_id,
            "ui_mode": "friday_mode",
        }
        speech_out = self.config.friday_output_mode != "text"
        try:
            bridge.submit_text_request(
                cleaned,
                task_id=task_id,
                metadata=metadata,
                request_speech_out=speech_out,
            )
        except Exception:
            self._friday_active_task_id = None
            return False
        return True

    def _on_runtime_token(self, token: str) -> None:
        if not token:
            return
        if self._friday_active_task_id:
            self._friday_stream_buffer += str(token)
            if not self.is_friday_mode:
                return
            visible = self._safe_reply(self._friday_stream_buffer)
            if visible:
                self._friday_mode.set_answer_text(visible, streaming=True)
            return
        if not self._runtime_active_task_id:
            return
        self._runtime_stream_buffer += str(token)
        if not self._runtime_stream_buffer.strip():
            return
        self.set_streaming_text(self._runtime_stream_buffer)

    def _handle_friday_mode_answer(self, result: dict[str, Any], *, task_id: str) -> None:
        active_id = self._friday_active_task_id
        if active_id and task_id and task_id != active_id:
            return
        if not task_id or task_id == active_id:
            self._friday_active_task_id = None
        self._friday_stream_buffer = ""

        status_raw = str(result.get("status") or "completed").strip().lower()
        explicit_stop = bool(task_id and task_id == self._friday_stopped_task)
        was_stopped = explicit_stop or (status_raw == "cancelled" and self._friday_mode_user_paused)
        error = str(result.get("error") or "").strip()
        if "invalid literal for int()" in error or "coordinate binder validation error" in error.lower() or "invalid coordinate '" in error.lower():
            error = "I couldn't aim at that target cleanly — try again."
        answer = self._safe_reply(result.get("text") or "")

        preserve_highlight = bool(self.is_friday_mode and self._friday_mode_recent_highlight)
        self._friday_mode_recent_highlight = False
        if not preserve_highlight:
            self.action_hud.hide_hud()

        if not self.is_friday_mode:
            return

        if was_stopped:
            self.set_state(AssistantState.IDLE)
            self._friday_mode.set_phase("paused")
            return

        if status_raw == "failed":
            summary = answer or error
            if summary:
                self._friday_mode.set_answer_text(summary, streaming=False)
            if self._friday_mode_user_paused:
                self.set_state(AssistantState.IDLE)
                self._friday_mode.set_phase("paused")
            else:
                self.set_state(AssistantState.LISTENING)
            return

        if answer:
            self._friday_mode.set_answer_text(answer, streaming=False)
            if self.config.friday_output_mode != "text" and not result.get("audio_chunks"):
                self._speak_reply(answer)

        if not self._friday_mode_user_paused:
            if answer:
                self.set_state(AssistantState.SPEAKING)
                delay_ms = 2400 if (self._speech_engine is not None and self.config.friday_output_mode != "text") else 650
                self._idle_reset_timer.start(delay_ms)
            else:
                self.set_state(AssistantState.LISTENING)
        else:
            self.set_state(AssistantState.IDLE)
            self._friday_mode.set_phase("paused")

    def _on_runtime_answer(self, result: dict[str, Any]) -> None:
        if not isinstance(result, dict):
            return
        raw_task_id = str(result.get("task_id") or "")
        ui_mode = str(result.get("ui_mode") or "").strip().lower()
        if ui_mode == "friday_mode" and raw_task_id:
            self._friday_mode_task_ids.add(raw_task_id)
        if (
            ui_mode == "friday_mode"
            or self._is_friday_task(raw_task_id)
            or (not raw_task_id and self._friday_active_task_id is not None and self._runtime_active_task_id is None)
        ):
            self._handle_friday_mode_answer(result, task_id=raw_task_id or self._friday_active_task_id or "")
            return
        task_id = str(raw_task_id or self._runtime_active_task_id or "")
        active_id = self._runtime_active_task_id
        if active_id and task_id and task_id != active_id:
            return
        self._runtime_active_task_id = None
        status_raw = str(result.get("status") or "completed").strip().lower()
        error = str(result.get("error") or "").strip()
        answer = self._safe_reply(result.get("text") or "")

        task = self.task_manager.resolve_task(task_id) if task_id else self.task_manager.get_active_task()
        if task is not None:
            if self.task_manager.get_active_task() is not task:
                self.task_manager.select_task(task.task_id)
            self._active_worker_task_id = task.task_id
            task_id = task.task_id

        if status_raw == "cancelled" or (task_id and task_id == self._stopped_task):
            summary = answer or self.tr("Task cancelled.")
            if task is not None:
                self.task_manager.update_active_from_payload(
                    {
                        "status": "cancelled",
                        "phase": "cancelled",
                        "transcript": summary,
                    }
                )
            if summary:
                self.set_assistant_text(summary)
            self._on_harness_complete(summary)
            self._refresh_tasks()
            self._sync_submission_state()
            return

        if status_raw == "failed":
            summary = answer or error or self.tr("Task failed.")
            if task is not None:
                self.task_manager.update_active_from_payload(
                    {
                        "status": "failed",
                        "phase": "failed",
                        "transcript": summary,
                    }
                )
            if summary:
                self.set_assistant_text(summary)
            self._on_harness_complete(summary)
            self._refresh_tasks()
            self._sync_submission_state()
            return

        if task is not None:
            self.task_manager.update_active_from_payload(
                {
                    "status": "done",
                    "phase": "completed",
                    "progress_pct": 100.0,
                    "transcript": answer,
                }
            )
        if answer:
            self.set_assistant_text(answer)
        self._on_harness_complete(answer)
        self._refresh_tasks()
        self._sync_submission_state()

    def _on_runtime_agent_event(self, event_dict: dict[str, Any]) -> None:
        if not isinstance(event_dict, dict):
            return
        ev_type = str(event_dict.get("event_type") or "").strip().lower()
        payload = event_dict.get("payload") if isinstance(event_dict.get("payload"), dict) else {}
        task_id = str(event_dict.get("task_id") or "").strip()
        ui_mode = str(event_dict.get("ui_mode") or payload.get("ui_mode") or "").strip().lower()
        if ui_mode == "friday_mode" and task_id:
            self._friday_mode_task_ids.add(task_id)
        is_friday_evt = ui_mode == "friday_mode" or self._is_friday_task(task_id)
        if ev_type == "task_started" and task_id:
            if is_friday_evt:
                if self.is_friday_mode and self._friday_active_task_id is None:
                    self._friday_active_task_id = task_id
            else:
                self._active_worker_task_id = task_id
        elif ev_type == "approval_resolved":
            approval_id = str(payload.get("request_id") or payload.get("approval_id") or "")
            if approval_id and approval_id == self._approval_id:
                self._resolve_active_approval(approval_id, bool(payload.get("approved", False)))
        self.apply_agent_event(event_dict)

    def _on_runtime_approval_requested(self, payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        approval_id = str(payload.get("approval_id") or payload.get("request_id") or "").strip()
        if not approval_id or approval_id == self._approval_id:
            return
        task_id = str(payload.get("task_id") or self._friday_active_task_id or self._runtime_active_task_id or "")
        ui_mode = str(payload.get("ui_mode") or "").strip().lower()
        if ui_mode == "friday_mode" and task_id:
            self._friday_mode_task_ids.add(task_id)
        expires_at = payload.get("expires_at")
        timeout_s = 60.0
        if expires_at is not None:
            try:
                timeout_s = max(1.0, float(expires_at) - time.time())
            except (TypeError, ValueError):
                timeout_s = 60.0
        elif payload.get("ttl_sec") is not None:
            try:
                timeout_s = max(1.0, float(payload.get("ttl_sec")))
            except (TypeError, ValueError):
                timeout_s = 60.0
        tool = str(payload.get("tool") or payload.get("action") or "action")
        args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
        ui_payload = {
            "request_id": approval_id,
            "task_id": task_id,
            "ui_mode": ui_mode or ("friday_mode" if self._is_friday_task(task_id) else "docked"),
            "action": tool,
            "args": dict(args),
            "risk_tier": "destructive_local",
            "reason": str(payload.get("reason") or f"Approve {tool}?"),
            "timeout_s": timeout_s,
        }
        bridge = self._runtime_bridge

        def _respond(approved: bool, aid: str = approval_id, b: RuntimeBridge | None = bridge) -> None:
            if b is not None:
                b.resolve_approval(aid, bool(approved))

        self.request_human_approval(ui_payload, _respond)

    def _on_runtime_state_changed(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or not self.is_friday_mode:
            return
        pill = self._friday_mode.pill
        if pill is None:
            return
        cognition = state.get("cognition") if isinstance(state.get("cognition"), dict) else {}
        phase_raw = str(cognition.get("phase") or "idle").strip().lower()
        if state.get("emergency_stopped") and (
            self._friday_mode_user_paused or self._friday_stopped_task is not None
        ):
            phase = "paused"
        elif state.get("pending_approval"):
            phase = "thinking"
        elif isinstance(state.get("active_tool"), dict):
            phase = "generating"
        elif state.get("unattended_allowed") is False:
            phase = "degraded"
        elif phase_raw in ("generating", "prefilling", "thinking"):
            phase = "generating"
        elif phase_raw == "speaking":
            phase = "speaking"
        elif phase_raw == "listening":
            phase = "paused" if self._friday_mode_user_paused else "listening"
        elif phase_raw == "interrupted":
            phase = "interrupted"
        else:
            tasks = state.get("tasks") if isinstance(state.get("tasks"), list) else []
            running = any(
                isinstance(t, dict) and str(t.get("status")) in ("running", "waiting_approval", "verifying")
                for t in tasks
            )
            if running:
                phase = "generating"
            elif self.wave.state == AssistantState.LISTENING:
                phase = "listening"
            elif self.wave.state == AssistantState.SPEAKING:
                phase = "speaking"
            elif not self._friday_mode_user_paused:
                phase = "listening"
            else:
                phase = "paused"
        pill.set_phase(phase)

    def _on_runtime_degraded(self, payload: dict[str, Any]) -> None:
        if isinstance(payload, dict):
            self._runtime_degraded.append(dict(payload))
            inner = payload.get("payload") if isinstance(payload.get("payload"), dict) else payload
            is_critical = bool(
                inner.get("critical")
                or payload.get("critical")
                or payload.get("kind") == "ui.failed"
            )
            if is_critical and self.is_friday_mode and self._friday_mode.pill is not None:
                self._friday_mode.pill.set_phase("degraded")

    def _on_runtime_error(self, message: str) -> None:
        if not message:
            return
        if self._friday_active_task_id:
            self._friday_stream_buffer = ""
            return
        if self._runtime_active_task_id:
            self._runtime_stream_buffer = ""
        if self.desktop is not None and not self._shutting_down and not self.is_friday_mode:
            self.desktop.show_notice(self.tr("The assistant could not complete the request."))

    def _on_runtime_recovered(self, tasks: list) -> None:
        if isinstance(tasks, list):
            self._runtime_recovered = [dict(t) for t in tasks if isinstance(t, dict)]

    def _on_runtime_audio_chunk(self, data: bytes, metadata: dict[str, Any]) -> None:
        """
        Handle streamed 24 kHz native Omni (`LiquidCodec`) audio chunks on the Qt thread.
        Actual DAC playback is drained off-thread by `AudioService._out_cb`; here we
        update live orb lip-sync amplitude, suppress fallback TTS, and transition the
        Friday Mode pill cleanly into `SPEAKING` while ignoring stopped/stale tasks.
        """
        if not data or not self.is_friday_mode or self._friday_mode_user_paused:
            return
        task_id = str((metadata or {}).get("task_id") or "")
        if task_id and task_id == self._friday_stopped_task:
            return
        if self.config.friday_output_mode == "text":
            return
        # Never overlap QTextToSpeech fallback with native 24 kHz Omni speech output.
        self._stop_speech()
        self._friday_native_audio_active = True
        if self.wave.state != AssistantState.SPEAKING:
            self.set_state(AssistantState.SPEAKING)
        try:
            import numpy as np

            usable = len(data) - (len(data) % 2)
            if usable > 0:
                samples = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(samples * samples)))
                # Set after set_state(SPEAKING) because AcousticWave.set_state clears audio_level on entry.
                self.wave.set_audio_level(min(1.0, rms * 6.0))
        except Exception:
            pass
        self._idle_reset_timer.start(1200)

    def toggle_friday_mode(self) -> bool:
        if self.is_friday_mode:
            self.exit_friday_mode()
            return False
        return self.enter_friday_mode()

    def _on_friday_mode_orb_clicked(self) -> None:
        # Clicking the orb has one concrete meaning in every state:
        # - Running/speaking -> barge-in (stop task/speech and start listening)
        # - Listening -> pause listening
        # - Paused -> resume listening
        if self._is_running():
            self._on_friday_mode_emergency_stop()
            self._on_friday_mode_resume()
            return
        if self.wave.state == AssistantState.LISTENING:
            logging.getLogger("FridayUI").info("FridayMode paused by user action=orb_clicked")
            self._friday_mode_user_paused = True
            self.set_state(AssistantState.IDLE)
            if self._friday_mode.pill is not None:
                self._friday_mode.pill.set_phase("paused")
            return
        self._on_friday_mode_resume()

    def _on_friday_mode_emergency_stop(self) -> None:
        logging.getLogger("FridayUI").info("FridayMode paused by user action=emergency_stop")
        self._friday_mode_user_paused = True
        self._stop_speech()
        was_running = self._is_running()
        bridge = self._runtime_bridge
        if was_running and bridge is not None and (
            self._friday_active_task_id or self._runtime_active_task_id or self._runtime_enabled()
        ):
            if self._friday_active_task_id:
                self._friday_stopped_task = self._friday_active_task_id
            elif self._runtime_active_task_id:
                self._stopped_task = self._runtime_active_task_id
            try:
                bridge.emergency_stop("user_hotkey")
            except Exception:
                pass
        if self._approval_id is not None and (
            self._is_friday_task(self._approval_owner) or self._approval_owner is None
        ):
            self.cancel_pending_approval(self._approval_id)
        if self._harness_worker is not None and hasattr(self._harness_worker, "cancel"):
            try:
                self._harness_worker.cancel()
            except Exception:
                pass
        if self.wave.state != AssistantState.IDLE:
            self.set_state(AssistantState.IDLE)
        if self._friday_mode.pill is not None:
            self._friday_mode.pill.set_phase("paused")

    def _on_friday_mode_resume(self) -> None:
        self._friday_mode_user_paused = False
        if not self._is_running():
            if self.audio_worker is not None:
                self.set_state(AssistantState.LISTENING)
            elif self._friday_mode.pill is not None:
                # Even without a live mic worker in headless tests, reflect explicit Listening toggle.
                self._friday_mode.pill.set_phase("listening")

    # Native window lifecycle

    def _compute_sidebar_width(self) -> int:
        return min(self.SIDEBAR_WIDTH, max(1, self._available_screen_rect().width()))

    def _compute_expanded_height(self) -> int:
        available = self._available_screen_rect().height()
        if self.config.dock_mode == "floating":
            return min(available, max(360, int(available * 0.86)))
        return max(1, available)

    def paintEvent(self, event) -> None:
        if self.desktop is None or self.is_collapsed:
            super().paintEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._stealth_hidden:
            self._stealth_hidden = False
            self._stealth_was_visible = False
        if self.desktop is not None:
            if self.config.dock_mode == "right":
                self.snap_to_right(persist=False)
            self._update_pill_animation()

    def hideEvent(self, event) -> None:
        if self.desktop is not None:
            self.desktop.dismiss_overlay()
            if not self._stealth_hidden and not self.is_friday_mode:
                self.cancel_pending_approval()
                if self.wave.state == AssistantState.LISTENING:
                    self.set_state(AssistantState.IDLE)
                self._stop_speech()
            self._update_pill_animation()
        super().hideEvent(event)

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        if self.desktop is not None and self.config.dock_mode == "floating" and not self.is_collapsed:
            if self._geom_anim is None:
                self._floating_rect = QRect(self.geometry())
            self._position_save_timer.start()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._position_resize_grip()

    def _position_resize_grip(self) -> None:
        grip = self._resize_grip
        if grip is not None:
            grip.move(self.width() - grip.width(), self.height() - grip.height())
        if not self._resize_edges:
            return
        w, h = self.width(), self.height()
        edge = 6
        corner = 10
        geoms = {
            "left": (0, corner, edge, max(0, h - 2 * corner)),
            "right": (max(0, w - edge), corner, edge, max(0, h - 2 * corner)),
            "top": (corner, 0, max(0, w - 2 * corner), edge),
            "bottom": (corner, max(0, h - edge), max(0, w - 2 * corner), edge),
            "top_left": (0, 0, corner, corner),
            "top_right": (max(0, w - corner), 0, corner, corner),
            "bottom_left": (0, max(0, h - corner), corner, corner),
            "bottom_right": (max(0, w - corner), max(0, h - corner), corner, corner),
        }
        for name, (x, y, ew, eh) in geoms.items():
            handle = self._resize_edges.get(name)
            if handle is not None:
                handle.setGeometry(x, y, ew, eh)
                handle.raise_()

    def _sync_resize_grip(self) -> None:
        expanded = not self.is_collapsed
        if expanded:
            self.setMinimumWidth(min(320, self._available_screen_rect().width()))
            self.setMaximumSize(4096, 4096)
        else:
            self.setMinimumWidth(1)
        if self._resize_grip is not None:
            self._resize_grip.setVisible(self.config.dock_mode == "floating" and expanded)
        for handle in self._resize_edges.values():
            handle.setVisible(expanded)
            if expanded:
                handle.raise_()

    def _save_window_position(self) -> None:
        if self.config.dock_mode == "floating" and not self.is_collapsed:
            self.config_manager.update(floating_x=self.x(), floating_y=self.y())

    def set_collapsed(self, collapsed: bool, animate: bool = True, persist: bool = True) -> None:
        if collapsed:
            self.setMinimumWidth(1)
        super().set_collapsed(collapsed, animate and not self.config.reduced_motion, persist)
        self._sync_native_visibility()

    def _on_collapse_anim_finished(self) -> None:
        super()._on_collapse_anim_finished()
        self._sync_native_visibility()

    def _sync_native_visibility(self) -> None:
        if self.desktop is None:
            return
        self._top_spacer.hide()
        self._body_widget.hide()
        self.desktop.setVisible(not self.is_collapsed)
        self._sync_resize_grip()
        self._update_pill_animation()

    def _update_pill_animation(self) -> None:
        if self.isVisible() and self.is_collapsed and not self.config.reduced_motion:
            if not self.anim_timer.isActive():
                self.last_frame_time = time.perf_counter()
                self.anim_timer.start()
        else:
            self.anim_timer.stop()

    def eventFilter(self, watched, event) -> bool:
        if (
            self.desktop is not None and watched.objectName() == "desktopHeader"
            and event.type() == QEvent.Type.MouseButtonPress
            and event.button() == Qt.MouseButton.LeftButton
            and self.config.dock_mode == "floating"
        ):
            handle = self.windowHandle()
            if handle is not None and handle.startSystemMove():
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:
        if self.desktop is not None and not self.is_collapsed:
            if event.key() == Qt.Key.Key_Escape:
                if self.desktop.dismiss_overlay():
                    return
                if self._approval_id is not None:
                    self._resolve_active_approval(self._approval_id, False)
                elif self.wave.state == AssistantState.LISTENING:
                    self.set_state(AssistantState.IDLE)
                else:
                    self.close()
                return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:
        if self.is_collapsed:
            super().contextMenuEvent(event)
            return
        menu = QMenu(self)
        menu.addAction(self.tr("Settings"), self.desktop.open_settings)
        if self.config.dock_mode == "right":
            menu.addAction(self.tr("Float sidebar"), lambda: self._on_dock_mode_selected("floating"))
        else:
            menu.addAction(self.tr("Dock to right edge"), lambda: self.snap_to_right())
        menu.addAction(self.tr("Collapse to pill"), self.toggle_collapsed)
        language = menu.addMenu(self.tr("Voice reply language"))
        for key, name in (("auto", self.tr("Automatic")), ("en", "English"), ("es", "Español")):
            item = language.addAction(name, lambda _checked=False, key=key: self._on_language_selected(key))
            item.setCheckable(True)
            item.setChecked(self.config.language == key)
        wave = menu.addMenu(self.tr("Synth wave"))
        for style, name in WAVE_STYLE_NAMES.items():
            item = wave.addAction(self.tr(name), lambda _checked=False, style=style: self.set_wave_style(style))
            item.setCheckable(True)
            item.setChecked(style == self.get_wave_style())
        speech = menu.addAction(self.tr("Speak voice replies"))
        speech.setCheckable(True)
        speech.setChecked(self.config.voice_replies)
        speech.toggled.connect(lambda enabled: self.config_manager.update(voice_replies=enabled))
        menu.exec(event.globalPos())
        menu.deleteLater()

    def focus_input(self) -> None:
        if self.is_collapsed:
            self.set_collapsed(False, animate=False)
        if self.desktop is None:
            super().focus_input()
        else:
            if self.isVisible() and self.windowHandle() is not None:
                self.windowHandle().requestActivate()
            self.desktop.focus_input()

    def _toggle_settings_popover(self) -> None:
        if self.desktop is None:
            super()._toggle_settings_popover()
        else:
            if self.is_collapsed:
                self.set_collapsed(False, animate=False)
            self.desktop.open_settings()

    # Settings, composition, and worker input

    def _on_config_changed(self, cfg) -> None:
        super()._on_config_changed(cfg)
        if self.desktop is not None:
            self._sync_desktop_preferences()
            self._sync_resize_grip()
            self._update_pill_animation()

    def _sync_desktop_preferences(self) -> None:
        if self._desktop_theme != self.config.theme:
            self.desktop.set_theme(self.config.theme)
            self._desktop_theme = self.config.theme
        if abs(self.desktop.zoom_factor - self.config.ui_zoom) >= 0.005:
            self.desktop.set_zoom(self.config.ui_zoom, notify=False)
        reason = screen_capture_unavailable_reason()
        self._screen_context_available = not reason
        if not self._screen_context_available and self._share_screen:
            self._share_screen = False
        self.desktop.set_preferences(
            wave_style=self.config.wave_style,
            highlights=self.config.hud_enabled,
            reduced_motion=self.config.reduced_motion,
            friday_output_mode=self.config.friday_output_mode,
            screen_enabled=self._share_screen,
            screen_always_on=self.config.screen_context_always_on and self._screen_context_available,
            share_metrics=bool(
                self.config.telemetry_share_usage
                or self.config.telemetry_share_crashes
            ),
            share_logs_and_chats=bool(self.config.telemetry_share_conversations),
        )
        self._sync_telemetry_client()
        self._notify_runtime_friday_output_mode(self.config.friday_output_mode)
        reduce_hud_motion = getattr(self.action_hud, "set_reduced_motion", None)
        if callable(reduce_hud_motion):
            reduce_hud_motion(self.config.reduced_motion)
        self.desktop.set_screen_available(not reason, reason)

    def _update_preference(self, key: str, value: Any) -> None:
        if key == "wave_style":
            self.set_wave_style(value)
        elif key == "highlights":
            self._on_hud_toggled(bool(value))
        elif key == "friday_output_mode":
            mode = "text" if str(value or "").strip().lower() == "text" else "voice"
            self.config_manager.update(friday_output_mode=mode)
            if self.desktop is not None:
                self.desktop.set_preferences(friday_output_mode=mode)
            self._notify_runtime_friday_output_mode(mode)
        elif key == "screen_context_always_on":
            enabled = bool(value) and self._screen_context_available
            self.config_manager.update(screen_context_always_on=enabled)
            self._set_screen_sharing(enabled)
            if enabled:
                self._verify_screen_permission_async(silent_on_ok=False)
        elif key == "share_metrics":
            enabled = bool(value)
            self.config_manager.update(
                save_local_metrics=enabled,
                telemetry_share_usage=enabled,
                telemetry_share_crashes=enabled,
            )
            if self.desktop is not None:
                self.desktop.set_preferences(share_metrics=enabled)
            self._sync_telemetry_client()
        elif key == "share_logs_and_chats":
            enabled = bool(value)
            self.config_manager.update(
                save_local_logs=enabled,
                telemetry_share_conversations=enabled,
            )
            if self.desktop is not None:
                self.desktop.set_preferences(share_logs_and_chats=enabled)
            self._sync_telemetry_client()
        elif key in {
            "theme",
            "reduced_motion",
            "ui_zoom",
            "save_local_metrics",
            "save_local_logs",
            "telemetry_share_crashes",
            "telemetry_share_usage",
            "telemetry_share_conversations",
        }:
            self.config_manager.update(**{key: value})
            self._sync_telemetry_client()

    def _sync_telemetry_client(self) -> None:
        client = self._telemetry_client
        if client is not None and getattr(client, "config", None) is not None:
            client.config.share_crashes = bool(self.config.telemetry_share_crashes)
            client.config.share_usage = bool(self.config.telemetry_share_usage)
            client.config.share_conversations = bool(self.config.telemetry_share_conversations)

    def _open_logs_folder(self) -> None:
        runs_dir = XDGPaths.runs_dir()
        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(runs_dir)))
        if not opened and self.desktop is not None:
            self.desktop.show_notice(
                self.tr("Saved data folder: {0}").format(str(runs_dir))
            )

    def _verify_screen_permission_async(self, *, silent_on_ok: bool = False) -> None:
        """Probe desktop screen capture permission off the UI thread."""
        if self._shutting_down or not self._screen_context_available:
            return

        def _probe() -> None:
            ok, msg = probe_screen_capture_permission()
            if not self._shutting_down:
                self._screen_probe_done.emit(ok, msg, silent_on_ok)

        self._history_writer.submit(_probe)

    @pyqtSlot(bool, str, bool)
    def _on_screen_probe_done(self, ok: bool, message: str, silent_on_ok: bool) -> None:
        if self.desktop is None or self._shutting_down:
            return
        if ok:
            if not silent_on_ok:
                self.desktop.show_notice(self.tr("Screen context permission verified."))
        else:
            self.desktop.show_notice(message)

    def _dismiss_permissions_banner(self) -> None:
        self.config_manager.update(permissions_onboarding_dismissed=True)

    def _refresh_permissions_async(self) -> None:
        if self._shutting_down:
            return

        def _collect() -> None:
            try:
                from friday_harness.os_permissions import run_permission_checks

                checks = run_permission_checks()
            except Exception:
                checks = []
            if not self._shutting_down:
                self._permissions_report_done.emit(checks)

        self._history_writer.submit(_collect)

    @pyqtSlot(object)
    def _on_permissions_report_done(self, checks: object) -> None:
        if self.desktop is None or self._shutting_down:
            return
        dismissed = bool(getattr(self.config, "permissions_onboarding_dismissed", False))
        self.desktop.set_permission_checks(
            list(checks) if isinstance(checks, (list, tuple)) else [],
            banner_dismissed=dismissed,
        )

    def _handle_permission_action(self, kind: str, target: str) -> None:
        if self._shutting_down:
            return
        if kind == "open_uri":
            from friday_harness.os_permissions import open_settings_uri

            ok = open_settings_uri(target)
            if not ok and self.desktop is not None:
                self.desktop.show_notice(self.tr("Open manually: {0}").format(target))
        elif kind == "fix" and target == "wayland_input":
            def _run_fix() -> None:
                from friday_harness.os_permissions import fix_linux_uinput

                ok, msg = fix_linux_uinput()
                if not self._shutting_down:
                    self._permissions_fix_done.emit(ok, msg)

            self._history_writer.submit(_run_fix)

    @pyqtSlot(bool, str)
    def _on_permissions_fix_done(self, ok: bool, message: str) -> None:
        if self.desktop is None or self._shutting_down:
            return
        self.desktop.show_notice(
            self.tr("Wayland input configured.") if ok else message
        )
        self._refresh_permissions_async()

    def _set_screen_sharing(self, enabled: bool) -> None:
        self._share_screen = enabled and self._screen_context_available
        self.desktop.set_preferences(screen_enabled=self._share_screen)
        bridge = self._runtime_bridge
        if bridge is not None and not self._shutting_down:
            try:
                bridge.set_screen_capture(bool(self._share_screen))
            except Exception:
                pass
        self._sync_task_views()

    def _select_attachments(self) -> None:
        patterns = " ".join(f"*{extension}" for extension in ATTACHMENT_EXTENSIONS)
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("Attach a file"), "", self.tr("Supported files ({0})").format(patterns),
        )
        selected = tuple(dict.fromkeys((*self._attachments, *paths)))
        if len(selected) > 4:
            self.desktop.show_notice(self.tr("Select up to four files per message."))
        self._attachments = selected[:4]
        self.desktop.set_attachments(self._attachments)
        self.desktop.focus_input()

    def _remove_attachment(self, path: str) -> None:
        self._attachments = tuple(item for item in self._attachments if item != path)
        self.desktop.set_attachments(self._attachments)

    def _suggestion(self, action: str) -> None:
        if action == "downloads":
            exchange = Exchange(self.tr("Organize my Downloads"), read_only=True)
            self._launch(exchange, _DOWNLOADS_PROMPT)
        elif action == "screen":
            self.desktop.set_draft(self.tr("Can you help me with what is on my screen?"))
            self.desktop.focus_input()
            if not self._share_screen:
                self.desktop.show_notice(self.tr("Enable Screen context for this request."))
        elif action == "document":
            self._select_attachments()
            if self._attachments:
                self.desktop.set_draft(self.tr("Summarize the attached document."))
                self.desktop.focus_input()

    def handle_external_query(self, query: str) -> None:
        """Retain the IPC entrypoint without consuming permissions from a pending draft."""
        if self.desktop is None:
            super().handle_external_query(query)
        else:
            self._launch(Exchange(query), query)

    def _submit(self, text: str) -> None:
        cleaned = text.strip()
        if self.is_friday_mode:
            if cleaned:
                self._submit_friday_mode(cleaned)
            return
        if not cleaned and not self._attachments:
            return
        attached = tuple(self._attachments)
        shown = cleaned
        if attached:
            names = ", ".join(Path(path).name for path in attached)
            shown = f"{shown}\n{self.tr('Attached: {0}').format(names)}".lstrip()
        exchange = Exchange(
            shown, attachments=attached, include_screen=self._share_screen,
            speak_reply=bool(self.is_friday_mode or (self._voice_draft and self.config.voice_replies)),
        )
        query = cleaned or self.tr("Help me with the attached files.")
        if self._launch(exchange, query):
            self.desktop.clear_draft()
            self._voice_draft = False
            self._attachments = ()
            self.desktop.set_attachments(())
            keep_screen = bool(self.config.screen_context_always_on and self._screen_context_available)
            self._set_screen_sharing(keep_screen)
            self.desktop.set_preferences(screen_enabled=keep_screen)

    def _launch(self, exchange: Exchange, query: str) -> bool:
        if not query.strip():
            return False
        if self._is_running():
            self.desktop.show_notice(self.tr("Wait for the current task or stop it first."))
            return False

        self._next_turn = exchange
        self._history_visible = False
        self._standalone_text = ""
        self._stop_speech()
        try:
            super().handle_external_query(query)
        finally:
            self._next_turn = None
        return bool(exchange.task_id)

    def _start_harness_worker(self, query: str, task_id: str) -> None:
        exchange = self._next_turn or Exchange(query)
        conversation = self._current_conversation()
        if conversation is None:
            conversation = self._create_conversation(exchange.saved_record()["user"])
            self._conversation_id = conversation.id
        self._bind_task(conversation, task_id, exchange)
        if self._runtime_enabled():
            if self._start_runtime_turn(query, task_id, exchange):
                self._sync_submission_state()
                self._schedule_history_save()
                return
        super()._start_harness_worker(query, task_id)
        self._sync_submission_state()
        self._schedule_history_save()

    def _new_harness_worker(self, query: str, task_id: str) -> HarnessExecutionWorker:
        conversation, exchange = self._task_owners[task_id]
        history = tuple(
            (turn.user, turn.assistant)
            for turn in conversation.turns[:-1] if turn.assistant and turn.status == "done"
        )[-8:]
        save_metrics = bool(
            self.config.save_local_metrics
            or self.config.telemetry_share_usage
            or self.config.telemetry_share_crashes
        )
        save_logs = bool(
            self.config.save_local_logs
            or self.config.telemetry_share_conversations
        )
        run_dir = (XDGPaths.runs_dir() / task_id) if (save_metrics or save_logs) else None
        return HarnessExecutionWorker(
            query, task_id=task_id, attachments=exchange.attachments,
            conversation_history=history, include_screen=exchange.include_screen,
            read_only=exchange.read_only, native_chat=True,
            run_dir=run_dir, save_metrics=save_metrics, save_logs=save_logs,
        )

    def _request_voice(self) -> None:
        if self.audio_worker is None:
            self.desktop.set_listening(False)
            self.desktop.show_notice(self.tr("Microphone input is unavailable."))
        elif not self._is_running():
            self._stop_speech()
            state = AssistantState.IDLE if self.wave.state == AssistantState.LISTENING else AssistantState.LISTENING
            self.set_state(state)

    @pyqtSlot()
    def on_speech_ended(self) -> None:
        """Give immediate visual feedback when speech ends while Whisper transcribes."""
        if not self.is_friday_mode or self._friday_mode_user_paused:
            return
        if self.wave.state == AssistantState.LISTENING and self._friday_mode.pill is not None:
            self._friday_mode.set_phase("generating")
            self._friday_mode.set_action_caption("Thinking", "Hearing you")

    @pyqtSlot(str)
    def receive_transcription(self, text: str) -> None:
        """Capture native dictation as a draft, or auto-submit/live-steer hands-free in Friday Mode."""
        if self.is_friday_mode:
            # Allow live voice interruption/steering while THINKING or SPEAKING (not only LISTENING),
            # as long as the user has not explicitly paused Friday Mode.
            if self._friday_mode_user_paused or self.wave.state == AssistantState.IDLE:
                return
            cleaned = text.strip()
            if cleaned:
                self._friday_capture_error_retries = 0
                self._friday_mode_recent_highlight = False
                self._friday_mode.clear_answer()
                self.action_hud.hide_hud()
                self._submit_friday_mode(cleaned)
            elif not self._friday_mode_user_paused:
                if not self._is_running() and self.wave.state == AssistantState.LISTENING:
                    self._friday_mode.set_phase("listening")
                if self.audio_worker is not None:
                    self.audio_worker.set_listening(True)
            return
        if self.wave.state != AssistantState.LISTENING:
            return
        self.set_state(AssistantState.IDLE)
        draft = self.desktop.draft()
        self.desktop.set_draft(f"{draft.rstrip()} {text}".lstrip())
        self._voice_draft = True
        self.desktop.focus_input()

    @pyqtSlot()
    def on_listening_timeout(self) -> None:
        if self.is_friday_mode and not self._friday_mode_user_paused:
            if not self._is_running():
                # Continuous hands-free listening in Friday Mode: re-arm the mic instead of pausing.
                if self.audio_worker is not None:
                    self.audio_worker.set_listening(True)
                if self.wave.state != AssistantState.LISTENING:
                    self.set_state(AssistantState.LISTENING)
                elif self._friday_mode.pill is not None and self._friday_mode.pill.phase != "listening":
                    self._friday_mode.set_phase("listening")
            elif self.wave.state == AssistantState.THINKING and self.audio_worker is not None:
                # Keep mic armed during THINKING so the user can live-steer/barge-in by voice.
                self.audio_worker.set_listening(True)
            return
        if self.wave.state == AssistantState.LISTENING:
            self.set_state(AssistantState.IDLE)

    @pyqtSlot(str)
    def on_capture_error(self, message: str) -> None:
        if self.is_friday_mode:
            if not self._friday_mode_user_paused and self._friday_capture_error_retries < 3 and self.audio_worker is not None:
                self._friday_capture_error_retries += 1
                delay_ms = 250 * (2 ** (self._friday_capture_error_retries - 1))
                logging.getLogger("FridayUI").warning(
                    "FridayMode transient capture error (retry %d/3 in %dms): %s",
                    self._friday_capture_error_retries,
                    delay_ms,
                    message,
                )
                QTimer.singleShot(
                    delay_ms,
                    lambda: (
                        self.audio_worker.set_listening(True)
                        if (self.is_friday_mode and not self._friday_mode_user_paused and self.audio_worker is not None)
                        else None
                    ),
                )
                return
            logging.getLogger("FridayUI").warning("FridayMode capture error paused listening: %s", message)
            self._friday_mode_user_paused = True
            if self.wave.state == AssistantState.LISTENING:
                self.set_state(AssistantState.IDLE)
            if message:
                self._friday_mode.set_answer_text(message, streaming=False)
            return
        if self.wave.state == AssistantState.LISTENING:
            self.set_state(AssistantState.IDLE)
        self.desktop.show_notice(message)

    def _stop_speech(self) -> None:
        if self._speech_engine is not None:
            self._speech_engine.stop()

    def _speak_reply(self, text: str) -> None:
        if not text or (not self.isVisible() and not self.is_friday_mode):
            return
        if self._speech_engine is None:
            try:
                from PyQt6.QtTextToSpeech import QTextToSpeech
            except ImportError:
                try:
                    from PySide6.QtTextToSpeech import QTextToSpeech
                except ImportError:
                    self.desktop.show_notice(self.tr("Speech output is unavailable."))
                    return
            engines = [engine for engine in QTextToSpeech.availableEngines() if engine != "mock"]
            if not engines:
                self.desktop.show_notice(self.tr("Speech output is unavailable."))
                return
            self._speech_engine = QTextToSpeech(engines[0], parent=self)
            self._speech_engine.errorOccurred.connect(
                lambda *args: self.desktop.show_notice(self.tr("Speech output is unavailable."))
            )
        if self._speech_engine.state() == self._speech_engine.State.Error:
            self.desktop.show_notice(self.tr("Speech output is unavailable."))
            return
        desired_locale = QLocale(self._active_lang)
        matching_locale = next((
            locale for locale in self._speech_engine.availableLocales()
            if locale.language() == desired_locale.language()
        ), None)
        if matching_locale is not None:
            self._speech_engine.setLocale(matching_locale)
        self._speech_engine.say(text)

    # Agent and approval events

    def _sync_audio_listening(self, state: AssistantState) -> None:
        worker = getattr(self, "audio_worker", None)
        if worker is None:
            return
        if self.is_friday_mode:
            # When AudioService owns native 16 kHz capture, disarm Whisper fallback (no dual-mic race).
            if self._friday_audio_io_mode == "native":
                worker.set_listening(False)
                return
            if not self._friday_mode_user_paused:
                allow_speaking_mic = (
                    self.config.friday_output_mode == "text"
                    or self._friday_has_active_aec
                )
                keep_open = state in (AssistantState.LISTENING, AssistantState.THINKING) or (
                    state == AssistantState.SPEAKING and allow_speaking_mic
                )
                if hasattr(worker, "set_muted"):
                    if state != AssistantState.IDLE:
                        worker.set_muted(not keep_open)
                        worker.set_listening(True)
                        return
                    worker.set_muted(False)
                worker.set_listening(keep_open)
                return
        super()._sync_audio_listening(state)

    def set_state(self, state: AssistantState) -> None:
        super().set_state(state)
        if self.is_friday_mode:
            phase_map = {
                AssistantState.IDLE: "paused",
                AssistantState.LISTENING: "listening",
                AssistantState.THINKING: "generating",
                AssistantState.SPEAKING: "speaking",
            }
            self._friday_mode.set_phase(phase_map.get(state, "paused"))
        if self.desktop is not None:
            self.desktop.set_listening(state == AssistantState.LISTENING)
            self._sync_task_views()

    def _sync_task_views(self) -> None:
        if self.desktop is not None and not self._shutting_down:
            if not self._render_timer.isActive():
                self._render_timer.start()
        else:
            super()._sync_task_views()

    def set_streaming_text(self, text: str) -> None:
        visible = self._safe_reply(text)
        if not visible:
            return
        if self.is_friday_mode and self._runtime_active_task_id is None and self._harness_thread is None:
            self._friday_mode.set_answer_text(visible, streaming=True)
            return
        self.body_text = visible
        task = self.task_manager.get_active_task()
        if task is not None:
            task.transcript = visible
        if self.is_friday_mode:
            self._friday_mode.set_answer_text(visible, streaming=True)
        self._sync_task_views()

    def set_assistant_text(self, text: str) -> None:
        if self.is_friday_mode and self._runtime_active_task_id is None and self._harness_thread is None:
            safe = self._safe_text(text)
            if safe:
                self._friday_mode.set_answer_text(safe, streaming=False)
            return
        previous = self.body_text
        super().set_assistant_text(text)
        if self.desktop is not None and self.body_text and self.body_text != previous:
            task = self.task_manager.get_active_task()
            safe = self._safe_text(self.body_text)
            if task is not None and task.task_id in self._task_owners and task.task_id != self._stopped_task:
                task.transcript = safe
            else:
                self._standalone_text = safe
            if self.is_friday_mode and safe:
                self._friday_mode.set_answer_text(safe, streaming=False)
            self._sync_task_views()

    def apply_agent_event(self, event_dict: dict[str, Any]) -> None:
        if not isinstance(event_dict, dict):
            super().apply_agent_event(event_dict)
            return
        task_id = str(event_dict.get("task_id") or "").strip()
        event_type = str(event_dict.get("event_type") or "").strip().lower()
        payload_evt = event_dict.get("payload") if isinstance(event_dict.get("payload"), dict) else {}
        ui_mode = str(event_dict.get("ui_mode") or payload_evt.get("ui_mode") or "").strip().lower()
        if ui_mode == "friday_mode" and task_id:
            self._friday_mode_task_ids.add(task_id)
        is_friday_event = (
            ui_mode == "friday_mode"
            or self._is_friday_task(task_id)
            or (self.is_friday_mode and (not task_id or task_id not in self._task_owners))
        )
        if is_friday_event and task_id:
            self._friday_mode_task_ids.add(task_id)

        if self.is_friday_mode:
            if self.config.hud_enabled and event_type in ("hud_highlight", "tool_started", "tool_finished"):
                self._friday_mode.update_from_hud_event(event_dict)
            elif self.config.hud_enabled and event_type == "task_finished" and not self._friday_mode_recent_highlight:
                self._friday_mode.update_from_hud_event(event_dict)
            verb_map = {
                "open_app": "Opening",
                "focus_window": "Focusing",
                "search": "Searching",
                "web_search": "Searching",
                "fetch_page": "Reading",
                "get_web_content": "Reading",
                "click": "Clicking",
                "double_click": "Clicking",
                "right_click": "Clicking",
                "drag": "Dragging",
                "scroll": "Scrolling",
                "type_text": "Typing",
                "press_key": "Pressing",
                "hotkey": "Pressing",
                "highlight": "Highlighting",
                "wait": "Waiting",
                "bash": "Running",
                "read_file": "Reading",
                "write_file": "Writing",
                "edit_file": "Editing",
                "take_screenshot": "Looking at",
            }
            if event_type == "tool_intent_started":
                tool = str(payload_evt.get("tool") or "").strip()
                primary = verb_map.get(tool, tool.replace("_", " ").capitalize() if tool else "Working")
                self._friday_mode.set_action_caption(primary, "")
            elif event_type == "tool_started":
                tool = str(payload_evt.get("tool") or payload_evt.get("action") or "").strip()
                args = payload_evt.get("args") if isinstance(payload_evt.get("args"), dict) else {}
                primary = verb_map.get(tool, tool.replace("_", " ").capitalize() if tool else "Working")
                target = (
                    args.get("app_name")
                    or args.get("query")
                    or args.get("target")
                    or args.get("label")
                    or args.get("key")
                    or args.get("path")
                    or args.get("title")
                    or ("" if args.get("sensitive") else args.get("text"))
                    or ("screen" if tool == "take_screenshot" else "")
                )
                secondary = str(target).strip()[:28] if target else ""
                self._friday_mode.set_action_caption(primary, secondary)
            elif event_type == "hud_highlight":
                self._friday_mode_recent_highlight = True
                hl_label = str(payload_evt.get("label") or "").strip()
                if hl_label:
                    self._friday_mode.set_action_caption("Highlighting", hl_label[:28])
            elif event_type == "friday_response":
                resp_text = str(payload_evt.get("text") or "").strip()
                if resp_text:
                    self._friday_mode.set_answer_text(resp_text, streaming=False)
            elif event_type == "audio_io_mode_changed":
                new_mode = str(payload_evt.get("mode") or "stt_fallback").strip().lower()
                self._friday_audio_io_mode = new_mode
                self._friday_has_active_aec = bool(payload_evt.get("has_active_aec", False))
                self._sync_audio_listening(self.wave.state)
            elif event_type == "friday_steered":
                steer_text = str(payload_evt.get("text") or "").strip()
                self._friday_mode.set_action_caption("Switching", steer_text[:24])
            elif event_type == "user_input_override":
                # Yield desktop motor control immediately for safety, but NEVER enter user-paused
                # unless the user explicitly clicked Pause — keep hands-free listening active.
                self.action_hud.hide_hud()
                if not self._friday_mode_user_paused:
                    if self.wave.state != AssistantState.LISTENING:
                        self.set_state(AssistantState.LISTENING)
                    self._friday_mode.set_action_caption("Listening", "Yielded control")
            elif event_type == "task_finished":
                explicit_stop = bool(task_id and task_id == self._friday_stopped_task)
                if self._friday_mode_user_paused or explicit_stop:
                    self._friday_mode.set_phase("paused")
                else:
                    self._friday_mode.set_phase("listening")

        if is_friday_event:
            if event_type == "task_finished":
                if task_id and self._approval_id and self._approval_owner == task_id:
                    self._resolve_active_approval(self._approval_id, False)
                if not self._friday_mode_recent_highlight:
                    self.action_hud.hide_hud()
            elif self.is_friday_mode and event_type in ("task_started", "tool_intent_started", "tool_started"):
                self._idle_reset_timer.stop()
                if self.wave.state != AssistantState.THINKING:
                    self.set_state(AssistantState.THINKING)
            return

        event_task = self.task_manager.resolve_task(task_id)
        if event_task is not None:
            if event_task.task_id == self._stopped_task:
                if event_type != "task_finished":
                    return
                payload = event_dict.get("payload")
                payload = dict(payload) if isinstance(payload, dict) else {}
                payload.update(status="cancelled", final_text=self.tr("Task cancelled."))
                event_dict = {**event_dict, "payload": payload}
            if event_type == "task_finished" and self._approval_id and self._approval_owner == event_task.task_id:
                self._resolve_active_approval(self._approval_id, False)
        if self.is_friday_mode and event_type == "task_finished" and self._friday_mode_recent_highlight:
            orig_hide = self.action_hud.hide_hud
            self.action_hud.hide_hud = lambda *a, **kw: None  # type: ignore[method-assign]
            try:
                super().apply_agent_event(event_dict)
            finally:
                self.action_hud.hide_hud = orig_hide  # type: ignore[method-assign]
            return
        super().apply_agent_event(event_dict)

    def _on_worker_harness_step_ready(
        self, user_query: str, agent_text: str, tool_code: str, tool_output: str, success: bool,
    ) -> None:
        super()._on_worker_harness_step_ready(user_query, agent_text, tool_code, tool_output, success)
        if success and tool_code == "computer.os.minimize_window()" and tool_output == "Window hidden":
            self.hide()

    def request_human_approval(self, payload, respond_cb) -> str:
        requested_id = str(payload.get("task_id") or "")
        ui_mode = str(payload.get("ui_mode") or "").strip().lower()
        if ui_mode == "friday_mode" and requested_id:
            self._friday_mode_task_ids.add(requested_id)
        is_friday_approval = (
            ui_mode == "friday_mode"
            or self._is_friday_task(requested_id)
            or (
                self.is_friday_mode
                and not requested_id
                and self._runtime_active_task_id is None
                and self._harness_thread is None
            )
        )
        if is_friday_approval:
            if not self.is_friday_mode or (requested_id and requested_id == self._friday_stopped_task):
                respond_cb(False)
                return str(payload.get("request_id") or "")
            if self._approval_id is not None:
                self._resolve_active_approval(self._approval_id, False)
            from ..core.task_model import _build_approval_request

            req = _build_approval_request(payload, default_task_id=requested_id)
            self._approval_callbacks[req.request_id] = respond_cb
            self._approval_owner = requested_id or None
            self._approval_id = req.request_id
            timeout_ms = int(min(2_147_483_647, req.timeout_s * 1000))
            self._approval_deadline = time.monotonic() + timeout_ms / 1000
            self._approval_timeout.start(timeout_ms)
            if self._friday_mode.pill is not None:
                desc = getattr(req, "reason", "") or self.tr("Action requires your approval")
                self._friday_mode.pill.show_approval(self._approval_id, desc)
            return self._approval_id

        task = self.task_manager.resolve_task(requested_id) if requested_id else self.task_manager.get_active_task()
        if task is None:
            task = self.task_manager.create_task(self.tr("Review computer action"), task_id=requested_id or None)
        if task.task_id == self._stopped_task:
            respond_cb(False)
            return str(payload.get("request_id") or "")
        if self._approval_id is not None:
            self._resolve_active_approval(self._approval_id, False)
        self.task_manager.select_task(task.task_id)
        previous_id = self._conversation_id
        conversation, _ = self._track_task(task)
        if previous_id != conversation.id:
            self._clear_draft_context()
        self._conversation_id = conversation.id
        self._history_visible = False
        self._approval_owner = task.task_id
        self._approval_id = super().request_human_approval(payload, respond_cb)
        approval = task.pending_approval
        if approval is not None:
            timeout_ms = int(min(2_147_483_647, approval.timeout_s * 1000))
            self._approval_deadline = time.monotonic() + timeout_ms / 1000
            self._approval_timeout.start(timeout_ms)
        if self.is_friday_mode and self._friday_mode.pill is not None:
            desc = (
                approval.description
                if approval is not None and getattr(approval, "description", "")
                else self.tr("Action requires your approval")
            )
            self._friday_mode.pill.show_approval(self._approval_id, desc)
        else:
            self._end_stealth_hide(activate=True)
        self._sync_submission_state()
        if self.isVisible():
            self._render_conversation()
        return self._approval_id

    def _expire_approval(self) -> None:
        if self._approval_id is not None:
            self._resolve_active_approval(self._approval_id, False)

    def _resolve_active_approval(self, request_id: str, approved: bool) -> None:
        was_friday_approval = False
        if request_id == self._approval_id:
            approved = approved and time.monotonic() < self._approval_deadline
            was_friday_approval = self._is_friday_task(self._approval_owner) or (
                self._approval_owner is None and self.is_friday_mode
            )
            if self._approval_owner is not None and not was_friday_approval:
                self.task_manager.select_task(self._approval_owner)
            self._approval_timeout.stop()
            self._approval_id = None
            self._approval_owner = None
            self._approval_deadline = 0.0
        if self._friday_mode.pill is not None and self._friday_mode.pill.active_approval_id == request_id:
            self._friday_mode.pill.clear_approval()
        if was_friday_approval:
            cb = self._approval_callbacks.pop(request_id, None)
            if cb is not None:
                try:
                    cb(bool(approved))
                except Exception:
                    pass
            return
        super()._resolve_active_approval(request_id, approved)
        self._sync_submission_state()

    def cancel_active_task(self) -> None:
        runtime_task = self._runtime_active_task_id
        if runtime_task and self._runtime_bridge is not None:
            self._stopped_task = runtime_task
            try:
                self._runtime_bridge.stop("user.stop")
            except Exception:
                pass
        self.cancel_pending_approval()
        self._select_worker_task()
        if self._harness_worker is not None:
            self._stopped_task = getattr(self, "_active_worker_task_id", None)
        super().cancel_active_task()
        self._refresh_tasks()

    def _on_harness_thread_finished(self, thread, worker) -> None:
        super()._on_harness_thread_finished(thread, worker)
        self._refresh_tasks()
        self._sync_submission_state()
        self._sync_task_views()

    def _sync_submission_state(self) -> None:
        if self.desktop is not None:
            self.desktop.set_submission_available(not self._is_running())

    def _on_harness_complete(self, summary: str) -> None:
        task_id = getattr(self, "_active_worker_task_id", "")
        was_stopped = task_id == self._stopped_task
        if was_stopped:
            summary = self.tr("Task cancelled.")
        preserve_highlight = bool(self.is_friday_mode and self._friday_mode_recent_highlight)
        self._friday_mode_recent_highlight = False
        if preserve_highlight:
            orig_hide = self.action_hud.hide_hud
            self.action_hud.hide_hud = lambda *a, **kw: None  # type: ignore[method-assign]
            try:
                super()._on_harness_complete(summary)
            finally:
                self.action_hud.hide_hud = orig_hide  # type: ignore[method-assign]
        else:
            super()._on_harness_complete(summary)
        tracked = self._task_owners.get(task_id)
        if tracked is not None and tracked[1].speak_reply:
            self._refresh_tasks()
            turn = tracked[1]
            if turn.status == "done" and self.config.friday_output_mode != "text":
                self._speak_reply(turn.assistant)
        if self.is_friday_mode and not self._friday_mode_user_paused and not was_stopped:
            # Resume hands-free listening promptly after reply (short window when not speaking).
            delay_ms = 2400 if (self._speech_engine is not None) else 650
            self._idle_reset_timer.start(delay_ms)

    def _return_to_idle_after_reply(self) -> None:
        if self.is_friday_mode and not self._friday_mode_user_paused:
            if self._is_running():
                if self.wave.state != AssistantState.THINKING:
                    self.set_state(AssistantState.THINKING)
            else:
                self.set_state(AssistantState.LISTENING)
            return
        super()._return_to_idle_after_reply()

    def _task_action(self, task_id: str, action: str) -> None:
        if action == "rerun":
            existing = self._task_owners.get(task_id)
            task = self.task_manager.get_task(task_id)
            if existing is not None and task is not None and task.user_query:
                _, old = existing
                # A fresh Screen opt-in is required for another capture.
                if old.attachments or old.include_screen:
                    self.desktop.set_draft(task.user_query)
                    self.desktop.focus_input()
                    self.desktop.show_notice(self.tr("Choose the context to include before sending again."))
                else:
                    self._launch(Exchange(old.user, read_only=old.read_only), task.user_query)
            return

        if task_id != getattr(self, "_active_worker_task_id", None) or self._harness_worker is None:
            return
        if action == "stop":
            self.cancel_active_task()
        elif action in {"pause", "resume"}:
            handler = getattr(self._harness_worker, action, None)
            if callable(handler) and handler():
                self._render_conversation()

    def _is_running(self) -> bool:
        return (
            self._harness_thread is not None
            or self._approval_id is not None
            or self._runtime_active_task_id is not None
            or self._friday_active_task_id is not None
        )

    # Conversation model and rendering

    def _current_conversation(self) -> Conversation | None:
        return self._conversations.get(self._conversation_id)

    def _create_conversation(self, initial_text: str) -> Conversation:
        title = " ".join(initial_text.split())[:80] or self.tr("Conversation")
        conversation = Conversation(uuid.uuid4().hex, title)
        self._conversations[conversation.id] = conversation
        return conversation

    def _bind_task(self, conversation: Conversation, task_id: str, exchange: Exchange) -> None:
        exchange.task_id = task_id
        conversation.turns.append(exchange)
        if len(conversation.turns) > MAX_TURNS:
            old = conversation.turns.pop(0)
            self._task_owners.pop(old.task_id, None)
        conversation.updated_at = time.time()
        self._task_owners[task_id] = conversation, exchange

    def _track_task(self, task: TaskSession) -> tuple[Conversation, Exchange]:
        tracked = self._task_owners.get(task.task_id)
        if tracked is not None:
            return tracked
        conversation = self._create_conversation(task.user_query or task.title)
        if self._conversation_id is None:
            self._conversation_id = conversation.id
        exchange = Exchange(task.user_query or task.title)
        self._bind_task(conversation, task.task_id, exchange)
        self._schedule_history_save()
        return conversation, exchange

    def _new_conversation(self) -> None:
        self._conversation_id = None
        self._history_visible = False
        self._standalone_text = ""
        self._clear_draft_context()
        self._render_conversation()
        self.desktop.focus_input()

    def _clear_draft_context(self) -> None:
        if self.wave.state == AssistantState.LISTENING:
            self.set_state(AssistantState.IDLE)
        self._stop_speech()
        self.desktop.dismiss_overlay()
        self._attachments = ()
        self._voice_draft = False
        keep_screen = bool(self.config.screen_context_always_on and self._screen_context_available)
        self._set_screen_sharing(keep_screen)
        self.desktop.set_attachments(())
        self.desktop.clear_draft()

    def _toggle_history(self) -> None:
        self._history_visible = not self._history_visible
        self._render_conversation()

    def _open_conversation(self, conversation_id: str) -> None:
        if conversation_id in self._conversations:
            if self._conversation_id != conversation_id:
                self._clear_draft_context()
            self._conversation_id = conversation_id
            self._history_visible = False
            self._render_conversation()

    def _is_conversation_active(self, conversation: Conversation) -> bool:
        if not self._is_running():
            return False
        active_ids = {
            tid for tid in (
                self._runtime_active_task_id,
                getattr(self, "_active_worker_task_id", None),
            )
            if tid
        }
        for turn in conversation.turns:
            if turn.task_id and turn.task_id in active_ids:
                return True
            if turn.status in _RUNNING_STATUSES:
                return True
        return False

    def _format_history_detail(self, conversation: Conversation) -> str:
        rel = format_relative_time(conversation.updated_at)
        if not conversation.turns:
            return rel
        if self._is_conversation_active(conversation):
            if self._approval_id is not None:
                prefix = self.tr("Review")
            elif self._harness_worker is not None and getattr(self._harness_worker, "is_paused", False):
                prefix = self.tr("Paused")
            else:
                prefix = self.tr("Working")
            return f"{prefix} · {rel}"
        last_status = conversation.turns[-1].status
        if last_status in ("failed", "blocked", "cancelled", "interrupted"):
            label_text = self.tr(_DISPLAY_STATUSES[last_status])
            return f"{label_text} · {rel}"
        return rel

    def _delete_conversation(self, conversation_id: str) -> None:
        conversation = self._conversations.get(conversation_id)
        if conversation is None:
            return
        if self._is_conversation_active(conversation):
            self.desktop.show_notice(
                self.tr("Stop the active task before deleting this conversation.")
            )
            return
        self._conversations.pop(conversation_id, None)
        for turn in conversation.turns:
            if turn.task_id:
                self._deleted_task_ids.add(turn.task_id)
                self._task_owners.pop(turn.task_id, None)
        if self._conversation_id == conversation_id:
            self._conversation_id = None
            self._standalone_text = ""
            self._clear_draft_context()
        self._schedule_history_save()
        self._render_conversation()
        self.desktop.show_notice(self.tr("Conversation deleted"))

    @staticmethod
    def _safe_text(text: str) -> str:
        from friday_harness.safety import redact_secrets

        return redact_secrets(_sanitize_stream_text(text or ""))

    @staticmethod
    def _safe_reply(text: str) -> str:
        from friday_harness.safety import redact_secrets

        return redact_secrets(visible_reply(text or "")).strip()

    def _refresh_tasks(self) -> None:
        for task in self.task_manager.list_tabs():
            if not task.user_query or not task.status:
                continue
            if self._is_friday_task(task.task_id) or task.task_id in self._deleted_task_ids:
                continue
            conversation, exchange = self._track_task(task)
            status = "cancelled" if task.task_id == self._stopped_task else task.status
            answer = self._safe_reply(task.transcript)
            if answer != exchange.assistant or status != exchange.status:
                exchange.assistant = answer
                exchange.status = status
                if status in TERMINAL_STATUSES:
                    conversation.updated_at = time.time()
                    self._schedule_history_save()

    def _approval_view(self, request: ApprovalRequest) -> ApprovalView | None:
        if request.request_id != self._approval_id or request.request_id not in self._approval_callbacks:
            return None
        from friday_harness.safety import redact_secrets

        action = request.action.replace("_", " ").strip()
        args = redact_secrets(request.args)
        arguments = json.dumps(args, ensure_ascii=False, indent=2) if args else ""
        parts = (action, request.risk_tier.replace("_", " "), request.reason, arguments)
        return ApprovalView(request.request_id, "\n".join(part for part in parts if part))

    @staticmethod
    def _humanize_step_detail(raw: str) -> str:
        """Convert raw tool/JSON output into concise human-readable step detail."""
        text = str(raw or "").strip()
        if not text:
            return ""
        # Strip leading raw function-call line when followed by "Output: ..."
        if "\nOutput:" in text:
            text = text.split("\nOutput:", 1)[1].strip()
        elif text.startswith("Output:"):
            text = text[len("Output:"):].strip()
        low = text.lower()
        if low in {"done", "ok", "true", "agent.done()"}:
            return ""
        if text.startswith("{") and text.endswith("}"):
            try:
                data = json.loads(text)
            except Exception:
                data = None
            if isinstance(data, dict):
                for key in ("message", "summary", "output", "detail"):
                    val = str(data.get(key) or "").strip()
                    if val and not (val.startswith("{") and val.endswith("}")):
                        return val
                err = str(data.get("error") or "").strip()
                if err:
                    return err
                action = str(data.get("action") or "").strip().lower()
                if action == "click":
                    btn = str(data.get("button") or "left").lower()
                    return "Right-clicked on screen." if btn == "right" else "Clicked on screen."
                if action in {"double_click", "doubleclick"}:
                    return "Double-clicked on screen."
                if action in {"type", "write"}:
                    return "Typed text."
                if action == "hotkey":
                    return "Pressed keyboard shortcut."
                if action == "scroll":
                    return "Scrolled screen."
                if data.get("success") is True:
                    return ""
        return text

    @staticmethod
    def _humanize_tool_title(verb: str, detail: str) -> str:
        """Turn raw tool call names into clean user-facing step titles."""
        raw = str(detail or verb or "").strip()
        low = raw.lower()
        if low.startswith("click(") or low == "click":
            return "Click on screen"
        if low.startswith("double_click(") or low == "double_click":
            return "Double-click on screen"
        if low.startswith("hotkey(") or low == "hotkey":
            return "Press keyboard shortcut"
        if low.startswith("scroll(") or low == "scroll":
            return "Scroll screen"
        if low.startswith("write(") or low.startswith("type("):
            return "Type text"
        if "_" in raw and "(" not in raw:
            return raw.replace("_", " ").strip().capitalize()
        return raw

    def _task_view(self, turn: Exchange) -> TaskView | None:
        task = self.task_manager.get_task(turn.task_id)
        if task is None:
            return None
        approval = self._approval_view(task.pending_approval) if task.pending_approval else None
        is_local = task.task_id == getattr(self, "_active_worker_task_id", None) and self._harness_worker is not None
        stopped = task.task_id == self._stopped_task
        paused = is_local and bool(getattr(self._harness_worker, "is_paused", False))
        if approval is None and task.status in {"idle", "done"} and not task.tool_steps and len(task.subtasks) < 2:
            return None

        status = "cancelled" if stopped else task.status
        if task.subtasks:
            steps = tuple(
                StepView(
                    self._safe_text(step.title),
                    _STEP_STATES.get(step.status.value, step.status.value),
                    self._safe_text(self._humanize_step_detail(step.detail or step.audit_reason)),
                )
                for step in task.subtasks
            )
        else:
            steps = tuple(
                StepView(
                    self._safe_text(self._humanize_tool_title(step.verb, step.detail)),
                    _STEP_STATES.get(step.status, step.status),
                    self._safe_text(self._humanize_step_detail(step.full_text or step.audit_reason)),
                )
                for step in task.tool_steps
                if step.verb.lower() not in {"thought", "done"}
                and str(step.detail or "").strip().lower() not in {"done", "agent.done()"}
            )

        total_steps = len(steps)
        done_steps = sum(1 for step in steps if step.state == "done")
        current = next((step.text for step in steps if step.state == "current"), "")
        failed_step = next((step for step in steps if step.state == "failed"), None)
        label = self.tr("Needs approval") if approval else self.tr("Paused") if paused else self.tr(
            _DISPLAY_STATUSES.get(status, "Working")
        )

        if approval:
            subtitle = self.tr("Action requires confirmation")
        elif paused:
            subtitle = self.tr("Paused")
        elif status == "done":
            if total_steps:
                noun = self.tr("step") if total_steps == 1 else self.tr("steps")
                subtitle = f"{total_steps} {noun} {self.tr('completed')}"
            else:
                subtitle = self.tr("Completed")
        elif status in _RUNNING_STATUSES:
            if total_steps:
                step_num = min(total_steps, done_steps + 1)
                subtitle = f"{self.tr('Step')} {step_num} {self.tr('of')} {total_steps}"
            else:
                subtitle = self.tr("Working on your request")
        elif status in {"failed", "error"}:
            if total_steps:
                subtitle = f"{done_steps} {self.tr('of')} {total_steps} {self.tr('steps completed')}"
            else:
                subtitle = self.tr("Could not complete task")
        else:
            if total_steps:
                subtitle = f"{self.tr('Stopped after')} {done_steps} {self.tr('of')} {total_steps} {self.tr('steps')}"
            else:
                subtitle = self.tr("Stopped")

        if current:
            current_line = current
        elif status == "done":
            current_line = self.tr("All steps completed") if total_steps > 1 else self.tr("Completed")
        elif failed_step is not None:
            current_line = failed_step.detail or failed_step.text or label
        else:
            current_line = label

        status_tone = (
            "success" if status == "done"
            else "danger" if status in {"failed", "error"}
            else "muted"
        )
        actions = []
        if is_local and status in _RUNNING_STATUSES and approval is None:
            if hasattr(self._harness_worker, "pause"):
                actions.append("resume" if paused else "pause")
            actions.append("stop")
        elif status in TERMINAL_STATUSES and task.user_query:
            actions.append("rerun")
        return TaskView(
            task.task_id, self._safe_text(task.title),
            subtitle=subtitle, status=label,
            current_step=current_line, progress=int(task.progress_pct), steps=steps,
            approval=approval, actions=tuple(actions),
            status_tone=status_tone,
        )

    def _render_conversation(self) -> None:
        view = self.desktop
        if view is None:
            return
        self._refresh_tasks()
        conversation = self._current_conversation()
        status = ""
        if self.wave.state == AssistantState.LISTENING:
            status = self.tr("Listening")
        elif self._approval_id is not None:
            status = self.tr("Review")
        elif self._harness_worker is not None and getattr(self._harness_worker, "is_paused", False):
            status = self.tr("Paused")
        elif self._is_running():
            status = self.tr("Working")
        elif conversation is not None and conversation.turns and conversation.turns[-1].status in _RUNNING_STATUSES:
            status = self.tr("Working")
        self._sync_submission_state()
        if self._history_visible:
            entries = [
                HistoryEntry(
                    item.id,
                    item.title,
                    self._format_history_detail(item),
                    deletable=not self._is_conversation_active(item),
                )
                for item in self._recent_conversations() if item.turns
            ]
            view.show_history(entries)
            view.set_header(self.tr("History"), "", status, self._is_running())
        elif conversation is not None and conversation.turns:
            turns: list[MessageView] = []
            cards: dict[int, TaskView] = {}
            for exchange in conversation.turns:
                turns.append(MessageView("user", exchange.user))
                card = self._task_view(exchange)
                is_latest = exchange is conversation.turns[-1]
                is_active = is_latest and exchange.status not in TERMINAL_STATUSES and (
                    self._is_running() or exchange.status in _RUNNING_STATUSES
                )
                if exchange.assistant or card is not None or is_active:
                    streaming = is_latest and exchange.status not in TERMINAL_STATUSES
                    thinking = is_active and not exchange.assistant and card is None
                    turns.append(
                        MessageView("assistant", exchange.assistant, streaming=streaming, thinking=thinking)
                    )
                    if card is not None:
                        cards[len(turns) - 1] = card
            date = datetime.fromtimestamp(conversation.updated_at).astimezone()
            date_label = self.tr("Today") if date.date() == datetime.now().date() else date.strftime("%x")
            view.show_conversation(turns, date_label=date_label, tasks=cards)
            subtitle = self.tr("Desktop task") if cards else ""
            view.set_header(conversation.title, subtitle, status, self._is_running())
        elif self._standalone_text:
            view.show_conversation([MessageView("assistant", self._standalone_text)])
        else:
            view.show_welcome()
            if status:
                view.set_header("", "", status, self._is_running())
        if self.wave.state == AssistantState.LISTENING:
            footer = self.tr("Listening")
        else:
            footer = self.tr("Local · Screen on") if self._share_screen else self.tr("Local")
        view.set_footer_status(footer)

    def _recent_conversations(self) -> list[Conversation]:
        return sorted(self._conversations.values(), key=lambda item: item.updated_at, reverse=True)[:MAX_CONVERSATIONS]

    def _schedule_history_save(self) -> None:
        self._history_dirty = True
        if not self._shutting_down:
            self._save_timer.start()

    def _persist_history(self) -> None:
        if self._shutting_down:
            return
        if self._write_future is not None and not self._write_future.done():
            self._schedule_history_save()
            return
        self._history_dirty = False
        records = [item.saved_record() for item in self._recent_conversations() if item.turns]
        self._write_future = self._history_writer.submit(save_history, self._history_path, records)

    def shutdown_workers(self, timeout_ms: int = 1500) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        bridge = self._runtime_bridge
        if bridge is not None:
            try:
                bridge.shutdown()
            except Exception:
                pass
        self._runtime_active_task_id = None
        self._friday_active_task_id = None
        self._save_timer.stop()
        self._render_timer.stop()
        self._approval_timeout.stop()
        self._position_save_timer.stop()
        self._probe_timer.stop()
        self._stop_speech()
        self._friday_mode.exit()
        super().shutdown_workers(timeout_ms)
        self._refresh_tasks()
        records = [item.saved_record() for item in self._recent_conversations() if item.turns]
        if records or self._history_dirty:
            self._history_dirty = False
            self._history_writer.submit(save_history, self._history_path, records)
        self._history_writer.shutdown(wait=True)

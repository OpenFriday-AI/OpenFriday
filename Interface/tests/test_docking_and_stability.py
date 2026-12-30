"""Headless regression & stress tests for right-edge docking, AcousticWave, and QThread stability."""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

try:
    from PyQt6.QtCore import QEvent, QObject, QRect, QRectF, QSize, Qt, pyqtSignal
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtCore import QEvent, QObject, QRect, QRectF, QSize, Qt, Signal as pyqtSignal
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

from Interface.friday_ui.core.config import ConfigManager
from Interface.friday_ui.core.execution_control import ExecutionControl
from Interface.friday_ui.core.state import AssistantState
from Interface.friday_ui.ui import assistant_window, desktop_window
from Interface.friday_ui.ui.acoustic_wave import AcousticWave, WaveStyle
from Interface.friday_ui.ui.desktop_components import VoiceOrb


class FakeScreen(QObject):
    """Minimal QScreen stand-in emitting real Qt geometry change signals."""

    geometryChanged = pyqtSignal(QRect)
    availableGeometryChanged = pyqtSignal(QRect)

    def __init__(self, geom: QRect, avail: QRect | None = None) -> None:
        super().__init__()
        self._geom = QRect(geom)
        self._avail = QRect(avail if avail is not None else geom)

    def geometry(self) -> QRect:
        return QRect(self._geom)

    def availableGeometry(self) -> QRect:
        return QRect(self._avail)

    def set_available(self, avail: QRect) -> None:
        self._avail = QRect(avail)
        self.availableGeometryChanged.emit(QRect(self._avail))

    def set_geometry(self, geom: QRect, avail: QRect | None = None) -> None:
        self._geom = QRect(geom)
        if avail is not None:
            self._avail = QRect(avail)
        self.geometryChanged.emit(QRect(self._geom))


class StressWorker(QObject):
    """QThread-backed worker supporting scripted delays, pause checkpoints, approvals, and stale-signal probes."""

    agent_event_emitted = pyqtSignal(dict)
    token_emitted = pyqtSignal(str)
    approval_requested = pyqtSignal(dict)
    task_initialized = pyqtSignal(dict)
    subtask_updated = pyqtSignal(dict)
    context_updated = pyqtSignal(dict)
    hud_hint = pyqtSignal(dict)
    harness_step_ready = pyqtSignal(str, str, str, str, bool)
    state_changed = pyqtSignal(str)
    execution_complete = pyqtSignal(str)
    ui_visibility_requested = pyqtSignal(bool, object)
    finished = pyqtSignal()

    started_queries: list[str] = []
    approval_outcomes: list[tuple[str, bool]] = []
    active_instances: list["StressWorker"] = []

    def __init__(
        self,
        query: str,
        task_id: str,
        *,
        attachments=(),
        conversation_history=(),
        include_screen: bool = False,
        read_only: bool = False,
        native_chat: bool = False,
        **_kwargs,
    ) -> None:
        super().__init__()
        self.query = query
        self.task_id = task_id
        self._control = ExecutionControl()
        self._approval_lock = threading.Lock()
        self._pending_approvals: dict[str, tuple[threading.Event, list[bool]]] = {}
        self.started_event = threading.Event()
        self.checkpoint_reached = threading.Event()
        self.started_queries.append(query)
        self.active_instances.append(self)

    @property
    def is_paused(self) -> bool:
        return self._control.paused

    def pause(self) -> bool:
        return self._control.pause()

    def resume(self) -> bool:
        return self._control.resume()

    def cancel(self) -> None:
        self._control.cancel()
        with self._approval_lock:
            for ev, box in list(self._pending_approvals.values()):
                box[0] = False
                ev.set()

    def resolve_approval(self, request_id: str, approved: bool) -> None:
        with self._approval_lock:
            entry = self._pending_approvals.get(request_id)
            if entry is not None:
                ev, box = entry
                if ev.is_set():
                    return
                box[0] = bool(approved) and not self._control.cancelled
                ev.set()

    def _emit_event(self, event_type: str, **payload) -> None:
        self.agent_event_emitted.emit({
            "event_type": event_type,
            "task_id": self.task_id,
            "payload": payload,
        })

    def run(self) -> None:
        try:
            self.started_event.set()
            self._emit_event("task_started", objective=self.query)

            if self.query.startswith("PAUSE:"):
                self._emit_event("token_delta", delta="Working before checkpoint...")
                # Poll briefly until paused or cancelled, then block at cooperative checkpoint.
                deadline = time.monotonic() + 2.0
                while not self._control.paused and not self._control.cancelled and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.checkpoint_reached.set()
                if self._control.is_set():
                    self._emit_event("task_finished", status="cancelled", final_response="Task cancelled.")
                    self.execution_complete.emit("Task cancelled.")
                    return
                self._emit_event("task_finished", status="done", final_response=f"Resumed:{self.query}")
                self.execution_complete.emit(f"Resumed:{self.query}")
                return

            if self.query.startswith("APPROVE:"):
                req_id = f"req-{self.task_id}"
                ev = threading.Event()
                box = [False]
                with self._approval_lock:
                    self._pending_approvals[req_id] = (ev, box)
                if not self._control.begin_approval():
                    self.approval_outcomes.append((self.query, False))
                    self.execution_complete.emit("Task cancelled.")
                    return
                try:
                    self.approval_requested.emit({
                        "request_id": req_id,
                        "task_id": self.task_id,
                        "action": "write_file",
                        "args": {"path": "/tmp/demo.txt"},
                        "reason": "Confirm demo write",
                        "timeout_s": 5,
                    })
                    ev.wait(3.0)
                    approved = bool(box[0]) and not self._control.cancelled
                finally:
                    with self._approval_lock:
                        self._pending_approvals.pop(req_id, None)
                    self._control.end_approval()
                self.approval_outcomes.append((self.query, approved))
                status = "cancelled" if self._control.cancelled else ("done" if approved else "blocked")
                reply = "Task cancelled." if self._control.cancelled else (
                    f"Approved:{self.query}" if approved else "Action denied."
                )
                self._emit_event("task_finished", status=status, final_response=reply)
                self.execution_complete.emit(reply)
                return

            if self.query.startswith("SLOW:"):
                self._emit_event("token_delta", delta=f"Slow start {self.query}")
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline:
                    if self._control.is_set():
                        # Even if a retired worker emits late signals, the window must ignore them.
                        self._emit_event("token_delta", delta="STALE_LATE_TOKEN")
                        self._emit_event("task_finished", status="cancelled", final_response="STALE_REPLY")
                        self.execution_complete.emit("STALE_REPLY")
                        return
                    time.sleep(0.01)
                self._emit_event("task_finished", status="done", final_response=f"SlowDone:{self.query}")
                self.execution_complete.emit(f"SlowDone:{self.query}")
                return

            # Fast consecutive query
            reply = f"Reply:{self.query}"
            self._emit_event("token_delta", delta=reply)
            self._emit_event("task_finished", status="done", final_response=reply)
            self.execution_complete.emit(reply)
        finally:
            self._control.finish()
            self.finished.emit()


def wait_until(predicate, ms: int = 3500) -> None:
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def desktop_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qapp: QApplication):
    StressWorker.started_queries.clear()
    StressWorker.approval_outcomes.clear()
    StressWorker.active_instances.clear()
    monkeypatch.setenv("FRIDAY_RUNTIME_ENGINE", "legacy")
    monkeypatch.setattr(desktop_window, "HarnessExecutionWorker", StressWorker)
    monkeypatch.setattr(assistant_window, "HarnessExecutionWorker", StressWorker)
    cfg = ConfigManager(tmp_path / "config.json")
    win = desktop_window.DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history.json")
    win.show()
    qapp.processEvents()
    yield win
    win.shutdown_workers()
    try:
        hud = getattr(win, "action_hud", None)
        if hud is not None:
            hud.hide_immediate()
            for overlay in (getattr(hud, "canvas_overlay", None), getattr(hud, "_target_highlight", None), hud):
                if overlay is not None:
                    overlay.close()
                    overlay.deleteLater()
        pill = getattr(getattr(win, "_friday_mode", None), "pill", None)
        if pill is not None:
            pill.close()
            pill.deleteLater()
    except RuntimeError:
        pass
    win.close()
    win.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


# ---------------------------------------------------------------------------
# 1. Right-Edge Docking & Multi-Monitor / HiDPI / Screen Change Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("geom", "avail", "expected_w"),
    [
        # Primary monitor with top bar + bottom taskbar insets
        (QRect(0, 0, 1920, 1080), QRect(0, 32, 1920, 1000), 428),
        # Secondary monitor to the left with negative X and Y origins + panel inset
        (QRect(-1920, -120, 1920, 1080), QRect(-1920, -88, 1920, 1008), 428),
        # Secondary monitor to the right with positive offset and right-side dock inset
        (QRect(1920, 0, 2560, 1440), QRect(1920, 28, 2500, 1364), 428),
        # Small / high-DPI logical viewport narrower than SIDEBAR_WIDTH (must clamp safely)
        (QRect(0, 0, 360, 500), QRect(0, 24, 360, 440), 360),
    ],
)
def test_right_edge_docking_across_monitors_and_insets(
    desktop_win, monkeypatch: pytest.MonkeyPatch, geom: QRect, avail: QRect, expected_w: int
) -> None:
    screen = FakeScreen(geom, avail)
    monkeypatch.setattr(desktop_win, "_target_screen", lambda: screen)
    desktop_win._sync_screen_watchers()
    desktop_win.snap_to_right(persist=False)

    rect = desktop_win.geometry()
    assert rect.width() == expected_w
    assert rect.height() == avail.height()
    assert rect.right() == avail.right()
    assert rect.top() == avail.top()
    assert rect.bottom() == avail.bottom()
    assert avail.contains(rect)


def test_docked_window_reanchors_on_available_geometry_and_screen_changes(
    desktop_win, monkeypatch: pytest.MonkeyPatch, qapp: QApplication
) -> None:
    screen_a = FakeScreen(QRect(0, 0, 1920, 1080), QRect(0, 0, 1920, 1040))
    active = [screen_a]
    monkeypatch.setattr(desktop_win, "_target_screen", lambda: active[0])
    desktop_win._sync_screen_watchers()
    desktop_win.snap_to_right(persist=True)
    assert desktop_win.geometry().right() == 1919
    assert desktop_win.geometry().height() == 1040

    # Taskbar grows / top panel appears -> availableGeometryChanged must re-anchor automatically
    screen_a.set_available(QRect(0, 36, 1860, 960))
    qapp.processEvents()
    assert desktop_win.geometry().right() == 1859
    assert desktop_win.geometry().top() == 36
    assert desktop_win.geometry().height() == 960

    # Moving to a negative-origin secondary monitor triggers screenChanged -> re-anchors to new screen
    screen_b = FakeScreen(QRect(-1440, 0, 1440, 900), QRect(-1440, 24, 1440, 840))
    active[0] = screen_b
    desktop_win._on_window_screen_changed(screen_b)
    qapp.processEvents()
    assert desktop_win.geometry().right() == -1
    assert desktop_win.geometry().top() == 24
    assert desktop_win.geometry().height() == 840


def test_floating_docked_collapsed_preserves_floating_dimensions(
    desktop_win, monkeypatch: pytest.MonkeyPatch
) -> None:
    screen = FakeScreen(QRect(0, 0, 1920, 1080), QRect(0, 32, 1920, 1008))
    monkeypatch.setattr(desktop_win, "_target_screen", lambda: screen)
    desktop_win.snap_to_right(persist=True)

    # Switch to floating and customize position & size
    desktop_win._on_dock_mode_selected("floating")
    desktop_win.setGeometry(140, 120, 370, 460)
    custom = QRect(desktop_win.geometry())
    assert custom == QRect(140, 120, 370, 460)

    # Floating -> collapsed -> expanded preserves floating rect
    desktop_win.set_collapsed(True, animate=False)
    assert desktop_win.is_collapsed
    assert desktop_win.width() == desktop_win.COLLAPSED_WIDTH
    desktop_win.set_collapsed(False, animate=False)
    assert desktop_win.geometry() == custom

    # Floating -> docked -> floating preserves custom floating dimensions
    desktop_win.snap_to_right(persist=True)
    assert desktop_win.geometry().right() == screen.availableGeometry().right()
    assert desktop_win.geometry().height() == screen.availableGeometry().height()
    assert desktop_win.width() == 428

    desktop_win._on_dock_mode_selected("floating")
    assert desktop_win.geometry() == custom

    # Floating -> collapse -> dock -> expand -> floating still remembers custom size
    desktop_win.set_collapsed(True, animate=False)
    desktop_win.snap_to_right(persist=True)
    desktop_win.set_collapsed(False, animate=False)
    assert desktop_win.geometry().right() == screen.availableGeometry().right()
    desktop_win._on_dock_mode_selected("floating")
    assert desktop_win.geometry() == custom


# ---------------------------------------------------------------------------
# 2. AcousticWave State Transitions, All 4 Styles, and Timer Lifecycle
# ---------------------------------------------------------------------------


def test_acoustic_wave_damped_state_transitions_and_all_styles(qapp: QApplication) -> None:
    wave = AcousticWave(WaveStyle.HARMONIC)
    assert wave.activity == 0.0

    # Smooth exponential ramp on IDLE -> LISTENING (no single-frame snap)
    wave.set_state(AssistantState.LISTENING)
    wave.update(0.016)
    assert 0.0 < wave.activity < 0.25
    for _ in range(180):
        wave.update(0.016)
    assert wave.activity > 0.99

    # Distinct damped equilibrium for THINKING and SPEAKING
    wave.set_state(AssistantState.THINKING)
    for _ in range(180):
        wave.update(0.016)
    thinking_activity = wave.activity
    assert 0.48 <= thinking_activity <= 0.52

    wave.set_state(AssistantState.SPEAKING)
    for _ in range(180):
        wave.update(0.016)
    speaking_activity = wave.activity
    assert 0.75 <= speaking_activity <= 0.81
    assert thinking_activity < speaking_activity < 1.0

    # Smooth return to IDLE & pulse decay
    wave.pulse_energy(2.0)
    wave.set_audio_level(0.9)
    wave.set_state(AssistantState.IDLE)
    assert wave.audio_level == 0.0
    for _ in range(240):
        wave.update(0.016)
    assert wave.activity == 0.0
    assert wave.energy_pulse == 0.0

    # Non-finite input guards
    wave.update(float("nan"))
    wave.set_audio_level(float("inf"))
    wave.pulse_energy(float("nan"))
    assert math.isfinite(wave.activity) and math.isfinite(wave.time) and math.isfinite(wave.audio_level)

    # All 4 styles render distinctly and cleanly on dark and light surfaces
    for light in (False, True):
        frames = []
        for style in (WaveStyle.WHISPER, WaveStyle.CHROMATIC, WaveStyle.HARMONIC, WaveStyle.BRAIDED):
            wave.set_wave_style(style)
            img = QImage(QSize(120, 120), QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            painter = QPainter(img)
            wave.render_in_rect(painter, QRectF(0, 0, 120, 120), light_surface=light, reduced_motion=True)
            # Zero-size rect must be a safe no-op
            wave.render_in_rect(painter, QRectF(0, 0, 0, 0), light_surface=light)
            painter.end()
            frames.append(img)
        assert all(a != b for i, a in enumerate(frames) for b in frames[i + 1:])


def test_voice_orb_and_pill_timer_lifecycle(desktop_win, qapp: QApplication) -> None:
    # Standalone VoiceOrb starts animating when shown and stops when hidden
    orb = VoiceOrb(desktop_win.wave)
    try:
        orb.show()
        qapp.processEvents()
        assert orb._animation.isActive()
        assert not desktop_win.anim_timer.isActive()

        orb.hide()
        qapp.processEvents()
        assert not orb._animation.isActive()
    finally:
        orb.close()

    # Settings wave preview timer runs only while Settings is visible and motion is enabled
    desktop_win.desktop.open_settings()
    qapp.processEvents()
    preview = desktop_win.desktop._wave_selector._thumbnail
    assert preview._timer.isActive()

    desktop_win.hide()
    qapp.processEvents()
    assert not preview._timer.isActive()
    assert not desktop_win.anim_timer.isActive()

    desktop_win.show()
    desktop_win.desktop.open_settings()
    qapp.processEvents()
    assert preview._timer.isActive()
    desktop_win.desktop.close_settings()

    # Collapsing to pill starts pill anim_timer
    desktop_win.set_collapsed(True, animate=False, persist=False)
    qapp.processEvents()
    assert desktop_win.anim_timer.isActive()

    # Reduced motion stops pill anim_timer too
    desktop_win.config_manager.update(reduced_motion=True)
    qapp.processEvents()
    assert not desktop_win.anim_timer.isActive()
    assert not preview._timer.isActive()


# ---------------------------------------------------------------------------
# 3. Multi-Message, Interruption, Pause/Resume, HITL Approval & Shutdown
# ---------------------------------------------------------------------------


def test_six_consecutive_back_to_back_queries_no_races(desktop_win) -> None:
    for idx in range(1, 7):
        prompt = f"Query #{idx}"
        desktop_win.desktop.set_draft(prompt)
        QTest.keyClick(desktop_win.desktop.input, Qt.Key.Key_Return)
        wait_until(
            lambda idx=idx: desktop_win._harness_thread is None
            and desktop_win._current_conversation() is not None
            and len(desktop_win._current_conversation().turns) == idx
            and desktop_win._current_conversation().turns[-1].assistant == f"Reply:Query #{idx}"
        )

    assert len(desktop_win._current_conversation().turns) == 6
    assert desktop_win._retiring_runs == []
    assert desktop_win._harness_thread is None


def test_interrupt_active_query_with_stop_and_with_new_prompt(desktop_win) -> None:
    # 1. Stop mid-run, then immediately run a clean follow-up
    desktop_win.handle_external_query("SLOW:first")
    wait_until(lambda: bool(StressWorker.active_instances) and StressWorker.active_instances[-1].started_event.is_set())
    # While running, a second DesktopAssistantWindow submission is gated rather than clobbering state
    assert desktop_win._launch(desktop_window.Exchange("Blocked while busy"), "Blocked while busy") is False
    desktop_win.cancel_active_task()
    wait_until(lambda: desktop_win._harness_thread is None and not desktop_win._retiring_runs)
    assert desktop_win._current_conversation().turns[-1].status == "cancelled"
    assert "STALE" not in desktop_win._current_conversation().turns[-1].assistant

    # 2. Supersede a live running query directly via base AssistantWindow.handle_external_query
    desktop_win.handle_external_query("SLOW:superseded")
    wait_until(lambda: StressWorker.active_instances[-1].started_event.is_set())
    assistant_window.AssistantWindow.handle_external_query(desktop_win, "Fresh winner")
    wait_until(
        lambda: desktop_win._harness_thread is None
        and not desktop_win._retiring_runs
        and desktop_win._current_conversation().turns[-1].assistant == "Reply:Fresh winner"
    )
    assert desktop_win._current_conversation().turns[-1].status == "done"
    assert "STALE" not in desktop_win._current_conversation().turns[-1].assistant


def test_pause_resume_and_stop_while_paused(desktop_win) -> None:
    # Pause then resume -> completes normally
    desktop_win.handle_external_query("PAUSE:resume-me")
    wait_until(lambda: StressWorker.active_instances[-1].started_event.is_set())
    task_id = desktop_win._current_conversation().turns[-1].task_id
    desktop_win.desktop.task_action.emit(task_id, "pause")
    wait_until(lambda: StressWorker.active_instances[-1].checkpoint_reached.is_set())
    assert desktop_win._harness_worker.is_paused

    desktop_win.desktop.task_action.emit(task_id, "resume")
    wait_until(
        lambda: desktop_win._harness_thread is None
        and desktop_win._current_conversation().turns[-1].assistant == "Resumed:PAUSE:resume-me"
    )

    # Pause then stop -> unblocks checkpoint and cancels cleanly
    desktop_win.handle_external_query("PAUSE:cancel-me")
    wait_until(lambda: StressWorker.active_instances[-1].started_event.is_set())
    task_id = desktop_win._current_conversation().turns[-1].task_id
    desktop_win.desktop.task_action.emit(task_id, "pause")
    wait_until(lambda: StressWorker.active_instances[-1].checkpoint_reached.is_set())
    desktop_win.desktop.task_action.emit(task_id, "stop")
    wait_until(
        lambda: desktop_win._harness_thread is None
        and desktop_win._current_conversation().turns[-1].status == "cancelled"
    )


def test_hitl_approval_during_rapid_state_changes_and_cancel(desktop_win) -> None:
    # Approve path
    desktop_win.handle_external_query("APPROVE:allow")
    wait_until(lambda: desktop_win._approval_id is not None)
    req_id = desktop_win._approval_id
    desktop_win._resolve_active_approval(req_id, True)
    wait_until(
        lambda: desktop_win._harness_thread is None
        and desktop_win._current_conversation().turns[-1].assistant == "Approved:APPROVE:allow"
    )
    assert ("APPROVE:allow", True) in StressWorker.approval_outcomes

    # Cancel mid-approval -> fail-closed even if a late approve arrives
    desktop_win.handle_external_query("APPROVE:cancel-race")
    wait_until(lambda: desktop_win._approval_id is not None)
    req_id = desktop_win._approval_id
    worker = desktop_win._harness_worker
    desktop_win.cancel_active_task()
    worker.resolve_approval(req_id, True)
    wait_until(lambda: desktop_win._harness_thread is None and not desktop_win._retiring_runs)
    assert desktop_win._approval_id is None
    assert ("APPROVE:cancel-race", False) in StressWorker.approval_outcomes


def test_shutdown_workers_with_live_and_retiring_threads_and_pending_approval(desktop_win) -> None:
    # Start a slow worker, supersede it via base handle_external_query so it enters _retiring_runs,
    # then enter pending approval on the new live worker
    desktop_win.handle_external_query("SLOW:retiring-on-quit")
    wait_until(lambda: StressWorker.active_instances[-1].started_event.is_set())
    assistant_window.AssistantWindow.handle_external_query(desktop_win, "APPROVE:live-on-quit")
    wait_until(lambda: desktop_win._approval_id is not None)

    desktop_win.shutdown_workers(timeout_ms=2000)
    # Idempotent second call must also be safe
    desktop_win.shutdown_workers(timeout_ms=2000)

    assert desktop_win._harness_thread is None
    assert desktop_win._harness_worker is None
    assert desktop_win._retiring_runs == []
    assert desktop_win._approval_id is None
    assert not desktop_win._approval_timeout.isActive()
    assert not desktop_win._render_timer.isActive()
    assert not desktop_win._save_timer.isActive()
    assert not desktop_win.anim_timer.isActive()

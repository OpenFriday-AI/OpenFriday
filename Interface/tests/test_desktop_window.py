"""Regression coverage for the desktop surface installed by the launcher."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

try:
    from PyQt6.QtCore import QObject, QPoint, QPropertyAnimation, QRect, Qt, pyqtSignal
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QPushButton
except ImportError:
    from PySide6.QtCore import QObject, QPoint, QPropertyAnimation, QRect, Qt, Signal as pyqtSignal
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton

from Interface.friday_ui.core.config import ConfigManager
from Interface.friday_ui.core.conversation_history import load_history
from Interface.friday_ui.core.state import AssistantState
from Interface.friday_ui.ui import desktop_window
from Interface.friday_ui.ui.desktop_components import TaskCard
from Interface.friday_ui.ui.desktop_view import ApprovalView, MessageView, TaskView


class ScriptedWorker(QObject):
    """Exercises real QThread delivery through the shared controller."""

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
    finished = pyqtSignal()

    calls = []

    def __init__(
        self, query, task_id, *, attachments=(), conversation_history=(),
        include_screen=False, read_only=False, native_chat=False, **_kwargs,
    ):
        super().__init__()
        self.query = query
        self.task_id = task_id
        self.review = threading.Event()
        self.approved = False
        self.is_paused = False
        assert native_chat
        self.calls.append((query, attachments, conversation_history, include_screen, read_only))

    def emit_event(self, name, **payload):
        self.agent_event_emitted.emit({
            "event_type": name, "task_id": self.task_id, "payload": payload,
        })

    def run(self):
        if self.query == "Show a code example":
            code = "Example:\n\n```python\nprint(42)\n```"
            private = "<think>private reasoning</think><tool_call>hidden action</tool_call>"
            self.token_emitted.emit(private + code)
            self.execution_complete.emit(private + code)
            self.finished.emit()
            return
        self.emit_event("task_started", objective=self.query)
        self.emit_event("token_delta", delta="<thought>private reasoning</thought>Answer so far")
        if self.query == "Review this change":
            self.emit_event("plan_created", subtasks=[
                {"step_id": "review", "title": "Review proposed change", "status": "done"},
                {"step_id": "apply", "title": "Apply approved change", "status": "active"},
            ])
            request = {
                "request_id": "review-change", "task_id": self.task_id,
                "action": "move_file", "args": {"path": "/tmp/example"},
                "reason": "Review the proposed path.", "timeout_s": 2,
            }
            self.approval_requested.emit(request)
            self.review.wait(3)
            status = "done" if self.approved else "blocked"
        elif self.query == "Wait for stop":
            self.review.wait(3)
            status = "cancelled"
        else:
            status = "done"
        self.emit_event("task_finished", status=status, final_response="Visible answer")
        self.execution_complete.emit("Visible answer")
        self.finished.emit()

    def resolve_approval(self, request_id, approved):
        assert request_id == "review-change"
        self.approved = approved
        self.review.set()

    def cancel(self):
        self.review.set()

    def pause(self):
        self.is_paused = True
        return True

    def resume(self):
        self.is_paused = False
        return True


def wait_until(predicate, ms=3000):
    for _ in range(ms // 10):
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


@pytest.fixture(scope="session")
def desktop_qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path, monkeypatch, desktop_qapp):
    ScriptedWorker.calls.clear()
    monkeypatch.setenv("FRIDAY_RUNTIME_ENGINE", "legacy")
    monkeypatch.setattr(desktop_window, "HarnessExecutionWorker", ScriptedWorker)
    config = ConfigManager(tmp_path / "config.json")
    win = desktop_window.DesktopAssistantWindow(config_manager=config, history_path=tmp_path / "history.json")
    win.show()
    desktop_qapp.processEvents()
    yield win
    win.shutdown_workers()
    win.hide()
    desktop_qapp.processEvents()


def submit(win, text):
    win.desktop.set_draft(text)
    QTest.keyClick(win.desktop.input, Qt.Key.Key_Return)


def test_production_window_streams_and_keeps_per_conversation_context(window, tmp_path):
    win = window
    assert win.width() == 428
    assert win.desktop.isVisible() and not win._body_widget.isVisible()
    win.resize(320, 420)
    assert win.width() == 320

    submit(win, "First message")
    wait_until(lambda: win._harness_thread is None and win._current_conversation().turns[0].assistant == "Visible answer")
    first_id = win._current_conversation().id

    submit(win, "Follow-up")
    wait_until(lambda: win._harness_thread is None and len(win._current_conversation().turns) == 2)
    assert ScriptedWorker.calls[-1][2] == (("First message", "Visible answer"),)
    win.set_assistant_text("Updated through IPC")
    wait_until(lambda: win._current_conversation().turns[-1].assistant == "Updated through IPC")

    win.desktop.new_requested.emit()
    submit(win, "Separate conversation")
    wait_until(lambda: win._harness_thread is None)
    assert ScriptedWorker.calls[-1][2] == ()
    win.desktop.history_requested.emit()
    win.desktop.conversation_requested.emit(first_id)
    assert win._current_conversation().id == first_id
    win.desktop.set_draft("Kept while hidden")
    win.desktop.close_requested.emit()
    assert not win.isVisible()
    win.show()
    assert win.desktop.draft() == "Kept while hidden"

    win.shutdown_workers()
    contents = (tmp_path / "history.json").read_text()
    assert "private reasoning" not in contents
    assert len(load_history(tmp_path / "history.json")[first_id].turns) == 2


def test_floating_window_resizes_and_restores_its_size_after_collapsing(window):
    grip = window._resize_grip
    assert grip.isHidden()
    window._on_dock_mode_selected("floating")
    window.set_collapsed(True, animate=False)
    window.set_collapsed(False, animate=False)
    assert window._available_screen_rect().contains(window.geometry())

    window.move(40, 40)
    window.resize(350, 400)
    assert grip.isVisible()
    corner = window.grab(grip.geometry()).toImage()
    grip.hide()
    assert window.grab(grip.geometry()).toImage() == corner
    grip.show()

    start = grip.rect().center()
    QTest.mousePress(grip, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(grip, start + QPoint(30, 40))
    QTest.mouseRelease(grip, Qt.MouseButton.LeftButton, pos=start)
    resized = window.size()
    assert (resized.width(), resized.height()) == (380, 440)

    window.set_collapsed(True, animate=False)
    assert grip.isHidden()
    window.set_collapsed(False, animate=False)
    assert window.size() == resized
    assert grip.isVisible()

    window.snap_to_right()
    assert grip.isHidden()
    assert window.geometry().right() == window._available_screen_rect().right()
    assert window.height() == window._available_screen_rect().height()
    assert window.width() == 428


def test_finished_geometry_animation_releases_its_qt_object(window):
    window.set_collapsed(True, persist=False)
    wait_until(lambda: window._geom_anim is None)
    wait_until(lambda: not any(
        animation.propertyName() == b"geometry" for animation in window.findChildren(QPropertyAnimation)
    ), ms=250)


def test_present_reopens_hidden_and_minimized_windows(window):
    window.hide()
    window.present()
    assert window.isVisible() and window.desktop.isVisible()
    window.showMinimized()
    assert window.isMinimized()
    window.present()
    assert window.isVisible() and not window.isMinimized()


def test_synth_wave_renders_in_welcome_and_collapsed_modes(window):
    orb = window.desktop._orb
    assert orb._animation.isActive()
    window.config_manager.update(reduced_motion=True)
    assert not orb._animation.isActive()

    expanded_frames, compact_frames = [], []
    for style in range(1, 5):
        window.set_wave_style(style)
        expanded_frames.append(orb.grab().toImage())
        window.set_collapsed(True, animate=False, persist=False)
        compact_frames.append(window.grab(QRect(10, (window.height() - 44) // 2, 44, 44)).toImage())
        window.set_collapsed(False, animate=False, persist=False)

    for frames in (expanded_frames, compact_frames):
        assert all(frame != other for index, frame in enumerate(frames) for other in frames[index + 1:])
    assert window.config.wave_style == 4
    idle = orb.grab().toImage()
    window.set_state(AssistantState.LISTENING)
    assert idle != orb.grab().toImage()
    assert not orb._animation.isActive()


def test_settings_arrows_cycle_and_save_each_synth_wave(window, desktop_qapp):
    window.resize(320, 420)
    settings = window.desktop
    QTest.mouseClick(settings._settings_button, Qt.MouseButton.LeftButton)
    selector = settings._wave_selector
    assert selector._name.accessibleName() == "Acoustic Ripples"
    assert selector._position.text() == "3 of 4"
    assert selector._previous.isVisible() and selector._next.isVisible()
    initial_preview = selector.grab(selector._thumbnail.geometry()).toImage()
    parts = (selector, selector._previous, selector._thumbnail, selector._name, selector._position, selector._next)
    initial_geometry = tuple(part.geometry() for part in parts)

    for style, name in ((4, "Omni Braid"), (1, "Pearl & Lilac"), (2, "Chromatic Ribbons"), (3, "Acoustic Ripples")):
        QTest.mouseClick(selector._next, Qt.MouseButton.LeftButton)
        desktop_qapp.processEvents()
        assert tuple(part.geometry() for part in parts) == initial_geometry
        assert selector._name.accessibleName() == name
        assert selector._position.text() == f"{style} of 4"
        assert window.get_wave_style() == style
        assert ConfigManager(window.config_manager.config_path).config.wave_style == style
        if style == 4:
            assert selector.grab(selector._thumbnail.geometry()).toImage() != initial_preview

    window.set_wave_style(1)
    assert selector._name.accessibleName() == "Pearl & Lilac"
    QTest.mouseClick(selector._previous, Qt.MouseButton.LeftButton)
    assert window.get_wave_style() == 4
    QTest.keyClick(selector._previous, Qt.Key.Key_Right)
    assert window.get_wave_style() == 1
    QTest.keyClick(selector._previous, Qt.Key.Key_Left)
    assert window.get_wave_style() == 4


def test_native_approval_uses_matching_callback_and_denies_hidden_review(window):
    win = window
    submit(win, "Review this change")
    wait_until(lambda: win._approval_id == "review-change")
    assert win._current_conversation().turns[-1].assistant == "Answer so far"
    button = win.desktop.findChild(QPushButton, "primaryAction")
    assert button is not None and button.isVisible()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    wait_until(lambda: win._harness_thread is None and win._current_conversation().turns[-1].status == "done")

    submit(win, "Review this change")
    wait_until(lambda: win._approval_id == "review-change")
    current_ids = {card.task_id for card in win.desktop.findChildren(TaskCard) if card.isVisible()}
    assert current_ids == {turn.task_id for turn in win._current_conversation().turns}
    win.desktop.close_requested.emit()
    wait_until(lambda: win._harness_thread is None and win._current_conversation().turns[-1].status == "blocked")
    assert win._approval_id is None and not win.isVisible()


def test_appended_approval_card_is_visible_when_the_conversation_render_returns(window):
    view = window.desktop
    messages = [MessageView("user", "First request"), MessageView("assistant", "First reply")]
    view.show_conversation(messages)
    view.show_conversation(
        [*messages, MessageView("user", "Second request"), MessageView("assistant", "Review this action")],
        tasks={3: TaskView("second", "Second request", approval=ApprovalView("review", "Move a file"))},
    )
    card = view.findChild(TaskCard)
    assert card is not None and card.isVisible()


def test_external_review_expires_without_user_interaction(window):
    decisions = []
    window.request_human_approval({
        "request_id": "deadline", "task_id": "external-task", "action": "move_file", "timeout_s": 1,
    }, decisions.append)
    assert window._approval_id == "deadline"
    wait_until(lambda: decisions == [False], ms=2000)
    assert window._approval_id is None


def test_inline_pause_resume_and_stop_apply_only_to_the_current_worker(window):
    win = window
    submit(win, "Wait for stop")
    wait_until(lambda: win._current_conversation().turns[-1].assistant == "Answer so far")
    assert not win.desktop._microphone.isEnabled()
    task_id = win._current_conversation().turns[-1].task_id
    win.desktop.task_action.emit("unrelated-task", "pause")
    assert not win._harness_worker.is_paused
    win.desktop.task_action.emit(task_id, "pause")
    assert win._harness_worker.is_paused
    win.desktop.task_action.emit(task_id, "resume")
    assert not win._harness_worker.is_paused
    win.desktop.task_action.emit(task_id, "stop")
    wait_until(lambda: win._harness_thread is None and win._current_conversation().turns[-1].status == "cancelled")
    assert win._current_conversation().turns[-1].assistant == "Task cancelled."
    assert win.desktop._microphone.isEnabled()


def test_missing_audio_worker_does_not_leave_the_microphone_checked(window):
    microphone = window.desktop._microphone
    QTest.mouseClick(microphone, Qt.MouseButton.LeftButton)
    assert not microphone.isChecked()
    assert window.wave.state == AssistantState.IDLE


def test_context_is_opted_in_per_message_and_downloads_does_not_use_draft(window, tmp_path):
    win = window
    path = str(tmp_path / "notes.txt")
    win._attachments = (path,)
    win.desktop.set_attachments((path,))
    win._screen_context_available = True
    win.desktop.screen_changed.emit(True)
    win.desktop.set_draft(f"Summarize {path}")

    win.desktop.suggestion_requested.emit("downloads")
    wait_until(lambda: win._harness_thread is None)
    assert ScriptedWorker.calls[-1][1:] == ((), (), False, True)
    assert win.desktop.draft() == f"Summarize {path}"
    assert win._attachments == (path,) and win._share_screen

    QTest.keyClick(win.desktop.input, Qt.Key.Key_Return)
    wait_until(lambda: win._harness_thread is None)
    assert ScriptedWorker.calls[-1][1] == (path,)
    assert ScriptedWorker.calls[-1][3:5] == (True, False)
    assert not win._share_screen and not win._attachments
    win.shutdown_workers()
    assert path not in (tmp_path / "history.json").read_text()


def test_voice_transcription_is_editable_and_ignores_cancelled_capture(window):
    win = window
    win.set_state(AssistantState.LISTENING)
    win.receive_transcription("Hello Friday")
    assert win.desktop.draft() == "Hello Friday"
    assert win.wave.state == AssistantState.IDLE
    assert ScriptedWorker.calls == []
    win.receive_transcription("Stale transcription")
    assert win.desktop.draft() == "Hello Friday"


def test_history_navigation_does_not_reuse_pending_context_in_another_chat(window, tmp_path):
    win = window
    submit(win, "Saved chat")
    wait_until(lambda: win._harness_thread is None)
    old_id = win._current_conversation().id
    win.desktop.new_requested.emit()
    submit(win, "Another conversation")
    wait_until(lambda: win._harness_thread is None)

    attachment = str(tmp_path / "unsent.txt")
    win._attachments = (attachment,)
    win.desktop.set_attachments((attachment,))
    win._screen_context_available = True
    win.desktop.screen_changed.emit(True)
    win.set_state(AssistantState.LISTENING)
    win.receive_transcription("Unsent dictation")
    win.set_state(AssistantState.LISTENING)

    win.desktop.history_requested.emit()
    win.desktop.back_requested.emit()
    assert win.desktop.draft() == "Unsent dictation"
    assert win._attachments and win._share_screen and win._voice_draft

    win.desktop.history_requested.emit()
    win.desktop.conversation_requested.emit(old_id)
    assert win._current_conversation().id == old_id
    assert not win.desktop.draft()
    assert not win._attachments and not win._share_screen and not win._voice_draft
    assert win.wave.state == AssistantState.IDLE
    win.receive_transcription("Stale dictation")
    assert not win.desktop.draft()


def test_screen_context_always_on_respects_the_next_message_override(desktop_qapp, tmp_path, monkeypatch):
    from Interface.friday_ui.core import request_context

    monkeypatch.setattr(request_context, "screen_capture_unavailable_reason", lambda: None)
    monkeypatch.setattr(desktop_window, "screen_capture_unavailable_reason", lambda: None)
    monkeypatch.setattr(desktop_window, "probe_screen_capture_permission", lambda: (True, "Screen capture permission verified."))
    monkeypatch.setattr(desktop_window, "HarnessExecutionWorker", ScriptedWorker)

    cfg_path = tmp_path / "config.json"
    cfg_mgr = ConfigManager(config_path=cfg_path)
    cfg_mgr.update(screen_context_always_on=True)

    win = desktop_window.DesktopAssistantWindow(config_manager=cfg_mgr, history_path=tmp_path / "history.json")
    try:
        assert win._screen_context_available is True
        assert win._share_screen is True
        assert win.desktop._screen_control.isChecked() is True
        assert win.desktop._screen_always_control.isChecked() is True
        assert win.desktop._settings_screen_always_control.isChecked() is True

        win.desktop.screen_changed.emit(False)
        win.desktop.setting_changed.emit("theme", "light")
        assert not win._share_screen
        assert not win.desktop._screen_control.isChecked()
        win._submit("Share nothing from the screen")
        wait_until(lambda: win._harness_thread is None)
        assert ScriptedWorker.calls[-1][3] is False
        assert win._share_screen

        # Turning it off persists False and turns off sharing
        win.desktop.setting_changed.emit("screen_context_always_on", False)
        assert cfg_mgr.config.screen_context_always_on is False
        assert win._share_screen is False
    finally:
        win.shutdown_workers()
        win.close()


def test_stealth_hide_hides_and_restores_window_and_safety_net_on_cancel(window):
    import threading

    win = window
    assert win.isVisible()

    ack_hide = threading.Event()
    win._on_worker_ui_visibility_requested(True, ack_hide)
    assert ack_hide.is_set()
    assert win._stealth_hidden is True
    assert not win.isVisible()

    ack_show = threading.Event()
    win._on_worker_ui_visibility_requested(False, ack_show)
    assert ack_show.is_set()
    assert win._stealth_hidden is False
    assert win.isVisible()

    # Safety net: cancel_active_task while stealth-hidden always restores Friday
    ack_hide2 = threading.Event()
    win._on_worker_ui_visibility_requested(True, ack_hide2)
    assert not win.isVisible()
    win.cancel_active_task()
    assert win._stealth_hidden is False
    assert win.isVisible()


def test_capture_settle_ms_on_non_offscreen_platform(monkeypatch):
    from Interface.friday_ui.ui import assistant_window

    monkeypatch.setattr(assistant_window.QGuiApplication, "platformName", lambda: "wayland")
    monkeypatch.delenv("FRIDAY_CAPTURE_SETTLE_MS", raising=False)
    assert assistant_window.AssistantWindow._capture_settle_ms() == 150
    monkeypatch.setenv("FRIDAY_CAPTURE_SETTLE_MS", "220")
    assert assistant_window.AssistantWindow._capture_settle_ms() == 220


def test_native_reply_keeps_visible_fenced_code_and_removes_private_tags(window):
    win = window
    submit(win, "Show a code example")
    wait_until(lambda: win._harness_thread is None and win._current_conversation().turns[-1].status == "done")
    reply = win._current_conversation().turns[-1].assistant
    assert "```python\nprint(42)\n```" in reply
    assert "private reasoning" not in reply and "hidden action" not in reply


def test_hud_enabled_gate_and_capture_mute_wiring(window):
    import threading

    win = window
    win.action_hud.hide_immediate()

    # 1. With visual cues enabled, cursor_moved activates the live cursor beacon
    win.config_manager.update(hud_enabled=True)
    win.apply_agent_event({
        "event_type": "cursor_moved",
        "task_id": "t-hud-gate",
        "payload": {"x": 280, "y": 190, "coordinate_space": "physical", "state": "moving"},
    })
    assert win.action_hud.live_cursor_beacon.active is True
    assert win.action_hud.canvas_overlay.isVisible() is True

    # 2. Capture mute temporarily hides canvas without wiping active cursor state
    ack_mute = threading.Event()
    win._on_worker_capture_mute_requested(True, ack_mute)
    assert ack_mute.is_set()
    assert win.action_hud.is_capture_muted is True
    assert win.action_hud.canvas_overlay.isVisible() is False
    assert win.action_hud.live_cursor_beacon.active is True

    ack_unmute = threading.Event()
    win._on_worker_capture_mute_requested(False, ack_unmute)
    assert ack_unmute.is_set()
    assert win.action_hud.is_capture_muted is False
    assert win.action_hud.canvas_overlay.isVisible() is True

    # 3. Turning visual cues OFF suppresses cursor_moved updates
    win.desktop.setting_changed.emit("highlights", False)
    assert win.config.hud_enabled is False
    win.action_hud.hide_immediate()
    win.apply_agent_event({
        "event_type": "cursor_moved",
        "task_id": "t-hud-gate",
        "payload": {"x": 500, "y": 400, "coordinate_space": "physical", "state": "moving"},
    })
    assert win.action_hud.live_cursor_beacon.active is False
    assert win.action_hud.canvas_overlay.isVisible() is False


def test_privacy_settings_decoupled_local_and_remote_toggles_and_open_folder(window, tmp_path, monkeypatch):
    from Interface.friday_ui.ui import desktop_window as dw_mod

    win = window
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    # Navigate from Settings -> Improving Friday sub-view
    win.desktop.open_settings()
    assert win.desktop._settings_stack.currentWidget() is win.desktop._settings_main_page
    win.desktop._open_privacy_button.click()
    assert win.desktop._settings_stack.currentWidget() is win.desktop._privacy_settings_page

    # All local & remote toggles default to False (strict opt-in)
    assert win.config.save_local_metrics is False
    assert win.config.save_local_logs is False
    assert win.config.telemetry_share_usage is False
    assert win.config.telemetry_share_crashes is False
    assert win.config.telemetry_share_conversations is False
    assert win.desktop._local_metrics_control.isChecked() is False
    assert win.desktop._local_logs_control.isChecked() is False
    assert win.desktop._share_metrics_control.isChecked() is False
    assert win.desktop._share_logs_chats_control.isChecked() is False

    # Enabling local metrics/logs NEVER enables remote sharing
    win.desktop.setting_changed.emit("save_local_metrics", True)
    win.desktop.setting_changed.emit("save_local_logs", True)
    assert win.config.save_local_metrics is True
    assert win.config.save_local_logs is True
    assert win.config.telemetry_share_usage is False
    assert win.config.telemetry_share_crashes is False
    assert win.config.telemetry_share_conversations is False
    assert win.desktop._local_metrics_control.isChecked() is True
    assert win.desktop._local_logs_control.isChecked() is True
    assert win.desktop._share_metrics_control.isChecked() is False
    assert win.desktop._share_logs_chats_control.isChecked() is False

    # Enabling remote sharing toggles updates only the remote telemetry flags
    win.desktop.setting_changed.emit("share_remote_metrics", True)
    assert win.config.telemetry_share_usage is True
    assert win.config.telemetry_share_crashes is True
    assert win.config.telemetry_share_conversations is False
    assert win.desktop._share_metrics_control.isChecked() is True
    assert win.desktop._share_logs_chats_control.isChecked() is False

    win.desktop.setting_changed.emit("share_remote_logs", True)
    assert win.config.telemetry_share_conversations is True
    assert win.desktop._share_logs_chats_control.isChecked() is True

    # Clicking Open folder invokes QDesktopServices.openUrl on XDGPaths.runs_dir()
    opened_urls = []
    monkeypatch.setattr(dw_mod.QDesktopServices, "openUrl", lambda url: opened_urls.append(url.toLocalFile()) or True)
    win.desktop._open_logs_folder_button.click()
    expected_runs = tmp_path / "state" / "friday" / "runs"
    assert expected_runs.is_dir()
    assert [Path(u) for u in opened_urls] == [expected_runs]

    # Back button returns to main Settings page
    win.desktop._privacy_back_button.click()
    assert win.desktop._settings_stack.currentWidget() is win.desktop._settings_main_page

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
    from PyQt6.QtCore import QEvent, QObject, QPoint, QPropertyAnimation, QRect, Qt, pyqtSignal
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QLabel, QPushButton
except ImportError:
    from PySide6.QtCore import QEvent, QObject, QPoint, QPropertyAnimation, QRect, Qt, Signal as pyqtSignal
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton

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


def test_synth_wave_renders_in_settings_and_collapsed_modes(window):
    window.desktop.open_settings()
    preview = window.desktop._wave_selector._thumbnail
    assert preview._timer.isActive()
    window.config_manager.update(reduced_motion=True)
    assert not preview._timer.isActive()

    preview_frames, compact_frames = [], []
    for style in range(1, 5):
        window.set_wave_style(style)
        preview_frames.append(preview.grab().toImage())
        window.set_collapsed(True, animate=False, persist=False)
        compact_frames.append(window.grab(QRect(10, (window.height() - 44) // 2, 44, 44)).toImage())
        window.set_collapsed(False, animate=False, persist=False)

    for frames in (preview_frames, compact_frames):
        assert all(frame != other for index, frame in enumerate(frames) for other in frames[index + 1:])
    assert window.config.wave_style == 4
    idle = preview.grab().toImage()
    window.set_state(AssistantState.LISTENING)
    assert idle != preview.grab().toImage()
    assert not preview._timer.isActive()
    window.desktop.close_settings()


def test_settings_arrows_cycle_and_save_each_synth_wave(window, desktop_qapp):
    window.resize(320, 420)
    settings = window.desktop
    QTest.mouseClick(settings._settings_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    selector = settings._wave_selector
    assert selector._name.accessibleName() == "Obsidian"
    assert selector._position.text() == "1 of 4"
    assert selector._previous.isVisible() and selector._next.isVisible()
    initial_preview = selector._thumbnail.grab().toImage()
    parts = (selector, selector._previous, selector._thumbnail, selector._name, selector._position, selector._next)
    initial_geometry = tuple(part.geometry() for part in parts)

    for style, name in (
        (2, "Nebula"),
        (3, "Arctic"),
        (4, "Champagne"),
        (1, "Obsidian"),
    ):
        QTest.mouseClick(selector._next, Qt.MouseButton.LeftButton)
        desktop_qapp.processEvents()
        assert tuple(part.geometry() for part in parts) == initial_geometry
        assert selector._name.accessibleName() == name
        assert selector._position.text() == f"{style} of 4"
        assert window.get_wave_style() == style
        assert ConfigManager(window.config_manager.config_path).config.wave_style == style
        if style == 2:
            assert selector._thumbnail.grab().toImage() != initial_preview

    window.set_wave_style(1)
    assert selector._name.accessibleName() == "Obsidian"
    QTest.mouseClick(selector._previous, Qt.MouseButton.LeftButton)
    assert window.get_wave_style() == 4
    QTest.keyClick(selector._previous, Qt.Key.Key_Right)
    assert window.get_wave_style() == 1
    QTest.keyClick(selector._previous, Qt.Key.Key_Left)
    assert window.get_wave_style() == 4


def test_overhauled_main_screen_decluttered_no_friday_ai_text_and_no_reply_stars(window):
    from Interface.friday_ui.ui.desktop_components import AssistantTurn, Glyph, IconButton, VoiceOrb

    view = window.desktop
    # 1. Header has the single crisp friday_mode icon button top-left (no text pill, no "FRIDAY.AI", no duplicate icons)
    header_labels = [lbl.text() for lbl in view._header_bar.findChildren(QLabel)]
    assert not any("FRIDAY" in txt or ".AI" in txt for txt in header_labels)
    assert isinstance(view._friday_mode_button, IconButton)
    assert view._friday_mode_button.glyph == "friday_mode"
    assert view._friday_mode_button.text() == ""
    assert not any(g.name in ("friday_mark", "friday_mode") for g in view._header_bar.findChildren(Glyph))

    # 2. Welcome screen hides redundant titlebar, has no middle synth wave, and hides "+" button
    assert view._titlebar.isHidden()
    assert view._new_button.isHidden()
    assert view._welcome.findChildren(VoiceOrb) == []

    # 3. Conversation timeline shows titlebar + "+" button, and assistant turns have NO star glyph
    view.show_conversation([
        MessageView("user", "Hello"),
        MessageView("assistant", "Clean reply with no sparkle star."),
    ])
    assert not view._titlebar.isHidden()
    assert not view._new_button.isHidden()
    turns = view.findChildren(AssistantTurn)
    assert len(turns) == 1
    assert not any(g.name == "star" for g in turns[0].findChildren(Glyph))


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


def test_privacy_settings_unified_toggles_live_telemetry_and_open_folder(window, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QLabel
    from Interface.friday_ui.ui import desktop_window as dw_mod
    from Interface.friday_ui.ui.desktop_components import Toggle

    win = window
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    # Navigate from Settings -> Improving Friday sub-view
    win.desktop.open_settings()
    assert win.desktop._settings_stack.currentWidget() is win.desktop._settings_main_page
    win.desktop._open_privacy_button.click()
    assert win.desktop._settings_stack.currentWidget() is win.desktop._privacy_settings_page

    # Exactly 2 toggles + 1 Open folder button, and zero em dashes in copy
    privacy_toggles = win.desktop._privacy_settings_page.findChildren(Toggle)
    assert len(privacy_toggles) == 2
    assert not hasattr(win.desktop, "_local_metrics_control")
    assert not hasattr(win.desktop, "_local_logs_control")
    for lbl in win.desktop._privacy_settings_page.findChildren(QLabel):
        assert "—" not in lbl.text()

    # All sharing/local flags default to False (strict opt-in)
    assert win.config.save_local_metrics is False
    assert win.config.save_local_logs is False
    assert win.config.telemetry_share_usage is False
    assert win.config.telemetry_share_crashes is False
    assert win.config.telemetry_share_conversations is False
    assert win.desktop._share_metrics_control.isChecked() is False
    assert win.desktop._share_logs_chats_control.isChecked() is False

    # Toggling Share anonymous metrics & crashes enables local metrics + remote metrics/crashes live
    win.desktop._share_metrics_control.click()
    assert win.config.save_local_metrics is True
    assert win.config.telemetry_share_usage is True
    assert win.config.telemetry_share_crashes is True
    assert win.config.save_local_logs is False
    assert win.config.telemetry_share_conversations is False
    if win._telemetry_client is not None:
        assert win._telemetry_client.config.share_usage is True
        assert win._telemetry_client.config.share_crashes is True
        assert win._telemetry_client.config.share_conversations is False

    # Toggling Share redacted logs & chats enables local logs + remote conversations live
    win.desktop._share_logs_chats_control.click()
    assert win.config.save_local_logs is True
    assert win.config.telemetry_share_conversations is True
    if win._telemetry_client is not None:
        assert win._telemetry_client.config.share_conversations is True

    # Turning both back OFF disables local + remote flags immediately
    win.desktop._share_metrics_control.click()
    win.desktop._share_logs_chats_control.click()
    assert win.config.save_local_metrics is False
    assert win.config.save_local_logs is False
    assert win.config.telemetry_share_usage is False
    assert win.config.telemetry_share_crashes is False
    assert win.config.telemetry_share_conversations is False
    if win._telemetry_client is not None:
        assert win._telemetry_client.config.share_usage is False
        assert win._telemetry_client.config.share_crashes is False
        assert win._telemetry_client.config.share_conversations is False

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


def test_assistant_markdown_rendering_is_safe_themed_and_copies_raw_source(desktop_qapp, window):
    from Interface.friday_ui.ui.desktop_components import AssistantTurn, markdown_to_html
    from Interface.friday_ui.ui.desktop_theme import PALETTES

    raw = (
        "## Summary\n"
        "Use **bold**, *italic*, and `pytest -q`.\n\n"
        "- Item one\n"
        "- <script>alert(1)</script> & <img src=x onerror=alert(2)>\n\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```"
    )
    rendered_dark = markdown_to_html(raw, "dark")
    assert "<b>bold</b>" in rendered_dark
    assert "<i>italic</i>" in rendered_dark
    assert "<code" in rendered_dark and "pytest -q" in rendered_dark
    assert "<ul" in rendered_dark and "<pre" in rendered_dark
    assert "<script>" not in rendered_dark and "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered_dark
    assert "<img" not in rendered_dark and "&lt;img src=x onerror=alert(2)&gt;" in rendered_dark
    assert PALETTES["dark"]["raised"] in rendered_dark

    # Unclosed code fence while streaming still renders inside <pre>
    streaming_html = markdown_to_html("Working:\n```bash\necho hi", "dark")
    assert "<pre" in streaming_html and "echo hi" in streaming_html

    win = window
    win.desktop.show_conversation([
        MessageView("user", "Show me an example"),
        MessageView("assistant", raw),
    ])
    turn = next(w for role, w in win.desktop._turns if role == "assistant")
    assert isinstance(turn, AssistantTurn)
    assert PALETTES["dark"]["raised"] in turn.message.toHtml()

    # Switching theme re-renders Markdown code blocks with the light palette
    win.desktop.set_theme("light")
    assert PALETTES["light"]["raised"] in turn.message.toHtml()

    # Copy preserves the original raw Markdown source
    turn.copy.click()
    assert desktop_qapp.clipboard().text() == raw


def test_composer_stop_button_and_screen_pill_behavior(window):
    from Interface.friday_ui.ui.desktop_components import DraftEdit

    win = window
    assert DraftEdit.MIN_HEIGHT <= 32

    # Screen pill shows live active dot only when screen context is enabled, not merely popover open
    win.desktop.set_preferences(screen_enabled=False)
    assert win.desktop._screen_button.property("screenActive") in (None, False)
    win.desktop._toggle_screen_popover()
    assert win.desktop._screen_button.isChecked() is True
    assert win.desktop._screen_button.property("screenActive") in (None, False)
    win.desktop.set_preferences(screen_enabled=True)
    assert win.desktop._screen_button.property("screenActive") is True

    # While submission is unavailable (task running), send button becomes active Stop button
    submitted = []
    stop_signals = []
    bridge_stops = []

    class _FakeBridge:
        def stop(self, reason: str = "") -> None:
            bridge_stops.append(reason)

    win.desktop.submitted.connect(submitted.append)
    win.desktop.stop_requested.connect(lambda: stop_signals.append(True))
    win._runtime_bridge = _FakeBridge()
    win._runtime_active_task_id = "task-stop-test"
    win.desktop.set_draft("Follow-up while busy")
    win.desktop.set_submission_available(False)

    assert win.desktop._send.isEnabled() is True
    assert win.desktop._send.glyph == "stop_solid"
    assert win.desktop._send.property("stopping") is True
    assert win.desktop._microphone.isEnabled() is False

    # Pressing Return in DraftEdit must NOT submit while busy
    win.desktop.input.submit_requested.emit()
    assert submitted == []

    # Clicking the Stop button emits stop_requested and cancels the active runtime task
    win.desktop._send.click()
    assert stop_signals == [True]
    assert bridge_stops == ["user.stop"]
    assert win._stopped_task == "task-stop-test"

    # Once idle again, send button restores to "up" arrow
    win._runtime_active_task_id = None
    win.desktop.set_submission_available(True)
    assert win.desktop._send.glyph == "up"
    assert win.desktop._send.property("stopping") is False
    assert win.desktop._send.isEnabled() is True


def test_inline_thinking_state_before_first_token_and_transition(window):
    from Interface.friday_ui.ui.desktop_components import AssistantTurn

    win = window
    win.show()
    # Submit a turn where no assistant tokens have arrived yet
    from Interface.friday_ui.ui.desktop_window import Exchange
    conv = win._create_conversation("Explain async")
    win._conversation_id = conv.id
    ex = Exchange("Explain async", status="running")
    conv.turns.append(ex)
    win._runtime_active_task_id = "task-thinking-1"
    win._render_conversation()

    assistant_turns = [w for role, w in win.desktop._turns if role == "assistant"]
    assert len(assistant_turns) == 1
    turn = assistant_turns[0]
    assert isinstance(turn, AssistantTurn)
    assert not turn.thinking.isHidden()
    assert turn.message.isHidden()
    assert turn.copy.isHidden()

    # Respects reduced_motion by stopping the dot timer
    win.desktop.set_preferences(reduced_motion=True)
    assert not turn.thinking._dot._timer.isActive()

    # First token arrives -> Thinking hides immediately, text streams in same widget
    ex.assistant = "Async lets tasks yield"
    win._render_conversation()
    assert turn.thinking.isHidden()
    assert not turn.message.isHidden()
    assert "Async lets tasks yield" in turn.message.text()
    assert turn.copy.isHidden()

    # Turn completes -> Copy appears
    ex.status = "done"
    win._runtime_active_task_id = None
    win._render_conversation()
    assert turn.thinking.isHidden()
    assert not turn.copy.isHidden()


def test_format_relative_time_buckets():
    from datetime import datetime, timedelta
    from Interface.friday_ui.core.conversation_history import format_relative_time

    anchor = datetime(2026, 6, 15, 14, 30, 0).astimezone()
    now_ts = anchor.timestamp()

    assert format_relative_time(now_ts - 10, now=now_ts) == "Just now"
    assert format_relative_time(now_ts - 5 * 60, now=now_ts) == "5m ago"
    assert format_relative_time(now_ts - 3 * 3600, now=now_ts) == "3h ago"
    assert format_relative_time((anchor - timedelta(days=1)).timestamp(), now=now_ts) == "Yesterday"
    assert format_relative_time((anchor - timedelta(days=4)).timestamp(), now=now_ts) == "4d ago"
    assert format_relative_time(datetime(2026, 4, 5, 10, 0).astimezone().timestamp(), now=now_ts) == "Apr 5"
    assert format_relative_time(datetime(2025, 11, 4, 10, 0).astimezone().timestamp(), now=now_ts) == "Nov 4, 2025"


def test_history_rows_relative_timestamps_delete_and_persist_empty(window, tmp_path):
    import time
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtGui import QEnterEvent
    from Interface.friday_ui.core.conversation_history import Conversation, Exchange, load_history
    from Interface.friday_ui.ui.desktop_components import HistoryRow

    win = window
    now = time.time()

    # Create a real session task in task_manager AND a second older failed conversation
    task = win.task_manager.create_task("Organize notes", task_id="task-hist-del-1")
    task.status = "done"
    task.transcript = "Organized."
    win._refresh_tasks()
    session_conv = next(iter(win._conversations.values()))
    session_conv.updated_at = now - 15  # "Just now"

    older = Conversation(
        id="conv-older-1",
        title="Debug failing build",
        updated_at=now - 2 * 86400,
        turns=[Exchange("Debug failing build", "Build error", status="failed")],
    )
    win._conversations[older.id] = older
    win._conversation_id = session_conv.id
    win._history_visible = True
    win._render_conversation()

    rows = [
        win.desktop._history_layout.itemAt(i).widget()
        for i in range(win.desktop._history_layout.count())
    ]
    rows = [r for r in rows if isinstance(r, HistoryRow)]
    assert len(rows) == 2

    # Subtitles use relative timestamps instead of repetitive "Completed"
    by_id = {r.entry.id: r for r in rows}
    assert by_id[session_conv.id].entry.detail == "Just now"
    assert "Completed" not in by_id[session_conv.id].entry.detail
    assert by_id[older.id].entry.detail.startswith("Failed · ")
    assert "2d ago" in by_id[older.id].entry.detail

    # Delete button starts visually unrevealed, reveals on row hover, hides on leave
    row_session = by_id[session_conv.id]
    assert row_session.delete_button.property("revealed") is False
    row_session.enterEvent(QEnterEvent(QPointF(4, 4), QPointF(4, 4), QPointF(4, 4)))
    assert row_session.delete_button.property("revealed") is True
    row_session.leaveEvent(QEvent(QEvent.Type.Leave))
    assert row_session.delete_button.property("revealed") is False

    # Delete the active session conversation via its delete button -> must NOT resurrect via task_manager!
    row_session.delete_button.click()
    assert session_conv.id not in win._conversations
    assert win._conversation_id is None
    win._refresh_tasks()
    win._render_conversation()
    assert session_conv.id not in win._conversations

    # Clicking Back after deleting the active conversation returns cleanly to Welcome
    win.desktop.back_requested.emit()
    assert win.desktop._pages.currentWidget() is win.desktop._welcome

    # Delete the last remaining conversation and shut down immediately -> disk persists empty []
    win._history_visible = True
    win._render_conversation()
    remaining_rows = [
        win.desktop._history_layout.itemAt(i).widget()
        for i in range(win.desktop._history_layout.count())
        if isinstance(win.desktop._history_layout.itemAt(i).widget(), HistoryRow)
    ]
    assert len(remaining_rows) == 1
    remaining_rows[0].delete_button.click()
    assert win._conversations == {}

    win.shutdown_workers()
    assert (tmp_path / "history.json").exists()
    assert load_history(tmp_path / "history.json") == {}


def test_history_delete_refuses_active_running_conversation(window):
    from Interface.friday_ui.core.conversation_history import Exchange
    from Interface.friday_ui.ui.desktop_components import HistoryRow

    win = window
    conv = win._create_conversation("Long running analysis")
    ex = Exchange("Long running analysis", status="running", task_id="task-active-99")
    conv.turns.append(ex)
    win._runtime_active_task_id = "task-active-99"
    win._history_visible = True
    win._render_conversation()

    rows = [
        win.desktop._history_layout.itemAt(i).widget()
        for i in range(win.desktop._history_layout.count())
        if isinstance(win.desktop._history_layout.itemAt(i).widget(), HistoryRow)
    ]
    assert len(rows) == 1
    assert rows[0].entry.deletable is False
    assert rows[0].delete_button.isHidden()
    assert rows[0].entry.detail.startswith("Working · ")

    # Direct controller signal also refuses deletion while active
    win.desktop.conversation_delete_requested.emit(conv.id)
    assert conv.id in win._conversations


def test_assistant_copy_button_reveals_on_hover_and_copied_feedback(desktop_qapp, window):
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtGui import QEnterEvent
    from Interface.friday_ui.ui.desktop_components import AssistantTurn

    win = window
    win.desktop.show_conversation([
        MessageView("user", "Give me a snippet"),
        MessageView("assistant", "Use `git status` to inspect changes."),
    ])
    turn = next(w for role, w in win.desktop._turns if role == "assistant")
    assert isinstance(turn, AssistantTurn)

    # Idle: layout-reserved icon-only, unrevealed (no noisy repeated "Copy" text)
    assert not turn.copy.isHidden()
    assert turn.copy.property("revealed") is False
    assert turn.copy.text() == ""

    # Hover over turn reveals full "Copy" label
    turn.enterEvent(QEnterEvent(QPointF(4, 4), QPointF(4, 4), QPointF(4, 4)))
    assert turn.copy.property("revealed") is True
    assert turn.copy.text() == "Copy"

    # Clicking Copy copies raw Markdown and keeps "Copied" visible even if mouse leaves
    turn.copy.click()
    assert desktop_qapp.clipboard().text() == "Use `git status` to inspect changes."
    assert turn.copy.property("copied") is True
    assert turn.copy.text() == "Copied"
    turn.leaveEvent(QEvent(QEvent.Type.Leave))
    assert turn.copy.property("revealed") is True
    assert turn.copy.text() == "Copied"

    # Once reset timer finishes while unhovered, returns to quiet idle icon
    turn._copy_reset.stop()
    turn._restore_copy_label()
    assert turn.copy.property("copied") is False
    assert turn.copy.property("revealed") is False
    assert turn.copy.text() == ""


def test_history_hides_new_button_and_mouse_clicks_avoid_focus_ring(desktop_qapp, window):
    from Interface.friday_ui.core.conversation_history import Conversation, Exchange
    from Interface.friday_ui.ui.desktop_components import Toggle, action_button

    view = window.desktop
    assert view._new_button.isHidden()

    # Clicking History from Welcome keeps "+" hidden and leaves focus off the button
    QTest.mouseClick(view._history_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert view._pages.currentWidget() is view._history_page
    assert view._history_button.isChecked()
    assert view._new_button.isHidden()
    assert not view._history_button.hasFocus()

    # Close History back to Welcome
    QTest.mouseClick(view._history_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert view._pages.currentWidget() is view._welcome
    assert view._new_button.isHidden()

    # With an active conversation: "+" shows on timeline, hides on History, returns on timeline
    conv = Conversation(id="conv-1", title="Hi", turns=[Exchange(user="Hi", assistant="Hello", status="done")])
    window._conversations[conv.id] = conv
    window._conversation_id = conv.id
    window._render_conversation()
    assert view._pages.currentWidget() is view._timeline
    assert not view._new_button.isHidden()

    QTest.mouseClick(view._history_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert view._pages.currentWidget() is view._history_page
    assert view._new_button.isHidden()
    assert not view._history_button.hasFocus()

    QTest.mouseClick(view._history_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert view._pages.currentWidget() is view._timeline
    assert not view._new_button.isHidden()

    # Shared button factories use TabFocus so clicks never stick a focus border
    assert view._history_button.focusPolicy() == Qt.FocusPolicy.TabFocus
    assert view._settings_button.focusPolicy() == Qt.FocusPolicy.TabFocus
    assert action_button("Ok", "controlButton").focusPolicy() == Qt.FocusPolicy.TabFocus
    assert Toggle("Test toggle").focusPolicy() == Qt.FocusPolicy.TabFocus

    # Opening Settings by mouse click focuses X for keyboard access without a visible ring
    window.activateWindow()
    desktop_qapp.processEvents()
    QTest.mouseClick(view._settings_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert view._settings_layer.isVisible()
    assert view._close_settings_button.hasFocus()
    assert not view._close_settings_button.property("focusVisible")

    # Keyboard Tab focus enables focusVisible, and losing focus clears it
    view._close_settings_button.clearFocus()
    desktop_qapp.processEvents()
    view._close_settings_button.setFocus(Qt.FocusReason.TabFocusReason)
    desktop_qapp.processEvents()
    assert view._close_settings_button.property("focusVisible") is True
    view._close_settings_button.clearFocus()
    desktop_qapp.processEvents()
    assert not view._close_settings_button.property("focusVisible")

    # Clicking Privacy keeps focusVisible off on Back; closing and opening Screen popover keeps it off on Toggle
    QTest.mouseClick(view._open_privacy_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert not view._privacy_back_button.property("focusVisible")
    QTest.mouseClick(view._close_privacy_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    view.set_screen_available(True)
    QTest.mouseClick(view._screen_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert view._screen_popover.isVisible()
    assert view._screen_control.hasFocus()
    assert not view._screen_control.property("focusVisible")

    # Tab focus on Toggle sets focusVisible True; mouse-opening Settings after Space still keeps it off
    view._screen_control.clearFocus()
    view._screen_control.setFocus(Qt.FocusReason.TabFocusReason)
    desktop_qapp.processEvents()
    assert view._screen_control.property("focusVisible") is True
    QTest.keyClick(view._screen_control, Qt.Key.Key_Space)
    desktop_qapp.processEvents()
    QTest.mouseClick(view._settings_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    assert not view._close_settings_button.property("focusVisible")

    # Keyboard-activated Settings open DOES show the focus ring on Close X
    QTest.mouseClick(view._close_settings_button, Qt.MouseButton.LeftButton)
    desktop_qapp.processEvents()
    view._settings_button.setFocus(Qt.FocusReason.TabFocusReason)
    QTest.keyClick(view._settings_button, Qt.Key.Key_Space)
    desktop_qapp.processEvents()
    assert view._settings_layer.isVisible()
    assert view._close_settings_button.property("focusVisible") is True

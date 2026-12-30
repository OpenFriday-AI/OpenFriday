"""Headless Qt tests for Detached Friday Mode UI, Synth-Wave Orb & Answer Bubbles."""

import os
from pathlib import Path

os.environ.setdefault("FRIDAY_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

try:
    from PyQt6.QtGui import QPixmap
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication

from friday_ui.core.config import ConfigManager
from friday_ui.core.state import AssistantState
from friday_ui.ui.acoustic_wave import AcousticWave, WaveStyle
from friday_ui.ui.desktop_theme import icon
from friday_ui.ui.desktop_window import DesktopAssistantWindow
from friday_ui.ui.friday_mode import (
    FridayModeController,
    FridayModePill,
    StopCircleButton,
    SynthWaveOrbWidget,
    split_answer_bubbles,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_custom_friday_mode_and_sidebar_svg_glyphs_render(qapp):
    orb_icon = icon("friday_mode", "#EEEEEE", 20)
    sidebar_icon = icon("sidebar", "#A8B0BE", 16)
    assert not orb_icon.isNull()
    assert not sidebar_icon.isNull()


def test_split_answer_bubbles_separates_trailing_question():
    assert split_answer_bubbles("") == []
    assert split_answer_bubbles("All tests passed.") == ["All tests passed."]

    multi = (
        "X is included, but the form also requires:\n"
        "Legal name, email and phone\n"
        "Current city and available start date\n"
        "What should I enter?"
    )
    bubbles = split_answer_bubbles(multi)
    assert len(bubbles) == 2
    assert "Legal name" in bubbles[0]
    assert bubbles[1] == "What should I enter?"


def test_synth_wave_orb_paints_all_wave_styles_offscreen(qapp):
    wave = AcousticWave()
    orb = SynthWaveOrbWidget(wave=wave)
    try:
        for style in WaveStyle:
            wave.set_wave_style(style)
            orb.set_phase("listening")
            pix = QPixmap(orb.size())
            orb.render(pix)
            assert not pix.isNull()
    finally:
        orb.close()


def test_friday_mode_pill_states_bubbles_and_compact_approval(qapp):
    pill = FridayModePill(autofade_ms=5000)
    try:
        pill.set_phase("listening")
        assert pill.phase == "listening"
        assert pill._status_label.text() == "Listening"

        # Stacked floating answer bubbles
        pill.set_answer_text(
            "Found 3 matching invoices in Downloads.\n\nShould I move them to Finance?",
            streaming=True,
        )
        assert not pill.bubble_stack.isHidden()
        assert pill.bubble_stack.bubble_texts == [
            "Found 3 matching invoices in Downloads.",
            "Should I move them to Finance?",
        ]
        assert not pill.bubble_stack._fade_timer.isActive()

        # Finalizing answer starts auto-fade timer
        pill.set_answer_text(
            "Found 3 matching invoices in Downloads.\n\nShould I move them to Finance?",
            streaming=False,
        )
        assert pill.bubble_stack._fade_timer.isActive()

        pill.clear_answer()
        assert pill.bubble_stack.isHidden()

        # Compact floating approval bar
        decisions = []
        pill.approval_decided.connect(lambda aid, ok: decisions.append((aid, ok)))
        pill.show_approval("apr-99", "Send email to alice@example.com?")
        assert pill.active_approval_id == "apr-99"
        assert not pill._approval_bar.isHidden()

        pill._approve_btn.click()
        assert decisions == [("apr-99", True)]
        assert pill.active_approval_id is None
        assert pill._approval_bar.isHidden()
    finally:
        pill.close()


def test_stop_circle_button_and_orb_capsule_overlap(qapp):
    btn = StopCircleButton()
    try:
        pix = QPixmap(btn.size())
        btn.render(pix)
        assert not pix.isNull()
    finally:
        btn.close()

    pill = FridayModePill()
    try:
        pill.show()
        # Energetic silhouette orb sits cleanly above the capsule with zero collision
        assert pill.orb_widget.geometry().bottom() < pill._capsule.geometry().top()

        # Two-tone live action caption escapes HTML safely
        pill.set_action_caption("Close browser", "tabs <1>")
        rendered = pill._status_label.text()
        assert "<b>Close browser</b>" in rendered
        assert "tabs &lt;1&gt;" in rendered

        # Paused/Listening/Active button modes emit distinct signals (Play / Pause / Stop).
        resumed = []
        paused = []
        stopped = []
        pill.resume_requested.connect(lambda: resumed.append(True))
        pill.pause_requested.connect(lambda: paused.append(True))
        pill.emergency_stop_requested.connect(lambda: stopped.append(True))

        pill.set_phase("listening")
        assert pill._stop_btn.mode == "pause"
        pill._stop_btn.click()
        assert len(paused) == 1
        assert len(stopped) == 0

        pill.set_phase("generating")
        assert pill._stop_btn.mode == "stop"
        pill._stop_btn.click()
        assert len(stopped) == 1
        assert len(paused) == 1

        pill.set_phase("paused")
        assert pill._stop_btn.mode == "play"
        pill._stop_btn.click()
        assert len(resumed) == 1
    finally:
        pill.close()


def test_desktop_window_friday_mode_syncs_text_state_and_context(qapp, tmp_path: Path):
    cfg = ConfigManager(config_path=tmp_path / "config.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history.json")
    try:
        assert win.is_friday_mode is False
        from friday_ui.core.conversation_history import Conversation

        conv = Conversation(id="conv-test-1", title="Test context")
        win._conversations[conv.id] = conv
        win._conversation_id = conv.id
        conv_id = conv.id

        assert win.enter_friday_mode() is True
        assert win.is_friday_mode is True
        pill = win.friday_mode_controller.pill
        assert pill is not None
        assert pill.orb_widget.wave is win.wave
        assert win._conversation_id == conv_id

        # State sync
        win.set_state(AssistantState.THINKING)
        assert pill.phase == "generating"
        assert "Thinking" in pill._status_label.text()

        # Live tool_started keeps calm "Thinking" status on capsule (no tool args leaked onto pill)
        win.apply_agent_event(
            {
                "event_type": "tool_started",
                "task_id": "t-live",
                "payload": {"tool": "open_app", "args": {"app_name": "Firefox"}},
            }
        )
        assert pill.phase == "generating"
        assert pill._status_label.text() == "Thinking"

        # Streaming & final answer sync to floating bubbles
        win.set_streaming_text("Checking your calendar...")
        assert pill.bubble_stack.bubble_texts == ["Checking your calendar..."]

        win.set_assistant_text("You have a 3 PM design review.\n\nWant me to open the notes?")
        assert pill.bubble_stack.bubble_texts == [
            "You have a 3 PM design review.",
            "Want me to open the notes?",
        ]

        # One-click expand back to Docked Sidebar preserves conversation
        pill._expand_btn.click()
        assert win.is_friday_mode is False
        assert win._conversation_id == conv_id
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_controller_disables_unattended_on_ui_or_hud_failure(qapp):
    disabled_reasons = []

    def _broken_pill():
        raise RuntimeError("Simulated Wayland surface error")

    ctrl = FridayModeController(
        pill_factory=_broken_pill,
        on_unattended_disabled=lambda r: disabled_reasons.append(r),
    )
    assert ctrl.unattended_allowed is True
    assert ctrl.enter() is False
    assert ctrl.unattended_allowed is False
    assert len(disabled_reasons) == 1

    class _BrokenHud:
        def handle_agent_event(self, event):
            raise RuntimeError("HUD paint crash")

    ctrl2 = FridayModeController(hud_overlay=_BrokenHud())
    assert ctrl2.unattended_allowed is True
    assert ctrl2.update_from_hud_event({"kind": "click"}) is False
    assert ctrl2.unattended_allowed is False


def test_friday_mode_no_false_safe_mode_and_resume_after_emergency_stop(qapp, tmp_path: Path):
    import asyncio
    from friday_bridge.omni_adapter import FakeOmniAdapter
    from friday_harness.runtime.service import FridayRuntimeService

    cfg = ConfigManager(config_path=tmp_path / "config2.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history2.json")
    try:
        # Show the sidebar first so enter_friday_mode() -> self.hide() triggers hideEvent().
        win.show()
        qapp.processEvents()
        assert win.enter_friday_mode() is True
        qapp.processEvents()
        pill = win.friday_mode_controller.pill
        assert pill is not None
        assert win.wave.state == AssistantState.LISTENING
        assert pill.phase == "listening"
        assert pill._status_label.text() == "Listening"
        assert pill._stop_btn.mode == "pause"

        # Clicking Pause switches to concrete Paused state with Play triangle
        pill._stop_btn.click()
        assert pill.phase == "paused"
        assert pill._status_label.text() == "Paused"
        assert pill._stop_btn.mode == "play"

        # Clicking Play resumes Listening with Pause bars
        pill._stop_btn.click()
        assert pill.phase == "listening"
        assert pill._status_label.text() == "Listening"
        assert pill._stop_btn.mode == "pause"

        # Non-critical degraded component (like speech_out_24k) must NOT trigger Safe Mode
        win._on_runtime_degraded({"component": "speech_out_24k", "critical": False})
        win._on_runtime_state_changed(
            {
                "emergency_stopped": False,
                "unattended_allowed": True,
                "degraded_components": ["speech_out_24k"],
                "cognition": {"phase": "idle"},
                "tasks": [],
            }
        )
        assert pill.phase != "degraded"
        assert pill._status_label.text() != "Safe Mode"

        # Critical UI failure DOES trigger Safe Mode
        win._on_runtime_state_changed(
            {
                "emergency_stopped": False,
                "unattended_allowed": False,
                "degraded_components": ["hud"],
                "cognition": {"phase": "idle"},
                "tasks": [],
            }
        )
        assert pill.phase == "degraded"
        assert pill._status_label.text() == "Safe Mode"
    finally:
        win.shutdown_workers()
        win.close()

    # Runtime turn after emergency_stop must clear stop latch and complete normally
    async def _run() -> None:
        service = FridayRuntimeService(
            adapter=FakeOmniAdapter(),
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
            enable_mcp=False,
        )
        service.start()
        try:
            await service.emergency_stop("user_hotkey")
            assert service.runtime.scheduler.is_stopped is True
            res = await service.submit_text("Hello after stop")
            assert res["status"] == "completed"
            assert service.runtime.scheduler.is_stopped is False
        finally:
            service.shutdown()

    asyncio.run(_run())


def test_friday_mode_voice_and_text_setting_syncs_with_runtime(qapp, tmp_path: Path):
    from friday_bridge.omni_adapter import FakeOmniAdapter
    from friday_harness.runtime.service import FridayRuntimeService
    from friday_ui.core.runtime_bridge import RuntimeBridge

    cfg = ConfigManager(config_path=tmp_path / "config_output_mode.json")
    service = FridayRuntimeService(
        adapter=FakeOmniAdapter(responses=["ok"]),
        memory_db_path=tmp_path / "mem.db",
        enable_knowledge_tools=False,
    )
    service.start()
    bridge = RuntimeBridge(service)
    win = DesktopAssistantWindow(
        config_manager=cfg,
        history_path=tmp_path / "history_output_mode.json",
        runtime_bridge=bridge,
    )
    try:
        # Defaults to voice across config, Settings segmented control, and runtime service
        assert win.config.friday_output_mode == "voice"
        assert win.desktop._friday_output_buttons["voice"].isChecked() is True
        assert win.desktop._friday_output_buttons["text"].isChecked() is False
        assert service.friday_output_mode == "voice"

        # Switching in Settings -> Friday Mode updates config + runtime service
        win.desktop._friday_output_buttons["text"].click()
        qapp.processEvents()
        assert win.config.friday_output_mode == "text"
        assert win.desktop._friday_output_buttons["text"].isChecked() is True
        assert service.friday_output_mode == "text"

        # Friday Mode pill stays minimal (no output-mode toggle button on pill)
        assert win.enter_friday_mode() is True
        pill = win.friday_mode_controller.pill
        assert pill is not None
        assert not hasattr(pill, "_output_mode_btn")

        # Switching back to Voice in Settings updates config + runtime service
        win.desktop._friday_output_buttons["voice"].click()
        qapp.processEvents()
        assert win.config.friday_output_mode == "voice"
        assert service.friday_output_mode == "voice"
    finally:
        win.shutdown_workers()
        win.close()
        service.shutdown()


def test_friday_mode_stays_listening_after_turn_and_silence_timeout_until_user_pauses(qapp, tmp_path: Path):
    from unittest.mock import MagicMock

    cfg = ConfigManager(config_path=tmp_path / "config_continuous.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_continuous.json")
    mock_audio = MagicMock()
    win.set_audio_worker(mock_audio)
    try:
        assert win.enter_friday_mode() is True
        pill = win.friday_mode_controller.pill
        assert pill is not None
        assert win.wave.state == AssistantState.LISTENING
        assert pill.phase == "listening"

        # 1. Silence timeout in Friday Mode re-arms mic instead of auto-pausing
        mock_audio.set_listening.reset_mock()
        win.on_listening_timeout()
        assert win.wave.state == AssistantState.LISTENING
        assert pill.phase == "listening"
        mock_audio.set_listening.assert_called_with(True)

        # 2. Mid-stream tool_intent_started keeps calm "Thinking" on pill; hud_highlight still triggers HUD
        win.set_state(AssistantState.THINKING)
        win.apply_agent_event(
            {
                "event_type": "tool_intent_started",
                "task_id": "t-live-2",
                "payload": {"tool": "click"},
            }
        )
        assert pill._status_label.text() == "Thinking"

        win.apply_agent_event(
            {
                "event_type": "hud_highlight",
                "task_id": "t-live-2",
                "payload": {"x": 400, "y": 300, "label": "Search box"},
            }
        )
        assert pill._status_label.text() == "Thinking"
        assert win.action_hud._auto_hide_timer.isActive() is True

        # 3. Task completion enters Speaking briefly (never Paused) and returns to Listening
        win.apply_agent_event(
            {
                "event_type": "task_finished",
                "task_id": "t-live-2",
                "payload": {"status": "completed", "final_text": "Done"},
            }
        )
        assert pill.phase in ("speaking", "listening")
        assert pill.phase != "paused"

        mock_audio.set_listening.reset_mock()
        win._return_to_idle_after_reply()
        assert win.wave.state == AssistantState.LISTENING
        assert pill.phase == "listening"
        mock_audio.set_listening.assert_called_with(True)

        # 4. Explicit user pause DOES pause and stays paused on timeout
        pill._stop_btn.click()
        assert pill.phase == "paused"
        assert win.wave.state == AssistantState.IDLE
        mock_audio.set_listening.reset_mock()
        win.on_listening_timeout()
        assert pill.phase == "paused"
        assert win.wave.state == AssistantState.IDLE
        mock_audio.set_listening.assert_not_called()
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_pill_streaming_reuses_bubbles_and_never_drifts_anchor(qapp):
    pill = FridayModePill(autofade_ms=5000)
    try:
        pill.show()
        qapp.processEvents()
        initial_anchor = pill._anchor_bottom_center
        assert initial_anchor is not None
        initial_bottom = pill.y() + pill.height()
        initial_center_x = pill.x() + pill.width() // 2

        # Stream many incremental tokens: bubble widget must be updated in-place (no rebuild flicker)
        text = ""
        first_bubble_widget = None
        for word in (
            "I", "see", "the", "Firefox", "desktop", "window", "with", "several",
            "long", "lines", "of", "status", "output", "and", "verification", "results.",
        ):
            text = f"{text} {word}".strip()
            pill.set_answer_text(text, streaming=True)
            qapp.processEvents()
            if first_bubble_widget is None:
                first_bubble_widget = pill.bubble_stack._bubbles[0]
            else:
                assert pill.bubble_stack._bubbles[0] is first_bubble_widget
            assert pill._anchor_bottom_center == initial_anchor

        # Dismissing the bubble must restore the exact original orb/capsule position with zero drift
        pill.clear_answer()
        qapp.processEvents()
        assert pill._anchor_bottom_center == initial_anchor
        assert pill.y() + pill.height() == initial_bottom
        assert abs((pill.x() + pill.width() // 2) - initial_center_x) <= 1
    finally:
        pill.close()


def test_friday_mode_conversation_and_tasks_do_not_leak_into_docked_after_exit(qapp, tmp_path: Path):
    import time
    from friday_bridge.omni_adapter import FakeOmniAdapter
    from friday_harness.runtime.service import FridayRuntimeService
    from friday_ui.core.runtime_bridge import RuntimeBridge

    try:
        from PyQt6.QtTest import QTest
    except ImportError:
        from PySide6.QtTest import QTest

    def _wait_until(pred, ms: int = 4000) -> None:
        deadline = time.monotonic() + ms / 1000.0
        while time.monotonic() < deadline:
            if pred():
                return
            QTest.qWait(10)
        assert pred()

    cfg = ConfigManager(config_path=tmp_path / "config_iso.json")
    cfg.update(runtime_engine="runtime", friday_output_mode="text")
    history_file = tmp_path / "history_iso.json"
    adapter = FakeOmniAdapter(
        responses=[
            "Just chilling!",
            "Looking for cats",
            "Docked summary ready.",
            "On it in Friday Mode.",
            "Docked follow-up reply.",
        ]
    )
    service = FridayRuntimeService(
        adapter=adapter,
        memory_db_path=tmp_path / "mem_iso.db",
        enable_knowledge_tools=False,
        enable_mcp=False,
    )
    service.start()
    bridge = RuntimeBridge(service=service)
    win = DesktopAssistantWindow(
        config_manager=cfg,
        history_path=history_file,
        runtime_bridge=bridge,
    )
    win.show()
    qapp.processEvents()
    try:
        # Case A: Docked starts on Welcome screen -> 2 Friday Mode voice turns -> exit Friday Mode
        assert win._conversation_id is None
        assert win._conversations == {}
        assert win.enter_friday_mode() is True
        _wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "friday_mode")
        pill = win.friday_mode_controller.pill
        assert pill is not None

        win.receive_transcription("Hey, what up?")
        _wait_until(lambda: win._friday_active_task_id is None and pill.bubble_stack.bubble_texts == ["Just chilling!"])

        # Re-enter listening state and submit a second Friday Mode turn
        win.set_state(AssistantState.LISTENING)
        win.receive_transcription("Hey, can you look for cats?")
        _wait_until(lambda: win._friday_active_task_id is None and pill.bubble_stack.bubble_texts == ["Looking for cats"])

        # Exit Friday Mode -> Docked MUST remain completely clean (Welcome screen, zero Friday turns/tasks/history)
        win.exit_friday_mode()
        qapp.processEvents()
        _wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "docked")
        assert win.is_friday_mode is False
        assert win._conversation_id is None
        assert win._conversations == {}
        assert win.task_manager.list_tabs() == []
        assert win._standalone_text == ""
        assert service._history == []
        assert not history_file.exists() or "Hey, what up?" not in history_file.read_text()

        # Case B: Docked has an existing conversation -> Friday Mode turn + approval -> exit Friday Mode
        win._submit("Summarize my notes")
        _wait_until(
            lambda: win._runtime_active_task_id is None
            and win._current_conversation() is not None
            and win._current_conversation().turns[0].status == "done"
        )
        docked_conv_id = win._conversation_id
        assert docked_conv_id is not None
        assert win._current_conversation().turns[0].assistant == "Docked summary ready."
        docked_task_ids = [t.task_id for t in win.task_manager.list_tabs()]
        assert len(docked_task_ids) == 1

        assert win.enter_friday_mode() is True
        _wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "friday_mode")
        # Fresh pill surface on re-entry (previous session's bubble was cleared on exit)
        assert pill.bubble_stack.bubble_texts == []

        win.receive_transcription("Open my browser")
        _wait_until(
            lambda: win._friday_active_task_id is None
            and pill.bubble_stack.bubble_texts == ["On it in Friday Mode."]
        )

        # Approval requested inside Friday Mode must NOT create a Docked conversation or TaskSession
        apr_results = []
        apr_id = win.request_human_approval(
            {"request_id": "apr-friday-1", "task_id": "friday-live-99", "ui_mode": "friday_mode", "reason": "Approve?"},
            lambda ok: apr_results.append(ok),
        )
        assert apr_id == "apr-friday-1"
        assert pill.active_approval_id == "apr-friday-1"
        assert win._conversation_id == docked_conv_id
        assert [t.task_id for t in win.task_manager.list_tabs()] == docked_task_ids

        # Exiting Friday Mode fails-closed any pending Friday approval and returns cleanly to Docked conversation
        win.exit_friday_mode()
        qapp.processEvents()
        _wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "docked")
        assert apr_results == [False]
        assert win._conversation_id == docked_conv_id
        assert len(win._conversations) == 1
        assert len(win._current_conversation().turns) == 1
        assert win._current_conversation().turns[0].user == "Summarize my notes"
        assert [t.task_id for t in win.task_manager.list_tabs()] == docked_task_ids
        assert service._history == [("Summarize my notes", "Docked summary ready.")]

        # Docked follow-up works cleanly after exiting Friday Mode
        win._submit("Next docked question")
        _wait_until(
            lambda: win._runtime_active_task_id is None
            and len(win._current_conversation().turns) == 2
            and win._current_conversation().turns[1].status == "done"
        )
        assert win._current_conversation().turns[1].assistant == "Docked follow-up reply."
    finally:
        win.shutdown_workers()
        win.close()
        service.shutdown()


def test_exiting_friday_mode_mid_flight_cancels_friday_turn_without_docked_leak(qapp, tmp_path: Path):
    import time
    from friday_bridge.omni_adapter import FakeOmniAdapter
    from friday_harness.runtime.service import FridayRuntimeService
    from friday_ui.core.runtime_bridge import RuntimeBridge

    try:
        from PyQt6.QtTest import QTest
    except ImportError:
        from PySide6.QtTest import QTest

    def _wait_until(pred, ms: int = 4000) -> None:
        deadline = time.monotonic() + ms / 1000.0
        while time.monotonic() < deadline:
            if pred():
                return
            QTest.qWait(10)
        assert pred()

    cfg = ConfigManager(config_path=tmp_path / "config_mid.json")
    cfg.update(runtime_engine="runtime", friday_output_mode="text")
    adapter = FakeOmniAdapter(
        response_fn=lambda _inputs, _mode, _depth: ["Slow ", "Friday ", "Mode ", "stream ", "reply."],
        token_delay_sec=0.05,
    )
    service = FridayRuntimeService(
        adapter=adapter,
        memory_db_path=tmp_path / "mem_mid.db",
        enable_knowledge_tools=False,
        enable_mcp=False,
    )
    service.start()
    bridge = RuntimeBridge(service=service)
    win = DesktopAssistantWindow(
        config_manager=cfg,
        history_path=tmp_path / "history_mid.json",
        runtime_bridge=bridge,
    )
    win.show()
    qapp.processEvents()
    try:
        assert win.enter_friday_mode() is True
        _wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "friday_mode")

        win.receive_transcription("Do something slow in Friday Mode")
        _wait_until(lambda: win._friday_active_task_id is not None and bool(win._friday_stream_buffer))

        # Exit Friday Mode mid-flight
        win.exit_friday_mode()
        qapp.processEvents()
        _wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "docked")
        _wait_until(lambda: service._active_turn_task is None)
        QTest.qWait(50)

        assert win.is_friday_mode is False
        assert win._conversation_id is None
        assert win._conversations == {}
        assert win.task_manager.list_tabs() == []
        assert win._standalone_text == ""
        assert service._history == []
    finally:
        win.shutdown_workers()
        win.close()
        service.shutdown()


def test_friday_mode_user_input_override_does_not_thrash_or_get_overwritten(qapp, tmp_path: Path):
    cfg = ConfigManager(config_path=tmp_path / "config_override_ui.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_override_ui.json")
    try:
        assert win.enter_friday_mode() is True
        pill = win.friday_mode_controller.pill
        assert pill is not None
        assert pill.phase == "listening"

        relayout_calls = {"n": 0}
        orig_relayout = pill._relayout_preserve_bottom

        def _counted_relayout():
            relayout_calls["n"] += 1
            orig_relayout()

        pill._relayout_preserve_bottom = _counted_relayout  # type: ignore[method-assign]

        # First override yields motor control WITHOUT pausing or adding noisy text.
        win.apply_agent_event({"event_type": "user_input_override", "ui_mode": "friday_mode", "payload": {}})
        assert win._friday_mode_user_paused is False
        assert pill.phase == "listening"
        assert pill._status_label.text() == "Listening"

        # Repeated overrides while already listening must NOT thrash layout.
        relayout_calls["n"] = 0
        win.apply_agent_event({"event_type": "user_input_override", "ui_mode": "friday_mode", "payload": {}})
        win.apply_agent_event({"event_type": "user_input_override", "ui_mode": "friday_mode", "payload": {}})
        assert relayout_calls["n"] == 0
        assert win._friday_mode_user_paused is False
        assert pill._status_label.text() == "Listening"

        # Explicit user pause locks paused even if stale runtime cognition.phase="listening" arrives.
        win._on_friday_mode_pause()
        assert win._friday_mode_user_paused is True
        assert pill.phase == "paused"
        relayout_calls["n"] = 0
        win._on_runtime_state_changed(
            {
                "emergency_stopped": False,
                "unattended_allowed": True,
                "cognition": {"phase": "listening"},
                "tasks": [],
            }
        )
        assert pill.phase == "paused"
        assert relayout_calls["n"] == 0
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_pill_wayland_relayout_uses_resize_never_setgeometry(qapp, monkeypatch):
    from unittest.mock import patch

    pill = FridayModePill(autofade_ms=5000)
    try:
        pill.show()
        qapp.processEvents()
        with patch("friday_ui.ui.friday_mode.QGuiApplication.platformName", return_value="wayland"):
            with patch.object(pill, "setGeometry") as mock_set_geo, patch.object(pill, "resize") as mock_resize:
                # Same phase + detail=None is a complete no-op
                pill.set_phase(pill.phase)
                mock_set_geo.assert_not_called()
                mock_resize.assert_not_called()

                # Caption change on Wayland must never call setGeometry (avoids compositor jumps)
                pill.set_action_caption("Paused", "You took control")
                mock_set_geo.assert_not_called()
    finally:
        pill.close()


def test_hud_capture_mute_never_calls_qt_widget_off_thread(qapp, tmp_path: Path):
    import threading
    from unittest.mock import patch

    cfg = ConfigManager(config_path=tmp_path / "config_hud_thread.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_hud_thread.json")
    try:
        called_threads = []
        win.action_hud.set_capture_muted = lambda _m: called_threads.append(threading.current_thread())  # type: ignore[method-assign]

        def _worker():
            # Simulate QTimer.singleShot failing inside background thread; must NOT fall back to off-thread mutation.
            with patch("PyQt6.QtCore.QTimer.singleShot", side_effect=RuntimeError("no queue")):
                win._set_hud_capture_muted_safe(True)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=1.0)
        assert called_threads == []
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_voice_transcription_steers_during_thinking_and_keeps_mic_open(qapp, tmp_path: Path):
    from unittest.mock import MagicMock

    cfg = ConfigManager(config_path=tmp_path / "config_voice_steer.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_voice_steer.json")
    mock_audio = MagicMock()
    mock_bridge = MagicMock()
    mock_bridge.is_started = True
    mock_bridge.steer_friday_mode.return_value = True
    win.set_audio_worker(mock_audio)
    win.set_runtime_bridge(mock_bridge)
    try:
        assert win.enter_friday_mode() is True
        pill = win.friday_mode_controller.pill
        assert pill is not None

        # Entering THINKING in Friday Mode keeps the microphone armed (never calls set_listening(False)).
        mock_audio.set_listening.reset_mock()
        win._friday_active_task_id = "friday-running-1"
        win.set_state(AssistantState.THINKING)
        assert all(call.args != (False,) for call in mock_audio.set_listening.call_args_list)
        mock_audio.set_listening.assert_called_with(True)

        # Voice transcription arriving while THINKING steers live with clean "Thinking" status!
        win.receive_transcription("Actually open Chrome")
        mock_bridge.steer_friday_mode.assert_called_once_with("Actually open Chrome", interrupt=True)
        assert pill._status_label.text() == "Thinking"
        assert win._friday_mode_user_paused is False

        # Clicking Stop (■) cancels the active task and returns to Listening (does NOT pause session).
        mock_audio.set_listening.reset_mock()
        assert pill._stop_btn.mode == "stop"
        pill._stop_btn.click()
        assert win._friday_mode_user_paused is False
        assert pill.phase == "listening"
        assert pill._stop_btn.mode == "pause"
        mock_bridge.emergency_stop.assert_called_once_with("user_stop_task")

        # Clicking Pause (||) explicitly pauses Friday Mode, disarms mic, and drops late transcriptions.
        mock_bridge.steer_friday_mode.reset_mock()
        mock_audio.set_listening.reset_mock()
        pill._stop_btn.click()
        assert win._friday_mode_user_paused is True
        assert pill.phase == "paused"
        assert pill._stop_btn.mode == "play"
        mock_audio.set_listening.assert_called_with(False)
        win.receive_transcription("Should be ignored while paused")
        mock_bridge.steer_friday_mode.assert_not_called()
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_native_audio_chunk_lip_sync_and_whisper_disarm(qapp, tmp_path: Path):
    from unittest.mock import MagicMock
    import numpy as np

    cfg = ConfigManager(config_path=tmp_path / "config_native_audio.json")
    cfg.update(friday_output_mode="voice")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_native_audio.json")
    mock_audio = MagicMock()
    win.set_audio_worker(mock_audio)
    try:
        assert win.enter_friday_mode() is True
        # When native AudioService owns 16 kHz capture, legacy Whisper worker is disarmed (no dual-mic race).
        mock_audio.set_listening.reset_mock()
        win.apply_agent_event(
            {
                "event_type": "audio_io_mode_changed",
                "ui_mode": "friday_mode",
                "payload": {"mode": "native", "has_active_aec": True, "speech_out_24k": True},
            }
        )
        assert win._friday_audio_io_mode == "native"
        assert win._friday_has_active_aec is True
        mock_audio.set_listening.assert_called_with(False)

        # Native 24 kHz PCM chunk updates orb amplitude and enters SPEAKING.
        tone = (np.sin(np.linspace(0, 20.0, 480)) * 12000.0).astype("<i2").tobytes()
        win._on_runtime_audio_chunk(tone, {"task_id": "friday-audio-1"})
        assert win._friday_native_audio_active is True
        assert win.wave.state == AssistantState.SPEAKING
        assert win.wave.audio_level > 0.05

        # Stopped task chunks are ignored.
        win._friday_stopped_task = "friday-stopped-9"
        win.set_state(AssistantState.LISTENING)
        win._on_runtime_audio_chunk(tone, {"task_id": "friday-stopped-9"})
        assert win.wave.state == AssistantState.LISTENING
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_cancelled_steering_stays_listening_and_sanitizes_coord_error(tmp_path):
    cfg = ConfigManager(config_path=tmp_path / "config_cancel_stay.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_cancel_stay.json")
    try:
        assert win.enter_friday_mode() is True
        win._friday_mode_user_paused = False
        win._friday_stopped_task = None
        win._friday_active_task_id = "friday-steer-1"

        # Internal cancel (no user pause, no explicit stop) must NOT flip pill to paused.
        win.apply_agent_event(
            {
                "event_type": "task_finished",
                "task_id": "friday-steer-1",
                "ui_mode": "friday_mode",
                "payload": {"status": "cancelled"},
            }
        )
        assert win._friday_mode.pill is not None
        assert win._friday_mode.pill.phase == "listening"

        win._handle_friday_mode_answer(
            {"status": "cancelled", "text": "", "error": ""},
            task_id="friday-steer-1",
        )
        assert win.wave.state == AssistantState.LISTENING

        # Raw coordinate binder ValueError is replaced with a clean user-facing message.
        seen_answers: list[str] = []
        win._friday_mode.set_answer_text = lambda text, streaming=False: seen_answers.append(text)
        win._friday_active_task_id = "friday-bad-coord"
        win._handle_friday_mode_answer(
            {
                "status": "failed",
                "text": "",
                "error": "Blocked: Coordinate binder validation error: invalid literal for int() with base 10: '100, 900'",
            },
            task_id="friday-bad-coord",
        )
        assert seen_answers == ["I couldn't aim at that target cleanly — try again."]
        assert win.wave.state == AssistantState.LISTENING
    finally:
        win.shutdown_workers()
        win.close()


def test_audio_worker_continuous_mode_captures_during_transcription_and_adapts_noise():
    import threading
    import time
    import numpy as np
    from Interface.friday_ui.core.workers import AudioCaptureWorker

    worker = AudioCaptureWorker(endpoint_silence_sec=0.35, base_rms_threshold=0.014)
    worker.set_continuous_mode(True)
    worker._is_listening = True
    worker._generation = 1

    queued_sizes: list[int] = []
    block_tx = threading.Event()
    entered_tx = threading.Event()

    def _fake_enqueue(audio, gen):
        queued_sizes.append(int(audio.size))
        entered_tx.set()
        block_tx.wait(timeout=0.5)

    worker._enqueue_transcription = _fake_enqueue  # type: ignore[method-assign]

    voiced = np.full((1024, 1), 0.12, dtype=np.float32)
    quiet = np.full((1024, 1), 0.002, dtype=np.float32)

    # First utterance: 3 voiced frames + trailing silence -> queued WITHOUT closing _is_listening.
    with worker._lock:
        for _ in range(4):
            worker._capture_frame(voiced, 16000)
        assert worker._speech_detected is True
        worker._capture_frame(quiet, 16000)
    time.sleep(0.38)
    with worker._lock:
        worker._capture_frame(quiet, 16000)
    assert len(queued_sizes) == 1
    assert worker._is_listening is True
    assert worker._speech_detected is False

    # Second utterance immediately while first is logically "transcribing" MUST be captured!
    with worker._lock:
        for _ in range(4):
            worker._capture_frame(voiced, 16000)
        assert worker._speech_detected is True
        worker._capture_frame(quiet, 16000)
    time.sleep(0.38)
    with worker._lock:
        worker._capture_frame(quiet, 16000)
    assert len(queued_sizes) == 2
    assert worker._is_listening is True
    block_tx.set()

    # Adaptive noise floor rejects steady hum after adaptation.
    hum = np.full((1024, 1), 0.018, dtype=np.float32)
    worker2 = AudioCaptureWorker(endpoint_silence_sec=0.35, base_rms_threshold=0.014)
    worker2._noise_floor_rms = 0.010  # dyn_thresh = 0.024 > 0.018
    with worker2._lock:
        for _ in range(10):
            worker2._capture_frame(hum, 16000)
    assert worker2._speech_detected is False


def test_friday_mode_speech_ended_feedback_capture_retry_and_no_idle_fallthrough(qapp, tmp_path):
    from unittest.mock import MagicMock

    cfg = ConfigManager(config_path=tmp_path / "config_voice_cont.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_voice_cont.json")
    mock_audio = MagicMock()
    win.set_audio_worker(mock_audio)
    try:
        assert win.enter_friday_mode() is True
        mock_audio.set_continuous_mode.assert_called_with(True)
        mock_audio.preload_async.assert_called()

        # Speech start/end keep calm "Listening" label (never "Thinking Hearing you").
        win.on_speech_detected()
        assert win._friday_mode.pill is not None
        assert win._friday_mode.pill.phase == "listening"
        assert win._friday_mode.pill._status_label.text() == "Listening"

        win.on_speech_ended()
        assert win._friday_mode.pill.phase == "listening"
        assert win._friday_mode.pill._status_label.text() == "Listening"

        # Empty transcription / listening timeout keeps listening.
        win.on_listening_timeout()
        assert win._friday_mode.pill.phase == "listening"

        # Transient capture errors retry instead of permanently pausing Friday Mode.
        win.on_capture_error("portaudio hiccup")
        assert win._friday_mode_user_paused is False
        win.on_capture_error("portaudio hiccup 2")
        assert win._friday_mode_user_paused is False
        win.on_capture_error("portaudio hiccup 3")
        assert win._friday_mode_user_paused is False
        win.on_capture_error("portaudio dead")
        assert win._friday_mode_user_paused is True

        # _return_to_idle_after_reply while running must NOT drop to IDLE/paused.
        win._friday_mode_user_paused = False
        win._friday_active_task_id = "friday-still-running"
        win.set_state(AssistantState.SPEAKING)
        win._return_to_idle_after_reply()
        assert win.wave.state == AssistantState.THINKING
    finally:
        win.shutdown_workers()
        win.close()


def test_friday_mode_never_auto_pauses_on_interrupted_or_leaks_tool_args_and_fits_bubbles(qapp, tmp_path):
    cfg = ConfigManager(config_path=tmp_path / "config_clean_pill.json")
    win = DesktopAssistantWindow(config_manager=cfg, history_path=tmp_path / "history_clean_pill.json")
    try:
        assert win.enter_friday_mode() is True
        pill = win.friday_mode_controller.pill
        assert pill is not None

        # Runtime cognition.phase="interrupted" during voice steering must stay Listening (not Paused).
        win._on_runtime_state_changed(
            {
                "emergency_stopped": False,
                "unattended_allowed": True,
                "cognition": {"phase": "interrupted"},
                "tasks": [],
            }
        )
        assert pill.phase == "listening"
        assert pill._status_label.text() == "Listening"
        assert pill._stop_btn.mode == "pause"

        # Speech onset while THINKING switches cleanly to Listening.
        win.set_state(AssistantState.THINKING)
        assert pill._status_label.text() == "Thinking"
        win.on_speech_detected()
        assert pill.phase == "listening"
        assert pill._status_label.text() == "Listening"

        # Long type_text tool_started must NOT leak raw arguments onto the capsule.
        win.apply_agent_event(
            {
                "event_type": "tool_started",
                "ui_mode": "friday_mode",
                "task_id": "friday-tool-1",
                "payload": {
                    "tool": "type_text",
                    "args": {"text": "I didn't get it. I see you're asking about cats and dogs and fish"},
                },
            }
        )
        assert pill._status_label.text() == "Thinking"

        # Clicking Stop (■) returns to Listening; stale emergency_stopped / late task_finished must NOT re-pause.
        win._friday_active_task_id = "friday-tool-1"
        pill._stop_btn.click()
        assert win._friday_mode_user_paused is False
        assert pill.phase == "listening"
        win._on_runtime_state_changed(
            {
                "emergency_stopped": True,
                "unattended_allowed": True,
                "cognition": {"phase": "interrupted"},
                "tasks": [],
            }
        )
        assert pill.phase == "listening"
        win._handle_friday_mode_answer(
            {"status": "cancelled", "text": "", "error": ""},
            task_id="friday-tool-1",
        )
        assert pill.phase == "listening"
        win.apply_agent_event(
            {
                "event_type": "task_finished",
                "ui_mode": "friday_mode",
                "task_id": "friday-tool-1",
                "payload": {"status": "cancelled"},
            }
        )
        assert pill.phase == "listening"

        # Long streaming bubble text fits inside pill window width without right-edge clipping.
        long_reply = (
            'I see you\'re asking about "cats" and "dogs and fish" in live mode. '
            "Let me check the current conversation context and see what's available across the desktop right now."
        )
        pill.set_answer_text(long_reply, streaming=True)
        qapp.processEvents()
        assert pill._bubble_stack.isVisible()
        assert pill._bubble_stack.sizeHint().width() + 20 <= max(pill.sizeHint().width(), pill.width())
    finally:
        win.shutdown_workers()
        win.close()

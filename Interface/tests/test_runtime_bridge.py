"""Offscreen Qt integration tests for RuntimeBridge + dual-mode continuity (Phase 2)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("FRIDAY_HEADLESS", "1")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

try:
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

from Interface.friday_ui.core.config import ConfigManager
from Interface.friday_ui.core.runtime_bridge import RuntimeBridge
from Interface.friday_ui.ui.desktop_window import DesktopAssistantWindow
from friday_bridge.omni_adapter import FakeOmniAdapter
from friday_harness.runtime.service import FridayRuntimeService


def wait_until(predicate, ms: int = 4000) -> None:
    deadline = time.monotonic() + ms / 1000.0
    while time.monotonic() < deadline:
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


@pytest.fixture(scope="session")
def desktop_qapp():
    return QApplication.instance() or QApplication([])


def test_runtime_bridge_mode_switch_mid_flight_and_single_answer(desktop_qapp, tmp_path: Path):
    config = ConfigManager(tmp_path / "config.json")
    config.update(runtime_engine="runtime")
    tokens = ["Runtime ", "keeps ", "one ", "task ", "across ", "modes."]
    adapter = FakeOmniAdapter(
        response_fn=lambda _inputs, _mode, _depth: tokens,
        token_delay_sec=0.04,
    )
    service = FridayRuntimeService(
        adapter=adapter,
        memory_db_path=tmp_path / "runtime_memory.db",
    )
    bridge = RuntimeBridge(service=service)
    bridge.start()
    window = DesktopAssistantWindow(
        config_manager=config,
        history_path=tmp_path / "history.json",
        runtime_bridge=bridge,
    )
    window.show()
    desktop_qapp.processEvents()
    try:
        # Submit text in Screen Mode through the real input widget.
        window.desktop.set_draft("Tell me something")
        QTest.keyClick(window.desktop.input, Qt.Key.Key_Return)
        wait_until(lambda: window._runtime_active_task_id is not None and window._runtime_stream_buffer)
        task_id = window._runtime_active_task_id
        assert task_id
        assert bridge.last_state is not None
        assert bridge.last_state["ui_mode"] == "docked"
        runtime_task = service.runtime.state.get_task(task_id)
        assert runtime_task is not None and runtime_task.status.value == "running"
        conversation_id = window._conversation_id

        # Switch to Friday Mode mid-flight: same task and conversation persist.
        assert window.enter_friday_mode() is True
        assert window.is_friday_mode is True
        wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "friday_mode")
        assert window._runtime_active_task_id == task_id
        assert window._conversation_id == conversation_id
        assert service.runtime.state.get_task(task_id) is not None
        pill = window.friday_mode_controller.pill
        assert pill is not None
        wait_until(lambda: pill.phase in ("generating", "thinking", "speaking"))

        # Completion in Friday Mode renders the final answer in the pill bubble.
        wait_until(lambda: window._runtime_active_task_id is None)
        expected = "Runtime keeps one task across modes."
        assert pill.bubble_stack.bubble_texts == [expected]
        assert window._conversation_id == conversation_id

        # Return to Screen Mode: same conversation with exactly one assistant answer.
        window.exit_friday_mode()
        desktop_qapp.processEvents()
        assert window.is_friday_mode is False
        wait_until(lambda: bridge.last_state and bridge.last_state["ui_mode"] == "docked")
        conversation = window._current_conversation()
        assert conversation is not None and conversation.id == conversation_id
        assert len(conversation.turns) == 1
        assert conversation.turns[0].task_id == task_id
        assert conversation.turns[0].assistant == expected
        assert conversation.turns[0].status == "done"
        assert len(adapter.recorded_turns) == 1
        ui_task = window.task_manager.get_task(task_id)
        assert ui_task is not None and ui_task.status == "done"
        assert service.runtime.state.get_task(task_id).status.value == "completed"
    finally:
        window.shutdown_workers()
        window.close()
        desktop_qapp.processEvents()


def test_runtime_bridge_cancel_from_screen_mode_emits_stop_and_cancels(desktop_qapp, tmp_path: Path):
    config = ConfigManager(tmp_path / "config.json")
    config.update(runtime_engine="runtime")
    adapter = FakeOmniAdapter(
        response_fn=lambda _inputs, _mode, _depth: ["slow ", "tokens ", "never ", "finish"],
        token_delay_sec=0.08,
    )
    service = FridayRuntimeService(
        adapter=adapter,
        memory_db_path=tmp_path / "runtime_memory.db",
    )
    bridge = RuntimeBridge(service=service)
    bridge.start()
    window = DesktopAssistantWindow(
        config_manager=config,
        history_path=tmp_path / "history.json",
        runtime_bridge=bridge,
    )
    window.show()
    desktop_qapp.processEvents()
    try:
        window.desktop.set_draft("Cancel me")
        QTest.keyClick(window.desktop.input, Qt.Key.Key_Return)
        wait_until(lambda: window._runtime_stream_buffer)
        task_id = window._runtime_active_task_id
        assert task_id
        started = time.monotonic()
        window.cancel_active_task()
        wait_until(lambda: window._runtime_active_task_id is None)
        assert (time.monotonic() - started) < 1.0
        assert service.runtime.state.emergency_stopped is True
        runtime_task = service.runtime.state.get_task(task_id)
        assert runtime_task is not None and runtime_task.status.value == "cancelled"
        conversation = window._current_conversation()
        assert conversation is not None and conversation.turns[0].status == "cancelled"
    finally:
        window.shutdown_workers()
        window.close()
        desktop_qapp.processEvents()

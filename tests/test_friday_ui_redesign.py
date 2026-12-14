"""
Comprehensive unit and integration test suite for the Friday UI redesign.

Covers:
- ConfigManager persistence, clamping, corrupt JSON recovery, and config_changed signal
- i18n language resolution and zero-emoji string catalogs
- TaskManager lifecycle, progress recomputation, tab ordering, payloads, and tool traces
- AssistantWindow geometry, collapse/expand pill, JSON task/HUD updates, HarnessCard tabs,
  and SettingsPopover controls with isolated temp config
- QLocalServer + IPCChannel TASK_UPDATE and HUD roundtrips
- FridayAgentLoop on_plan and on_progress callbacks with mocked inference
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERFACE_DIR = PROJECT_ROOT / "Interface"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(INTERFACE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERFACE_DIR))

try:
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtNetwork import QLocalServer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

from Interface.friday_ui.core.config import (
    ConfigManager,
    FridayConfig,
    MAX_GLASS_OPACITY,
    MAX_WAVE_STYLE,
    MIN_GLASS_OPACITY,
    MIN_WAVE_STYLE,
)
from Interface.friday_ui.core.dbus_service import setup_local_socket_server
from Interface.friday_ui.core.i18n import get_strings, resolve_language
from Interface.friday_ui.core.task_model import SubTaskStatus, TaskManager, TaskSession
from Interface.friday_ui.core.xdg import XDGPaths
from Interface.friday_ui.ui.assistant_window import AssistantWindow
from friday_bridge.ipc_channel import IPCChannel
from friday_harness.agent_loop import FridayAgentLoop
from friday_harness.auditor import DeterministicAuditor
from friday_harness.computer import FridayComputer
from friday_harness.prompt_builder import TaskContract

_EMOJI_RE = re.compile(
    r"[\U00010000-\U0010ffff]|[\u2600-\u27bf]|[\u2300-\u23ff]|[\ufe00-\ufe0f]"
)


def _assert_no_emojis(text: str) -> None:
    assert not _EMOJI_RE.search(text or ""), f"Unexpected emoji in text: {text!r}"


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def isolated_window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qapp: QApplication):
    """Provide an AssistantWindow bound to a temporary config.json without touching ~/.config."""
    cfg_file = tmp_path / "friday" / "config.json"
    monkeypatch.setattr(XDGPaths, "config_file", classmethod(lambda cls: cfg_file))
    cfg_mgr = ConfigManager(config_path=cfg_file)
    window = AssistantWindow(config_manager=cfg_mgr)
    yield window
    window.anim_timer.stop()
    window._idle_reset_timer.stop()
    window.action_hud._anim_timer.stop()
    window.action_hud._auto_hide_timer.stop()
    window.action_hud.hide()
    window.hide()
    window.deleteLater()
    qapp.processEvents()


# ----------------------------------------------------------------------
# 1. ConfigManager Tests
# ----------------------------------------------------------------------


def test_config_manager_load_save_and_atomic_persistence(tmp_path: Path, qapp: QApplication) -> None:
    cfg_path = tmp_path / "nested" / "config.json"
    mgr = ConfigManager(config_path=cfg_path)

    assert mgr.config_path == cfg_path
    assert mgr.config.wave_style == 3
    assert mgr.config.language == "auto"
    assert mgr.config.dock_mode == "right"
    assert mgr.config.glass_opacity == 0.88

    emitted: List[FridayConfig] = []
    mgr.config_changed.connect(emitted.append)

    updated = mgr.update(
        language="es",
        wave_style=4,
        dock_mode="floating",
        collapsed=True,
        glass_opacity=0.93,
        hud_enabled=False,
        floating_x=120,
        floating_y=240,
    )

    assert len(emitted) == 1
    assert emitted[0] == updated
    assert cfg_path.is_file()

    # Atomic save must not leave temporary .tmp files in the parent directory
    leftover_tmps = [p for p in cfg_path.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmps == []

    # Reload from disk into a fresh ConfigManager
    reloaded = ConfigManager(config_path=cfg_path)
    assert reloaded.config.language == "es"
    assert reloaded.config.wave_style == 4
    assert reloaded.config.dock_mode == "floating"
    assert reloaded.config.collapsed is True
    assert reloaded.config.glass_opacity == 0.93
    assert reloaded.config.hud_enabled is False
    assert reloaded.config.floating_x == 120
    assert reloaded.config.floating_y == 240


def test_config_manager_value_clamping(tmp_path: Path, qapp: QApplication) -> None:
    cfg_path = tmp_path / "clamp_config.json"
    mgr = ConfigManager(config_path=cfg_path)

    mgr.update(wave_style=-5, glass_opacity=0.25, language="invalid_lang", dock_mode="top")
    assert mgr.config.wave_style == MIN_WAVE_STYLE
    assert mgr.config.glass_opacity == MIN_GLASS_OPACITY
    assert mgr.config.language == "auto"
    assert mgr.config.dock_mode == "right"

    mgr.update(wave_style=99, glass_opacity=1.75)
    assert mgr.config.wave_style == MAX_WAVE_STYLE
    assert mgr.config.glass_opacity == MAX_GLASS_OPACITY

    mgr.update(wave_style=True, glass_opacity=math.nan)
    assert mgr.config.wave_style == 3
    assert mgr.config.glass_opacity == 0.88


def test_config_manager_corrupt_json_recovery(tmp_path: Path, qapp: QApplication) -> None:
    cfg_path = tmp_path / "corrupt.json"
    cfg_path.write_text("{broken json!!!", encoding="utf-8")

    mgr = ConfigManager(config_path=cfg_path)
    assert mgr.config == FridayConfig()

    # Non-object JSON should also fall back to defaults cleanly
    cfg_path.write_text('["unexpected", "list"]', encoding="utf-8")
    recovered = mgr.load()
    assert recovered == FridayConfig()

    # Subsequent save restores valid JSON on disk
    assert mgr.save() is True
    parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed["wave_style"] == 3


# ----------------------------------------------------------------------
# 2. i18n Tests
# ----------------------------------------------------------------------


def test_i18n_resolve_language_and_zero_emoji_catalogs(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force fallback locale to English so system locale never skews "auto" without cues
    import Interface.friday_ui.core.i18n as i18n_mod

    class _FakeLocale:
        @staticmethod
        def system():
            class _Sys:
                @staticmethod
                def name() -> str:
                    return "en_US"

            return _Sys()

    monkeypatch.setattr(i18n_mod, "QLocale", _FakeLocale)

    assert resolve_language("auto", "Abre spotify") == "es"
    assert resolve_language("en", "Abre spotify") == "en"
    assert resolve_language("es", "Open spotify") == "es"
    assert resolve_language("auto", "Open spotify") == "en"

    for lang in ("en", "es"):
        catalog = get_strings(lang)
        assert len(catalog) > 0
        for key, value in catalog.items():
            assert isinstance(value, str) and value.strip(), f"Empty string for {lang}.{key}"
            _assert_no_emojis(value)


# ----------------------------------------------------------------------
# 3. TaskManager Tests
# ----------------------------------------------------------------------


def test_task_manager_lifecycle_progress_tabs_and_traces(qapp: QApplication) -> None:
    mgr = TaskManager()
    changed_events: List[str] = []
    active_events: List[str] = []
    updated_events: List[str] = []

    mgr.tasks_changed.connect(lambda: changed_events.append("changed"))
    mgr.active_task_changed.connect(active_events.append)
    mgr.task_updated.connect(updated_events.append)

    t1 = mgr.create_task(
        "Analyze Q3 sales",
        title="Q3 Sales",
        subtasks=["Load CSV", "Compute totals", "Draft report", "Export PDF"],
    )
    assert mgr.get_active_task() is t1
    assert t1.status == "running"
    assert t1.progress_pct == 0.0
    assert active_events[-1] == t1.task_id

    # Mark subtask statuses: 1 DONE (1.0), 1 ACTIVE (0.45), 1 FAILED (1.0), 1 PENDING (0.0)
    mgr.sync_subtask_status(t1.task_id, 0, SubTaskStatus.DONE)
    mgr.sync_subtask_status(t1.task_id, 1, SubTaskStatus.ACTIVE)
    mgr.sync_subtask_status(t1.task_id, 2, SubTaskStatus.FAILED, detail="Missing font")
    pct = t1.recompute_progress()
    expected_pct = round(((1.0 + 0.45 + 1.0 + 0.0) / 4.0) * 100.0, 2)
    assert pct == expected_pct
    assert t1.progress_pct == expected_pct
    assert t1.subtasks[2].detail == "Missing font"

    # Toggle pin on t1
    assert mgr.toggle_pin(t1.task_id) is True
    assert t1.is_pinned is True

    # Create > MAX_RECENT_UNPINNED additional unpinned tasks and verify pinned + active survive
    extra_tasks: List[TaskSession] = []
    for idx in range(TaskManager.MAX_RECENT_UNPINNED + 2):
        extra = mgr.create_task(f"Task {idx}", title=f"Task {idx}")
        extra.created_at = 1000.0 + idx
        extra_tasks.append(extra)

    # Select an older unpinned task as active (outside top 6 recent unpinned)
    oldest_unpinned = extra_tasks[0]
    assert mgr.select_task(oldest_unpinned.task_id) is True
    assert mgr.get_active_task() is oldest_unpinned

    tabs = mgr.list_tabs()
    tab_ids = [t.task_id for t in tabs]
    assert t1.task_id in tab_ids  # pinned task preserved
    assert oldest_unpinned.task_id in tab_ids  # active task preserved
    assert len(tab_ids) == 1 + 1 + TaskManager.MAX_RECENT_UNPINNED

    # Update active task via structured payload
    mgr.update_active_from_payload(
        {
            "title": "Updated Oldest",
            "status": "running",
            "transcript": "Working through step 2",
            "elapsed_s": 4.2,
            "subtasks": [
                {"id": "s1", "title": "First", "status": "done"},
                {"id": "s2", "title": "Second", "status": "active"},
            ],
            "context": {"active_window": "Terminal", "target_file": "sales.csv"},
        }
    )
    assert oldest_unpinned.title == "Updated Oldest"
    assert oldest_unpinned.progress_pct == round((1.45 / 2.0) * 100.0, 2)
    assert oldest_unpinned.context.active_window == "Terminal"
    assert oldest_unpinned.context.target_file == "sales.csv"

    # Add tool trace
    trace = mgr.add_tool_trace(
        oldest_unpinned.task_id,
        verb="Analyzed",
        detail="sales.csv",
        full_text="rows=420 cols=8",
        has_arrow=True,
        success=True,
        duration_s=0.35,
        audit_reason="File verified on disk",
    )
    assert trace is not None
    assert len(oldest_unpinned.tool_steps) == 1
    assert oldest_unpinned.tool_steps[0].verb == "Analyzed"
    assert oldest_unpinned.task_id in updated_events

    # Remove active task -> fallback selection
    assert mgr.remove_task(oldest_unpinned.task_id) is True
    assert mgr.get_task(oldest_unpinned.task_id) is None
    assert mgr.get_active_task() is not None
    assert mgr.get_active_task().task_id != oldest_unpinned.task_id

    # Empty subtasks progress check
    empty_done = TaskSession(task_id="e1", title="Done", user_query="", created_at=1.0, status="done")
    assert empty_done.recompute_progress() == 100.0
    empty_idle = TaskSession(task_id="e2", title="Idle", user_query="", created_at=1.0, status="idle")
    assert empty_idle.recompute_progress() == 0.0


# ----------------------------------------------------------------------
# 4. AssistantWindow Integration Tests
# ----------------------------------------------------------------------


def test_assistant_window_geometry_snap_and_collapse(isolated_window: AssistantWindow, qapp: QApplication) -> None:
    win = isolated_window
    assert win.width() == AssistantWindow.SIDEBAR_WIDTH == 460
    assert win.is_collapsed is False

    win.snap_to_right(persist=False)
    avail = win._available_screen_rect()
    expected_right_x = max(avail.x(), avail.x() + avail.width() - win._compute_sidebar_width())
    assert win.x() == expected_right_x
    assert win.width() == 460

    win.set_collapsed(True, animate=False)
    qapp.processEvents()
    assert win.is_collapsed is True
    assert win.width() == AssistantWindow.COLLAPSED_WIDTH == 206
    assert win.height() == AssistantWindow.COLLAPSED_HEIGHT == 60
    assert win.config_manager.config.collapsed is True

    win.set_collapsed(False, animate=False)
    qapp.processEvents()
    assert win.is_collapsed is False
    assert win.width() == AssistantWindow.SIDEBAR_WIDTH == 460
    assert win.config_manager.config.collapsed is False


def test_oled_monochrome_tokens_and_codex_layout(isolated_window: AssistantWindow, qapp: QApplication) -> None:
    win = isolated_window
    tokens = win.theme_bridge.get_sidebar_tokens(0.88)
    assert tokens["bg_canvas"].name().lower() == "#0d0d0d"
    assert tokens["bg_gutter"].name().lower() == "#0a0a0a"
    assert tokens["card_bg"].name().lower() == "#141414"
    assert tokens["bg_input"].name().lower() == "#111111"
    assert tokens["bubble_bg"].name().lower() == "#161616"
    assert tokens["border"].name().lower() == "#262626"
    assert tokens["text_primary"].name().lower() == "#ededed"
    assert tokens["status_online"].name().lower() == "#4ade80"

    assert AssistantWindow.HEADER_HEIGHT == 48
    assert AssistantWindow.EDGE_MARGIN == 0
    assert win.input_bar.height() == 40
    assert win.input_bar.text_input.placeholderText() == "Type a command..."

    win.resize(AssistantWindow.SIDEBAR_WIDTH, 900)
    win.show()
    win.apply_task_update_json(
        json.dumps(
            {
                "task_id": "codex-1",
                "title": "Drafting Marketing Report & Analyzing Sales Data",
                "status": "running",
                "subtasks": [
                    {"id": "s1", "title": "Gather Q3 sales figures", "status": "done"},
                    {"id": "s2", "title": "Identify top-performing regions", "status": "done"},
                    {"id": "s3", "title": "Generate insights & summary", "status": "done"},
                    {"id": "s4", "title": "Format & Export PDF", "status": "pending"},
                ],
                "transcript": "Aggregated Q3 metrics across 4 regions. Ready to export.",
            }
        )
    )
    qapp.processEvents()

    expanded_pix = win.grab()
    assert not expanded_pix.isNull()
    assert expanded_pix.width() == 460
    assert expanded_pix.height() == 900

    win.set_collapsed(True, animate=False)
    qapp.processEvents()
    collapsed_pix = win.grab()
    assert not collapsed_pix.isNull()
    assert collapsed_pix.width() == AssistantWindow.COLLAPSED_WIDTH
    assert collapsed_pix.height() == AssistantWindow.COLLAPSED_HEIGHT


def test_assistant_window_apply_task_update_json_and_strip_thought_and_emoji(
    isolated_window: AssistantWindow, qapp: QApplication
) -> None:
    win = isolated_window
    payload = {
        "task_id": "ext-101",
        "title": "Drafting Report 🚀 & Sales Analysis",
        "user_query": "Analyze Q3 data 📊",
        "status": "running",
        "elapsed_s": 3.5,
        "subtasks": [
            {"id": "st1", "title": "Parse CSV ✅", "status": "done"},
            {"id": "st2", "title": "Aggregate metrics", "status": "active"},
            {"id": "st3", "title": "Write summary", "status": "pending"},
        ],
        "tool_steps": [
            {
                "id": "tool1",
                "verb": "Analyzed",
                "detail": "sales_q3.csv",
                "full_text": "columns=['region','revenue']",
                "has_arrow": True,
                "success": True,
                "audit_reason": "Verified rows",
            }
        ],
        "transcript": "<thought>Internal chain of thought should never leak.</thought> I have analyzed the Q3 data. ✨",
        "context": {
            "active_window": "LibreOffice Calc",
            "target_file": "sales_q3.csv",
            "screen_resolution": "1024x576",
        },
    }

    win.apply_task_update_json(json.dumps(payload))
    qapp.processEvents()

    active = win.task_manager.get_active_task()
    assert active is not None
    assert "Internal chain of thought" not in active.transcript
    assert "<thought>" not in active.transcript
    assert active.transcript == "I have analyzed the Q3 data."
    _assert_no_emojis(active.title)
    _assert_no_emojis(active.user_query)
    _assert_no_emojis(active.transcript)

    # Verify child widgets received updated state
    assert win.current_task_card._task is active
    assert win.current_task_card.target_progress == active.progress_pct
    assert len(win.task_tabs._tasks) == 1
    assert win.task_tabs._active_task_id == active.task_id
    assert win.harness_card._task is active
    assert win.transcript_card.transcript_text == "I have analyzed the Q3 data."
    _assert_no_emojis(win.transcript_card.transcript_text)


def test_harness_card_mini_tab_switching(isolated_window: AssistantWindow, qapp: QApplication) -> None:
    win = isolated_window
    win.resize(AssistantWindow.SIDEBAR_WIDTH, 740)
    win.show()
    qapp.processEvents()

    win.apply_task_update_json(
        json.dumps(
            {
                "task_id": "tab-test",
                "title": "Tab Switching Task",
                "status": "running",
                "subtasks": [{"id": "s1", "title": "Step 1", "status": "done"}],
                "tool_steps": [{"id": "t1", "verb": "Ran", "detail": "ls -la", "success": True}],
                "context": {"active_window": "Terminal"},
            }
        )
    )
    qapp.processEvents()

    card = win.harness_card
    assert card.active_tab() == "subtasks"

    for tab_key in ("tools", "context", "history", "subtasks"):
        card._compute_tab_rects()
        rect = card._tab_rects[tab_key]
        QTest.mouseClick(card, Qt.MouseButton.LeftButton, pos=rect.center().toPoint())
        qapp.processEvents()
        assert card.active_tab() == tab_key

        # Render via grab() to ensure paintEvent executes cleanly for every tab
        pixmap = card.grab()
        assert not pixmap.isNull()


def test_settings_popover_toggling_and_preferences(isolated_window: AssistantWindow, qapp: QApplication) -> None:
    win = isolated_window
    win.show()
    qapp.processEvents()

    assert win.settings_popover.isVisible() is False

    win._toggle_settings_popover()
    qapp.processEvents()
    assert win.settings_popover.isVisible() is True

    pop = win.settings_popover
    # Change wave style to 2
    QTest.mouseClick(pop._wave_group._value_map[2], Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert win.get_wave_style() == 2
    assert win.config_manager.config.wave_style == 2

    # Change language to 'es'
    QTest.mouseClick(pop._lang_group._value_map["es"], Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert win.config_manager.config.language == "es"
    assert win._active_lang == "es"
    assert win._strings["tab_subtasks"] == "Subtareas"

    # Change glass opacity via slider (94%)
    pop._opacity_slider.setValue(94)
    qapp.processEvents()
    assert win.config_manager.config.glass_opacity == 0.94

    # Toggle HUD off via switch
    assert pop._hud_switch.is_checked() is True
    QTest.mouseClick(pop._hud_switch, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert pop._hud_switch.is_checked() is False
    assert win.config_manager.config.hud_enabled is False

    # When HUD is disabled, apply_hud_update_json keeps it hidden
    win.apply_hud_update_json(json.dumps({"visible": True, "label": "Blocked HUD"}))
    assert win.action_hud.isVisible() is False

    # Re-enable HUD and verify toggling popover off
    QTest.mouseClick(pop._hud_switch, Qt.MouseButton.LeftButton)
    qapp.processEvents()
    assert win.config_manager.config.hud_enabled is True


def test_assistant_window_apply_hud_update_json(isolated_window: AssistantWindow, qapp: QApplication) -> None:
    win = isolated_window
    assert win.action_hud.isVisible() is False

    win.apply_hud_update_json(
        json.dumps(
            {
                "visible": True,
                "label": "Friday processing... 🚀",
                "x": 512,
                "y": 288,
                "is_model_coords": True,
            }
        )
    )
    qapp.processEvents()

    assert win.action_hud.isVisible() is True
    assert win.action_hud._raw_label == "Friday processing..."
    _assert_no_emojis(win.action_hud._display_label)

    win.apply_hud_update_json(json.dumps({"visible": False}))
    qapp.processEvents()
    assert win.action_hud._target_opacity == 0.0

    # Tick HUD fade-out until hidden
    for _ in range(80):
        win.action_hud._on_tick()
        if not win.action_hud.isVisible():
            break
    assert win.action_hud.isVisible() is False


# ----------------------------------------------------------------------
# 5. QLocalServer + IPCChannel Roundtrip Tests
# ----------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX AF_UNIX IPC backend")
def test_qlocalserver_ipc_channel_task_update_and_hud_roundtrip(
    isolated_window: AssistantWindow, qapp: QApplication
) -> None:
    win = isolated_window
    server = setup_local_socket_server(win)
    assert server is not None
    assert server.isListening()
    server_path = server.fullServerName()
    assert server_path

    try:
        channel = IPCChannel()
        assert channel.unix_backend is not None
        channel.unix_backend._resolve_candidates = lambda: [server_path]  # type: ignore[method-assign]

        def _run_in_thread(fn) -> Any:
            box: Dict[str, Any] = {}
            done = threading.Event()

            def _worker() -> None:
                try:
                    box["result"] = fn()
                except Exception as exc:
                    box["error"] = exc
                finally:
                    done.set()

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()
            deadline = time.monotonic() + 3.0
            while not done.is_set() and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.01)
            qapp.processEvents()
            assert done.is_set(), "IPC roundtrip timed out"
            if "error" in box:
                raise box["error"]
            return box["result"]

        # 1. TASK_UPDATE roundtrip
        task_payload = {
            "task_id": "ipc-task-1",
            "title": "IPC Synced Task",
            "status": "running",
            "subtasks": [
                {"id": "ip1", "title": "Connect socket", "status": "done"},
                {"id": "ip2", "title": "Apply task payload", "status": "active"},
            ],
            "transcript": "<thought>Hidden thought</thought> IPC task updated.",
        }
        ok_task = _run_in_thread(lambda: channel.update_task(task_payload))
        assert ok_task is True
        active = win.task_manager.get_active_task()
        assert active is not None
        assert active.title == "IPC Synced Task"
        assert active.transcript == "IPC task updated."
        assert len(active.subtasks) == 2

        # 2. HUD show roundtrip
        ok_hud_show = _run_in_thread(
            lambda: channel.update_hud(visible=True, label="Clicking Search Bar", x=400, y=160)
        )
        assert ok_hud_show is True
        assert win.action_hud.isVisible() is True
        assert win.action_hud._raw_label == "Clicking Search Bar"

        # 3. HUD hide roundtrip
        ok_hud_hide = _run_in_thread(lambda: channel.update_hud(visible=False))
        assert ok_hud_hide is True
        assert win.action_hud._target_opacity == 0.0
    finally:
        server.close()
        QLocalServer.removeServer("friday_assistant_ipc")
        qapp.processEvents()


# ----------------------------------------------------------------------
# 6. FridayAgentLoop Callback Tests
# ----------------------------------------------------------------------


class _MockInference:
    """Deterministic inference double for FridayAgentLoop callback tests."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, str]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return {"text": self._responses[idx]}


def test_friday_agent_loop_on_plan_and_on_progress_callbacks() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        computer = FridayComputer(storage_root=tmp_dir, headless=True)
        auditor = DeterministicAuditor(default_work_dir=tmp_dir)

        mock_inf = _MockInference(
            [
                """<thought>Checking unread emails first.</thought>
<tool_call>
<function=check_email>
</function>
</tool_call>""",
                """<thought>Now deleting spam messages.</thought>
<tool_call>
<function=delete_spam>
</function>
</tool_call>""",
                "Checked your inbox and deleted the spam messages.",
            ]
        )

        loop = FridayAgentLoop(
            computer=computer,
            inference=mock_inf,
            auditor=auditor,
            max_steps=4,
        )

        plan_snapshots: List[tuple[str, List[str], int]] = []
        progress_snapshots: List[tuple[int, List[str], str]] = []

        def _on_plan(contract: TaskContract) -> None:
            plan_snapshots.append(
                (contract.objective, list(contract.milestones), contract.current_milestone_idx)
            )

        def _on_progress(contract: TaskContract) -> None:
            progress_snapshots.append(
                (
                    contract.current_milestone_idx,
                    list(contract.completed_milestones),
                    contract.current_subtask,
                )
            )

        res = loop.run(
            "Check email and delete spam",
            on_plan=_on_plan,
            on_progress=_on_progress,
        )

        assert res["success"] is True
        assert len(plan_snapshots) == 1
        objective, milestones, init_idx = plan_snapshots[0]
        assert objective == "Check email and delete spam"
        assert milestones == ["Check new emails in Inbox", "Delete spam messages"]
        assert init_idx == 0

        assert len(progress_snapshots) >= 2
        assert progress_snapshots[0][0] == 1
        assert progress_snapshots[0][1] == ["Check new emails in Inbox"]
        assert progress_snapshots[1][0] == 2
        assert progress_snapshots[1][1] == ["Check new emails in Inbox", "Delete spam messages"]
        assert progress_snapshots[-1][0] == 2
        assert progress_snapshots[-1][1] == ["Check new emails in Inbox", "Delete spam messages"]

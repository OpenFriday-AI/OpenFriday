"""
Comprehensive integration & offscreen Qt tests for Milestone 3:
Full Interface Reflection, Bridge Event Protocol, Interactive HITL Approval & Stop Control.

Covers:
1. TaskManager.apply_agent_event canonical lifecycle (task_started -> planning ->
   plan_created -> subagent_started -> tool_started -> audit_result -> tool_finished
   -> subagent_finished -> plan_updated with stable IDs/timestamps -> step 2 -> task_finished)
2. Multi-step tool trace accumulation across BOTH apply_agent_event AND legacy set_harness_state
3. AssistantWindow offscreen rendering across CurrentTaskCard (phase & subagent badges),
   HarnessCard (subtasks with BLOCKED/SKIPPED/timers/audit + tools with live spinner/subagent),
   TranscriptCard, ApprovalCard, and BottomInputBar (Stop button toggle), verifying zero emojis
4. Interactive HITL Approval (Path B in-process HarnessExecutionWorker): Approve, Deny,
   secret redaction, Esc-to-deny, and fail-closed timeout
5. Path A QLocalServer + IPCChannel roundtrips: AGENT_EVENT, bidirectional CONFIRM_REQUEST
   (ALLOW & DENY), CANCEL, and FridayOrchestrator run_planned integration
6. Stop button / cancel_active_task() abort_event cancellation of a running planned task
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INTERFACE_DIR = PROJECT_ROOT / "Interface"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(INTERFACE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERFACE_DIR))

try:
    from PyQt6.QtCore import Qt, QThread
    from PyQt6.QtNetwork import QLocalServer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtCore import Qt, QThread
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

from Interface.friday_ui.core.config import ConfigManager  # noqa: E402
from Interface.friday_ui.core.dbus_service import setup_local_socket_server  # noqa: E402
from Interface.friday_ui.core.i18n import get_strings  # noqa: E402
from Interface.friday_ui.core.task_model import (  # noqa: E402
    SubTaskStatus,
    TaskManager,
)
from Interface.friday_ui.core.workers import HarnessExecutionWorker  # noqa: E402
from Interface.friday_ui.core.xdg import XDGPaths  # noqa: E402
from Interface.friday_ui.ui.assistant_window import AssistantWindow  # noqa: E402
from friday_bridge.ipc_channel import IPCChannel  # noqa: E402
from friday_bridge.orchestrator import FridayOrchestrator  # noqa: E402
from friday_harness.computer import FridayComputer  # noqa: E402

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
    """Provide an isolated AssistantWindow backed by a temporary config file."""
    cfg_file = tmp_path / "friday" / "config.json"
    monkeypatch.setattr(XDGPaths, "config_file", classmethod(lambda cls: cfg_file))
    cfg_mgr = ConfigManager(config_path=cfg_file)
    win = AssistantWindow(config_manager=cfg_mgr)
    yield win
    win.cancel_active_task()
    win.anim_timer.stop()
    win._idle_reset_timer.stop()
    win.action_hud._anim_timer.stop()
    win.action_hud._auto_hide_timer.stop()
    win.action_hud.hide()
    win.hide()
    win.deleteLater()
    qapp.processEvents()


# ----------------------------------------------------------------------
# 1. TaskManager.apply_agent_event Full Lifecycle & Stable Upsert
# ----------------------------------------------------------------------


def test_task_manager_apply_agent_event_full_lifecycle(qapp: QApplication) -> None:
    mgr = TaskManager()
    tid = "task_m3_lifecycle"

    # 1. task_started -> phase_changed(planning) -> plan_created
    t = mgr.apply_agent_event({
        "event_type": "task_started",
        "task_id": tid,
        "timestamp": 100.0,
        "phase": "planning",
        "payload": {"objective": "Read notes.txt and write summary.md"},
    })
    assert t is not None
    assert t.task_id == tid
    assert t.status == "running"
    assert t.phase == "planning"

    mgr.apply_agent_event({
        "event_type": "phase_changed",
        "task_id": tid,
        "timestamp": 100.1,
        "phase": "planning",
        "payload": {"phase": "planning"},
    })

    mgr.apply_agent_event({
        "event_type": "plan_created",
        "task_id": tid,
        "timestamp": 100.2,
        "phase": "planning",
        "payload": {
            "task_id": tid,
            "title": "Read notes and write summary",
            "user_query": "Read notes.txt and write summary.md",
            "plan_version": 1,
            "subtasks": [
                {
                    "id": "step_1",
                    "title": "Read notes.txt",
                    "status": "pending",
                    "subagent_role": "files",
                    "subagent_name": "FileOps",
                },
                {
                    "id": "step_2",
                    "title": "Write summary.md",
                    "status": "pending",
                    "subagent_role": "documents",
                    "subagent_name": "Docs",
                },
            ],
        },
    })
    assert len(t.subtasks) == 2
    assert t.subtasks[0].id == "step_1"
    assert t.subtasks[0].subagent_name == "FileOps"
    assert t.subtasks[1].subagent_name == "Docs"

    # 2. Step 1: subagent_started -> tool_started (running) -> audit_result -> tool_finished
    mgr.apply_agent_event({
        "event_type": "subagent_started",
        "task_id": tid,
        "timestamp": 101.0,
        "phase": "executing",
        "step_id": "step_1",
        "subagent_role": "files",
        "subagent_name": "FileOps",
        "payload": {"title": "Read notes.txt", "attempt": 1},
    })
    assert t.active_subagent_name == "FileOps"
    assert t.active_step_id == "step_1"
    assert t.subtasks[0].status == SubTaskStatus.ACTIVE
    assert t.subtasks[0].started_at == 101.0

    mgr.apply_agent_event({
        "event_type": "tool_started",
        "task_id": tid,
        "timestamp": 101.2,
        "phase": "tool_running",
        "step_id": "step_1",
        "subagent_role": "files",
        "subagent_name": "FileOps",
        "trace_id": "step_1_t1",
        "payload": {"tool": "read_file", "args": {"path": "notes.txt"}},
    })
    assert len(t.tool_steps) == 1
    assert t.tool_steps[0].trace_id == "step_1_t1"
    assert t.tool_steps[0].status == "running"
    assert t.tool_steps[0].subagent_name == "FileOps"
    assert t.tool_steps[0].detail == "notes.txt"

    mgr.apply_agent_event({
        "event_type": "audit_result",
        "task_id": tid,
        "timestamp": 101.5,
        "phase": "auditing",
        "step_id": "step_1",
        "subagent_role": "files",
        "subagent_name": "FileOps",
        "trace_id": "step_1_t1",
        "payload": {"tool": "read_file", "passed": True, "reason": "Read 240 bytes from notes.txt"},
    })
    assert t.phase == "auditing"
    assert t.tool_steps[0].audit_passed is True
    assert "240 bytes" in t.tool_steps[0].audit_reason

    mgr.apply_agent_event({
        "event_type": "tool_finished",
        "task_id": tid,
        "timestamp": 101.6,
        "phase": "tool_running",
        "step_id": "step_1",
        "subagent_role": "files",
        "subagent_name": "FileOps",
        "trace_id": "step_1_t1",
        "payload": {
            "tool": "read_file",
            "actions": ["read_file(path='notes.txt')"],
            "success": True,
            "audit_passed": True,
            "audit_reason": "Read 240 bytes from notes.txt",
            "duration_s": 0.4,
            "output": "Quarterly targets achieved.",
        },
    })
    # Updated in-place, not duplicated!
    assert len(t.tool_steps) == 1
    assert t.tool_steps[0].status == "done"
    assert t.tool_steps[0].duration_s == 0.4
    assert t.tool_steps[0].success is True

    mgr.apply_agent_event({
        "event_type": "subagent_finished",
        "task_id": tid,
        "timestamp": 102.0,
        "phase": "executing",
        "step_id": "step_1",
        "subagent_role": "files",
        "subagent_name": "FileOps",
        "payload": {
            "status": "done",
            "summary": "Read notes.txt successfully.",
            "audit_passed": True,
            "audit_reason": "Verified read.",
            "duration_s": 1.0,
        },
    })
    assert t.subtasks[0].status == SubTaskStatus.DONE
    assert t.subtasks[0].started_at == 101.0
    assert t.subtasks[0].finished_at == 102.0

    # 3. plan_updated WITHOUT timestamps in dict MUST preserve started_at & finished_at and stable IDs!
    mgr.apply_agent_event({
        "event_type": "plan_updated",
        "task_id": tid,
        "timestamp": 102.1,
        "phase": "executing",
        "payload": {
            "plan_version": 2,
            "subtasks": [
                {"id": "step_1", "title": "Read notes.txt", "status": "done"},
                {"id": "step_2", "title": "Write summary.md", "status": "pending"},
            ],
        },
    })
    assert t.plan_version == 2
    assert t.subtasks[0].id == "step_1"
    assert t.subtasks[0].started_at == 101.0
    assert t.subtasks[0].finished_at == 102.0
    assert t.subtasks[0].subagent_name == "FileOps"

    # 4. Step 2 accumulates tool trace #2 without wiping trace #1
    mgr.apply_agent_event({
        "event_type": "subagent_started",
        "task_id": tid,
        "timestamp": 102.5,
        "phase": "executing",
        "step_id": "step_2",
        "subagent_role": "documents",
        "subagent_name": "Docs",
        "payload": {"title": "Write summary.md", "attempt": 1},
    })
    mgr.apply_agent_event({
        "event_type": "tool_started",
        "task_id": tid,
        "timestamp": 102.6,
        "phase": "tool_running",
        "step_id": "step_2",
        "subagent_role": "documents",
        "subagent_name": "Docs",
        "trace_id": "step_2_t1",
        "payload": {"tool": "create_file", "args": {"path": "summary.md"}},
    })
    mgr.apply_agent_event({
        "event_type": "tool_finished",
        "task_id": tid,
        "timestamp": 103.0,
        "phase": "tool_running",
        "step_id": "step_2",
        "subagent_role": "documents",
        "subagent_name": "Docs",
        "trace_id": "step_2_t1",
        "payload": {
            "tool": "create_file",
            "actions": ["create_file(path='summary.md')"],
            "success": True,
            "audit_passed": True,
            "audit_reason": "Verified summary.md on disk",
            "duration_s": 0.4,
            "output": "Created summary.md",
        },
    })
    mgr.apply_agent_event({
        "event_type": "subagent_finished",
        "task_id": tid,
        "timestamp": 103.2,
        "phase": "executing",
        "step_id": "step_2",
        "subagent_role": "documents",
        "subagent_name": "Docs",
        "payload": {"status": "done", "summary": "Wrote summary.md", "audit_passed": True},
    })

    # Streamed token deltas strip <thought> and emojis without touching tool_steps
    mgr.apply_agent_event({
        "event_type": "token_delta",
        "task_id": tid,
        "timestamp": 103.3,
        "payload": {"delta": "<thought>Secret reasoning</thought>Summary created "},
    })
    mgr.apply_agent_event({
        "event_type": "token_delta",
        "task_id": tid,
        "timestamp": 103.4,
        "payload": {"delta": "in summary.md."},
    })
    assert "Secret reasoning" not in t.transcript
    assert t.transcript == "Summary created in summary.md."

    mgr.apply_agent_event({
        "event_type": "task_finished",
        "task_id": tid,
        "timestamp": 103.5,
        "phase": "completed",
        "payload": {
            "status": "complete",
            "success": True,
            "steps_taken": 2,
            "plan_version": 2,
            "final_text": "Read notes.txt and wrote summary.md.",
        },
    })
    assert t.status == "done"
    assert t.phase == "completed"
    assert t.progress_pct == 100.0
    assert len(t.tool_steps) == 2
    assert [s.trace_id for s in t.tool_steps] == ["step_1_t1", "step_2_t1"]
    assert t.active_subagent_name == ""


# ----------------------------------------------------------------------
# 2. Multi-step Tool Trace Accumulation (apply_agent_event & set_harness_state)
# ----------------------------------------------------------------------


def test_multi_step_tool_trace_accumulation_legacy_and_events(
    isolated_window: AssistantWindow, qapp: QApplication
) -> None:
    win = isolated_window

    # Legacy set_harness_state called across multiple steps of the same task
    win.set_harness_state(
        "Inspect workspace",
        "<thought>Step 1</thought>Reading file A.",
        "read_file('alpha.py')",
        "alpha contents",
        True,
    )
    win.set_harness_state(
        "Inspect workspace",
        "<thought>Step 2</thought>Running tests.",
        "computer.shell('pytest -q')",
        "10 passed",
        True,
    )
    active = win.task_manager.get_active_task()
    assert active is not None
    details = [t.detail for t in active.tool_steps]
    assert any("alpha.py" in d for d in details), f"Step 1 trace was wiped! Got: {details}"
    assert any("pytest" in d for d in details), f"Step 2 trace missing! Got: {details}"

    # Verify streaming text NEVER clears harness steps
    win.set_streaming_text("Streaming partial answer without wiping harness...")
    assert win.harness.has_harness is True
    assert len(active.tool_steps) >= 2
    assert win.transcript_card.transcript_text == "Streaming partial answer without wiping harness..."


# ----------------------------------------------------------------------
# 3. Offscreen Qt Rendering of Full Planned Execution, Badges, Approval & Stop
# ----------------------------------------------------------------------


def test_assistant_window_offscreen_rendering_and_zero_emoji(
    isolated_window: AssistantWindow, qapp: QApplication
) -> None:
    win = isolated_window
    win.resize(AssistantWindow.SIDEBAR_WIDTH, 920)
    win.show()

    # Check all new i18n strings have zero emojis
    for lang in ("en", "es"):
        for key, val in get_strings(lang).items():
            _assert_no_emojis(val)

    tid = "render-task-1"
    events = [
        {
            "event_type": "task_started",
            "task_id": tid,
            "phase": "planning",
            "payload": {"objective": "Audit repo and remove stale build artifact"},
        },
        {
            "event_type": "plan_created",
            "task_id": tid,
            "phase": "planning",
            "payload": {
                "title": "Audit repo and remove stale artifact",
                "user_query": "Audit repo and remove stale build artifact",
                "plan_version": 2,
                "subtasks": [
                    {
                        "id": "s1",
                        "title": "Inspect build directory",
                        "status": "done",
                        "subagent_name": "FileOps",
                        "audit_passed": True,
                    },
                    {"id": "s2", "title": "Remove stale archive", "status": "active", "subagent_name": "System"},
                    {
                        "id": "s3",
                        "title": "Upload release notes",
                        "status": "blocked",
                        "subagent_name": "Browser",
                        "detail": "Blocked by policy",
                    },
                    {"id": "s4", "title": "Optional cleanup", "status": "skipped", "subagent_name": "FileOps"},
                ],
            },
        },
        {
            "event_type": "subagent_started",
            "task_id": tid,
            "phase": "executing",
            "step_id": "s2",
            "subagent_role": "system",
            "subagent_name": "System",
            "payload": {"title": "Remove stale archive"},
        },
        {
            "event_type": "tool_started",
            "task_id": tid,
            "phase": "tool_running",
            "step_id": "s1",
            "subagent_name": "FileOps",
            "trace_id": "t1",
            "payload": {"tool": "list_files", "args": {"directory": "dist"}},
        },
        {
            "event_type": "tool_finished",
            "task_id": tid,
            "phase": "tool_running",
            "step_id": "s1",
            "subagent_name": "FileOps",
            "trace_id": "t1",
            "payload": {
                "tool": "list_files",
                "actions": ["list_files('dist')"],
                "success": True,
                "audit_passed": True,
                "audit_reason": "Directory listed cleanly",
                "duration_s": 0.25,
                "output": "old.tar.gz",
            },
        },
        {
            "event_type": "tool_started",
            "task_id": tid,
            "phase": "tool_running",
            "step_id": "s2",
            "subagent_name": "System",
            "trace_id": "t2",
            "payload": {"tool": "delete_file", "args": {"path": "dist/old.tar.gz"}},
        },
    ]

    for ev in events:
        win.apply_agent_event(ev)
    qapp.processEvents()

    # Stop button must be visible while busy!
    assert win.input_bar.stop_button.isVisible() is True
    assert win.input_bar.height() == 40
    # Phase / subagent badge reflects active specialist
    badge = win.current_task_card._phase_badge_text()
    assert "System" in badge or "RUNNING" in badge
    _assert_no_emojis(badge)

    # Render subtasks tab and tools tab cleanly
    for tab in ("subtasks", "tools", "context", "history"):
        win.harness_card.set_active_tab(tab)
        win.on_animation_tick()
        qapp.processEvents()
        pix = win.grab()
        assert not pix.isNull()
        assert pix.width() == AssistantWindow.SIDEBAR_WIDTH

    # Show ApprovalCard and paint cleanly
    decisions: List[bool] = []
    win.request_human_approval(
        {
            "request_id": "req-render-1",
            "task_id": tid,
            "subagent_name": "System",
            "action": "delete_file",
            "args": {"path": "dist/old.tar.gz", "api_key": "[REDACTED]"},
            "risk_tier": "destructive_local",
            "reason": "Deleting file from disk requires confirmation.",
            "timeout_s": 30.0,
        },
        decisions.append,
    )
    qapp.processEvents()
    assert win.approval_card.isVisible() is True
    assert "APPROVAL" in win.current_task_card._phase_badge_text().upper()
    win.approval_card.tick(0.5)
    approval_pix = win.grab()
    assert not approval_pix.isNull()

    # Pressing Esc denies fail-closed without hiding window
    QTest.keyClick(win, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert decisions == [False]
    assert win.approval_card.isVisible() is False

    # Countdown expiry auto-denies fail-closed
    timeout_decisions: List[bool] = []
    win.request_human_approval(
        {
            "request_id": "req-timeout-1",
            "action": "empty_trash",
            "risk_tier": "destructive_local",
            "reason": "Permanent deletion.",
            "timeout_s": 1.0,
        },
        timeout_decisions.append,
    )
    for _ in range(10):
        win.approval_card.tick(0.2)
    qapp.processEvents()
    assert timeout_decisions == [False]
    assert win.approval_card.isVisible() is False


# ----------------------------------------------------------------------
# 4. Interactive HITL Approval (Path B In-Process HarnessExecutionWorker)
# ----------------------------------------------------------------------


class _ScriptedInference:
    """Deterministic inference double that emits tool calls then completes."""

    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self._engine_type = "simulation"

    def load_engine(self) -> bool:
        return True

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, str]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return {"text": self._responses[idx]}


@pytest.mark.parametrize("user_approves", [True, False])
def test_path_b_worker_interactive_hitl_approval(
    tmp_path: Path,
    isolated_window: AssistantWindow,
    qapp: QApplication,
    user_approves: bool,
) -> None:
    win = isolated_window
    win.show()

    target_file = tmp_path / "secret_draft.txt"
    target_file.write_text("temporary content", encoding="utf-8")

    # Destructive action (bash rm) triggers SafetyPolicy DESTRUCTIVE_LOCAL HITL hook,
    # with a bearer token in args to verify redaction before reaching ApprovalCard!
    tool_resp = (
        "Deleting temporary draft file.\n"
        "<tool_call>\n"
        "<function=bash>\n"
        f"<parameter=command>rm {target_file} # sk-1234567890abcdefghijklmnop</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    inf = _ScriptedInference([tool_resp, "Draft file removed."])
    comp = FridayComputer(storage_root=str(tmp_path), headless=True)

    worker = HarnessExecutionWorker(
        "Execute shell command in terminal to clean temp artifact",
        task_id=f"hitl-pathb-{user_approves}",
        workspace_root=tmp_path,
        llm_planning=False,
        approval_timeout_s=10.0,
    )
    worker._connector = inf
    worker._computer = comp

    thread = QThread()
    worker.moveToThread(thread)

    seen_events: List[Dict[str, Any]] = []
    seen_approvals: List[Dict[str, Any]] = []
    done = threading.Event()

    def _on_approval(payload: Dict[str, Any]) -> None:
        seen_approvals.append(payload)
        rid = str(payload.get("request_id") or "")
        win.request_human_approval(payload, lambda ok, r=rid: worker.resolve_approval(r, ok))

    worker.agent_event_emitted.connect(lambda ev: (seen_events.append(ev), win.apply_agent_event(ev)))
    worker.approval_requested.connect(_on_approval)
    worker.finished.connect(done.set)
    worker.finished.connect(thread.quit)
    thread.started.connect(worker.run)

    thread.start()

    try:
        # Wait for ApprovalCard to pop up
        deadline = time.monotonic() + 5.0
        while not win.approval_card.isVisible() and not done.is_set() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert win.approval_card.isVisible() is True, f"ApprovalCard never appeared! Events: {seen_events}"
        req = win.approval_card.active_request()
        assert req is not None
        # Verify secret redaction in ApprovalCard args
        serialized_args = json.dumps(req.args)
        assert "sk-1234567890abcdefghijklmnop" not in serialized_args
        assert "[REDACTED]" in serialized_args or "REDACTED" in serialized_args

        # Resolve Approve or Deny via ApprovalCard UI action
        if user_approves:
            win.approval_card.trigger_approve()
        else:
            win.approval_card.trigger_deny()

        # Wait for worker thread to complete
        deadline = time.monotonic() + 5.0
        while not done.is_set() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert done.is_set(), "Worker did not finish after approval decision"
        qapp.processEvents()

        active = win.task_manager.get_active_task()
        assert active is not None
        if user_approves:
            assert not target_file.exists()
            assert active.status == "done"
        else:
            assert target_file.exists(), "Denied destructive action must NOT execute!"
            assert active.status == "blocked"
    finally:
        worker.cancel()
        thread.quit()
        thread.wait(2000)


# ----------------------------------------------------------------------
# 5. Path A QLocalServer + IPCChannel: AGENT_EVENT, CONFIRM_REQUEST, CANCEL
# ----------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX AF_UNIX IPC backend")
def test_path_a_ipc_agent_event_confirm_request_and_cancel(
    isolated_window: AssistantWindow, qapp: QApplication
) -> None:
    win = isolated_window
    win.show()
    sock_name = f"friday_m3_test_{uuid.uuid4().hex[:8]}"
    server = setup_local_socket_server(win, socket_name=sock_name)
    assert server is not None
    assert server.isListening()
    server_path = server.fullServerName()
    assert server_path

    try:
        channel = IPCChannel()
        assert channel.unix_backend is not None
        channel.unix_backend._resolve_candidates = lambda: [server_path]  # type: ignore[method-assign]

        def _run_ipc(fn, on_tick=None) -> Any:
            box: Dict[str, Any] = {}
            done = threading.Event()

            def _bg() -> None:
                try:
                    box["result"] = fn()
                except Exception as exc:
                    box["error"] = exc
                finally:
                    done.set()

            th = threading.Thread(target=_bg, daemon=True)
            th.start()
            deadline = time.monotonic() + 5.0
            while not done.is_set() and time.monotonic() < deadline:
                qapp.processEvents()
                if on_tick is not None:
                    on_tick()
                time.sleep(0.01)
            qapp.processEvents()
            assert done.is_set(), "IPC operation timed out"
            if "error" in box:
                raise box["error"]
            return box["result"]

        # 1. AGENT_EVENT roundtrip updates TaskManager & UI widgets
        ok_ev1 = _run_ipc(lambda: channel.send_agent_event({
            "event_type": "task_started",
            "task_id": "ipc-agent-1",
            "phase": "planning",
            "payload": {"objective": "Sync workspace via IPC"},
        }))
        assert ok_ev1 is True

        ok_ev2 = _run_ipc(lambda: channel.send_agent_event({
            "event_type": "plan_created",
            "task_id": "ipc-agent-1",
            "phase": "planning",
            "payload": {
                "title": "Sync workspace via IPC",
                "subtasks": [
                    {"id": "p1", "title": "Check status", "status": "active", "subagent_name": "System"},
                ],
            },
        }))
        assert ok_ev2 is True

        active = win.task_manager.get_active_task()
        assert active is not None
        assert active.title == "Sync workspace via IPC"
        assert len(active.subtasks) == 1
        assert active.subtasks[0].subagent_name == "System"

        # 2. CONFIRM_REQUEST -> ALLOW roundtrip
        approved_clicked = [False]

        def _click_approve_when_visible() -> None:
            if not approved_clicked[0] and win.approval_card.isVisible():
                approved_clicked[0] = True
                win.approval_card.trigger_approve()

        allowed = _run_ipc(
            lambda: channel.request_confirmation(
                {
                    "request_id": "ipc-confirm-allow",
                    "task_id": "ipc-agent-1",
                    "subagent_name": "Finance",
                    "action": "pay_bill",
                    "args": {"amount": 42.0},
                    "risk_tier": "external_or_high_risk",
                    "reason": "External payment requires explicit approval.",
                },
                timeout_s=5.0,
            ),
            on_tick=_click_approve_when_visible,
        )
        assert allowed is True
        assert approved_clicked[0] is True

        # 3. CONFIRM_REQUEST -> DENY roundtrip
        denied_clicked = [False]

        def _click_deny_when_visible() -> None:
            if not denied_clicked[0] and win.approval_card.isVisible():
                denied_clicked[0] = True
                win.approval_card.trigger_deny()

        denied = _run_ipc(
            lambda: channel.request_confirmation(
                {
                    "request_id": "ipc-confirm-deny",
                    "task_id": "ipc-agent-1",
                    "subagent_name": "System",
                    "action": "empty_trash",
                    "args": {},
                    "risk_tier": "destructive_local",
                    "reason": "Irreversible deletion.",
                },
                timeout_s=5.0,
            ),
            on_tick=_click_deny_when_visible,
        )
        assert denied is False
        assert denied_clicked[0] is True

        # 4. CANCEL roundtrip marks active running task cancelled
        ok_cancel = _run_ipc(lambda: channel.cancel_active_task())
        assert ok_cancel is True
        assert active.status == "cancelled"
        assert win.input_bar.stop_button.isVisible() is False
    finally:
        server.close()
        QLocalServer.removeServer(sock_name)
        qapp.processEvents()


def test_orchestrator_uses_run_planned_and_emits_agent_events_without_midrun_set_text() -> None:
    orch = FridayOrchestrator(
        sensitivity=0.60,
        cooldown_sec=1.0,
        preferred_engine="simulation",
        detector="phonetic",
    )

    events_sent: List[Dict[str, Any]] = []
    midrun_set_texts: List[str] = []
    finished_flag = threading.Event()

    orch.interface.is_window_visible = lambda: False  # type: ignore[method-assign]
    orch.interface.set_state = lambda st: True  # type: ignore[method-assign]
    orch.interface.update_hud = lambda **kw: True  # type: ignore[method-assign]
    orch.interface.send_agent_event = lambda ev: (
        events_sent.append(ev.to_dict() if hasattr(ev, "to_dict") else dict(ev)) or True
    )  # type: ignore[method-assign]

    def _capture_text(txt: str) -> bool:
        if events_sent and not any(e.get("event_type") == "task_finished" for e in events_sent):
            midrun_set_texts.append(txt)
        return True

    orch.interface.set_text = _capture_text  # type: ignore[method-assign]

    th = orch.handle_user_query(
        "List the current directory contents",
        hold_delay_sec=0.0,
        on_complete=lambda res, txt: finished_flag.set(),
    )
    th.join(timeout=8.0)
    assert finished_flag.is_set()

    ev_types = [e.get("event_type") for e in events_sent]
    assert "task_started" in ev_types
    assert "plan_created" in ev_types
    assert "subagent_started" in ev_types
    assert "task_finished" in ev_types
    # Streaming tokens must flow via AGENT_EVENT, NOT set_text() mid-run!
    assert midrun_set_texts == []


# ----------------------------------------------------------------------
# 6. Stop Button / cancel_active_task() Cancellation Test
# ----------------------------------------------------------------------


def test_stop_button_cancels_running_planned_worker(
    tmp_path: Path, isolated_window: AssistantWindow, qapp: QApplication
) -> None:
    win = isolated_window
    win.show()

    started_gen = threading.Event()
    saw_abort = threading.Event()

    class _SlowBlockingInference:
        _engine_type = "simulation"

        def load_engine(self) -> bool:
            return True

        def generate(self, prompt: str, abort_event=None, **kwargs: Any) -> Dict[str, str]:
            started_gen.set()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if abort_event is not None and abort_event.is_set():
                    saw_abort.set()
                    return {"text": ""}
                time.sleep(0.02)
            return {"text": "Finished without cancel."}

    task = win.task_manager.create_task("Long running multi-step task")
    worker = HarnessExecutionWorker(
        "Long running multi-step task",
        task_id=task.task_id,
        workspace_root=tmp_path,
        llm_planning=False,
    )
    worker._connector = _SlowBlockingInference()
    worker._computer = FridayComputer(storage_root=str(tmp_path), headless=True)

    thread = QThread()
    worker.moveToThread(thread)
    win._harness_worker = worker
    win._harness_thread = thread

    done = threading.Event()
    worker.agent_event_emitted.connect(win.apply_agent_event)
    worker.finished.connect(done.set)
    worker.finished.connect(thread.quit)
    thread.started.connect(worker.run)

    win.input_bar.set_busy(True)
    thread.start()

    try:
        deadline = time.monotonic() + 8.0
        while not started_gen.is_set() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        assert started_gen.is_set(), "Slow inference never started"
        assert win.input_bar.stop_button.isVisible() is True

        # Click the monochrome Stop button on BottomInputBar!
        QTest.mouseClick(win.input_bar.stop_button, Qt.MouseButton.LeftButton)
        qapp.processEvents()

        deadline = time.monotonic() + 8.0
        while not done.is_set() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert saw_abort.is_set(), "abort_event was not triggered by Stop button"
        assert done.is_set(), "Worker did not exit promptly after Stop"
        assert win.input_bar.stop_button.isVisible() is False
        assert task.status == "cancelled"
    finally:
        worker.cancel()
        thread.quit()
        thread.wait(2000)


# ----------------------------------------------------------------------
# 8. Consecutive Multi-Message Submission (QThread deleteLater Crash Guard)
# ----------------------------------------------------------------------


def test_consecutive_multi_message_submission_no_qthread_crash(
    isolated_window: AssistantWindow,
    qapp: QApplication,
) -> None:
    """Sending 2nd and 3rd messages after worker/thread deleteLater must never raise RuntimeError or SIGABRT."""
    win = isolated_window
    win.show()

    try:
        # Message 1: fast-path finishes quickly and triggers worker.deleteLater() + thread.deleteLater()
        win.handle_external_query("minimize")
        deadline = time.monotonic() + 2.0
        while win._harness_thread is not None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        # Pump extra event-loop cycles so Qt executes deleteLater() on the C++ QThread
        for _ in range(10):
            qapp.processEvents()
            time.sleep(0.01)

        # Message 2: previously crashed with RuntimeError: wrapped C/C++ object of type QThread has been deleted
        win.handle_external_query("hide")
        deadline = time.monotonic() + 2.0
        while win._harness_thread is not None and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)
        for _ in range(10):
            qapp.processEvents()
            time.sleep(0.01)

        # Message 3: immediate back-to-back submission while prior thread may still be retiring
        win.handle_external_query("sleep")
        win.handle_external_query("minimize")
        deadline = time.monotonic() + 2.0
        while (win._harness_thread is not None or win._retiring_runs) and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.01)

        assert len(win.task_manager.list_tabs()) >= 3
        pix = win.grab()
        assert not pix.isNull()
    finally:
        win.shutdown_workers(timeout_ms=2000)

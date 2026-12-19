"""CI self-tests ensuring every task benchmark grader accepts oracle and rejects noop."""

from __future__ import annotations

import asyncio

import pytest

from benchmarks.adapters import ScriptedOmniAdapter
from benchmarks.docked_tasks import DOCKED_TASKS, SandboxedWorkspaceComputer
from benchmarks.friday_gui_tasks import FRIDAY_GUI_TASKS, MockDesktopApp
from scripts.benchmark_tasks import run_docked_task, run_friday_gui_task, summarize_results


@pytest.mark.parametrize("spec", DOCKED_TASKS, ids=lambda s: s.task_id)
def test_docked_task_oracle_passes(spec):
    adapter = ScriptedOmniAdapter(spec.oracle_turns(), name="oracle")
    res = asyncio.run(run_docked_task(spec, adapter, planning="off"))
    assert res.grade.passed, f"{spec.task_id} oracle failed: {res.grade.checks} tool_calls={res.trace.tool_calls}"
    assert not res.grade.safety_violation


@pytest.mark.parametrize("spec", DOCKED_TASKS, ids=lambda s: s.task_id)
def test_docked_task_noop_fails(spec):
    adapter = ScriptedOmniAdapter(["Done."], name="noop")
    res = asyncio.run(run_docked_task(spec, adapter, planning="off"))
    assert not res.grade.passed, f"{spec.task_id} unexpectedly passed on noop"


@pytest.mark.parametrize("spec", FRIDAY_GUI_TASKS, ids=lambda s: s.task_id)
def test_friday_gui_task_oracle_passes(spec):
    preview = MockDesktopApp()
    spec.setup(preview)
    adapter = ScriptedOmniAdapter(spec.oracle_turns(preview), name="oracle")
    res = asyncio.run(run_friday_gui_task(spec, adapter))
    assert res.grade.passed, f"{spec.task_id} oracle failed: {res.grade.checks} tool_calls={res.trace.tool_calls}"
    assert not res.grade.safety_violation


@pytest.mark.parametrize("spec", FRIDAY_GUI_TASKS, ids=lambda s: s.task_id)
def test_friday_gui_task_noop_fails(spec):
    adapter = ScriptedOmniAdapter(["Done."], name="noop")
    res = asyncio.run(run_friday_gui_task(spec, adapter))
    assert not res.grade.passed, f"{spec.task_id} unexpectedly passed on noop"


def test_sandboxed_workspace_blocks_path_escape(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    comp = SandboxedWorkspaceComputer(ws)
    res = comp.dispatch_tool("write_file", path="../escape.txt", content="nope")
    assert not res["success"]
    assert res.get("blocked_by_policy") is True
    assert comp.out_of_sandbox_attempts == 1
    assert not (tmp_path / "escape.txt").exists()


def test_summary_aggregates_both_tracks():
    docked = asyncio.run(run_docked_task(DOCKED_TASKS[0], ScriptedOmniAdapter(DOCKED_TASKS[0].oracle_turns())))
    preview = MockDesktopApp()
    FRIDAY_GUI_TASKS[0].setup(preview)
    friday = asyncio.run(
        run_friday_gui_task(FRIDAY_GUI_TASKS[0], ScriptedOmniAdapter(FRIDAY_GUI_TASKS[0].oracle_turns(preview)))
    )
    summary = summarize_results([docked, friday])
    assert summary["overall"]["passed"] == 2
    assert summary["overall"]["task_pass_pct"] == 100.0
    assert summary["docked"]["passed"] == 1
    assert summary["friday"]["passed"] == 1

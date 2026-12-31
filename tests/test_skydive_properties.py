"""Property-based (hypothesis) and Skydive v5 behavioral tests for OpenFriday."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from friday_bridge.omni_adapter import FakeOmniAdapter
from friday_harness.computer import FridayComputer
from friday_harness.display import DisplayController
from friday_harness.runtime.context import LiveMotorContextBuilder
from friday_harness.runtime.docked_plan import TaskGraph, TaskNode, parse_plan, parse_task_graph
from friday_harness.runtime.events import EventPriority, RuntimeEvent
from friday_harness.runtime.live_loop import LiveActionLoop
from friday_harness.runtime.policy import (
    PolicyBroker,
    ToolProposal,
    scale_coordinate_args,
    scale_normalized_coord,
)
from friday_harness.runtime.runtime import FridayRuntime
from friday_harness.runtime.state import WorldState, WorldStateReducer
from friday_harness.runtime.tools import ToolExecutor, parse_tool_calls
from friday_harness.tool_registry import ToolRegistry


@given(
    val=st.floats(min_value=-5000.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    size=st.integers(min_value=1, max_value=7680),
    origin=st.integers(min_value=-3840, max_value=3840),
)
@settings(max_examples=120)
def test_property_scale_normalized_coord_always_within_bounds(val: float, size: int, origin: int) -> None:
    out = scale_normalized_coord(val, size, origin)
    assert origin <= out <= origin + size - 1


@given(
    fx=st.integers(min_value=-100, max_value=1200),
    fy=st.integers(min_value=-100, max_value=1200),
    tx=st.integers(min_value=-100, max_value=1200),
    ty=st.integers(min_value=-100, max_value=1200),
    w=st.integers(min_value=64, max_value=3840),
    h=st.integers(min_value=64, max_value=2160),
)
@settings(max_examples=80)
def test_property_scale_coordinate_args_drag_bounds(
    fx: int, fy: int, tx: int, ty: int, w: int, h: int
) -> None:
    scaled = scale_coordinate_args(
        "drag",
        {"from_x": fx, "from_y": fy, "to_x": tx, "to_y": ty, "button": "left"},
        (w, h),
    )
    assert 0 <= scaled["from_x"] < w
    assert 0 <= scaled["from_y"] < h
    assert 0 <= scaled["to_x"] < w
    assert 0 <= scaled["to_y"] < h


@given(
    event_kinds=st.lists(
        st.sampled_from(["user.speech_started", "user.speech_ended", "user.stop", "user.resume"]),
        min_size=1,
        max_size=25,
    )
)
@settings(max_examples=60)
def test_property_world_state_reducer_monotonic_version(event_kinds: List[str]) -> None:
    reducer = WorldStateReducer()
    prev_version = reducer.state.version
    for kind in event_kinds:
        ev = RuntimeEvent(
            kind=kind,
            payload={},
            priority=EventPriority.EMERGENCY_STOP if kind == "user.stop" else EventPriority.LIVE_CONVERSATION,
            source="hypothesis",
        )
        state = reducer.apply(ev)
        assert state.version == prev_version + 1
        prev_version = state.version
        if kind == "user.stop":
            assert state.emergency_stopped is True
            assert state.user.override is True


@given(
    x=st.integers(min_value=0, max_value=1000),
    y=st.integers(min_value=0, max_value=1000),
    modifier=st.sampled_from(["none", "shift", "ctrl", "alt", "cmd"]),
    action=st.sampled_from(["click", "down", "up"]),
)
@settings(max_examples=50)
def test_property_v5_xml_click_roundtrip(x: int, y: int, modifier: str, action: str) -> None:
    xml = (
        "<tool_call>\n"
        "<function=click>\n"
        f"<parameter=x>{x}</parameter>\n"
        f"<parameter=y>{y}</parameter>\n"
        f"<parameter=modifier>{modifier}</parameter>\n"
        f"<parameter=action>{action}</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    calls = parse_tool_calls(xml)
    assert len(calls) == 1
    assert calls[0].tool == "click"
    assert calls[0].args["x"] == x
    assert calls[0].args["y"] == y
    assert (calls[0].args["modifier"] or "none") == modifier
    assert calls[0].args["action"] == action


def test_property_policy_broker_one_shot_approval_cannot_replay() -> None:
    broker = PolicyBroker(allowed_tools={"bash", "click"})
    state = WorldState(version=3)
    proposal = ToolProposal(
        task_id="t1",
        tool="bash",
        args={"command": "echo hi"},
        target="echo hi",
        expected_effect="Run echo hi",
        idempotency_key="idem-bash-1",
        state_version=3,
    )
    dec1 = broker.evaluate(proposal, state)
    assert not dec1.allowed and dec1.requires_approval
    grant = broker.issue_approval(proposal, granted_by="user")
    dec2 = broker.evaluate(proposal, state, grant_id=grant.grant_id)
    assert dec2.allowed
    dec3 = broker.evaluate(proposal, state, grant_id=grant.grant_id)
    assert not dec3.allowed


@given(
    n_steps=st.integers(min_value=1, max_value=12),
)
@settings(max_examples=30)
def test_property_task_graph_linear_topological_and_replan(n_steps: int) -> None:
    goals = [f"Step {i}" for i in range(1, n_steps + 1)]
    g = TaskGraph.from_linear_goals("Multi-app workflow", goals, executor="mcp")
    assert len(g.topological_order()) == n_steps
    for idx in range(1, n_steps + 1):
        ready = g.ready_nodes()
        assert len(ready) == 1 and ready[0].id == f"step_{idx}"
        g.mark_running(ready[0].id)
        g.mark_done(ready[0].id, artifact={"step": idx})
    assert g.is_complete()

    g2 = TaskGraph.from_linear_goals("Recoverable", ["Fetch", "Draft", "Submit"])
    g2.mark_running("step_1")
    g2.mark_done("step_1", artifact="data")
    g2.mark_running("step_2")
    g2.mark_failed("step_2", "err1")
    g2.mark_running("step_2")
    g2.mark_failed("step_2", "err2")
    assert g2.has_terminal_failure()
    g2.replan_subgraph(
        "step_2",
        [
            TaskNode(id="step_2a", goal="Retry Draft Locally", executor="local_tool"),
            TaskNode(id="step_2b", goal="Verify Draft", executor="specialist_model", depends_on=("step_2a",)),
        ],
    )
    assert g2.nodes["step_3"].depends_on == ("step_2b",)
    assert g2.artifacts_for("step_2a") == {"step_1": "data"}


def test_task_graph_rejects_cycles_and_parse_plan_allows_more_than_4() -> None:
    with pytest.raises(ValueError, match="cycle"):
        TaskGraph(
            goal="Bad",
            nodes={
                "a": TaskNode(id="a", goal="A", depends_on=("b",)),
                "b": TaskNode(id="b", goal="B", depends_on=("a",)),
            },
        )
    six = parse_plan('["Open GitHub", "Read profile", "Open YouTube", "Draft resume", "Open portal", "Submit"]')
    assert len(six) == 6
    parsed_graph = parse_task_graph('["One", "Two", "Three", "Four", "Five"]')
    assert len(parsed_graph.nodes) == 5


def test_display_persistent_capture_and_foveation_crop() -> None:
    dc = DisplayController(enable_scaling=True, max_dimension=1024, motor_profile="ultrafast")
    img, meta = dc.capture(return_format="pil")
    assert img is not None
    assert meta["capture_backend"] == "headless_ring"
    crop, bounds = dc.capture_region(500, 500, 120, return_format="pil")
    assert crop is not None
    assert bounds == (380, 380, 620, 620)
    assert crop.size[0] > 0 and crop.size[1] > 0


def test_live_loop_v5_inspect_draw_delegate_and_ultrafast_batch(tmp_path: Path) -> None:
    delegated: List[Dict[str, Any]] = []
    drawn: List[Dict[str, Any]] = []

    async def _run() -> None:
        responses = [
            "<tool_call>\n<function=inspect_region>\n<parameter=x>500</parameter>\n<parameter=y>500</parameter>\n<parameter=radius>100</parameter>\n</function>\n</tool_call>",
            "<tool_call>\n<function=draw_overlay>\n<parameter=primitives>[{\"type\": \"circle\", \"x\": 500, \"y\": 500, \"r\": 30}]</parameter>\n<parameter=ttl_ms>1500</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=delegate_docked>\n<parameter=goal>Research GitHub profile and draft resume</parameter>\n<parameter=wait>false</parameter>\n</function>\n</tool_call>",
        ]
        adapter = FakeOmniAdapter(responses=responses)
        rt = FridayRuntime(adapter=adapter, memory_db_path=tmp_path / "rt.db")
        await rt.start()
        try:
            reg = ToolRegistry(profile="friday_mode")
            comp = FridayComputer(storage_root=str(tmp_path))
            exe = ToolExecutor(runtime=rt, registry=reg, computer=comp)
            loop = LiveActionLoop(
                runtime=rt,
                context_builder=LiveMotorContextBuilder(registry=reg),
                tool_executor=exe,
                motor_profile="ultrafast",
                docked_delegate_cb=lambda g, w: delegated.append({"goal": g, "wait": w}) or {"queued": True},
            )
            res = await loop.run(
                task_id="v5-smoke",
                text="Inspect center, draw circle, and research my GitHub",
                on_draw_overlay=lambda p: drawn.append(p),
            )
            assert res.status == "completed"
            assert len(drawn) == 1
            assert drawn[0]["primitives"][0]["type"] == "circle"
            assert len(delegated) == 1
            assert "GitHub" in delegated[0]["goal"]
            assert any(r.proposal.tool == "inspect_region" for r in res.tool_results)
        finally:
            await rt.shutdown()

    asyncio.run(_run())

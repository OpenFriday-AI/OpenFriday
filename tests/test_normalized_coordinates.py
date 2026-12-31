"""Unit tests for the 0-1000 normalized GUI coordinate contract."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.adapters import ScriptedOmniAdapter
from friday_harness.runtime.context import FRIDAY_MODE_SYSTEM_PROMPT, LiveMotorContextBuilder
from friday_harness.runtime.live_loop import LiveActionLoop
from friday_harness.runtime.policy import PolicyBroker, scale_coordinate_args, scale_normalized_coord
from friday_harness.runtime.runtime import FridayRuntime
from friday_harness.runtime.tools import ToolExecutor
from friday_harness.tool_registry import ToolRegistry


@pytest.mark.parametrize(
    "value,size,origin,expected",
    [
        (0, 800, 0, 0),
        (500, 800, 0, 400),
        (1000, 800, 0, 799),
        (-50, 800, 0, 0),
        (1500, 800, 0, 799),
        (500, 1920, 0, 960),
        (500, 1080, 0, 540),
        (250, 2560, 1920, 2560),
    ],
)
def test_scale_normalized_coord(value: int, size: int, origin: int, expected: int) -> None:
    assert scale_normalized_coord(value, size, origin) == expected


def test_scale_coordinate_args_handles_click_drag_highlight_and_ignores_non_gui() -> None:
    assert scale_coordinate_args("click", {"x": 500, "y": 250, "button": "left"}, (800, 600)) == {
        "x": 400,
        "y": 150,
        "button": "left",
    }
    assert scale_coordinate_args("drag", {"to_x": 1000, "to_y": 500}, (1920, 1080)) == {
        "to_x": 1919,
        "to_y": 540,
    }
    assert scale_coordinate_args("highlight", {"x": 792, "y": 878, "label": "Export"}, (800, 600)) == {
        "x": 634,
        "y": 527,
        "label": "Export",
    }
    assert scale_coordinate_args("type_text", {"text": "500"}, (800, 600)) == {"text": "500"}


def test_tool_schemas_and_prompt_specify_normalized_0_1000() -> None:
    assert "0-1000" in FRIDAY_MODE_SYSTEM_PROMPT
    reg_friday = ToolRegistry(profile="friday_mode")
    assert "0-1000" in reg_friday.get("click").parameters["properties"]["x"]["description"]
    assert "0-1000" in reg_friday.get("click").parameters["properties"]["y"]["description"]
    assert "0-1000" in reg_friday.get("drag").parameters["properties"]["from_x"]["description"]
    assert "0-1000" in reg_friday.get("drag").parameters["properties"]["from_y"]["description"]
    assert "0-1000" in reg_friday.get("drag").parameters["properties"]["to_x"]["description"]
    assert "0-1000" in reg_friday.get("drag").parameters["properties"]["to_y"]["description"]
    assert "0-1000" in reg_friday.get("inspect_region").parameters["properties"]["x"]["description"]
    assert "0-1000" in reg_friday.get("inspect_region").parameters["properties"]["y"]["description"]
    assert "0-1000" in reg_friday.get("move_mouse").parameters["properties"]["x"]["description"]
    assert "0-1000" in reg_friday.get("move_mouse").parameters["properties"]["y"]["description"]
    reg_core = ToolRegistry(profile="core")
    for tool in ("click", "double_click", "right_click"):
        props = reg_core.get(tool).parameters["properties"]
        assert "0-1000" in props["x"]["description"]
        assert "0-1000" in props["y"]["description"]


def test_live_loop_scales_highlight_when_frame_valid(tmp_path: Path) -> None:
    captured = {}

    async def _run() -> None:
        adapter = ScriptedOmniAdapter(
            [
                "<tool_call>\n<function=highlight>\n<parameter=x>792</parameter>\n"
                "<parameter=y>878</parameter>\n<parameter=label>Export</parameter>\n"
                "</function>\n</tool_call>"
            ]
        )
        reg = ToolRegistry(profile="friday_mode")
        broker = PolicyBroker(allowed_tools=set(reg.list_names()), tool_registry=reg)
        runtime = FridayRuntime(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            policy_broker=broker,
            tool_profile="friday_mode",
        )
        await runtime.start()
        try:
            await runtime.emit("frame.changed", {"frame_id": "f1", "window_id": "w1", "dimensions": (800, 600)})

            async def _approve(proposal, _reason):
                grant = broker.issue_approval(proposal)
                return SimpleNamespace(approved=True, grant_id=grant.grant_id, reason="ok")

            loop = LiveActionLoop(
                runtime=runtime,
                context_builder=LiveMotorContextBuilder(registry=reg),
                tool_executor=ToolExecutor(runtime=runtime, registry=reg, approval_requester=_approve),
                max_ticks=2,
                persist_episodic_outcomes=False,
            )
            await loop.run(
                task_id="hl-test",
                text="Where is Export?",
                request_speech_out=False,
                output_mode="text",
                on_highlight=lambda p: captured.update(p),
            )
        finally:
            await runtime.shutdown()

    asyncio.run(_run())
    assert captured["x"] == 634
    assert captured["y"] == 527
    assert captured["x_norm"] == 792
    assert captured["y_norm"] == 878

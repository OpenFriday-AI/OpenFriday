"""Tests for Dual-Mode Specialist Contracts: Friday Mode (`friday_mode`) vs Docked Mode (`docked`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import List
from unittest.mock import MagicMock

from friday_bridge.omni_adapter import FakeOmniAdapter, TurnInputs
from friday_harness.computer import FridayComputer
from friday_harness.grammars import build_xml_tool_grammar
from friday_harness.runtime import (
    DOCKED_MODE_SYSTEM_PROMPT,
    FRIDAY_MODE_SYSTEM_PROMPT,
    FridayRuntimeService,
    LiveMotorContextBuilder,
)
from friday_harness.tool_registry import FRIDAY_MODE_TOOL_NAMES, ToolRegistry


def test_grammar_friday_mode_zero_thinking_tool_or_plain_text() -> None:
    grammar = build_xml_tool_grammar(
        FRIDAY_MODE_TOOL_NAMES,
        allow_thinking=False,
        require_tool=False,
    )
    assert "root ::= (tool-call | plain-text)" in grammar
    assert "thought-prefix" not in grammar
    assert "plain-text ::= [^<]+" in grammar
    for tool in (
        "click",
        "delegate_docked",
        "drag",
        "draw_overlay",
        "inspect_region",
        "key_hold",
        "move_mouse",
        "press_key",
        "scroll",
        "type_text",
        "wait",
    ):
        assert f'"{tool}"' in grammar

    strict_grammar = build_xml_tool_grammar(
        FRIDAY_MODE_TOOL_NAMES,
        allow_thinking=False,
        require_tool=True,
    )
    assert "root ::= tool-call" in strict_grammar
    assert "plain-text" not in strict_grammar


def test_friday_mode_tool_registry_profile_is_11_v5_skydive_tools() -> None:
    reg = ToolRegistry(profile="friday_mode")
    names = set(reg.list_names())
    assert names == set(FRIDAY_MODE_TOOL_NAMES)
    assert len(names) == 11
    for forbidden in (
        "bash",
        "read_file",
        "edit_file",
        "take_screenshot",
        "web_search",
        "hotkey",
        "double_click",
        "right_click",
        "speak",
        "respond",
    ):
        assert forbidden not in names

    click_props = reg.get("click").parameters["properties"]
    assert "button" in click_props
    assert "clicks" in click_props
    assert "action" in click_props
    assert "modifier" in click_props
    assert set(reg.get("drag").parameters["required"]) == {"from_x", "from_y", "to_x", "to_y"}


def test_press_key_handles_single_key_and_plus_combos() -> None:
    comp = object.__new__(FridayComputer)
    comp.keyboard = MagicMock()

    res_single = comp.press_key("enter")
    assert res_single["success"] is True
    comp.keyboard.press.assert_called_once_with("enter")
    comp.keyboard.hotkey.assert_not_called()

    comp.keyboard.reset_mock()
    res_combo = comp.press_key("ctrl+shift+p")
    assert res_combo["success"] is True
    assert res_combo["keys"] == ["ctrl", "shift", "p"]
    comp.keyboard.hotkey.assert_called_once_with("ctrl", "shift", "p")
    comp.keyboard.press.assert_not_called()


def test_live_motor_context_builder_isolates_context_and_has_no_output_mode_hint() -> None:
    builder = LiveMotorContextBuilder()
    inputs = builder.build(
        text="Click the play button",
        recent_actions=["click(x=10, y=20) -> ok", "type_text(text='hi') -> ok"],
        frame={"app_name": "Firefox", "window_title": "YouTube", "frame_id": "f7", "dimensions": (1280, 720)},
        user_speaking=False,
    )
    assert FRIDAY_MODE_SYSTEM_PROMPT in inputs.system_prompt
    assert DOCKED_MODE_SYSTEM_PROMPT not in inputs.system_prompt
    assert "output_mode" not in inputs.system_prompt
    assert "output=voice" not in inputs.system_prompt
    assert "output=text" not in inputs.system_prompt
    # Dynamic state lives in the user turn so the system prompt prefix stays cache-stable.
    assert "app=Firefox" not in inputs.system_prompt
    assert "frame=f7" not in inputs.system_prompt
    assert "app=Firefox" in inputs.text
    assert "frame=f7 (1280x720)" in inputs.text
    assert "Recent actions:" in inputs.text
    assert "Click the play button" in inputs.text
    assert inputs.grammar is not None
    assert "root ::= (tool-batch | plain-text)" in inputs.grammar
    assert "tool-batch ::= tool-call (ws tool-call (ws tool-call)?)?" in inputs.grammar
    assert "thought-prefix" not in inputs.grammar
    assert inputs.metadata["context_mode"] == "friday_mode"
    assert inputs.metadata["memory_ids"] == []
    assert set(inputs.metadata["selected_tools"]) == set(FRIDAY_MODE_TOOL_NAMES)


class _RecordingAdapter(FakeOmniAdapter):
    """FakeOmniAdapter that records received TurnInputs and emits scripted replies."""

    def __init__(self, responses: List[str]) -> None:
        super().__init__(responses=responses)
        self.received_inputs: List[TurnInputs] = []

    async def generate(self, session, inputs: TurnInputs, **kwargs):
        self.received_inputs.append(inputs)
        async for chunk in super().generate(session, inputs, **kwargs):
            yield chunk


def test_service_routes_docked_and_friday_mode_with_direct_plain_text_replies(tmp_path: Path) -> None:
    async def _run() -> None:
        adapter = _RecordingAdapter(
            responses=[
                "Docked answer from TurnRunner.",
                "<tool_call>\n<function=highlight>\n<parameter=x>320</parameter>\n<parameter=y>240</parameter>\n<parameter=label>Settings</parameter>\n</function>\n</tool_call>",
                "Still required:\nCity and start date\n\nWhat should I enter?",
                "All set!",
            ]
        )
        events: List[dict] = []
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            enable_knowledge_tools=False,
            on_agent_event=lambda e: events.append(e),
        )
        svc.start()
        try:
            # 1. Docked mode uses TurnRunner + ContextBuilder
            res_docked = await svc.submit_text("Docked question about my files")
            assert res_docked["status"] == "completed"
            assert res_docked["text"] == "Docked answer from TurnRunner."
            assert adapter.received_inputs[0].metadata["context_mode"] == "docked"
            assert DOCKED_MODE_SYSTEM_PROMPT in adapter.received_inputs[0].system_prompt

            # 2. Switch to Friday Mode -> fresh isolated rolling context + LiveActionLoop
            await svc.set_ui_mode("friday_mode")
            res_hl = await svc.submit_text("Where is settings?")
            assert res_hl["status"] == "completed"
            assert res_hl["text"] == "Settings"
            assert adapter.received_inputs[1].metadata["context_mode"] == "friday_mode"
            assert FRIDAY_MODE_SYSTEM_PROMPT in adapter.received_inputs[1].system_prompt
            # Docked history must NOT bleed into Friday Mode context
            assert "Docked question about my files" not in adapter.received_inputs[1].text
            assert "Docked answer from TurnRunner." not in adapter.received_inputs[1].text
            assert any(e.get("event_type") == "tool_intent_started" and e["payload"]["tool"] == "highlight" for e in events)
            assert any(e.get("event_type") == "hud_highlight" and e["payload"]["x"] == 320 for e in events)

            # 3. Settings Text Mode: non-tool plain-text reply goes straight to stacked OLED bubbles
            assert svc.set_friday_output_mode("text") == "text"
            res_text = await svc.submit_text("Check the form", request_speech_out=True)
            assert res_text["status"] == "completed"
            assert adapter.received_inputs[2].request_speech_out is False
            assert "output_mode" not in adapter.received_inputs[2].system_prompt
            assert "highlight(" in adapter.received_inputs[2].text
            resp_events = [e["payload"] for e in events if e.get("event_type") == "friday_response"]
            assert resp_events[-1]["output_mode"] == "text"
            assert resp_events[-1]["bubbles"] == ["Still required:\nCity and start date", "What should I enter?"]

            # 4. Settings Voice Mode: non-tool plain-text reply enables native Omni speech_out
            assert svc.set_friday_output_mode("voice") == "voice"
            res_voice = await svc.submit_text("Thanks", request_speech_out=True)
            assert res_voice["status"] == "completed"
            assert res_voice["text"] == "All set!"
            assert adapter.received_inputs[3].request_speech_out is True
            resp_events = [e["payload"] for e in events if e.get("event_type") == "friday_response"]
            assert resp_events[-1]["output_mode"] == "voice"
            assert resp_events[-1]["bubbles"] == ["All set!"]

            # 5. Re-entering Friday Mode resets the rolling motor buffer
            await svc.set_ui_mode("docked")
            assert svc.live_action_loop.recent_actions == []
            await svc.set_ui_mode("friday_mode")
            assert svc.live_action_loop.recent_actions == []

            # 6. Friday Mode turns must NEVER bleed into Docked Mode history or subsequent Docked prompts
            assert svc._history == [("Docked question about my files", "Docked answer from TurnRunner.")]
            await svc.set_ui_mode("docked")
            adapter._responses.append("Follow-up docked reply.")
            res_docked_2 = await svc.submit_text("Follow-up docked question")
            assert res_docked_2["status"] == "completed"
            assert res_docked_2["ui_mode"] == "docked"
            docked_2_input = adapter.received_inputs[-1]
            assert docked_2_input.metadata["context_mode"] == "docked"
            assert "Docked question about my files" in docked_2_input.text
            assert "Where is settings?" not in docked_2_input.text
            assert "Check the form" not in docked_2_input.text
            assert "All set!" not in docked_2_input.text
            assert res_hl["ui_mode"] == "friday_mode"
            assert res_text["ui_mode"] == "friday_mode"
            assert res_voice["ui_mode"] == "friday_mode"
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_friday_mode_captures_live_frames_and_executes_multi_step_gui_actions_without_approval(tmp_path: Path) -> None:
    """Friday Mode must capture live frames per tick, preserve the goal, and execute motor tools seamlessly."""
    import contextlib
    from PIL import Image

    frame_counter = {"n": 0}

    def _fake_capture() -> dict:
        frame_counter["n"] += 1
        img = Image.new("RGB", (640, 360), (frame_counter["n"] * 40 % 255, 80, 120))
        return {
            "image": img,
            "display_id": "primary",
            "window_id": "win-browser",
            "app_name": "Firefox",
            "window_title": "New Tab — Firefox",
            "dimensions": (1920, 1080),
            "scale": 1.0,
            "origin": (0, 0),
        }

    class _FakeDesktopComputer:
        def __init__(self) -> None:
            self.calls: List[dict] = []
            self.last_policy_ctx: dict = {}

        @contextlib.contextmanager
        def policy_context(self, **kwargs):
            self.last_policy_ctx = dict(kwargs.get("context") or {})
            yield

        def dispatch_tool(self, tool_name: str, **kwargs):
            self.calls.append({"tool": tool_name, "args": dict(kwargs), "ctx": dict(self.last_policy_ctx)})
            return {"success": True, "action": tool_name}

    async def _run() -> None:
        adapter = _RecordingAdapter(
            responses=[
                "<tool_call>\n<function=click>\n<parameter=x>500</parameter>\n<parameter=y>250</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=type_text>\n<parameter=text>cats</parameter>\n</function>\n</tool_call>",
                "Looking up cats now.",
            ]
        )
        comp = _FakeDesktopComputer()
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            enable_knowledge_tools=False,
            enable_mcp=False,
            computer=comp,
            frame_capture_fn=_fake_capture,
        )
        svc.live_action_loop.post_action_settle_sec = 0.0
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            res = await svc.submit_text("Can you look for cats?")
            assert res["status"] == "completed"
            assert res["text"] == "Looking up cats now."
            assert len(comp.calls) == 2

            # Tick 1 click was scaled from 0-1000 to physical 1920x1080 and marked already-scaled
            assert comp.calls[0]["tool"] == "click"
            assert comp.calls[0]["args"]["x"] == 960
            assert comp.calls[0]["args"]["y"] == 270
            assert comp.calls[0]["ctx"].get("coordinates_already_scaled") is True

            # Tick 2 executed type_text cleanly without stalling on an approval card
            assert comp.calls[1]["tool"] == "type_text"
            assert comp.calls[1]["args"]["text"] == "cats"

            # Every tick received a live base64 screenshot and preserved the user's goal
            assert len(adapter.received_inputs) == 3
            for inp in adapter.received_inputs:
                assert inp.image_base64 is not None and len(inp.image_base64) > 50
                assert "Can you look for cats?" in inp.text
            assert "click(" in adapter.received_inputs[1].text
            assert "type_text(" in adapter.received_inputs[2].text

            # Task local scope must be revoked after the turn finishes
            assert res["task_id"] not in svc.policy_broker._task_local_grants
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_default_capture_frame_uses_display_capture_and_physical_dimensions(monkeypatch) -> None:
    from PIL import Image
    from friday_harness.display import DisplayController
    from friday_harness.os_control import OsController
    from friday_harness.runtime.perception_service import _default_capture_frame

    fake_img = Image.new("RGB", (1024, 576), (10, 20, 30))
    monkeypatch.setattr(OsController, "is_headless", staticmethod(lambda: False))
    monkeypatch.setattr(
        DisplayController,
        "capture",
        lambda self, return_format="pil": (
            fake_img,
            {"physical_width": 2560, "physical_height": 1440, "scaled_width": 1024, "scaled_height": 576},
        ),
    )
    monkeypatch.setattr(OsController, "get_active_window", lambda self: {"title": "Cats - Firefox"})

    sample = _default_capture_frame()
    assert sample is not None
    assert sample["image"] is fake_img
    assert sample["dimensions"] == (2560, 1440)
    assert sample["window_title"] == "Cats - Firefox"
    assert sample["app_name"] == "Firefox"


def test_inference_connector_routes_multimodal_images_to_chat_completions() -> None:
    import base64
    from friday_bridge.inference_connector import InferenceConnector

    captured: dict = {}

    class _FakeEngine:
        def generate(self, prompt, **kwargs):
            captured["prompt"] = prompt
            captured.update(kwargs)
            return {"text": "Red", "streamed": True}

    conn = InferenceConnector(preferred_engine="simulation")
    conn._engine_type = "llamacpp"
    conn._engine = _FakeEngine()
    conn._is_loaded = True

    b64 = base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii")
    grammar = build_xml_tool_grammar(FRIDAY_MODE_TOOL_NAMES, allow_thinking=False, require_tool=False)
    res = conn.generate(
        prompt="User: Click search",
        system_prompt=FRIDAY_MODE_SYSTEM_PROMPT,
        image_base64=b64,
        grammar=grammar,
    )
    assert res["text"] == "Red"
    assert "messages" in captured
    user_content = captured["messages"][-1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert captured["reasoning_budget"] == 0
    assert captured["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["grammar"] == grammar


def test_computer_dispatch_tool_supports_drag_clicks_and_no_double_scaling() -> None:
    import threading
    from friday_harness.computer import FridayComputer

    comp = object.__new__(FridayComputer)
    comp.mouse = MagicMock()
    comp.display = MagicMock()
    comp.display.model_to_physical.return_value = (1900, 1000)
    comp.safety_policy = None
    comp.human_hook = None
    comp.tool_registry = None
    comp._policy_tls = threading.local()

    with comp.policy_context(
        context={"external_policy_checked": True, "coordinates_already_scaled": True}
    ):
        res_click = comp.dispatch_tool("click", x=400, y=300, button="left", clicks=2)
        assert res_click["success"] is True
        comp.mouse.click.assert_called_once_with(
            x=400, y=300, button="left", clicks=2, from_model_coords=False, action="click", modifier="none"
        )

        res_drag = comp.dispatch_tool("drag", from_x=100, from_y=120, to_x=500, to_y=400, button="left")
        assert res_drag["success"] is True
        comp.mouse.drag.assert_called_once_with(
            to_x=500, to_y=400, button="left", from_model_coords=False, from_x=100, from_y=120, modifier="none"
        )

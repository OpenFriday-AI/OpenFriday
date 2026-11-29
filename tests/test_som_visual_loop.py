"""Tests for Section 2.2 & 3.2: Element-ID Actions and grounding_mode='som' Visual Loop Integration."""

import sys
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

from friday_harness.action_parser import ActionParser
from friday_harness.agent_loop import FridayAgentLoop
from friday_harness.computer import FridayComputer
from friday_harness.prompt_builder import HermesPromptBuilder
from friday_harness.safety import SafetyPolicy


@dataclass
class _StubUIElement:
    id: int
    role: str
    name: str
    bbox_physical: Tuple[int, int, int, int]
    bbox_model: Tuple[int, int, int, int]
    source: str = "ocr"

    @property
    def center_model(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox_model
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def center_physical(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox_physical
        return ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass
class _StubGroundedFrame:
    raw_b64: str
    annotated_b64: str
    elements: List[_StubUIElement]
    element_map: Dict[int, _StubUIElement]
    index_text: str


def _make_stub_elements() -> Dict[int, _StubUIElement]:
    return {
        1: _StubUIElement(
            id=1,
            role="button",
            name="Back",
            bbox_physical=(20, 20, 100, 60),
            bbox_model=(10, 10, 50, 30),
        ),
        2: _StubUIElement(
            id=2,
            role="text_input",
            name="What do you want to play?",
            bbox_physical=(400, 40, 1000, 120),
            bbox_model=(200, 20, 500, 60),
        ),
        3: _StubUIElement(
            id=3,
            role="button",
            name="Play Speak Now",
            bbox_physical=(600, 400, 800, 480),
            bbox_model=(300, 200, 400, 240),
        ),
    }


def _make_headless_computer(tmp_path, enable_scaling: bool = True) -> FridayComputer:
    comp = FridayComputer(
        enable_scaling=enable_scaling,
        storage_root=str(tmp_path),
        headless=True,
    )
    comp.click = MagicMock(return_value={"success": True, "action": "click"})
    comp.double_click = MagicMock(return_value={"success": True, "action": "double_click"})
    comp.type_text = MagicMock(return_value={"success": True, "action": "type_text"})
    comp.press_key = MagicMock(return_value={"success": True, "action": "press_key"})
    return comp


# ---------------------------------------------------------------------------
# 1. FridayComputer Element-ID Actions
# ---------------------------------------------------------------------------

def test_computer_click_element_found_and_missing(tmp_path):
    comp = _make_headless_computer(tmp_path, enable_scaling=True)
    elems = _make_stub_elements()
    comp.set_active_elements(elems)

    res = comp.click_element(3)
    assert res["success"] is True
    assert res["action"] == "click_element"
    assert res["element_id"] == 3
    assert res["element_name"] == "Play Speak Now"
    assert res["bbox_physical"] == [600, 400, 800, 480]
    assert res["bbox_model"] == [300, 200, 400, 240]
    comp.click.assert_called_once_with(350, 220)

    missing = comp.click_element(99)
    assert missing["success"] is False
    assert "99" in missing["error"]
    assert "not found" in missing["error"]


def test_computer_double_click_element_found_and_missing(tmp_path):
    comp = _make_headless_computer(tmp_path, enable_scaling=True)
    comp.set_active_elements(_make_stub_elements())

    res = comp.double_click_element(1)
    assert res["success"] is True
    assert res["action"] == "double_click_element"
    assert res["element_id"] == 1
    assert res["element_name"] == "Back"
    assert res["bbox_physical"] == [20, 20, 100, 60]
    assert res["bbox_model"] == [10, 10, 50, 30]
    comp.double_click.assert_called_once_with(30, 20)

    missing = comp.double_click_element(404)
    assert missing["success"] is False
    assert "404" in missing["error"]


def test_computer_type_into_element_with_and_without_enter(tmp_path):
    comp = _make_headless_computer(tmp_path, enable_scaling=True)
    comp.set_active_elements(_make_stub_elements())

    res = comp.type_into_element(2, "Speak Now", enter=True)
    assert res["success"] is True
    assert res["action"] == "type_into_element"
    assert res["element_id"] == 2
    assert res["element_name"] == "What do you want to play?"
    assert res["bbox_physical"] == [400, 40, 1000, 120]
    assert res["bbox_model"] == [200, 20, 500, 60]
    comp.click.assert_called_once_with(350, 40)
    comp.type_text.assert_called_once_with("Speak Now")
    comp.press_key.assert_called_once_with("enter")

    comp.click.reset_mock()
    comp.type_text.reset_mock()
    comp.press_key.reset_mock()

    res_no_enter = comp.type_into_element(2, "Taylor", enter=False)
    assert res_no_enter["success"] is True
    comp.click.assert_called_once_with(350, 40)
    comp.type_text.assert_called_once_with("Taylor")
    comp.press_key.assert_not_called()

    missing = comp.type_into_element(77, "Speak Now", enter=True)
    assert missing["success"] is False
    assert "77" in missing["error"]


def test_computer_click_element_uses_physical_when_scaling_disabled(tmp_path):
    comp = _make_headless_computer(tmp_path, enable_scaling=False)
    comp.set_active_elements(_make_stub_elements())

    res = comp.click_element(3)
    assert res["success"] is True
    comp.click.assert_called_once_with(700, 440)


# ---------------------------------------------------------------------------
# 2. ActionParser & SafetyPolicy Integration
# ---------------------------------------------------------------------------

def test_action_parser_executes_agent_and_computer_element_actions(tmp_path):
    comp = _make_headless_computer(tmp_path, enable_scaling=True)
    comp.set_active_elements(_make_stub_elements())
    parser = ActionParser(comp, safety_policy=SafetyPolicy())

    r1 = parser.execute_text("```python\nagent.type_into_element(2, 'Speak Now', enter=True)\n```")
    assert r1.success is True
    comp.click.assert_called_once_with(350, 40)
    comp.type_text.assert_called_once_with("Speak Now")
    comp.press_key.assert_called_once_with("enter")

    r2 = parser.execute_text("```python\nagent.click_element(3)\n```")
    assert r2.success is True
    assert comp.click.call_count == 2

    r3 = parser.execute_text("```python\nagent.double_click_element(1)\n```")
    assert r3.success is True
    comp.double_click.assert_called_once_with(30, 20)

    r4 = parser.execute_text("```python\ncomputer.click_element(3)\n```")
    assert r4.success is True
    assert comp.click.call_count == 3


def test_action_parser_respects_safety_policy_for_risky_element(tmp_path):
    comp = _make_headless_computer(tmp_path, enable_scaling=True)
    comp.set_active_elements({
        9: _StubUIElement(
            id=9,
            role="button",
            name="Delete Account",
            bbox_physical=(100, 100, 260, 140),
            bbox_model=(50, 50, 130, 70),
        )
    })
    parser = ActionParser(comp, safety_policy=SafetyPolicy())

    res = parser.execute_text("```python\nagent.click_element(9)\n```")
    assert res.success is False
    assert isinstance(res.output, dict)
    assert res.output.get("requires_confirmation") is True
    comp.click.assert_not_called()


# ---------------------------------------------------------------------------
# 3. Prompt Builder: grounding_mode="som" & Backward Compatibility
# ---------------------------------------------------------------------------

def test_build_visual_gui_messages_som_mode():
    index_txt = (
        "Visible UI Elements (use click_element(id) to click):\n"
        '[1] button: "Back"\n'
        '[2] text_input: "What do you want to play?"\n'
        '[3] button: "Play Speak Now"'
    )
    msgs = HermesPromptBuilder.build_visual_gui_messages(
        instruction="Play Speak Now on Spotify",
        screen_width=1024,
        screen_height=576,
        current_screenshot_b64="iVBORw0KGgoAAAANSUhEUg==",
        window_title="Spotify",
        grounding_mode="som",
        element_index_text=index_txt,
    )
    sys_msg = msgs[0]["content"]
    user_parts = msgs[-1]["content"]
    user_text = next(p["text"] for p in user_parts if p["type"] == "text")

    assert "agent.click_element(id)" in sys_msg
    assert "agent.double_click_element(id)" in sys_msg
    assert "agent.type_into_element(id, 'text', enter=True)" in sys_msg
    assert "agent.click(x, y)" in sys_msg
    assert '[2] text_input: "What do you want to play?"' in user_text
    assert '[3] button: "Play Speak Now"' in user_text


def test_build_visual_gui_messages_coordinates_and_element_unchanged():
    coords_msgs = HermesPromptBuilder.build_visual_gui_messages(
        instruction="Click Play",
        screen_width=1024,
        screen_height=576,
        window_title="Spotify",
        grounding_mode="coordinates",
    )
    assert "agent.click(x, y)" in coords_msgs[0]["content"]
    assert "click_element" not in coords_msgs[0]["content"]

    elem_msgs = HermesPromptBuilder.build_visual_gui_messages(
        instruction="Click Save",
        screen_width=1024,
        screen_height=576,
        window_title="Calendar",
        grounding_mode="element",
    )
    assert "agent.click(element_label)" in elem_msgs[0]["content"]
    assert "click_element" not in elem_msgs[0]["content"]

    assert "click_element" in HermesPromptBuilder._ALL_TOOL_SPECS
    assert "double_click_element" in HermesPromptBuilder._ALL_TOOL_SPECS
    assert "type_into_element" in HermesPromptBuilder._ALL_TOOL_SPECS


# ---------------------------------------------------------------------------
# 4. Agent Loop: run_visual_gui_task(..., grounding_mode="som")
# ---------------------------------------------------------------------------

def test_agent_loop_visual_validation_allows_som_actions():
    for act in (
        "agent.click_element(3)",
        "agent.double_click_element(1)",
        "agent.type_into_element(2, 'Speak Now', enter=True)",
    ):
        extracted = FridayAgentLoop._extract_visual_actions(f"<thought>Act.</thought>\n```python\n{act}\n```")
        assert extracted == [act]
        guard = FridayAgentLoop._validate_visual_action(
            act,
            instruction="Play Speak Now",
            prev_actions=[],
            outcomes=[],
            window_title="Spotify",
            grounding_mode="som",
        )
        assert guard is None


def test_run_visual_gui_task_som_end_to_end(tmp_path, monkeypatch):
    elems = _make_stub_elements()
    index_text = (
        "Visible UI Elements (use click_element(id) to click):\n"
        '[1] button: "Back"\n'
        '[2] text_input: "What do you want to play?"\n'
        '[3] button: "Play Speak Now"'
    )
    ground_calls: List[Dict[str, Any]] = []

    class _FakeScreenGrounder:
        def ground_frame(
            self,
            raw_b64: str,
            computer: Any = None,
            window_title: str = "",
            screen_width: int = 1024,
            screen_height: int = 576,
            use_atspi: bool = True,
            use_ocr_fallback: bool = True,
        ) -> _StubGroundedFrame:
            ground_calls.append({
                "raw_b64": raw_b64,
                "window_title": window_title,
                "screen_width": screen_width,
                "screen_height": screen_height,
                "use_atspi": use_atspi,
            })
            return _StubGroundedFrame(
                raw_b64=raw_b64,
                annotated_b64="iVBORw0KGgoANNOTATED==",
                elements=list(elems.values()),
                element_map=dict(elems),
                index_text=index_text,
            )

    fake_grounding_mod = types.ModuleType("friday_harness.grounding")
    fake_grounding_mod.ScreenGrounder = _FakeScreenGrounder
    fake_grounding_mod.GroundedFrame = _StubGroundedFrame
    fake_grounding_mod.UIElement = _StubUIElement
    monkeypatch.setitem(sys.modules, "friday_harness.grounding", fake_grounding_mod)

    comp = _make_headless_computer(tmp_path, enable_scaling=True)
    loop = FridayAgentLoop(computer=comp, inference=MagicMock())

    vlm_replies = iter([
        "<thought>Search for Speak Now.</thought>\n```python\nagent.type_into_element(2, 'Speak Now', enter=True)\n```",
        "<thought>Click Play Speak Now button.</thought>\n```python\nagent.click_element(3)\n```",
        "<thought>Playback started, task complete.</thought>\n```python\nagent.done()\n```",
    ])
    seen_messages: List[List[Dict[str, Any]]] = []

    def _fake_vlm(messages: List[Dict[str, Any]]) -> str:
        seen_messages.append(messages)
        return next(vlm_replies)

    def _fake_capture() -> Tuple[str, str, int, int]:
        return "iVBORw0KGgoRAW==", "Spotify", 1024, 576

    res = loop.run_visual_gui_task(
        instruction="Search for Speak Now and click the result button",
        max_steps=5,
        capture_fn=_fake_capture,
        vlm_callable=_fake_vlm,
        grounding_mode="som",
        verify_fn=lambda: (True, "ok"),
    )

    assert res["status"] == "complete"
    assert res["done"] is True
    assert res["actions"] == [
        "agent.type_into_element(2, 'Speak Now', enter=True)",
        "agent.click_element(3)",
    ]

    # Verify ScreenGrounder was invoked with use_atspi=False for synthetic capture_fn
    assert len(ground_calls) == 3
    assert all(c["use_atspi"] is False for c in ground_calls)

    # Verify annotated screenshot and element index were passed to VLM
    first_user_parts = seen_messages[0][-1]["content"]
    first_img_url = next(p["image_url"]["url"] for p in first_user_parts if p["type"] == "image_url")
    first_user_txt = next(p["text"] for p in first_user_parts if p["type"] == "text")
    assert "iVBORw0KGgoANNOTATED==" in first_img_url
    assert '[3] button: "Play Speak Now"' in first_user_txt

    # Verify FridayComputer received exact element-center clicks, text, and Enter
    assert comp.click.call_args_list[0].args == (350, 40)
    comp.type_text.assert_called_once_with("Speak Now")
    comp.press_key.assert_called_once_with("enter")
    assert comp.click.call_args_list[1].args == (350, 220)

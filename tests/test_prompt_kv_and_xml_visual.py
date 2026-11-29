"""Tests for Sections 2.2 (1-Shot Micro-Examples), 2.3 (Unified XML Visual Loop), and 2.5 (KV-Cache Prefix Stability)."""

import ast
import re
import sys
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest

from friday_harness.agent_loop import FridayAgentLoop
from friday_harness.computer import FridayComputer
from friday_harness.prompt_builder import (
    EnvironmentSnapshot,
    HermesPromptBuilder,
    TaskContract,
)


_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+"
)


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


def _extract_system_block(chatml: str) -> str:
    m = re.search(r"<\|im_start\|>system\n([\s\S]*?)<\|im_end\|>", chatml)
    assert m is not None, "Missing <|im_start|>system block in ChatML output"
    return m.group(1)


def _extract_last_user_block(chatml: str) -> str:
    matches = re.findall(r"<\|im_start\|>user\n([\s\S]*?)<\|im_end\|>", chatml)
    assert matches, "Missing <|im_start|>user block in ChatML output"
    return matches[-1]


# ---------------------------------------------------------------------------
# 1. Section 2.2: 1-Shot Micro-Examples in _ALL_TOOL_SPECS
# ---------------------------------------------------------------------------

def test_all_tool_specs_have_concise_zero_emoji_examples():
    specs = HermesPromptBuilder._ALL_TOOL_SPECS
    assert len(specs) >= 70
    for tool_name, spec in specs.items():
        assert not _EMOJI_RE.search(spec), f"Emoji found in spec for {tool_name}: {spec}"
        ex_m = re.search(r"<example>([\s\S]*?)</example>", spec)
        assert ex_m is not None, f"Tool '{tool_name}' is missing <example>...</example>"
        ex_body = ex_m.group(1).strip()
        assert ex_body, f"Tool '{tool_name}' has empty <example>"
        assert len(ex_body) < 120, f"Example for '{tool_name}' is too long ({len(ex_body)} chars): {ex_body}"
        assert tool_name in ex_body, f"Example for '{tool_name}' does not reference tool name: {ex_body}"


def test_high_value_tool_examples_are_exact_and_clean():
    specs = HermesPromptBuilder._ALL_TOOL_SPECS

    assert 'query="Speak Now"' in specs["open_spotify"]
    assert "on spotify" not in specs["open_spotify"].lower()

    assert 'query="Python asyncio tutorial"' in specs["open_youtube"]

    assert 'path="/tmp/budget.csv"' in specs["update_spreadsheet"]
    assert 'append_rows=[["Chair","Office",250]]' in specs["update_spreadsheet"]
    assert 'sum_column="Cost"' in specs["update_spreadsheet"]

    assert "to=" in specs["draft_email"]
    assert "subject=" in specs["draft_email"]
    assert "body=" in specs["draft_email"]

    assert 'platform="slack"' in specs["send_chat_message"]
    assert 'channel_or_contact="#engineering"' in specs["send_chat_message"]
    assert 'message="Standup in 5m"' in specs["send_chat_message"]
    assert "draft_only=true" in specs["send_chat_message"]

    assert 'path="/tmp/photo.png"' in specs["edit_image"]
    assert 'output_path="/tmp/photo_small.png"' in specs["edit_image"]
    assert 'operation="resize"' in specs["edit_image"]
    assert "width=80" in specs["edit_image"]
    assert "height=40" in specs["edit_image"]

    assert "element_id=3" in specs["click_element"]
    assert 'element_id=2, text="Speak Now", enter=true' in specs["type_into_element"]
    assert 'target_window="Spotify"' in specs["handoff_to_gui"]
    assert "goal=\"Click Play for 'Speak Now'\"" in specs["handoff_to_gui"]


# ---------------------------------------------------------------------------
# 2. Section 2.5: Deterministic Tool Ordering & KV-Cache Prefix Stabilization
# ---------------------------------------------------------------------------

def test_scoped_tool_specs_are_deterministically_alphabetically_ordered():
    a = HermesPromptBuilder._build_scoped_tool_specs(["write_file", "bash", "read_file"])
    b = HermesPromptBuilder._build_scoped_tool_specs(["bash", "read_file", "write_file"])
    c = HermesPromptBuilder._build_scoped_tool_specs(["read_file", "write_file", "run_command", "bash"])
    assert a == b == c

    funcs = re.findall(r"<function=([a-zA-Z0-9_]+)>", a)
    assert funcs == ["bash", "read_file", "write_file"]
    assert funcs == sorted(funcs)


def test_kv_cache_system_prefix_byte_identical_when_active_window_changes():
    builder = HermesPromptBuilder()
    contract = TaskContract(objective="Open Spotify and play Speak Now")

    env_turn_1 = EnvironmentSnapshot(
        os_name="Linux",
        username="tester",
        home_dir="/home/tester",
        work_dir="/home/tester/Desktop",
        screen_width=1024,
        screen_height=576,
        active_window="Desktop",
    )
    env_turn_2 = EnvironmentSnapshot(
        os_name="Linux",
        username="tester",
        home_dir="/home/tester",
        work_dir="/home/tester/Desktop",
        screen_width=1024,
        screen_height=576,
        active_window="Firefox - Spotify",
    )
    env_turn_3 = EnvironmentSnapshot(
        os_name="Linux",
        username="tester",
        home_dir="/home/tester",
        work_dir="/home/tester/Desktop",
        screen_width=1024,
        screen_height=576,
        active_window="Spotify",
    )

    p1 = builder.build_chatml_messages(contract, env=env_turn_1, allowed_tools=["open_spotify", "handoff_to_gui"])
    p2 = builder.build_chatml_messages(contract, env=env_turn_2, allowed_tools=["handoff_to_gui", "open_spotify"])
    p3 = builder.build_chatml_messages(contract, env=env_turn_3, allowed_tools=["open_spotify", "handoff_to_gui"])

    sys1 = _extract_system_block(p1)
    sys2 = _extract_system_block(p2)
    sys3 = _extract_system_block(p3)
    assert sys1 == sys2 == sys3
    assert "Active Window:" not in sys1

    assert "Active Window: Desktop" in _extract_last_user_block(p1)
    assert "Active Window: Firefox - Spotify" in _extract_last_user_block(p2)
    assert "Active Window: Spotify" in _extract_last_user_block(p3)

    # Backward compatibility: direct build_context_tier(env) still includes Active Window
    ctx_direct = builder.build_context_tier(env_turn_2)
    assert "- Active Window: Firefox - Spotify" in ctx_direct


# ---------------------------------------------------------------------------
# 3. Section 2.3: Unified <tool_call> XML Parsing in _extract_visual_actions
# ---------------------------------------------------------------------------

def test_extract_visual_actions_parses_xml_and_legacy_python():
    # click_element with id
    assert FridayAgentLoop._extract_visual_actions(
        "<tool_call><function=click_element><parameter=id>3</parameter></function></tool_call>"
    ) == ["agent.click_element(3)"]

    # click_element with element_id alias
    assert FridayAgentLoop._extract_visual_actions(
        "<tool_call><function=click_element><parameter=element_id>3</parameter></function></tool_call>"
    ) == ["agent.click_element(3)"]

    # type_into_element with mixed single/double quotes and boolean enter
    raw_type = (
        '<tool_call><function=type_into_element>'
        '<parameter=id>2</parameter>'
        '<parameter=text>It\'s "Speak Now"</parameter>'
        '<parameter=enter>true</parameter>'
        '</function></tool_call>'
    )
    parsed_type = FridayAgentLoop._extract_visual_actions(raw_type)
    assert len(parsed_type) == 1
    call_node = ast.parse(parsed_type[0], mode="eval").body
    assert isinstance(call_node, ast.Call)
    assert ast.unparse(call_node.func) == "agent.type_into_element"
    assert ast.literal_eval(call_node.args[0]) == 2
    assert ast.literal_eval(call_node.args[1]) == 'It\'s "Speak Now"'
    assert {kw.arg: ast.literal_eval(kw.value) for kw in call_node.keywords} == {"enter": True}

    # done with empty body and missing </function>
    assert FridayAgentLoop._extract_visual_actions(
        "<tool_call><function=done></function></tool_call>"
    ) == ["agent.done()"]
    assert FridayAgentLoop._extract_visual_actions(
        "<tool_call>\n<function=done>\n</tool_call>"
    ) == ["agent.done()"]

    # Legacy fenced python fallback remains 100% intact
    assert FridayAgentLoop._extract_visual_actions(
        "<thought>Click Play.</thought>\n```python\nagent.click('Play')\n```"
    ) == ["agent.click('Play')"]


def test_extract_visual_actions_maps_all_xml_visual_tools_and_types():
    cases = [
        (
            "<tool_call><function=double_click_element><parameter=id>4</parameter></function></tool_call>",
            "agent.double_click_element(4)",
        ),
        (
            "<tool_call><function=click><parameter=x>320</parameter><parameter=y>180</parameter></function></tool_call>",
            "agent.click(320, 180)",
        ),
        (
            "<tool_call><function=click><parameter=target>Save Button</parameter></function></tool_call>",
            "agent.click('Save Button')",
        ),
        (
            "<tool_call><function=double_click><parameter=x>100</parameter><parameter=y>200</parameter></function></tool_call>",
            "agent.double_click(100, 200)",
        ),
        (
            "<tool_call><function=right_click><parameter=x>50</parameter><parameter=y>60</parameter></function></tool_call>",
            "agent.right_click(50, 60)",
        ),
        (
            "<tool_call><function=move><parameter=x>400</parameter><parameter=y>250</parameter></function></tool_call>",
            "agent.move(400, 250)",
        ),
        (
            "<tool_call><function=scroll><parameter=clicks>-3</parameter></function></tool_call>",
            "agent.scroll(-3)",
        ),
        (
            "<tool_call><function=drag><parameter=to_x>600</parameter><parameter=to_y>400</parameter></function></tool_call>",
            "agent.drag(600, 400)",
        ),
        (
            "<tool_call><function=type_text><parameter=text>12345</parameter><parameter=enter>false</parameter></function></tool_call>",
            "agent.type('12345', enter=False)",
        ),
        (
            "<tool_call><function=press_key><parameter=key>enter</parameter></function></tool_call>",
            "agent.press('enter')",
        ),
        (
            "<tool_call><function=hotkey><parameter=keys>ctrl+shift+s</parameter></function></tool_call>",
            "agent.hotkey('ctrl', 'shift', 's')",
        ),
        (
            "<tool_call><function=open_app><parameter=app_name>Spotify</parameter></function></tool_call>",
            "agent.open('Spotify')",
        ),
        (
            "<tool_call><function=wait><parameter=seconds>1.5</parameter></function></tool_call>",
            "agent.wait(1.5)",
        ),
        (
            "<tool_call><function=fail><parameter=reason>Dialog blocked</parameter></function></tool_call>",
            "agent.fail('Dialog blocked')",
        ),
    ]
    for raw_xml, expected in cases:
        assert FridayAgentLoop._extract_visual_actions(raw_xml) == [expected]


# ---------------------------------------------------------------------------
# 4. End-to-End: run_visual_gui_task(..., grounding_mode="som", tool_format="xml")
# ---------------------------------------------------------------------------

def test_run_visual_gui_task_som_xml_end_to_end(tmp_path, monkeypatch):
    elems = _make_stub_elements()
    index_text = (
        "Visible UI Elements (use click_element(id) to click):\n"
        '[1] button: "Back"\n'
        '[2] text_input: "What do you want to play?"\n'
        '[3] button: "Play Speak Now"'
    )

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

    comp = FridayComputer(enable_scaling=True, storage_root=str(tmp_path), headless=True)
    comp.click = MagicMock(return_value={"success": True, "action": "click"})
    comp.double_click = MagicMock(return_value={"success": True, "action": "double_click"})
    comp.type_text = MagicMock(return_value={"success": True, "action": "type_text"})
    comp.press_key = MagicMock(return_value={"success": True, "action": "press_key"})

    loop = FridayAgentLoop(computer=comp, inference=MagicMock())

    vlm_replies = iter([
        (
            "<thought>Search for Speak Now.</thought>\n"
            "<tool_call>\n"
            "<function=type_into_element>\n"
            "<parameter=id>2</parameter>\n"
            "<parameter=text>Speak Now</parameter>\n"
            "<parameter=enter>true</parameter>\n"
            "</function>\n"
            "</tool_call>"
        ),
        (
            "<thought>Click Play Speak Now button.</thought>\n"
            "<tool_call>\n"
            "<function=click_element>\n"
            "<parameter=id>3</parameter>\n"
            "</function>\n"
            "</tool_call>"
        ),
        (
            "<thought>Task complete.</thought>\n"
            "<tool_call>\n"
            "<function=done>\n"
            "</function>\n"
            "</tool_call>"
        ),
    ])
    seen_messages: List[List[Dict[str, Any]]] = []

    def _fake_vlm(messages: List[Dict[str, Any]]) -> str:
        seen_messages.append(messages)
        return next(vlm_replies)

    res = loop.run_visual_gui_task(
        instruction="Search for Speak Now and click the result button",
        max_steps=5,
        capture_fn=lambda: ("iVBORw0KGgoRAW==", "Spotify", 1024, 576),
        vlm_callable=_fake_vlm,
        grounding_mode="som",
        tool_format="xml",
        verify_fn=lambda: (True, "ok"),
    )

    assert res["status"] == "complete"
    assert res["done"] is True
    assert res["actions"] == [
        "agent.type_into_element(2, 'Speak Now', enter=True)",
        "agent.click_element(3)",
    ]

    # Verify XML prompt format and zero emojis
    sys_msg = seen_messages[0][0]["content"]
    assert "<tool_call><function=click_element>" in sys_msg
    assert "<tool_call><function=type_into_element>" in sys_msg
    assert "```python" not in sys_msg
    assert not _EMOJI_RE.search(sys_msg)

    # Verify FridayComputer received exact element-center clicks, text, and Enter
    assert comp.click.call_args_list[0].args == (350, 40)
    comp.type_text.assert_called_once_with("Speak Now")
    comp.press_key.assert_called_once_with("enter")
    assert comp.click.call_args_list[1].args == (350, 220)

"""
Headless PyQt6 test suite for ActionHudOverlay & Live Visual Interaction Overlay.

Covers:
- Click-through window flags and translucent/non-activating widget attributes
- Target bounding rectangles with OLED-monochrome corner brackets and callouts
- Expanding click ripples (left, right, double) and cursor motion trails
- Drag vector paths and typing focus/caret indicators
- Model-to-physical/logical coordinate mapping (DisplayController + fallback)
- Subagent action callout formatting & zero-emoji normalization
- High-level `show_action_feedback()` and `handle_agent_event()` lifecycle
- Fade-out, hide_hud, hide_immediate, reduced-motion, and backwards compatibility
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERFACE_DIR = PROJECT_ROOT / "Interface"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(INTERFACE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERFACE_DIR))

try:
    from PyQt6.QtCore import QPoint, QRect, Qt
    from PyQt6.QtWidgets import QApplication
except ImportError:
    from PySide6.QtCore import QPoint, QRect, Qt
    from PySide6.QtWidgets import QApplication

from friday_ui.ui.action_hud import (
    ActionHudOverlay,
    _OVERLAY_FLAGS,
    format_action_callout,
    map_model_point,
    map_model_rect,
)
from friday_harness.events import AgentEvent, AgentEventType, AgentPhase


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


@pytest.fixture
def hud(qapp: QApplication) -> ActionHudOverlay:
    overlay = ActionHudOverlay()
    yield overlay
    overlay.hide_immediate()
    overlay.canvas_overlay.deleteLater()
    overlay.deleteLater()
    qapp.processEvents()


def _assert_click_through_widget(widget) -> None:
    flags = widget.windowFlags()
    assert bool(flags & Qt.WindowType.FramelessWindowHint)
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(flags & Qt.WindowType.Tool)
    assert bool(flags & Qt.WindowType.WindowDoesNotAcceptFocus)
    assert bool(flags & Qt.WindowType.WindowTransparentForInput)
    assert widget.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert widget.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert widget.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def test_click_through_flags_and_attributes(hud: ActionHudOverlay) -> None:
    assert bool(_OVERLAY_FLAGS & Qt.WindowType.WindowTransparentForInput)
    _assert_click_through_widget(hud)
    _assert_click_through_widget(hud._target_highlight)
    _assert_click_through_widget(hud.canvas_overlay)


def test_subagent_callout_formatting_and_emoji_stripping() -> None:
    assert format_action_callout("MediaAgent", "Click Search") == "MediaAgent · Click Search"
    assert (
        ActionHudOverlay.format_callout("GuiAgent", 'Type "Speak Now" 🎵')
        == 'GuiAgent · Type "Speak Now"'
    )
    # Deduplicates already-prefixed callout
    assert (
        format_action_callout("MediaAgent", "MediaAgent · Click Search")
        == "MediaAgent · Click Search"
    )
    assert format_action_callout("", "Click Play") == "Click Play"
    assert format_action_callout("FileOps", "") == "FileOps"
    assert format_action_callout("", "🚀✨") == "Friday processing..."


def test_coordinate_mapping_fallback_and_display_controller() -> None:
    screen_geo = QRect(0, 0, 1920, 1080)

    # Proportional fallback
    pt = map_model_point(512, 288, canvas_w=1024, canvas_h=576, screen_geo=screen_geo)
    assert pt == QPoint(960, 540)

    rect = map_model_rect(256, 144, 768, 432, canvas_w=1024, canvas_h=576, screen_geo=screen_geo)
    assert rect == QRect(480, 270, 960, 540)

    # Integration with a DisplayController-like object exposing model_to_physical
    class _MockDisplayController:
        model_resolution = (1280, 720)
        physical_resolution = (2560, 1440)

        def __init__(self) -> None:
            self.calls = []

        def model_to_physical(self, x: int, y: int) -> Tuple[int, int]:
            self.calls.append((x, y))
            return x * 2, y * 2

    ctrl = _MockDisplayController()
    mapped = map_model_point(
        640, 360,
        canvas_w=1280,
        canvas_h=720,
        screen_geo=screen_geo,
        display_controller=ctrl,
    )
    assert ctrl.calls == [(640, 360)]
    assert mapped == QPoint(960, 540)

    # Multi-monitor offset screen geometry
    second_monitor = QRect(1920, 0, 1920, 1080)
    mapped_second = map_model_point(
        512, 288,
        canvas_w=1024,
        canvas_h=576,
        screen_geo=second_monitor,
        display_controller=ctrl,
    )
    assert mapped_second == QPoint(1920 + 960, 540)


def test_target_bounding_rect_and_offscreen_render(hud: ActionHudOverlay, qapp: QApplication) -> None:
    mapped = hud.show_target_rect(
        QRect(120, 140, 240, 64),
        label="Click Search",
        agent="MediaAgent",
        is_model_coords=False,
        duration_ms=2000,
    )
    assert mapped == QRect(120, 140, 240, 64)
    assert len(hud.active_target_rects) == 1
    assert hud.active_target_rects[0].callout_text == "MediaAgent · Click Search"
    assert hud.canvas_overlay.isVisible() is True

    # Ensure offscreen paintEvent renders cleanly
    hud._on_tick()
    qapp.processEvents()
    pix = hud.canvas_overlay.grab()
    assert not pix.isNull()

    # Complete action triggers fade-out
    hud.complete_action_feedback(fade_ms=200, verified=True)
    assert hud.active_target_rects[0].fading_out is True
    for _ in range(30):
        hud._on_tick()
    assert hud.active_target_rects == []
    assert hud.canvas_overlay.isVisible() is False


def test_click_ripples_and_cursor_motion_trail(hud: ActionHudOverlay, qapp: QApplication) -> None:
    p1 = hud.show_click_effect(
        (200, 180),
        button="left",
        label="Click Search",
        agent="MediaAgent",
        is_model_coords=False,
        duration_ms=400,
    )
    p2 = hud.show_click_effect(
        QPoint(420, 260),
        button="double",
        label="Open Playlist",
        agent="MediaAgent",
        is_model_coords=False,
        duration_ms=400,
    )

    assert p1 == QPoint(200, 180)
    assert p2 == QPoint(420, 260)
    assert len(hud.active_ripples) == 2
    assert hud.active_ripples[1].button == "double"
    assert len(hud.cursor_trail) == 2
    assert hud.cursor_trail[0].point == p1
    assert hud.cursor_trail[1].point == p2
    assert hud._raw_label == "MediaAgent · Open Playlist"

    # Paint both pill and canvas cleanly
    hud._on_tick()
    qapp.processEvents()
    assert not hud.grab().isNull()
    assert not hud.canvas_overlay.grab().isNull()

    # Advance past ripple duration (0.4s -> ~26 ticks)
    for _ in range(32):
        hud._on_tick()
    assert hud.active_ripples == []

    # Advance past trail duration (~1.05s total -> 45 more ticks)
    for _ in range(50):
        hud._on_tick()
    assert hud.cursor_trail == []


def test_drag_and_typing_indicators(hud: ActionHudOverlay, qapp: QApplication) -> None:
    s, e = hud.show_drag_effect(
        (100, 120),
        (360, 280),
        label="Drag Slider",
        agent="GuiAgent",
        is_model_coords=False,
        duration_ms=500,
    )
    assert s == QPoint(100, 120)
    assert e == QPoint(360, 280)
    assert len(hud.active_drags) == 1
    assert hud.active_drags[0].label == "GuiAgent · Drag Slider"

    typing_rect = hud.show_typing_effect(
        {"x": 240, "y": 300, "width": 220, "height": 34},
        text="Speak Now 🎶",
        agent="GuiAgent",
        is_model_coords=False,
        duration_ms=500,
    )
    assert typing_rect == QRect(240, 300, 220, 34)
    assert len(hud.active_typing_effects) == 1
    assert hud.active_typing_effects[0].text_preview == "Speak Now"
    assert hud._raw_label == 'GuiAgent · Type "Speak Now"'

    hud._on_tick()
    qapp.processEvents()
    assert not hud.canvas_overlay.grab().isNull()

    for _ in range(45):
        hud._on_tick()
    assert hud.active_drags == []
    assert hud.active_typing_effects == []


def test_handle_agent_event_end_to_end(hud: ActionHudOverlay, qapp: QApplication) -> None:
    # 1. AgentEvent dataclass for click + bbox
    click_ev = AgentEvent(
        event_type=AgentEventType.TOOL_STARTED,
        task_id="t-1",
        phase=AgentPhase.TOOL_RUNNING,
        subagent_name="MediaAgent",
        payload={
            "tool": "left_click",
            "args": {
                "x": 512,
                "y": 288,
                "bbox": [460, 260, 564, 316],
                "target": "Search",
                "canvas_w": 1024,
                "canvas_h": 576,
                "is_model_coords": True,
            },
        },
    )
    assert hud.handle_agent_event(click_ev) is True
    assert hud.isVisible() is True
    assert hud._raw_label == "MediaAgent · Click Search"
    assert len(hud.active_ripples) == 1
    assert len(hud.active_target_rects) == 1

    # 2. Dict event for typing
    type_ev = {
        "event_type": "tool_started",
        "task_id": "t-1",
        "subagent_name": "GuiAgent",
        "payload": {
            "tool": "type_text",
            "args": {
                "x": 300,
                "y": 200,
                "text": "Speak Now",
                "is_model_coords": False,
            },
        },
    }
    assert hud.handle_agent_event(type_ev) is True
    assert hud._raw_label == 'GuiAgent · Type "Speak Now"'
    assert len(hud.active_typing_effects) == 1

    # 3. tool_finished triggers smooth fade-out of target rects
    assert hud.handle_agent_event({
        "event_type": "tool_finished",
        "task_id": "t-1",
        "payload": {"tool": "type_text", "success": True, "audit_passed": True},
    }) is True
    assert all(r.fading_out for r in hud.active_target_rects)

    # 4. task_finished hides HUD
    assert hud.handle_agent_event({
        "event_type": "task_finished",
        "task_id": "t-1",
        "payload": {"success": True},
    }) is True
    assert hud._target_opacity == 0.0

    for _ in range(80):
        hud._on_tick()
        if not hud.isVisible():
            break
    assert hud.isVisible() is False


def test_backwards_compatibility_and_reduced_motion(hud: ActionHudOverlay, qapp: QApplication) -> None:
    # Existing show_action + map_to_screen contract
    anchor = hud.map_to_screen(512, 288, canvas_w=1024, canvas_h=576)
    assert isinstance(anchor, QPoint)

    hud.show_action("Clicking button 🚀", screen_x=512, screen_y=288, is_model_coords=True)
    assert hud.isVisible() is True
    assert hud._raw_label == "Clicking button"
    assert hud._target_opacity == 1.0

    # Reduced motion immediately settles opacity and hides synchronously
    hud.set_reduced_motion(True)
    assert hud._opacity == 1.0
    assert hud.cursor_trail == []

    hud.hide_hud()
    assert hud.isVisible() is False
    assert hud.canvas_overlay.isVisible() is False

    # hide_immediate returns visibility state cleanly
    hud.set_reduced_motion(False)
    hud.show_action("Visible again", screen_x=100, screen_y=100, is_model_coords=False)
    assert hud.hide_immediate() is True
    assert hud.hide_immediate() is False


def test_structured_harness_overlay_payload_integration(hud: ActionHudOverlay, qapp: QApplication) -> None:
    from friday_harness.events import attach_overlay_metadata, build_overlay_metadata

    overlay = build_overlay_metadata(
        "left_click",
        {"x": 420, "y": 240, "bbox": [390, 220, 450, 260]},
        subagent_name="MediaAgent",
        canvas_size=(1024, 576),
    )
    assert overlay is not None
    payload = attach_overlay_metadata({"tool": "left_click"}, overlay)
    ev = AgentEvent(
        event_type=AgentEventType.TOOL_STARTED,
        task_id="t-overlay-1",
        phase=AgentPhase.TOOL_RUNNING,
        subagent_name="MediaAgent",
        payload=payload,
    )
    assert hud.handle_agent_event(ev.to_dict()) is True
    assert hud.isVisible() is True
    assert "MediaAgent" in hud._raw_label
    assert len(hud.active_ripples) == 1
    assert len(hud.active_target_rects) == 1


def test_live_cursor_beacon_and_ambient_control_render(hud: ActionHudOverlay, qapp: QApplication) -> None:
    hud.set_control_active(True, banner_text="Clicking Search")
    assert hud.is_control_active is True

    handled = hud.handle_agent_event({
        "event_type": "cursor_moved",
        "task_id": "t-cur-1",
        "payload": {
            "x": 320,
            "y": 240,
            "coordinate_space": "physical",
            "state": "moving",
        },
    })
    assert handled is True
    assert hud.live_cursor_beacon.active is True
    assert hud.canvas_overlay.isVisible() is True

    # Update cursor to a new target and verify spring interpolation moves toward it
    hud.update_cursor_position((520, 360), state="clicking", action_tag="Clicking", is_model_coords=False)
    start_x = hud.live_cursor_beacon.current_pos.x()
    for _ in range(10):
        hud._on_tick()
    assert hud.live_cursor_beacon.current_pos.x() > start_x
    assert hud.live_cursor_beacon.action_tag == "Clicking"

    qapp.processEvents()
    assert not hud.canvas_overlay.grab().isNull()

    hud.set_control_active(False)
    assert hud.is_control_active is False


def test_scroll_hotkey_aim_and_distinct_click_tags(hud: ActionHudOverlay, qapp: QApplication) -> None:
    from friday_harness.events import attach_overlay_metadata, build_overlay_metadata

    # 1. Right-click produces distinct amber ripple + tag + pre-click aim reticle
    rc_overlay = build_overlay_metadata("right_click", {"x": 512, "y": 288}, canvas_size=(1024, 576))
    rc_payload = attach_overlay_metadata({"tool": "right_click"}, rc_overlay)
    assert hud.handle_agent_event({
        "event_type": "tool_started",
        "task_id": "t-rc",
        "payload": rc_payload,
    }) is True
    assert len(hud.active_aim_previews) == 1
    assert len(hud.active_ripples) == 1
    assert hud.active_ripples[0].button == "right"
    assert hud.active_ripples[0].tag == "Right-click"

    # 2. Scroll event produces directional chevron cue
    sc_overlay = build_overlay_metadata("scroll", {"clicks": -3})
    sc_payload = attach_overlay_metadata({"tool": "scroll", "args": {"clicks": -3}}, sc_overlay)
    assert hud.handle_agent_event({
        "event_type": "tool_started",
        "task_id": "t-sc",
        "payload": sc_payload,
    }) is True
    assert len(hud.active_scrolls) == 1
    assert hud.active_scrolls[0].direction == "down"

    # 3. Hotkey event produces tactile on-screen keycaps
    hk_overlay = build_overlay_metadata("hotkey", {"keys": ["ctrl", "l"]})
    hk_payload = attach_overlay_metadata({"tool": "hotkey", "args": {"keys": ["ctrl", "l"]}}, hk_overlay)
    assert hud.handle_agent_event({
        "event_type": "tool_started",
        "task_id": "t-hk",
        "payload": hk_payload,
    }) is True
    assert len(hud.active_hotkeys) == 1
    assert hud.active_hotkeys[0].keys == ["Ctrl", "L"]

    # Offscreen render of all combined cues succeeds cleanly
    hud._on_tick()
    qapp.processEvents()
    assert not hud.canvas_overlay.grab().isNull()


def test_capture_mute_preserves_active_cues_across_screenshot(hud: ActionHudOverlay, qapp: QApplication) -> None:
    hud.set_control_active(True, banner_text="Clicking Play")
    hud.update_cursor_position((400, 300), state="moving", is_model_coords=False)
    hud.show_target_rect(QRect(350, 260, 120, 48), label="Clicking Play", is_model_coords=False)
    hud.show_action("Clicking Play", screen_x=400, screen_y=300, is_model_coords=False)

    assert hud.canvas_overlay.isVisible() is True
    assert len(hud.active_target_rects) == 1

    # Mute for screenshot capture: hides surfaces WITHOUT wiping state
    was_vis = hud.set_capture_muted(True)
    assert was_vis is True
    assert hud.is_capture_muted is True
    assert hud.canvas_overlay.isVisible() is False
    assert hud.isVisible() is False
    assert len(hud.active_target_rects) == 1
    assert hud.live_cursor_beacon.active is True

    # Unmute immediately restores overlay and active cues
    hud.set_capture_muted(False)
    assert hud.is_capture_muted is False
    assert hud.canvas_overlay.isVisible() is True
    assert hud.isVisible() is True
    assert len(hud.active_target_rects) == 1
    assert hud.live_cursor_beacon.active is True


def test_vector_overlay_primitives_keyframes_and_capture_mute(hud: ActionHudOverlay, qapp: QApplication) -> None:
    payload = {
        "frames": [
            [
                {"type": "circle", "x": 500, "y": 500, "r": 40, "color": "#60A5FA"},
                {"type": "arrow", "x1": 300, "y1": 300, "x2": 480, "y2": 480},
                {"type": "text", "x": 500, "y": 420, "text": "Wave 1"},
            ],
            [
                {"type": "path", "points": [[450, 500], [500, 460], [550, 500]], "color": "#4ADE80"},
                {"type": "rect", "x": 400, "y": 400, "w": 200, "h": 200},
            ],
        ],
        "fps": 4.0,
        "ttl_ms": 2000,
    }
    assert hud.handle_agent_event({"event_type": "hud.draw_overlay", "payload": payload}) is True
    assert len(hud.canvas_overlay.vector_overlays) == 1
    assert hud.canvas_overlay.isVisible() is True
    qapp.processEvents()
    assert not hud.canvas_overlay.grab().isNull()

    fx = hud.canvas_overlay.vector_overlays[0]
    assert fx.current_primitives()[0]["type"] == "circle"
    hud.canvas_overlay.tick(0.3)
    assert fx.current_primitives()[0]["type"] == "path"

    hud.set_capture_muted(True)
    assert hud.canvas_overlay.isVisible() is False
    hud.set_capture_muted(False)
    assert hud.canvas_overlay.isVisible() is True
    hud.clear_vector_overlays()
    assert len(hud.canvas_overlay.vector_overlays) == 0

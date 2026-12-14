"""
Tests for friday_harness/grounding.py (AT-SPI2 + OCR + Set-of-Marks).
Executed inside the Docker GUI sandbox.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import shutil
import sys
import types
from types import SimpleNamespace
from typing import Dict, List, Tuple

import pytest
from PIL import Image, ImageDraw, ImageFont

from friday_harness.grounding import (
    GroundedFrame,
    ScreenGrounder,
    UIElement,
    clean_element_name,
    compute_iou,
)


_HAS_OCR = bool(shutil.which("tesseract")) and importlib.util.find_spec("pytesseract") is not None


def _load_test_font(size: int = 28):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _make_three_button_png(
    width: int = 1024,
    height: int = 576,
) -> Tuple[Image.Image, str, Dict[str, Tuple[int, int, int, int]]]:
    """Creates a clean high-contrast synthetic PNG with 3 labeled buttons."""
    img = Image.new("RGB", (width, height), color=(245, 247, 250))
    draw = ImageDraw.Draw(img)
    font = _load_test_font(30)

    buttons: Dict[str, Tuple[int, int, int, int]] = {
        "Play": (80, 120, 280, 200),
        "Search": (380, 120, 620, 200),
        "Save": (720, 120, 920, 200),
    }

    for label, (x1, y1, x2, y2) in buttons.items():
        draw.rectangle([x1, y1, x2, y2], fill=(255, 255, 255), outline=(203, 213, 225), width=1)
        tb = draw.textbbox((0, 0), label, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        tx = x1 + (x2 - x1 - tw) // 2
        ty = y1 + (y2 - y1 - th) // 2 - tb[1]
        draw.text((tx, ty), label, fill=(15, 23, 42), font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return img, raw_b64, buttons


class _FakeStateSet:
    def __init__(self, states):
        self._states = set(states)

    def contains(self, state) -> bool:
        return state in self._states


class _FakeComponent:
    def __init__(self, x: int, y: int, w: int, h: int):
        self._ext = SimpleNamespace(x=x, y=y, width=w, height=h)

    def getExtents(self, _coord_type):
        return self._ext


class _FakeAccessible:
    def __init__(
        self,
        *,
        name: str = "",
        role: int = 0,
        role_name: str = "panel",
        states=(),
        extents: Tuple[int, int, int, int] = (0, 0, 100, 40),
        children: List["_FakeAccessible"] = None,
    ):
        self.name = name
        self._role = role
        self._role_name = role_name
        self._states = _FakeStateSet(states)
        self._comp = _FakeComponent(*extents)
        self._children = list(children or [])

    @property
    def childCount(self) -> int:
        return len(self._children)

    def getChildAtIndex(self, idx: int):
        return self._children[idx]

    def getRole(self):
        return self._role

    def getRoleName(self) -> str:
        return self._role_name

    def getState(self):
        return self._states

    def queryComponent(self):
        return self._comp


def _make_fake_pyatspi(desktop_apps: List[_FakeAccessible]) -> types.ModuleType:
    mod = types.ModuleType("pyatspi")
    mod.STATE_ACTIVE = "STATE_ACTIVE"
    mod.STATE_VISIBLE = "STATE_VISIBLE"
    mod.STATE_SHOWING = "STATE_SHOWING"
    mod.STATE_SENSITIVE = "STATE_SENSITIVE"
    mod.STATE_FOCUSED = "STATE_FOCUSED"
    mod.STATE_ENABLED = "STATE_ENABLED"
    mod.DESKTOP_COORDS = 0
    mod.ROLE_PUSH_BUTTON = 1
    mod.ROLE_TOGGLE_BUTTON = 2
    mod.ROLE_TEXT = 3
    mod.ROLE_ENTRY = 4
    mod.ROLE_PASSWORD_TEXT = 5
    mod.ROLE_LINK = 6
    mod.ROLE_PAGE_TAB = 7
    mod.ROLE_MENU_ITEM = 8
    mod.ROLE_CHECK_BOX = 9
    mod.ROLE_RADIO_BUTTON = 10
    mod.ROLE_COMBO_BOX = 11
    mod.ROLE_LIST_ITEM = 12

    desktop = _FakeAccessible(name="desktop", role_name="desktop frame", children=desktop_apps)
    mod.Registry = SimpleNamespace(getDesktop=lambda _idx=0: desktop)
    return mod


# ---------------------------------------------------------------------------
# 1. Synthetic PNG with 3 labeled buttons ("Play", "Search", "Save")
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_OCR, reason="tesseract binary and pytesseract package required")
def test_ocr_grounding_three_buttons_som_and_centers():
    raw_img, raw_b64, buttons = _make_three_button_png(width=1024, height=576)
    raw_bytes_before = raw_img.tobytes()

    grounder = ScreenGrounder(max_elements=45, ocr_min_conf=40)
    frame = grounder.ground_frame(
        raw_b64,
        window_title="Demo App",
        screen_width=1024,
        screen_height=576,
        physical_width=2048,
        physical_height=1152,
        use_atspi=False,
        use_ocr_fallback=True,
    )

    assert isinstance(frame, GroundedFrame)
    assert frame.source == "ocr"
    assert frame.window_title == "Demo App"
    assert frame.screen_width == 1024
    assert frame.screen_height == 576
    assert len(frame.elements) >= 3

    # IDs must be sequential 1..N and match element_map
    assert [el.id for el in frame.elements] == list(range(1, len(frame.elements) + 1))
    assert set(frame.element_map.keys()) == set(range(1, len(frame.elements) + 1))

    # Each of the 3 target buttons must be detected with centers inside its box
    for label, (bx1, by1, bx2, by2) in buttons.items():
        matched = [el for el in frame.elements if label.lower() in el.name.lower()]
        assert matched, f"Expected OCR to detect '{label}', got {[e.name for e in frame.elements]}"
        el = matched[0]
        cx_m, cy_m = el.center_model
        assert bx1 <= cx_m <= bx2, f"Model center x={cx_m} outside [{bx1}, {bx2}] for {label}"
        assert by1 <= cy_m <= by2, f"Model center y={cy_m} outside [{by1}, {by2}] for {label}"

        cx_p, cy_p = el.center_physical
        assert bx1 * 2 <= cx_p <= bx2 * 2, f"Physical center x={cx_p} outside [{bx1*2}, {bx2*2}] for {label}"
        assert by1 * 2 <= cy_p <= by2 * 2, f"Physical center y={cy_p} outside [{by1*2}, {by2*2}] for {label}"

        d = el.to_dict()
        assert d["id"] == el.id
        assert d["source"] == "ocr"
        assert tuple(d["center_model"]) == el.center_model
        assert tuple(d["center_physical"]) == el.center_physical

    # Annotated PNG must be valid and visually distinct from raw image
    assert frame.annotated_b64
    assert frame.annotated_b64 != frame.raw_b64
    ann_bytes = base64.b64decode(frame.annotated_b64)
    ann_img = Image.open(io.BytesIO(ann_bytes))
    assert ann_img.format == "PNG"
    assert ann_img.size == (1024, 576)

    # Original PIL image must not have been mutated by annotate_screenshot_som
    b64_direct, direct_img = grounder.annotate_screenshot_som(raw_img, frame.elements)
    assert raw_img.tobytes() == raw_bytes_before
    assert direct_img is not raw_img
    assert b64_direct


# ---------------------------------------------------------------------------
# 2. Password-role AT-SPI2 node masking ("***") in format_element_index
# ---------------------------------------------------------------------------


def test_atspi_password_role_masked_in_element_and_index(monkeypatch):
    monkeypatch.delenv("FRIDAY_HEADLESS", raising=False)

    base_states = ("STATE_VISIBLE", "STATE_SHOWING", "STATE_SENSITIVE", "STATE_ENABLED")
    pw_node = _FakeAccessible(
        name="SuperSecretPass123!",
        role=5,
        role_name="password text",
        states=(*base_states, "STATE_FOCUSED"),
        extents=(200, 300, 300, 40),
    )
    play_btn = _FakeAccessible(
        name="Play",
        role=1,
        role_name="push button",
        states=base_states,
        extents=(100, 100, 120, 40),
    )
    window = _FakeAccessible(
        name="Login Window",
        role_name="frame",
        states=(*base_states, "STATE_ACTIVE"),
        extents=(0, 0, 1280, 720),
        children=[play_btn, pw_node],
    )
    app = _FakeAccessible(name="browser", role_name="application", children=[window])
    fake_pyatspi = _make_fake_pyatspi([app])
    monkeypatch.setitem(sys.modules, "pyatspi", fake_pyatspi)

    grounder = ScreenGrounder()
    elements = grounder._collect_atspi_elements(
        screen_width=1024,
        screen_height=576,
        physical_width=1280,
        physical_height=720,
    )

    assert len(elements) == 2
    pw_els = [el for el in elements if el.role == "text_input"]
    assert len(pw_els) == 1
    assert pw_els[0].name == "***"
    assert pw_els[0].focused is True

    index_text = grounder.format_element_index(elements)
    assert "SuperSecretPass123!" not in index_text
    assert 'Visible UI Elements (use click_element(id) or type_into_element(id, text)):' in index_text
    assert '[1] button: "Play"' in index_text
    assert '[2] text_input: "***" (focused)' in index_text


# ---------------------------------------------------------------------------
# 3. IoU deduplication (> 0.85) preferring named elements
# ---------------------------------------------------------------------------


def test_iou_deduplication_prefers_named_elements():
    unnamed = UIElement(
        id=1,
        role="button",
        name="",
        bbox_physical=(100, 100, 200, 150),
        bbox_model=(100, 100, 200, 150),
        source="atspi",
    )
    named_overlapping = UIElement(
        id=2,
        role="button",
        name="Play",
        bbox_physical=(101, 100, 200, 150),
        bbox_model=(101, 100, 200, 150),
        source="atspi",
    )
    distinct = UIElement(
        id=3,
        role="button",
        name="Save",
        bbox_physical=(300, 100, 400, 150),
        bbox_model=(300, 100, 400, 150),
        source="atspi",
    )

    assert compute_iou(unnamed.bbox_model, named_overlapping.bbox_model) > 0.85
    assert compute_iou(named_overlapping.bbox_model, distinct.bbox_model) == 0.0

    # Unnamed first, named second -> named must win
    deduped = ScreenGrounder._deduplicate_elements([unnamed, named_overlapping, distinct], iou_threshold=0.85)
    assert len(deduped) == 2
    assert deduped[0].name == "Play"
    assert deduped[1].name == "Save"

    # Named first, unnamed second -> named must still win
    deduped_rev = ScreenGrounder._deduplicate_elements([named_overlapping, unnamed, distinct], iou_threshold=0.85)
    assert len(deduped_rev) == 2
    assert deduped_rev[0].name == "Play"
    assert deduped_rev[1].name == "Save"


# ---------------------------------------------------------------------------
# 4. Headless short-circuit returning [] immediately for AT-SPI2
# ---------------------------------------------------------------------------


def test_atspi_headless_short_circuits_immediately(monkeypatch):
    called = {"desktop": False}

    def _boom(_idx=0):
        called["desktop"] = True
        raise AssertionError("pyatspi.Registry.getDesktop must not be called when headless")

    fake_pyatspi = types.ModuleType("pyatspi")
    fake_pyatspi.Registry = SimpleNamespace(getDesktop=_boom)
    monkeypatch.setitem(sys.modules, "pyatspi", fake_pyatspi)
    monkeypatch.setenv("FRIDAY_HEADLESS", "1")

    grounder = ScreenGrounder()
    res = grounder._collect_atspi_elements()
    assert res == []
    assert called["desktop"] is False


# ---------------------------------------------------------------------------
# 5. Additional unit tests: sanitization, formatting, capture_and_ground
# ---------------------------------------------------------------------------


def test_clean_element_name_strips_emojis_redacts_secrets_and_truncates():
    assert clean_element_name("🎵 Play Music 🚀") == "Play Music"
    assert clean_element_name("my_secret", is_password=True) == "***"

    redacted = clean_element_name("key sk-1234567890abcdef1234")
    assert "sk-1234567890abcdef1234" not in redacted

    long_label = "A" * 100
    cleaned = clean_element_name(long_label)
    assert len(cleaned) <= 60
    assert cleaned.endswith("...")


@pytest.mark.skipif(not _HAS_OCR, reason="tesseract binary and pytesseract package required")
def test_capture_and_ground_with_mock_computer(monkeypatch):
    monkeypatch.setenv("FRIDAY_HEADLESS", "1")
    _, raw_b64, _ = _make_three_button_png(width=1024, height=576)

    mock_computer = SimpleNamespace(
        headless=True,
        display=SimpleNamespace(physical_resolution=(1280, 720), model_resolution=(1024, 576)),
        os=SimpleNamespace(get_active_window=lambda: {"title": "Mock Desktop"}),
        screenshot=lambda return_format="base64": (
            raw_b64,
            {
                "scaled_width": 1024,
                "scaled_height": 576,
                "physical_width": 1280,
                "physical_height": 720,
            },
        ),
    )

    grounder = ScreenGrounder(ocr_min_conf=40)
    frame = grounder.capture_and_ground(mock_computer)
    assert frame.source == "ocr"
    assert frame.window_title == "Mock Desktop"
    assert len(frame.elements) >= 3
    assert "Play" in frame.index_text
    assert "Search" in frame.index_text
    assert "Save" in frame.index_text

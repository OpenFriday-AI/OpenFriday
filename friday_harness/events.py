"""
Friday Harness - Typed, Secret-Redacted Agent Event Bus
=======================================================
Defines the structured event protocol used by the planner, subagent runner,
MEA agent loop, and UI bridge to observe execution state safely.
"""

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from .safety import redact_secrets

logger = logging.getLogger("FridayAgentEvents")

_MAX_BASE64_CHARS = 64 * 1024
_BASE64_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,[A-Za-z0-9+/=\s]+$")
_BASE64_RAW_RE = re.compile(r"^[A-Za-z0-9+/=\r\n]+$")
_BASE64_HINT_KEYS = frozenset({
    "base64",
    "b64",
    "base64_image",
    "image_base64",
    "screenshot_b64",
    "audio_b64",
    "raw_image",
    "image_data",
})


class AgentPhase(str, Enum):
    """Lifecycle phases for a Friday agent task."""

    IDLE = "idle"
    PLANNING = "planning"
    EXECUTING = "executing"
    TOOL_RUNNING = "tool_running"
    AUDITING = "auditing"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class AgentEventType(str, Enum):
    """Typed event identifiers emitted during task planning and execution."""

    TASK_STARTED = "task_started"
    PHASE_CHANGED = "phase_changed"
    PLAN_CREATED = "plan_created"
    PLAN_UPDATED = "plan_updated"
    SUBAGENT_STARTED = "subagent_started"
    SUBAGENT_FINISHED = "subagent_finished"
    TOOL_STARTED = "tool_started"
    TOOL_LOG = "tool_log"
    TOOL_FINISHED = "tool_finished"
    AUDIT_RESULT = "audit_result"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    TOKEN_DELTA = "token_delta"
    CONTEXT_UPDATED = "context_updated"
    CURSOR_MOVED = "cursor_moved"
    TASK_FINISHED = "task_finished"


def _is_large_base64(value: str, parent_key: Optional[str] = None) -> bool:
    """Returns True when a string exceeds 64KB and looks like raw/data-URI base64."""
    if len(value) <= _MAX_BASE64_CHARS:
        return False
    if _BASE64_DATA_URI_RE.match(value[:2048]):
        return True
    key_norm = str(parent_key or "").strip().lower()
    if key_norm in _BASE64_HINT_KEYS or "base64" in key_norm or key_norm.endswith("_b64"):
        return True
    sample_head = value[:2048]
    sample_tail = value[-2048:]
    if " " not in sample_head and _BASE64_RAW_RE.match(sample_head) and _BASE64_RAW_RE.match(sample_tail):
        return True
    return False


def _prepare_value(
    value: Any,
    *,
    event_type: AgentEventType,
    parent_key: Optional[str] = None,
    preserve_screenshot_keys: Optional[List[tuple]] = None,
) -> Any:
    """Normalizes Enums/Paths/dataclasses and strips oversized base64 blobs before redaction."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _prepare_value(
            asdict(value),
            event_type=event_type,
            parent_key=parent_key,
            preserve_screenshot_keys=preserve_screenshot_keys,
        )
    if isinstance(value, str):
        if _is_large_base64(value, parent_key=parent_key):
            return f"[STRIPPED_BASE64:{len(value)}_chars]"
        return value
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k.value if isinstance(k, Enum) else k)
            if (
                event_type == AgentEventType.CONTEXT_UPDATED
                and k_str == "screenshot_b64"
                and isinstance(v, str)
            ):
                if preserve_screenshot_keys is not None:
                    placeholder = f"__PRESERVED_SCREENSHOT_B64_{len(preserve_screenshot_keys)}__"
                    preserve_screenshot_keys.append((placeholder, v))
                    out[k_str] = placeholder
                else:
                    out[k_str] = v
                continue
            out[k_str] = _prepare_value(
                v,
                event_type=event_type,
                parent_key=k_str,
                preserve_screenshot_keys=preserve_screenshot_keys,
            )
        return out
    if isinstance(value, list):
        return [
            _prepare_value(
                item,
                event_type=event_type,
                parent_key=parent_key,
                preserve_screenshot_keys=preserve_screenshot_keys,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            _prepare_value(
                item,
                event_type=event_type,
                parent_key=parent_key,
                preserve_screenshot_keys=preserve_screenshot_keys,
            )
            for item in value
        ]
    return value


def _restore_placeholders(value: Any, lookup: Dict[str, str]) -> Any:
    """Restores explicitly preserved screenshot_b64 strings after secret redaction."""
    if not lookup:
        return value
    if isinstance(value, str):
        return lookup.get(value, value)
    if isinstance(value, dict):
        return {k: _restore_placeholders(v, lookup) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_placeholders(item, lookup) for item in value]
    return value


GUI_OVERLAY_ACTIONS: Dict[str, str] = {
    "click": "click",
    "left_click": "click",
    "click_at": "click",
    "click_element": "click",
    "double_click": "double_click",
    "double_click_element": "double_click",
    "right_click": "right_click",
    "middle_click": "middle_click",
    "move": "move",
    "move_mouse": "move",
    "mouse_move": "move",
    "hover": "move",
    "drag": "drag",
    "drag_and_drop": "drag",
    "drag_to": "drag",
    "scroll": "scroll",
    "scroll_up": "scroll",
    "scroll_down": "scroll",
    "type": "type",
    "type_text": "type",
    "type_into_element": "type",
    "write": "type",
    "press": "hotkey",
    "press_key": "hotkey",
    "key": "hotkey",
    "hotkey": "hotkey",
    "shortcut": "hotkey",
    "open": "window",
    "open_app": "window",
    "focus_window": "window",
    "switch_window": "window",
    "minimize_window": "window",
    "maximize_window": "window",
    "close_window": "window",
    "screenshot": "inspect",
    "take_screenshot": "inspect",
    "capture_screen": "inspect",
    "inspect_screen": "inspect",
    "handoff_to_gui": "window",
}

_KEYCAP_DISPLAY_MAP: Dict[str, str] = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "ctrl_l": "Ctrl",
    "ctrl_r": "Ctrl",
    "alt": "Alt",
    "alt_l": "Alt",
    "alt_r": "Alt",
    "option": "Option",
    "shift": "Shift",
    "shift_l": "Shift",
    "shift_r": "Shift",
    "cmd": "Cmd",
    "command": "Cmd",
    "super": "Super",
    "win": "Win",
    "meta": "Super",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Esc",
    "escape": "Esc",
    "tab": "Tab",
    "space": "Space",
    "backspace": "Backspace",
    "delete": "Del",
    "del": "Del",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "pageup": "PgUp",
    "page_up": "PgUp",
    "pagedown": "PgDn",
    "page_down": "PgDn",
    "home": "Home",
    "end": "End",
}


def _normalize_keycaps(raw_keys: Any) -> List[str]:
    """Converts raw key/hotkey arguments into clean display keycap strings."""
    tokens: List[str] = []
    if isinstance(raw_keys, (list, tuple)):
        for item in raw_keys:
            s = str(item or "").strip()
            if s:
                tokens.append(s)
    elif isinstance(raw_keys, str):
        raw = raw_keys.strip()
        if raw:
            parts = [p.strip() for p in re.split(r"[+\s,]+", raw) if p.strip()]
            tokens.extend(parts or [raw])
    elif raw_keys:
        tokens.append(str(raw_keys).strip())

    formatted: List[str] = []
    for tok in tokens[:5]:
        low = tok.lower()
        if low in _KEYCAP_DISPLAY_MAP:
            formatted.append(_KEYCAP_DISPLAY_MAP[low])
        elif len(tok) == 1:
            formatted.append(tok.upper())
        elif re.match(r"^f\d{1,2}$", low):
            formatted.append(tok.upper())
        else:
            formatted.append(tok.capitalize())
    return formatted


def _resolve_active_element_info(
    args_map: Mapping[str, Any],
    active_elements: Optional[Mapping[int, Any]],
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], str]:
    """Resolves a grounded SoM UIElement from `element_id`/`id` before action execution."""
    if not active_elements:
        return None, None, ""
    raw_eid = args_map.get("element_id")
    if raw_eid is None:
        raw_eid = args_map.get("id")
    if raw_eid is None or isinstance(raw_eid, bool):
        return None, None, ""
    try:
        eid = int(raw_eid)
    except (TypeError, ValueError):
        return None, None, ""
    elem = active_elements.get(eid)
    if elem is None:
        return None, None, ""

    rect: Optional[Dict[str, Any]] = None
    point: Optional[Dict[str, Any]] = None
    bbox_model = getattr(elem, "bbox_model", None)
    if isinstance(bbox_model, (list, tuple)) and len(bbox_model) == 4:
        x1, y1, x2, y2 = (_to_number(v) for v in bbox_model)
        if x1 is not None and y1 is not None and x2 is not None and y2 is not None and x2 > x1 and y2 > y1:
            rect = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
    center_model = getattr(elem, "center_model", None)
    if isinstance(center_model, (list, tuple)) and len(center_model) == 2:
        cx, cy = _to_number(center_model[0]), _to_number(center_model[1])
        if cx is not None and cy is not None:
            point = {"x": cx, "y": cy}
    name = str(getattr(elem, "name", "") or "").strip()
    return rect, point, name


def _to_number(value: Any) -> Optional[float]:
    """Converts a numeric scalar (excluding bool) to int/float, or returns None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value) if float(value).is_integer() else float(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            f = float(raw)
            return int(f) if f.is_integer() else f
        except ValueError:
            return None
    return None


def _extract_point(source: Mapping[str, Any], keys: Tuple[Tuple[str, str], ...]) -> Optional[Dict[str, Any]]:
    for kx, ky in keys:
        if kx in source and ky in source:
            xv = _to_number(source.get(kx))
            yv = _to_number(source.get(ky))
            if xv is not None and yv is not None:
                return {"x": xv, "y": yv}
    return None


def _extract_point_from_container(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, Mapping):
        xv = _to_number(value.get("x"))
        yv = _to_number(value.get("y"))
        if xv is not None and yv is not None:
            return {"x": xv, "y": yv}
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        xv = _to_number(value[0])
        yv = _to_number(value[1])
        if xv is not None and yv is not None:
            return {"x": xv, "y": yv}
    return None


def _extract_rect_from_container(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, Mapping):
        rx = _to_number(value.get("x", value.get("left", value.get("x1"))))
        ry = _to_number(value.get("y", value.get("top", value.get("y1"))))
        rw = _to_number(value.get("width", value.get("w")))
        rh = _to_number(value.get("height", value.get("h")))
        if rx is not None and ry is not None and rw is not None and rh is not None and rw > 0 and rh > 0:
            return {"x": rx, "y": ry, "width": rw, "height": rh}
        x2 = _to_number(value.get("right", value.get("x2")))
        y2 = _to_number(value.get("bottom", value.get("y2")))
        if rx is not None and ry is not None and x2 is not None and y2 is not None and x2 > rx and y2 > ry:
            return {"x": rx, "y": ry, "width": x2 - rx, "height": y2 - ry}
    elif isinstance(value, (list, tuple)) and len(value) == 4:
        v0, v1, v2, v3 = (_to_number(v) for v in value)
        if v0 is not None and v1 is not None and v2 is not None and v3 is not None and v2 > 0 and v3 > 0:
            return {"x": v0, "y": v1, "width": v2, "height": v3}
    return None


def _normalize_action_name(tool_name: str) -> str:
    raw = str(tool_name or "").strip().lower()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


def _format_plain_overlay_label(
    *,
    action_name: str,
    action_kind: str,
    args: Mapping[str, Any],
    element_name: str = "",
    keys: Optional[List[str]] = None,
    scroll_delta: Optional[int] = None,
) -> str:
    """Formats a clear, jargon-free label that any everyday desktop user can understand."""
    target = (
        element_name
        or str(args.get("target") or args.get("element") or args.get("label") or "").strip()
    )[:32]

    if action_kind == "type":
        if args.get("sensitive"):
            return "Typing private text"
        txt = str(args.get("text") or args.get("value") or args.get("query") or "").strip()
        if txt:
            short = txt[:26] + ("..." if len(txt) > 26 else "")
            return f'Typing "{short}"'
        if target:
            return f'Typing into "{target}"'
        return "Typing text"

    if action_kind == "double_click":
        return f'Double-clicking "{target}"' if target else "Double-clicking"

    if action_kind == "right_click":
        return f'Right-clicking "{target}"' if target else "Right-clicking"

    if action_kind == "middle_click":
        return f'Middle-clicking "{target}"' if target else "Middle-clicking"

    if action_kind == "click":
        btn = str(args.get("button") or "left").strip().lower()
        if btn == "right":
            return f'Right-clicking "{target}"' if target else "Right-clicking"
        if btn == "middle":
            return f'Middle-clicking "{target}"' if target else "Middle-clicking"
        return f'Clicking "{target}"' if target else "Clicking here"

    if action_kind == "move":
        return f'Moving to "{target}"' if target else "Moving cursor"

    if action_kind == "drag":
        return f'Dragging "{target}"' if target else "Dragging"

    if action_kind == "scroll":
        if action_name == "scroll_up" or (scroll_delta is not None and scroll_delta > 0):
            return "Scrolling up"
        if action_name == "scroll_down" or (scroll_delta is not None and scroll_delta < 0):
            return "Scrolling down"
        return "Scrolling"

    if action_kind == "hotkey":
        keycaps = keys or _normalize_keycaps(args.get("keys") or args.get("key") or args.get("combo"))
        if keycaps:
            return f"Pressing {' + '.join(keycaps)}"
        return "Pressing key"

    if action_kind == "window":
        win_target = str(
            args.get("app_name")
            or args.get("app")
            or args.get("target_window")
            or args.get("window")
            or args.get("title")
            or args.get("name")
            or target
        ).strip()[:32]
        if action_name in ("open", "open_app"):
            return f"Opening {win_target}" if win_target else "Opening app"
        if action_name in ("focus_window", "switch_window", "handoff_to_gui"):
            return f"Switching to {win_target}" if win_target else "Switching window"
        if action_name == "minimize_window":
            return f"Minimizing {win_target}" if win_target else "Minimizing window"
        if action_name == "maximize_window":
            return f"Maximizing {win_target}" if win_target else "Maximizing window"
        if action_name == "close_window":
            return f"Closing {win_target}" if win_target else "Closing window"
        return f"Working in {win_target}" if win_target else "Switching window"

    if action_kind == "inspect":
        return "Looking at your screen"

    pretty_action = action_name.replace("_", " ").strip().capitalize() or "Working"
    return f"{pretty_action} {target}".strip() if target else pretty_action


def _format_overlay_label(
    *,
    subagent: Optional[str],
    action_name: str,
    args: Mapping[str, Any],
    target_point: Optional[Dict[str, Any]],
    action_kind: Optional[str] = None,
    element_name: str = "",
    keys: Optional[List[str]] = None,
    scroll_delta: Optional[int] = None,
) -> str:
    resolved_kind = action_kind or GUI_OVERLAY_ACTIONS.get(action_name, "click")
    body = _format_plain_overlay_label(
        action_name=action_name,
        action_kind=resolved_kind,
        args=args,
        element_name=element_name,
        keys=keys,
        scroll_delta=scroll_delta,
    )
    return f"{subagent} · {body}" if subagent else body


def build_overlay_metadata(
    tool_name: str,
    args: Optional[Mapping[str, Any]] = None,
    *,
    subagent_name: Optional[str] = None,
    subagent_role: Optional[str] = None,
    coordinate_space: Optional[str] = None,
    canvas_size: Optional[Tuple[int, int]] = None,
    result: Optional[Any] = None,
    active_elements: Optional[Mapping[int, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Extracts structured, optional visual-overlay metadata for GUI/desktop tool events
    so ActionHudOverlay can render bounding boxes, click ripples, drag trails, scroll
    chevrons, keycap HUDs, and plain-language callouts without brittle string parsing.

    Returns None for non-GUI actions that carry no spatial metadata.
    """
    action_name = _normalize_action_name(tool_name)
    args_map: Mapping[str, Any] = args if isinstance(args, Mapping) else {}
    res_map: Mapping[str, Any] = result if isinstance(result, Mapping) else {}

    elem_rect, elem_point, elem_name = _resolve_active_element_info(args_map, active_elements)
    if not elem_name:
        elem_name = str(res_map.get("element_name") or "").strip()

    target_rect: Optional[Dict[str, Any]] = None
    for container in (args_map, res_map):
        for rkey in ("target_rect", "rect", "bbox", "bbox_model", "bounds", "region"):
            if rkey in container:
                val = container.get(rkey)
                if rkey == "bbox_model" and isinstance(val, (list, tuple)) and len(val) == 4:
                    x1, y1, x2, y2 = (_to_number(v) for v in val)
                    if x1 is not None and y1 is not None and x2 is not None and y2 is not None and x2 > x1 and y2 > y1:
                        target_rect = {"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1}
                else:
                    target_rect = _extract_rect_from_container(val)
                if target_rect is not None:
                    break
        if (
            target_rect is None
            and ("width" in container or "w" in container or ("x2" in container and action_name not in ("drag", "drag_and_drop", "drag_to")))
        ):
            target_rect = _extract_rect_from_container(container)
        if target_rect is not None:
            break
    if target_rect is None and elem_rect is not None:
        target_rect = elem_rect

    target_point: Optional[Dict[str, Any]] = None
    for container in (args_map, res_map):
        if "target_point" in container:
            target_point = _extract_point_from_container(container.get("target_point"))
        elif "point" in container:
            target_point = _extract_point_from_container(container.get("point"))
        if target_point is None:
            target_point = _extract_point(
                container,
                (("x", "y"), ("target_x", "target_y"), ("start_x", "start_y"), ("from_x", "from_y"), ("x1", "y1")),
            )
        if target_point is not None:
            break
    if target_point is None and elem_point is not None:
        target_point = elem_point

    if target_point is None and target_rect is not None:
        cx = target_rect["x"] + target_rect["width"] / 2.0
        cy = target_rect["y"] + target_rect["height"] / 2.0
        target_point = {
            "x": int(cx) if float(cx).is_integer() else round(cx, 2),
            "y": int(cy) if float(cy).is_integer() else round(cy, 2),
        }

    end_point: Optional[Dict[str, Any]] = None
    for container in (args_map, res_map):
        if "end_point" in container:
            end_point = _extract_point_from_container(container.get("end_point"))
        if end_point is None:
            end_point = _extract_point(
                container,
                (("end_x", "end_y"), ("to_x", "to_y"), ("dest_x", "dest_y"), ("x2", "y2")),
            )
        if end_point is not None:
            break

    action_kind = GUI_OVERLAY_ACTIONS.get(action_name)
    if action_kind is None and target_point is None and target_rect is None:
        return None
    if action_kind is None:
        action_kind = "click"

    subagent = (
        str(subagent_name).strip()
        if subagent_name
        else (str(subagent_role).strip() if subagent_role else None)
    )

    resolved_space: Optional[str] = None
    if target_point is not None or target_rect is not None or end_point is not None:
        explicit_space = (
            coordinate_space
            or args_map.get("coordinate_space")
            or res_map.get("coordinate_space")
        )
        if isinstance(explicit_space, str) and explicit_space.strip():
            resolved_space = explicit_space.strip().lower()
        elif args_map.get("is_model_coords") is False or res_map.get("is_model_coords") is False:
            resolved_space = "physical"
        elif (
            target_point is not None
            and isinstance(target_point["x"], float)
            and isinstance(target_point["y"], float)
            and 0.0 <= target_point["x"] <= 1.0
            and 0.0 <= target_point["y"] <= 1.0
        ):
            resolved_space = "normalized"
        else:
            resolved_space = "model"

    scroll_delta: Optional[int] = None
    if action_kind == "scroll":
        raw_clicks = args_map.get("clicks", args_map.get("delta", args_map.get("amount")))
        num_clicks = _to_number(raw_clicks)
        if num_clicks is not None:
            scroll_delta = int(round(num_clicks))
        elif action_name == "scroll_up":
            scroll_delta = 3
        elif action_name == "scroll_down":
            scroll_delta = -3

    keycaps: List[str] = []
    if action_kind == "hotkey":
        raw_keys = args_map.get("keys")
        if raw_keys is None:
            raw_keys = args_map.get("key") or args_map.get("combo")
        if raw_keys is None and any(k in args_map for k in ("key1", "key2", "key3")):
            raw_keys = [args_map[k] for k in ("key1", "key2", "key3") if args_map.get(k)]
        keycaps = _normalize_keycaps(raw_keys)

    plain_label = _format_plain_overlay_label(
        action_name=action_name,
        action_kind=action_kind,
        args=args_map,
        element_name=elem_name,
        keys=keycaps,
        scroll_delta=scroll_delta,
    )
    overlay: Dict[str, Any] = {
        "action_name": action_name,
        "action_kind": action_kind,
        "plain_label": plain_label,
        "label": f"{subagent} · {plain_label}" if subagent else plain_label,
    }
    if subagent:
        overlay["subagent"] = subagent
    if elem_name:
        overlay["element_name"] = elem_name
    if action_kind in ("click", "double_click", "right_click", "middle_click"):
        if action_kind == "double_click":
            overlay["button"] = "double"
        elif action_kind == "right_click":
            overlay["button"] = "right"
        elif action_kind == "middle_click":
            overlay["button"] = "middle"
        else:
            overlay["button"] = str(args_map.get("button") or "left").strip().lower()
    if scroll_delta is not None:
        overlay["scroll_delta"] = scroll_delta
        overlay["direction"] = "up" if scroll_delta >= 0 else "down"
    if keycaps:
        overlay["keys"] = keycaps
    if target_point is not None:
        overlay["target_point"] = target_point
    if end_point is not None:
        overlay["end_point"] = end_point
    if target_rect is not None:
        overlay["target_rect"] = target_rect
    if resolved_space is not None:
        overlay["coordinate_space"] = resolved_space
        if resolved_space == "model":
            cw, ch = canvas_size if (canvas_size and len(canvas_size) == 2) else (1024, 576)
            overlay["canvas_size"] = {"width": int(cw), "height": int(ch)}

    return overlay


def attach_overlay_metadata(
    payload: Dict[str, Any],
    overlay: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Attaches structured overlay metadata to an AgentEvent payload dict in-place."""
    if not overlay:
        return payload
    payload["overlay"] = dict(overlay)
    for key in ("subagent", "action_name", "target_point", "end_point", "target_rect", "coordinate_space"):
        if key in overlay and key not in payload:
            payload[key] = overlay[key]
    return payload


@dataclass
class AgentEvent:
    """Structured, secret-redacted telemetry event emitted by Friday Harness."""

    event_type: AgentEventType
    task_id: str
    timestamp: float = field(default_factory=time.time)
    phase: Optional[AgentPhase] = None
    step_id: Optional[str] = None
    subagent_role: Optional[str] = None
    subagent_name: Optional[str] = None
    trace_id: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    @property
    def data(self) -> Dict[str, Any]:
        """Alias for ``payload`` so consumers can access ``event.data`` or ``event.payload``."""
        return self.payload

    def to_dict(self) -> Dict[str, Any]:
        """Serializes event to a JSON-safe, secret-redacted dictionary."""
        ev_type = (
            self.event_type
            if isinstance(self.event_type, AgentEventType)
            else AgentEventType(str(self.event_type))
        )
        phase_val = self.phase.value if isinstance(self.phase, Enum) else self.phase

        preserved: List[tuple] = []
        prepared_payload = _prepare_value(
            self.payload or {},
            event_type=ev_type,
            preserve_screenshot_keys=preserved,
        )
        redacted_payload = redact_secrets(prepared_payload)
        if preserved:
            redacted_payload = _restore_placeholders(redacted_payload, dict(preserved))

        return {
            "event_type": ev_type.value,
            "task_id": str(self.task_id),
            "timestamp": float(self.timestamp),
            "phase": phase_val,
            "step_id": self.step_id,
            "subagent_role": self.subagent_role,
            "subagent_name": self.subagent_name,
            "trace_id": self.trace_id,
            "payload": redacted_payload if isinstance(redacted_payload, dict) else {"value": redacted_payload},
        }

    def to_json(self) -> str:
        """Serializes event to a compact, secret-redacted JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


class AgentEventEmitter:
    """Safe event dispatcher wrapping optional UI/telemetry callbacks."""

    def __init__(self, on_event: Optional[Callable[[AgentEvent], None]] = None):
        self._listeners: List[Callable[[AgentEvent], None]] = []
        if on_event is not None:
            self._listeners.append(on_event)

    def add_listener(self, callback: Callable[[AgentEvent], None]) -> None:
        """Registers an additional event callback."""
        if callback is not None and callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[AgentEvent], None]) -> None:
        """Unregisters an event callback if present."""
        if callback in self._listeners:
            self._listeners.remove(callback)

    def emit(self, event: AgentEvent) -> AgentEvent:
        """Delivers an event to all registered listeners, swallowing callback errors."""
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as exc:
                logger.debug("AgentEventEmitter listener error on %s: %s", event.event_type, exc)
        return event

    def emit_event(
        self,
        event_type: AgentEventType,
        task_id: str,
        *,
        phase: Optional[AgentPhase] = None,
        step_id: Optional[str] = None,
        subagent_role: Optional[str] = None,
        subagent_name: Optional[str] = None,
        trace_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> AgentEvent:
        """Constructs and emits an AgentEvent in a single call."""
        event = AgentEvent(
            event_type=event_type,
            task_id=task_id,
            phase=phase,
            step_id=step_id,
            subagent_role=subagent_role,
            subagent_name=subagent_name,
            trace_id=trace_id,
            payload=dict(payload) if payload is not None else {},
        )
        return self.emit(event)

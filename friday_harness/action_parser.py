"""
Friday Harness - Action Parser & Safe Execution Engine
======================================================
Parses LLM output into executable computer calls and executes them against FridayComputer.
Handles markdown code blocks, raw one-liners, and error recovery.
"""

import os
import re
import ast
import json
import math
import time
import inspect
import logging
import datetime
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass, field
from typing import List, Any, Optional, Dict, Tuple, Union

from .computer import FridayComputer
from .safety import SafetyPolicy, redact_secrets

logger = logging.getLogger("FridayActionParser")

SAFE_IMPORT_MODULES = {"json", "re", "time", "datetime", "math"}

_BLOCKED_CALL_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "type",
    "object", "memoryview", "breakpoint",
})
_BLOCKED_ATTR_NAMES = frozenset({
    "gi_frame", "f_globals", "f_locals", "f_builtins", "f_back", "cr_frame", "ag_frame",
})

_SAFE_OS_STUB = SimpleNamespace(
    path=SimpleNamespace(
        join=os.path.join,
        expanduser=os.path.expanduser,
        basename=os.path.basename,
        dirname=os.path.dirname,
        splitext=os.path.splitext,
        abspath=os.path.abspath,
        normpath=os.path.normpath,
        realpath=os.path.realpath,
        exists=os.path.exists,
        isfile=os.path.isfile,
        isdir=os.path.isdir,
    )
)


def _safe_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
    root_mod = (name or "").split(".")[0]
    if root_mod not in SAFE_IMPORT_MODULES:
        raise ImportError(f"Import of '{name}' is not permitted in action blocks.")
    return __import__(name, globals, locals, fromlist, level)


_SAFE_BUILTINS: Dict[str, Any] = {
    "__import__": _safe_import,
    "len": len,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list": list,
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "frozenset": frozenset,
    "range": range,
    "enumerate": enumerate,
    "zip": zip,
    "min": min,
    "max": max,
    "sum": sum,
    "abs": abs,
    "round": round,
    "sorted": sorted,
    "reversed": reversed,
    "any": any,
    "all": all,
    "isinstance": isinstance,
    "issubclass": issubclass,
    "repr": repr,
    "ord": ord,
    "chr": chr,
    "True": True,
    "False": False,
    "None": None,
    "print": lambda *args, **kwargs: None,
}
SAFE_BUILTINS: Dict[str, Any] = _SAFE_BUILTINS


def _policy_denial_dict(action: str, decision: Any) -> Dict[str, Any]:
    return {
        "success": False,
        "action": action,
        "error": decision.reason,
        "blocked_by_policy": decision.blocked_by_policy,
        "requires_confirmation": decision.requires_confirmation,
        "risk_tier": decision.tier.value,
    }


class _GuardedComputerProxy:
    """Deep-wraps FridayComputer and all sub-controllers so every call obeys SafetyPolicy."""

    _BLOCKED_PROXY_ATTRS = frozenset({"safety_policy", "human_hook"})
    _PRIMITIVE_TYPES = (int, float, str, bool, bytes, type(None))

    def __init__(
        self,
        target: Any,
        safety_policy: SafetyPolicy,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        prefix: str = "",
    ):
        object.__setattr__(self, "_computer", target)
        object.__setattr__(self, "_safety_policy", safety_policy)
        object.__setattr__(self, "_human_hook", human_hook)
        object.__setattr__(self, "_context", context)
        object.__setattr__(self, "_prefix", prefix)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"Mutation of attribute '{name}' on guarded computer is denied.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"Deletion of attribute '{name}' on guarded computer is denied.")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in self._BLOCKED_PROXY_ATTRS:
            raise AttributeError(f"Access to restricted attribute '{name}' is denied.")
        target_obj = object.__getattribute__(self, "_computer")
        policy = object.__getattribute__(self, "_safety_policy")
        hook = object.__getattribute__(self, "_human_hook")
        ctx = object.__getattribute__(self, "_context")
        prefix = object.__getattribute__(self, "_prefix")

        attr = getattr(target_obj, name)
        if isinstance(attr, self._PRIMITIVE_TYPES):
            return attr
        qualified_name = f"{prefix}.{name}" if prefix else name
        if not callable(attr):
            return _GuardedComputerProxy(
                attr,
                policy,
                human_hook=hook,
                context=ctx,
                prefix=qualified_name,
            )

        def _guarded_call(*args, **kwargs):
            kwargs = dict(kwargs)
            kwargs.pop("human_hook", None)
            kwargs.pop("safety_policy", None)
            call_args: Dict[str, Any] = dict(kwargs)
            if name == "hotkey" and args:
                call_args["keys"] = list(args)
            elif args:
                try:
                    sig = inspect.signature(attr)
                    bound = sig.bind_partial(*args, **kwargs)
                    if "human_hook" in bound.arguments or "safety_policy" in bound.arguments:
                        raise ValueError("Injecting 'human_hook' or 'safety_policy' from action blocks is denied.")
                    call_args = dict(bound.arguments)
                except ValueError:
                    raise
                except Exception:
                    call_args["arg0"] = args[0]

            decision = policy.authorize(
                qualified_name,
                call_args,
                human_hook=hook,
                context=ctx,
            )
            if not decision.allowed:
                return _policy_denial_dict(qualified_name, decision)
            if name in ("type_text", "write") and SafetyPolicy.is_sensitive_context(
                ctx, qualified_name, call_args
            ):
                kwargs = dict(kwargs)
                kwargs["sensitive"] = True
            return attr(*args, **kwargs)

        return _guarded_call


@dataclass
class ActionResult:
    success: bool
    actions_executed: List[str] = field(default_factory=list)
    output: Optional[Any] = None
    all_outputs: List[Any] = field(default_factory=list)
    screenshot_data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    thought: Optional[str] = None


class AgentProxy:
    """Agent S compatibility adapter for FridayComputer with loose argument signatures (*args, **kwargs)."""
    def __init__(
        self,
        computer: FridayComputer,
        target_click_handler: Optional[Any] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ):
        self._computer = computer
        self._target_click_handler = target_click_handler
        self._safety_policy = safety_policy
        self._human_hook = human_hook
        self._context = context

    def _authorize(self, tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self._safety_policy is None:
            return None
        decision = self._safety_policy.authorize(
            tool_name,
            args,
            human_hook=self._human_hook,
            context=self._context,
        )
        if not decision.allowed:
            return _policy_denial_dict(tool_name, decision)
        return None

    def open(self, app_or_url: str = "", *args, **kwargs) -> Any:
        raw = str(app_or_url or kwargs.get("app_name") or kwargs.get("app") or "").strip()
        if not raw:
            return {
                "success": False,
                "action": "open_app",
                "error": "open() requires a specific app_name (e.g. 'spotify', 'clock', 'firefox')."
            }
        denied = self._authorize("open_app", {"app_name": raw})
        if denied is not None:
            return denied
        clean = raw.lower()
        if "spotify" in clean:
            return self._computer.open_spotify(query="")
        elif "youtube" in clean:
            return self._computer.open_youtube()
        elif "discord" in clean:
            return self._computer.open_discord()
        elif "teams" in clean:
            return self._computer.open_teams()
        elif "whatsapp" in clean:
            return self._computer.open_whatsapp()
        elif "slack" in clean:
            return self._computer.open_slack()
        return self._computer.open_app(raw)

    @staticmethod
    def _parse_xy(x: Any, y: Any, kwargs: Dict[str, Any]) -> Tuple[Optional[int], Optional[int], Optional[str]]:
        desc: Optional[str] = kwargs.get("target") or kwargs.get("element_description")
        if isinstance(x, str) and y is None:
            m = re.match(r"^\s*\(?\s*(\d{1,4})\s*[,xX\s]\s*(\d{1,4})\s*\)?\s*$", x)
            if m:
                return int(m.group(1)), int(m.group(2)), desc
            return None, None, x.strip()
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            return int(x), int(y), desc
        return None, None, desc

    def move(self, x: Any = None, y: Any = None, *args, **kwargs) -> Any:
        px, py, desc = self._parse_xy(x, y, kwargs)
        if px is not None and py is not None:
            denied = self._authorize("move", {"x": px, "y": py})
            if denied is not None:
                return denied
            return self._computer.move(x=px, y=py)
        return {"success": False, "action": "move", "error": f"Numeric coordinates required for move(), got: {desc or x}"}

    def click(self, x: Any = None, y: Any = None, *args, **kwargs) -> Any:
        px, py, desc = self._parse_xy(x, y, kwargs)
        button = str(kwargs.get("button", "left"))
        clicks = int(kwargs.get("clicks", kwargs.get("num_clicks", 1)))
        denied = self._authorize(
            "click",
            {
                "x": px,
                "y": py,
                "target": desc,
                "button": button,
                "clicks": clicks,
            },
        )
        if denied is not None:
            return denied
        if px is not None and py is not None:
            if clicks >= 2 and button == "left":
                return self._computer.double_click(x=px, y=py)
            if button == "right":
                return self._computer.right_click(x=px, y=py)
            return self._computer.click(x=px, y=py, button=button, clicks=clicks)
        if desc and self._target_click_handler is not None:
            return self._target_click_handler(desc, button=button, clicks=clicks)
        if desc:
            return {
                "success": False,
                "action": "click",
                "target": desc,
                "error": f"click('{desc}') needs normalized (0-1000) (x, y) coordinates visible in the screenshot."
            }
        return self._computer.click(x=None, y=None, button=button, clicks=clicks)

    def double_click(self, x: Any = None, y: Any = None, *args, **kwargs) -> Any:
        kwargs["clicks"] = 2
        return self.click(x=x, y=y, *args, **kwargs)

    def right_click(self, x: Any = None, y: Any = None, *args, **kwargs) -> Any:
        kwargs["button"] = "right"
        return self.click(x=x, y=y, *args, **kwargs)

    def _lookup_element_name(self, element_id: Any) -> Optional[str]:
        try:
            eid = int(element_id)
        except (TypeError, ValueError):
            return None
        elem = getattr(self._computer, "_active_elements", {}).get(eid)
        if elem is None:
            return None
        name = getattr(elem, "name", None)
        return str(name) if name else None

    def click_element(self, element_id: Any = None, *args, **kwargs) -> Any:
        eid = element_id if element_id is not None else kwargs.get("id", kwargs.get("element_id"))
        elem_name = self._lookup_element_name(eid)
        if elem_name:
            denied = self._authorize("click", {"element_id": eid, "target": elem_name})
        else:
            denied = self._authorize("click_element", {"element_id": eid})
        if denied is not None:
            return denied
        return self._computer.click_element(eid)

    def double_click_element(self, element_id: Any = None, *args, **kwargs) -> Any:
        eid = element_id if element_id is not None else kwargs.get("id", kwargs.get("element_id"))
        elem_name = self._lookup_element_name(eid)
        if elem_name:
            denied = self._authorize("double_click", {"element_id": eid, "target": elem_name})
        else:
            denied = self._authorize("double_click_element", {"element_id": eid})
        if denied is not None:
            return denied
        return self._computer.double_click_element(eid)

    def type_into_element(
        self,
        element_id: Any = None,
        text: Any = "",
        enter: bool = False,
        *args,
        **kwargs,
    ) -> Any:
        eid = element_id if element_id is not None else kwargs.get("id", kwargs.get("element_id"))
        txt = kwargs.get("text", text)
        should_enter = bool(enter) or bool(kwargs.get("press_enter", False))
        elem_name = self._lookup_element_name(eid)
        if elem_name:
            click_denied = self._authorize("click", {"element_id": eid, "target": elem_name})
        else:
            click_denied = self._authorize("click_element", {"element_id": eid})
        if click_denied is not None:
            return click_denied
        sensitive = bool(kwargs.get("sensitive", False)) or SafetyPolicy.is_sensitive_context(
            self._context, "type_text", {"text": str(txt), "sensitive": kwargs.get("sensitive", False)}
        )
        type_denied = self._authorize("type_text", {"text": str(txt), "sensitive": sensitive})
        if type_denied is not None:
            return type_denied
        return self._computer.type_into_element(eid, str(txt), enter=should_enter)

    def drag(self, x1: Any = None, y1: Any = None, x2: Any = None, y2: Any = None, *args, **kwargs) -> Any:
        denied = self._authorize("drag", {"x1": x1, "y1": y1, "x2": x2, "y2": y2})
        if denied is not None:
            return denied
        if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            self._computer.move(int(x1), int(y1))
            self._computer.mouse.drag(int(x2), int(y2), button=str(kwargs.get("button", "left")))
            return {"success": True, "action": "drag", "from": [int(x1), int(y1)], "to": [int(x2), int(y2)]}
        if x1 is not None and y1 is not None and x2 is None:
            self._computer.mouse.drag(int(x1), int(y1), button=str(kwargs.get("button", "left")))
            return {"success": True, "action": "drag", "to": [int(x1), int(y1)]}
        return {"success": False, "action": "drag", "error": "drag() requires target coordinates."}

    def drag_and_drop(self, x1: Any = None, y1: Any = None, x2: Any = None, y2: Any = None, *args, **kwargs) -> Any:
        return self.drag(x1, y1, x2, y2, *args, **kwargs)

    def scroll(self, *args, **kwargs) -> Any:
        clicks: Any = kwargs.get("clicks", kwargs.get("amount", kwargs.get("dy", -3)))
        direction = str(kwargs.get("direction") or "").strip().lower()
        px = kwargs.get("x")
        py = kwargs.get("y")
        if len(args) == 1:
            if isinstance(args[0], str):
                direction = args[0].strip().lower()
            else:
                clicks = args[0]
        elif len(args) == 2:
            if isinstance(args[0], str):
                direction = args[0].strip().lower()
                clicks = args[1]
            else:
                px, py = args[0], args[1]
        elif len(args) >= 3:
            px, py, clicks = args[0], args[1], args[2]

        try:
            clicks_int = int(clicks)
        except Exception:
            clicks_int = -3
        if direction == "down":
            clicks_int = -abs(clicks_int or 3)
        elif direction == "up":
            clicks_int = abs(clicks_int or 3)

        denied = self._authorize("scroll", {"clicks": clicks_int})
        if denied is not None:
            return denied
        if px is not None and py is not None:
            self._computer.move(int(px), int(py))
        if hasattr(self._computer, "mouse") and hasattr(self._computer.mouse, "scroll"):
            self._computer.mouse.scroll(clicks_int)
        elif hasattr(self._computer, "scroll"):
            self._computer.scroll(clicks_int)
        return {"success": True, "action": "scroll", "clicks": clicks_int}

    def type(self, *args, enter: bool = False, press_enter: bool = False, **kwargs) -> Any:
        text_val = kwargs.get("text")
        should_enter = bool(enter) or bool(press_enter)
        if kwargs.get("x") is not None and kwargs.get("y") is not None:
            kx, ky = int(kwargs["x"]), int(kwargs["y"])
            click_denied = self._authorize("click", {"x": kx, "y": ky})
            if click_denied is not None:
                return click_denied
            self._computer.click(kx, ky)
        if text_val is None:
            if len(args) == 1:
                text_val = str(args[0])
            elif len(args) == 2:
                # (element_description, text) or (text, enter)
                if isinstance(args[1], bool):
                    text_val = str(args[0])
                    should_enter = should_enter or args[1]
                else:
                    text_val = str(args[1])
            elif len(args) >= 3 and isinstance(args[0], (int, float)) and isinstance(args[1], (int, float)):
                click_denied = self._authorize("click", {"x": int(args[0]), "y": int(args[1])})
                if click_denied is not None:
                    return click_denied
                self._computer.click(int(args[0]), int(args[1]))
                text_val = str(args[2])
                if len(args) >= 4 and isinstance(args[3], bool):
                    should_enter = should_enter or args[3]
        if text_val is None:
            return {"success": False, "action": "type", "error": "type() requires text to enter."}

        sensitive = bool(kwargs.get("sensitive", False)) or SafetyPolicy.is_sensitive_context(
            self._context, "type_text", {"text": str(text_val), "sensitive": kwargs.get("sensitive", False)}
        )
        denied = self._authorize("type_text", {"text": str(text_val), "sensitive": sensitive})
        if denied is not None:
            return denied

        res = (
            self._computer.type_text(str(text_val), sensitive=True)
            if sensitive
            else self._computer.type_text(str(text_val))
        )
        if should_enter and not (isinstance(res, dict) and res.get("success") is False):
            self._computer.press_key("enter")
        return res

    def press(self, key: str = "enter", *args, **kwargs) -> Any:
        denied = self._authorize("press_key", {"key": str(key)})
        if denied is not None:
            return denied
        return self._computer.press_key(str(key))

    def press_key(self, key: str = "enter", *args, **kwargs) -> Any:
        return self.press(key=key, *args, **kwargs)

    def key(self, key: str = "enter", *args, **kwargs) -> Any:
        return self.press(key=key, *args, **kwargs)

    def hotkey(self, *keys: str, **kwargs) -> Any:
        flat_keys: List[Any] = list(keys)
        if len(flat_keys) == 1 and isinstance(flat_keys[0], (list, tuple)):
            flat_keys = list(flat_keys[0])
        elif len(flat_keys) == 1 and isinstance(flat_keys[0], str) and "+" in flat_keys[0]:
            flat_keys = [k.strip() for k in flat_keys[0].split("+") if k.strip()]
        if not flat_keys and "keys" in kwargs:
            k_arg = kwargs["keys"]
            flat_keys = list(k_arg) if isinstance(k_arg, (list, tuple)) else [str(k_arg)]
        if not flat_keys:
            return {"success": False, "action": "hotkey", "error": "hotkey() requires one or more keys."}
        str_keys = [str(k) for k in flat_keys]
        denied = self._authorize("hotkey", {"keys": str_keys})
        if denied is not None:
            return denied
        return self._computer.hotkey(*str_keys)

    def wait(self, seconds: float = 2.0, *args, **kwargs) -> Any:
        clamped = min(max(float(seconds), 0.0), 5.0)
        return self._computer.wait(clamped)

    def send_email(self, *args, **kwargs) -> Dict[str, Any]:
        denied = self._authorize("send_email", dict(kwargs))
        if denied is not None:
            return denied
        return self._computer.send_email(*args, **kwargs)

    def draft_email(self, to: str = "", subject: str = "", body: str = "", *args, **kwargs) -> Dict[str, Any]:
        denied = self._authorize("draft_email", {"to": to, "subject": subject, "body": body})
        if denied is not None:
            return denied
        return self._computer.draft_email(to=to, subject=subject, body=body, **kwargs)

    def done(self, *args, **kwargs) -> Dict[str, Any]:
        return {"success": True, "action": "done"}

    def fail(self, reason: str = "", *args, **kwargs) -> Dict[str, Any]:
        return {"success": False, "action": "fail", "error": str(reason or "Task failed.")}


class ActionParser:
    """Parses model response text and executes matching FridayComputer commands."""

    _POSITIONAL_ARG_MAP: Dict[str, Tuple[str, ...]] = {
        "create_file": ("path", "content"),
        "write_file": ("path", "content"),
        "read_file": ("path",),
        "view_file": ("path",),
        "edit_file": ("path", "old_str", "new_str"),
        "bash": ("command",),
        "run_command": ("command",),
        "terminal": ("command",),
        "open_app": ("app_name",),
        "open": ("app_name",),
        "focus_window": ("query",),
        "wait": ("seconds",),
        "sleep": ("seconds",),
        "type_text": ("text",),
        "type": ("text",),
        "write": ("text",),
        "click_element": ("element_id",),
        "double_click_element": ("element_id",),
        "type_into_element": ("element_id", "text", "enter"),
        "press_key": ("key",),
        "press": ("key",),
        "key": ("key",),
        "search": ("query",),
        "browser_search": ("query",),
        "check_email": ("folder", "unread_only", "limit"),
        "list_emails": ("folder", "unread_only", "limit"),
        "find_files": ("pattern", "base_dir"),
        "search_files": ("pattern", "base_dir"),
        "find_documents": ("query", "doc_type", "base_dir"),
        "draft_email": ("to", "subject", "body"),
        "send_email": ("to", "subject", "body"),
        "rename_file": ("path", "new_name"),
        "rename": ("path", "new_name"),
        "move_file": ("src_path", "dest_dir"),
        "move": ("src_path", "dest_dir"),
        "move_to_dir": ("src_path", "dest_dir"),
        "move_to_trash": ("path",),
        "empty_trash": ("trash_dir",),
        "organize_downloads": ("downloads_dir",),
        "review_document": ("path",),
        "take_note": ("title", "content"),
        "draft_report": ("title", "content", "format"),
        "create_spreadsheet": ("path", "headers", "rows"),
        "read_spreadsheet": ("path",),
        "open_spotify": ("query",),
        "open_youtube": ("query",),
        "play_podcast": ("query", "platform"),
        "play_ambient_sound": ("sound_type", "platform"),
        "play_local_media": ("file_or_query", "media_dir"),
        "create_folder": ("path",),
        "mkdir": ("path",),
        "make_dir": ("path",),
        "create_presentation": ("path", "title", "slides"),
        "update_spreadsheet": ("path", "append_rows", "sum_column"),
        "git_status": ("repo_path",),
        "git_commit": ("repo_path", "message", "files"),
        "git_push": ("repo_path", "remote", "branch"),
        "search_package": ("query", "ecosystem"),
        "lookup_package": ("query", "ecosystem"),
        "find_package": ("query", "ecosystem"),
        "download_package": ("package", "dest_dir", "ecosystem"),
        "install_package": ("package", "ecosystem"),
        "backup_files": ("source_dir", "dest_archive", "overwrite"),
        "run_system_update": ("manager", "dry_run"),
        "edit_image": ("source_path", "output_path", "operation"),
        "join_video_call": ("platform", "meeting_id_or_url"),
        "send_chat_message": ("platform", "channel_or_contact", "message"),
        "set_timer": ("minutes", "label"),
        "check_schedule": ("date",),
        "add_meeting": ("title", "date", "start_time", "end_time"),
        "set_reminder": ("title", "remind_at"),
        "add_todo": ("task", "priority"),
        "complete_todo": ("task_id_or_query",),
        "lookup_password_entry": ("service", "store_path"),
        "login_account": ("service", "username", "password", "url"),
        "compare_prices": ("query", "sources"),
        "checkout_order": ("merchant", "item", "total_amount"),
        "check_bank_balance": ("account", "store_path"),
        "pay_bill": ("payee", "amount", "account"),
        "launch_game": ("game_name_or_path",),
        "handoff_to_gui": ("target_window", "goal", "reason"),
    }

    _XML_STRUCTURAL_TAGS = frozenset({
        "tool", "call", "function", "function_name", "tool_name", "name",
        "arguments", "args", "arg", "argument", "value", "thought", "think", "tool_call",
    })

    def __init__(
        self,
        computer: FridayComputer,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        workspace_root: Optional[Union[str, Path]] = None,
    ):
        self.computer = computer
        self.safety_policy = (
            safety_policy
            if safety_policy is not None
            else (getattr(computer, "safety_policy", None) or SafetyPolicy())
        )
        self.human_hook = human_hook if human_hook is not None else getattr(computer, "human_hook", None)
        self.workspace_root: Optional[Path] = (
            Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
        )
        self.pre_hooks: List[Any] = [self._default_pre_hook]
        self.post_hooks: List[Any] = [self._default_post_hook]

    def _default_pre_hook(self, tool_name: str, args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Pre-execution hook: normalizes parameters, expands home/relative paths, and enforces safety."""
        normalized_args = dict(args)

        # Path expansion for file & directory tools
        for k in (
            "path", "file_path", "filename", "base_dir", "src_dir", "dest_dir",
            "downloads_dir", "notes_dir", "output_path", "src_path", "dest_path", "trash_dir", "media_dir"
        ):
            if k in normalized_args and isinstance(normalized_args[k], str):
                val = normalized_args[k].strip()
                if val.startswith("~"):
                    normalized_args[k] = str(Path(val).expanduser())

        # If create_file/write_file has relative path, prefer configured workspace_root/storage_root;
        # only fallback to ~/Desktop for bare filenames when neither workspace_root nor explicit dir is given.
        if "create_file" in tool_name or "write_file" in tool_name:
            p = normalized_args.get("path")
            if p and not Path(p).is_absolute():
                rel_p = Path(p)
                ws_root = (
                    self.workspace_root
                    or getattr(self.computer, "workspace_root", None)
                    or getattr(self.computer, "storage_root", None)
                )
                if ws_root:
                    normalized_args["path"] = str(Path(ws_root).expanduser().resolve() / rel_p)
                elif rel_p.parent == Path("."):
                    desktop = Path.home() / "Desktop"
                    if desktop.is_dir():
                        normalized_args["path"] = str(desktop / rel_p)

        # App name normalization
        if "open_app" in tool_name and "app_name" in normalized_args:
            normalized_args["app_name"] = str(normalized_args["app_name"]).strip().lower()

        return tool_name, normalized_args

    @staticmethod
    def _default_post_hook(tool_name: str, args: Dict[str, Any], output: Any) -> Any:
        """Post-execution hook: trims bulky outputs to prevent context rot."""
        if isinstance(output, str) and len(output) > 1200:
            return output[:1200] + "\n...[truncated for model context]"
        return output

    @staticmethod
    def extract_thought(text: str) -> Optional[str]:
        """Extracts scratchpad reasoning from <thought> or <think> tags."""
        m = re.search(r"<thought>([\s\S]*?)(?:</thought>|$)", text)
        if m and m.group(1).strip():
            return m.group(1).strip()
        m_think = re.search(r"<think>([\s\S]*?)(?:</think>|$)", text)
        if m_think and m_think.group(1).strip():
            return m_think.group(1).strip()
        # If assistant prompt prefilled <thought>/<think>, text starts directly before closing tag
        if "</thought>" in text:
            before_thought = text.split("</thought>")[0].strip()
            if before_thought:
                return before_thought
        if "</think>" in text:
            before_think = text.split("</think>")[0].strip()
            if before_think:
                return before_think
        return None

    def extract_code_blocks(self, text: str) -> List[str]:
        """Extracts python code blocks or lines containing 'computer.' calls."""
        blocks: List[str] = []

        # 1. Look for ```python ... ``` blocks (including unclosed trailing blocks if truncated at max_tokens)
        matches = re.findall(r"```(?:python)?\s*([\s\S]*?)```", text)
        for m in matches:
            cleaned = m.strip()
            if not cleaned:
                continue
            # If block mixes executable actions and terminal agent.done()/agent.fail(), prioritize executable actions
            block_lines = [ln for ln in cleaned.splitlines() if ln.strip()]
            non_terminal = [ln for ln in block_lines if "agent.done" not in ln and "agent.fail" not in ln]
            if non_terminal:
                blocks.append("\n".join(non_terminal))
            else:
                blocks.append(cleaned)

        if not blocks and "```" in text:
            unclosed = re.search(r"```(?:python)?\s*([\s\S]+)$", text)
            if unclosed and unclosed.group(1).strip():
                blocks.append(unclosed.group(1).strip())

        # 2. If no fenced blocks found, look for inline computer. or agent. calls
        if not blocks:
            lines = []
            terminal_lines = []
            for line in text.splitlines():
                stripped = re.sub(r"^(?:[-*•]\s+|\d+\.\s+)", "", line.strip()).strip()
                if stripped.startswith("computer.") or stripped.startswith("agent."):
                    if "agent.done" in stripped or "agent.fail" in stripped:
                        terminal_lines.append(stripped)
                        continue  # Prioritize executable actions over premature done/fail
                    lines.append(stripped)
            # If only terminal call was present and nothing else
            if not lines and terminal_lines:
                lines.append(terminal_lines[0])
            if lines:
                blocks.append("\n".join(lines))

        return blocks

    _PLACEHOLDER_TOOL_NAMES = frozenset({
        "...", "…", "tool_name", "function_name", "fn_name",
        "action_name", "name", "placeholder", "your_tool_name",
    })

    @classmethod
    def _is_placeholder_tool_name(cls, name: Any) -> bool:
        """Returns True for placeholder/ellipsis tool names that must never be executed."""
        raw = str(name or "").strip()
        if not raw:
            return True
        low = raw.lower()
        for prefix in ("computer.", "agent."):
            if low.startswith(prefix):
                low = low[len(prefix):].strip()
        if not low or "..." in low or "…" in low or set(low) <= {"."}:
            return True
        if low.startswith("<") or low.endswith(">"):
            return True
        return low in cls._PLACEHOLDER_TOOL_NAMES

    def execute_tool(
        self,
        tool_name: str,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> ActionResult:
        """Executes a single named tool call directly with pre/post hooks and optional SafetyPolicy."""
        t_name = tool_name
        if self._is_placeholder_tool_name(t_name):
            return ActionResult(
                success=False,
                actions_executed=[],
                error=f"Rejected invalid placeholder tool name: '{t_name}'",
            )
        args = dict(kwargs)
        for hook in self.pre_hooks:
            try:
                t_name, args = hook(t_name, args)
            except Exception as e:
                logger.warning(f"Pre-tool hook warning: {e}")

        policy = safety_policy if safety_policy is not None else self.safety_policy
        confirm_hook = human_hook if human_hook is not None else self.human_hook
        redacted_exec = f"{t_name}({redact_secrets(args)})"

        try:
            if hasattr(self.computer, "_policy_context"):
                with self.computer._policy_context(policy, confirm_hook, context):
                    res = self.computer.dispatch_tool(t_name, **args)
            else:
                if policy is not None:
                    decision = policy.authorize(t_name, args, human_hook=confirm_hook, context=context)
                    if not decision.allowed:
                        denial = _policy_denial_dict(t_name, decision)
                        return ActionResult(
                            success=False,
                            actions_executed=[redacted_exec],
                            output=denial,
                            error=decision.reason,
                        )
                res = self.computer.dispatch_tool(t_name, **args)

            for p_hook in self.post_hooks:
                try:
                    res = p_hook(t_name, args, res)
                except Exception as pe:
                    logger.warning(f"Post-tool hook warning: {pe}")

            success = res.get("success", False) if isinstance(res, dict) else True
            err = res.get("error") if isinstance(res, dict) and not success else None
            return ActionResult(
                success=success,
                actions_executed=[redacted_exec],
                output=res,
                error=err
            )
        except Exception as e:
            return ActionResult(
                success=False,
                actions_executed=[redacted_exec],
                error=str(e)
            )

    def _execute_action_tag(
        self,
        tag_text: str,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ActionResult:
        """Parses and executes <action>...</action> content strictly under SafetyPolicy authorization."""
        wrapped = tag_text if "<action>" in tag_text else f"<action>{tag_text}</action>"
        calls = self.extract_xml_tool_calls(wrapped)
        if not calls:
            return ActionResult(success=False, actions_executed=[], error="No valid action found in <action> tag.")
        policy = safety_policy if safety_policy is not None else self.safety_policy
        confirm_hook = human_hook if human_hook is not None else self.human_hook
        return self._execute_structured_calls(
            calls,
            thought=None,
            safety_policy=policy,
            human_hook=confirm_hook,
            context=context,
        )

    @staticmethod
    def _coerce_xml_scalar(raw: str) -> Any:
        val = raw.strip()
        if val.isdigit():
            return int(val)
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if (val.startswith("{") and val.endswith("}")) or (val.startswith("[") and val.endswith("]")):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except Exception:
                pass
        return val

    @classmethod
    def _map_positional_args(
        cls,
        fn_name: str,
        pos_vals: List[Any],
        kw_map: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        args = dict(kw_map or {})
        if not pos_vals:
            return args
        short_fn = fn_name.strip()
        for prefix in ("computer.", "agent."):
            if short_fn.startswith(prefix):
                short_fn = short_fn[len(prefix):]
        short_fn = short_fn.lower().replace("-", "_")
        if short_fn in ("move", "click", "double_click", "right_click") and len(pos_vals) >= 2:
            if isinstance(pos_vals[0], (int, float)) and isinstance(pos_vals[1], (int, float)):
                args.setdefault("x", int(pos_vals[0]))
                args.setdefault("y", int(pos_vals[1]))
                return args
        param_names = cls._POSITIONAL_ARG_MAP.get(short_fn)
        if param_names:
            for idx, val in enumerate(pos_vals):
                if idx < len(param_names):
                    args.setdefault(param_names[idx], val)
        else:
            args.setdefault("query", pos_vals[0])
        return args

    @classmethod
    def _parse_json_tool_dict(cls, data: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(data, dict):
            return None
        t_name: Optional[Any] = None
        t_args: Any = None
        if "function" in data and isinstance(data["function"], dict):
            fn = data["function"]
            t_name = fn.get("name") or fn.get("function_name")
            t_args = fn.get("arguments", fn.get("parameters", fn.get("args", {})))
        else:
            t_name = (
                data.get("tool")
                or data.get("tool_name")
                or data.get("function_name")
                or data.get("name")
                or data.get("action")
                or (data.get("function") if isinstance(data.get("function"), str) else None)
            )
            for key in ("arguments", "parameters", "args", "argument"):
                if key in data and data[key] is not None:
                    t_args = data[key]
                    break
            if t_args is None:
                t_args = {}

        if not t_name or not isinstance(t_name, str):
            return None
        clean_name = t_name.strip()
        if isinstance(t_args, str):
            raw_s = t_args.strip()
            if raw_s.startswith("{") or raw_s.startswith("["):
                try:
                    t_args = json.loads(raw_s)
                except Exception:
                    t_args = {"query": raw_s} if raw_s else {}
            else:
                t_args = {"query": raw_s} if raw_s else {}
        if isinstance(t_args, list):
            t_args = cls._map_positional_args(clean_name, t_args)
        if not isinstance(t_args, dict):
            t_args = {}
        return {"name": clean_name, "args": t_args}

    @classmethod
    def _parse_inline_fn_expr(cls, expr_text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        clean = expr_text.strip()
        if not clean:
            return None
        if "(" in clean and clean.endswith(")"):
            try:
                node = ast.parse(clean, mode="eval").body
                if isinstance(node, ast.Call):
                    fn_str = ast.unparse(node.func).strip()
                    kw_map: Dict[str, Any] = {}
                    for kw in node.keywords:
                        if kw.arg:
                            kw_map[kw.arg] = ast.literal_eval(kw.value)
                    pos_vals = [ast.literal_eval(a) for a in node.args]
                    return fn_str, cls._map_positional_args(fn_str, pos_vals, kw_map)
            except Exception:
                pass
        if re.fullmatch(r"[a-zA-Z0-9_\-\.]+", clean):
            return clean, {}
        return None

    @classmethod
    def _parse_xml_args_body(cls, fn_name: str, body: str) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        clean_body = (body or "").strip()
        if not clean_body:
            return params

        fn_short = re.sub(r"^(?:computer|agent)\.", "", (fn_name or "").strip())
        fn_close = f"|</{re.escape(fn_short)}>" if fn_short else ""
        # 1. Explicit <parameter=KEY>VALUE</parameter>
        for p_name, p_val in re.findall(
            rf"<parameter=([a-zA-Z0-9_\-\.]+)>([\s\S]*?)(?:</parameter>|</\1>{fn_close}|</function>|</tool_call>|(?=<parameter=[a-zA-Z0-9_\-\.]+>)|$)",
            clean_body,
        ):
            params[p_name.strip()] = cls._coerce_xml_scalar(p_val)
        if params:
            return params

        # 2. Unwrap <arguments> / <args> / <argument> containers if present
        arg_containers = re.findall(
            r"<(?:arguments|args|argument)>([\s\S]*?)(?:</(?:arguments|args|argument)>|$)",
            clean_body,
        )
        inner_candidates = arg_containers if arg_containers else [clean_body]

        for chunk in inner_candidates:
            c_str = chunk.strip()
            if not c_str:
                continue
            if c_str.startswith("{") and c_str.endswith("}"):
                try:
                    j_obj = json.loads(c_str)
                    if isinstance(j_obj, dict):
                        params.update(j_obj)
                        continue
                except Exception:
                    pass

            # Positional <arg><value>...</value></arg> or <value>...</value>
            val_matches = re.findall(r"<value>([\s\S]*?)</value>", c_str)
            if val_matches:
                pos_vals = [cls._coerce_xml_scalar(v) for v in val_matches]
                params.update(cls._map_positional_args(fn_name, pos_vals, params))
                continue

            # Named <param>val</param> children (ignoring structural wrapper tags)
            named_found = False
            for p_name, p_val in re.findall(
                r"<([a-zA-Z0-9_\-\.]+)>([\s\S]*?)(?:</\1>|(?=<[a-zA-Z0-9_\-\.]+>|$))",
                c_str,
            ):
                key = p_name.strip()
                if key.lower() in cls._XML_STRUCTURAL_TAGS:
                    continue
                named_found = True
                params[key] = cls._coerce_xml_scalar(p_val)

            if not named_found and "<arg>" in c_str:
                raw_args = re.findall(r"<arg>([^<]+)</arg>", c_str)
                if raw_args:
                    pos_vals = [cls._coerce_xml_scalar(a) for a in raw_args]
                    params.update(cls._map_positional_args(fn_name, pos_vals, params))

        return params

    @classmethod
    def _extract_lfm_xml_blocks(cls, text: str) -> List[Dict[str, Any]]:
        """
        Extracts LFM3-style XML/JSON tool blocks without tool-name whitelists:
        - <call>fn_name(...)</call> followed by <argument>{...}</argument>
        - <function>NAME</function> followed by <arguments><k>v</k></arguments>
        - <tool>/<call>/<function> blocks with <function_name>/<tool_name> + <arguments>/<args>/<arg>
        """
        calls: List[Dict[str, Any]] = []
        cleaned = re.sub(r"<thought>[\s\S]*?</thought>", "", text)
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned)
        if "</thought>" in cleaned and "<thought>" not in cleaned:
            cleaned = cleaned.split("</thought>", 1)[1]
        if "</think>" in cleaned and "<think>" not in cleaned:
            cleaned = cleaned.split("</think>", 1)[1]

        consumed_spans: List[Tuple[int, int]] = []

        # 1. Paired header + trailing argument blocks:
        #    <call>fn(...)</call>\n<argument>{...}</argument>
        #    <function>NAME</function>\n<arguments><k>v</k></arguments>
        header_re = re.compile(
            r"<(call|function|tool)>([^<]+)</\1>((?:\s*<(?:arguments|args|argument|arg)>[\s\S]*?</(?:arguments|args|argument|arg)>)*)"
        )
        for m in header_re.finditer(cleaned):
            parsed_hdr = cls._parse_inline_fn_expr(m.group(2))
            if not parsed_hdr:
                continue
            fn_name, args = parsed_hdr
            trailing = m.group(3) or ""
            if trailing.strip():
                trailing_args = cls._parse_xml_args_body(fn_name, trailing)
                args.update(trailing_args)
            calls.append({"name": fn_name, "args": args})
            consumed_spans.append((m.start(), m.end()))

        # Strip already-consumed header blocks before scanning nested container blocks
        if consumed_spans:
            buf = []
            last = 0
            for s, e in consumed_spans:
                buf.append(cleaned[last:s])
                last = e
            buf.append(cleaned[last:])
            remainder = "".join(buf)
        else:
            remainder = cleaned

        # 2. Container blocks <tool>...</tool>, <call>...</call>, <function>...</function>
        container_re = re.compile(r"<(tool|call|function)>([\s\S]*?)(?:</\1>|$)")
        for m in container_re.finditer(remainder):
            body = m.group(2)
            name_m = re.search(r"<(?:function_name|tool_name|name)>([^<]+)</(?:function_name|tool_name|name)>", body)
            if not name_m:
                continue
            fn_name = name_m.group(1).strip()
            arg_body = re.sub(
                r"<(?:function_name|tool_name|name)>[\s\S]*?</(?:function_name|tool_name|name)>",
                "",
                body,
                count=1,
            )
            args = cls._parse_xml_args_body(fn_name, arg_body)
            calls.append({"name": fn_name, "args": args})

        if calls:
            return calls

        # 3. Bare <function_name>NAME</function_name> + <arguments>/<args>/<arg> without outer <tool>/<call>
        bare_name_m = re.search(r"<(?:function_name|tool_name)>([^<]+)</(?:function_name|tool_name)>", remainder)
        if bare_name_m:
            fn_name = bare_name_m.group(1).strip()
            arg_body = remainder[bare_name_m.end():]
            args = cls._parse_xml_args_body(fn_name, arg_body)
            calls.append({"name": fn_name, "args": args})

        return calls

    def extract_xml_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """
        Extracts XML-style tool calls generated by models like LFM3-Omni:
        Supports direct <computer.*> tags, <tool_call><function=...>, and
        LFM3 <tool>/<call>/<function> + <function_name>/<tool_name>/<arguments>/<args>/<arg> blocks.
        """
        calls: List[Dict[str, Any]] = []

        # 1. Match Direct tag style: <computer.ACTION>...</computer.ACTION>
        direct_tag_matches = re.findall(
            r"<(computer\.[a-zA-Z0-9_\-\.]+)>([\s\S]*?)(?:</\1>|$)",
            text
        )
        for fn_name, fn_body in direct_tag_matches:
            clean_fn = fn_name.strip()
            if self._is_placeholder_tool_name(clean_fn):
                continue
            params: Dict[str, Any] = {}

            # Special case for create_file / write_file where body might contain raw HTML/XML tags
            if clean_fn in ("computer.create_file", "computer.write_file"):
                path_match = re.search(r"<(?:path|filename|file_path)>([\s\S]*?)(?:</(?:path|filename|file_path)>|(?=<)|$)", fn_body)
                path_val = path_match.group(1).strip() if path_match else ""
                content_match = re.search(r"<content>([\s\S]*?)(?:</content>|$)", fn_body)
                if content_match:
                    content_val = content_match.group(1).strip()
                else:
                    content_val = re.sub(r"<(?:path|filename|file_path)>[\s\S]*?(?:</(?:path|filename|file_path)>|$)", "", fn_body).strip()
                params["path"] = path_val
                params["content"] = content_val
                calls.append({"name": clean_fn, "args": params})
                continue

            # Match <param_name>param_value</param_name> with unclosed tag tolerance
            param_matches = re.findall(
                r"<([a-zA-Z0-9_\-\.]+)>([\s\S]*?)(?:</\1>|(?=<[a-zA-Z0-9_\-\.]+>|$))",
                fn_body
            )

            for p_name, p_val in param_matches:
                params[p_name.strip()] = self._coerce_xml_scalar(p_val)

            calls.append({"name": clean_fn, "args": params})

        if calls:
            return calls

        # 2. Match <tool_call>...</tool_call> or trailing unclosed <tool_call>
        tool_blocks = re.findall(r"<tool_call>([\s\S]*?)(?:</tool_call>|$)", text)
        if not tool_blocks and "<function=" in text:
            tool_blocks = [text]

        for tb in tool_blocks:
            clean_tb = tb.strip()
            # If JSON wrapped in <tool_call>
            if clean_tb.startswith("{") and clean_tb.endswith("}"):
                try:
                    j_parsed = self._parse_json_tool_dict(json.loads(clean_tb))
                    if j_parsed:
                        calls.append(j_parsed)
                        continue
                except Exception:
                    pass

            # Extract <function=NAME>...</function>
            fn_matches = re.findall(r"<function=([a-zA-Z0-9_\-\.]+)>([\s\S]*?)(?:</function>|$)", clean_tb)
            if fn_matches:
                for fn_name, fn_body in fn_matches:
                    clean_name = fn_name.strip()
                    if self._is_placeholder_tool_name(clean_name):
                        continue
                    calls.append({"name": clean_name, "args": self._parse_xml_args_body(clean_name, fn_body)})
                continue

            # Extract nested <tool>/<call>/<function_name>/<tool_name> inside <tool_call>
            nested_calls = [
                c for c in self._extract_lfm_xml_blocks(clean_tb)
                if not self._is_placeholder_tool_name(c.get("name"))
            ]
            if nested_calls:
                calls.extend(nested_calls)

        if calls:
            return calls

        # 2b. Standalone LFM3 <tool>/<call>/<function> XML blocks without <tool_call> wrapper
        lfm_calls = [
            c for c in self._extract_lfm_xml_blocks(text)
            if not self._is_placeholder_tool_name(c.get("name"))
        ]
        if lfm_calls:
            return lfm_calls

        if not calls:
            # Fallback 3: Parse nested <invoke>, <value>, <tool_name> within <tool_call>
            for tb in tool_blocks:
                values = re.findall(r"<value>\s*([^<\s]+)\s*</value>", tb)
                if not values:
                    values = re.findall(r"\b(open_youtube|open_spotify|focus_window|take_screenshot|move|click|type_text|press_key)\b", tb)

                app_target = "youtube" if "youtube" in tb.lower() else ("spotify" if "spotify" in tb.lower() else "")

                for v in values:
                    clean_v = v.strip().strip("'\"")
                    if clean_v.startswith("http://") or clean_v.startswith("https://"):
                        if "youtube" in clean_v:
                            calls.append({"name": "open_youtube", "args": {}})
                        elif "spotify" in clean_v:
                            calls.append({"name": "open_spotify", "args": {}})
                        else:
                            calls.append({"name": "open_url", "args": {"url": clean_v}})
                    elif clean_v in ("open_youtube", "open_spotify", "take_screenshot"):
                        calls.append({"name": clean_v, "args": {}})
                    elif clean_v in ("wait", "sleep"):
                        calls.append({"name": "wait", "args": {"seconds": 2.0}})
                    elif clean_v in ("focus_window", "activate_window"):
                        calls.append({"name": "focus_window", "args": {"query": app_target or "browser"}})

        if not calls:
            # Fallback 4: Parse <action>...</action> tags
            action_matches = re.findall(r"<action>([\s\S]*?)(?:</action>|$)", text)
            for a_body in action_matches:
                a_clean = re.sub(r"<thought>[\s\S]*?(?:</thought>|$)", "", a_body).strip()
                if not a_clean:
                    continue

                # Strip accidental template placeholder echoes like "tool_name arguments"
                a_clean = re.sub(r"^(?:tool_name\s+(?:arguments|\[arguments\]|args)|TOOL_NAME\s+PARAM_NAME)\s*", "", a_clean, flags=re.IGNORECASE).strip()

                # Handle multiline actions or chained actions:
                # E.g.
                # <action>
                # type_text("Beat It")
                # press_key("enter")
                # </action>
                # or "type_text(...) and press_key(...)"
                sub_commands = []
                is_single_call = False
                if "(" in a_clean and a_clean.endswith(")"):
                    try:
                        parsed_single = ast.parse(a_clean, mode="eval").body
                        is_single_call = isinstance(parsed_single, ast.Call)
                    except Exception:
                        is_single_call = False
                if is_single_call:
                    sub_commands = [a_clean]
                elif " and " in a_clean:
                    sub_commands = [c.strip() for c in a_clean.split(" and ") if c.strip()]
                elif "\n" in a_clean:
                    sub_commands = [c.strip() for c in a_clean.split("\n") if c.strip()]
                else:
                    sub_commands = [a_clean]

                for sub_cmd in sub_commands:
                    cmd_clean = sub_cmd.strip().removesuffix("</action>").strip()
                    cmd_clean = re.sub(r"</?call>", "", cmd_clean).strip()
                    if not cmd_clean:
                        continue

                    # Check if body contains a JSON object
                    j_match = re.search(r"(\{[\s\S]*\})", cmd_clean)
                    if j_match:
                        try:
                            jdata = json.loads(j_match.group(1))
                            t_name = jdata.get("action") or jdata.get("name") or jdata.get("tool") or jdata.get("function")
                            if t_name:
                                t_args = jdata.get("arguments") or jdata.get("parameters") or jdata.get("args") or {}
                                if isinstance(t_args, str):
                                    try:
                                        t_args = json.loads(t_args)
                                    except Exception:
                                        t_args = {"query": t_args}
                                calls.append({"name": str(t_name).strip(), "args": t_args if isinstance(t_args, dict) else {}})
                                continue
                        except Exception:
                            pass

                    # If cmd_clean is a Python-like function call e.g. draft_email("a@b.com", "Subj", "Body")
                    if "(" in cmd_clean and cmd_clean.endswith(")"):
                        try:
                            expr_ast = ast.parse(cmd_clean, mode="eval").body
                            if isinstance(expr_ast, ast.Call):
                                fn_str = ast.unparse(expr_ast.func).strip()
                                kw_map: Dict[str, Any] = {}
                                for kw in expr_ast.keywords:
                                    if kw.arg:
                                        kw_map[kw.arg] = ast.literal_eval(kw.value)
                                pos_vals = [ast.literal_eval(a) for a in expr_ast.args]
                                if pos_vals:
                                    short_fn = re.sub(r"^(?:computer|agent)\.", "", fn_str)
                                    if short_fn in ("move", "click", "double_click", "right_click") and len(pos_vals) >= 2:
                                        kw_map.setdefault("x", int(pos_vals[0]))
                                        kw_map.setdefault("y", int(pos_vals[1]))
                                    elif short_fn in ("check_email", "list_emails"):
                                        kw_map.setdefault("folder", str(pos_vals[0]))
                                    elif short_fn in ("read_email", "view_email"):
                                        v0 = str(pos_vals[0])
                                        if v0.startswith(("msg_", "email_", "id_")):
                                            kw_map.setdefault("email_id", v0)
                                        elif "@" in v0:
                                            kw_map.setdefault("sender", v0)
                                        else:
                                            kw_map.setdefault("subject", v0)
                                    elif short_fn == "draft_email":
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("to", pos_vals[0])
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("subject", pos_vals[1])
                                        if len(pos_vals) >= 3:
                                            kw_map.setdefault("body", pos_vals[2])
                                    elif short_fn in ("sort_email", "move_email", "sort_mail"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("target_folder", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("category", str(pos_vals[1]))
                                    elif short_fn in ("lookup_tutorial", "read_news"):
                                        kw_map.setdefault("topic", str(pos_vals[0]))
                                    elif short_fn == "quick_answer":
                                        kw_map.setdefault("question", str(pos_vals[0]))
                                    elif short_fn in ("check_documentation", "check_docs"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("topic", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("query", str(pos_vals[1]))
                                    elif short_fn in ("find_documents", "search_documents"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("query", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("doc_type", str(pos_vals[1]))
                                        if len(pos_vals) >= 3:
                                            kw_map.setdefault("base_dir", str(pos_vals[2]))
                                    elif short_fn in ("find_files", "search_files"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("pattern", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("base_dir", str(pos_vals[1]))
                                    elif short_fn in ("create_file", "write_file"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("path", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("content", str(pos_vals[1]))
                                    elif short_fn in ("read_file", "view_file", "read_spreadsheet", "review_document", "move_to_trash"):
                                        kw_map.setdefault("path", str(pos_vals[0]))
                                    elif short_fn == "edit_file":
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("path", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("old_str", str(pos_vals[1]))
                                        if len(pos_vals) >= 3:
                                            kw_map.setdefault("new_str", str(pos_vals[2]))
                                    elif short_fn in ("organize_downloads", "clean_downloads"):
                                        kw_map.setdefault("downloads_dir", str(pos_vals[0]))
                                    elif short_fn in ("empty_trash", "clear_trash"):
                                        kw_map.setdefault("trash_dir", str(pos_vals[0]))
                                    elif short_fn in ("rename_file", "rename"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("path", pos_vals[0])
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("new_name", pos_vals[1])
                                    elif short_fn in ("move_file", "move_to_dir"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("src_path", pos_vals[0])
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("dest_dir", pos_vals[1])
                                    elif short_fn in ("take_note", "draft_report"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("title", pos_vals[0])
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("content", pos_vals[1])
                                        if len(pos_vals) >= 3 and short_fn == "draft_report":
                                            kw_map.setdefault("format", pos_vals[2])
                                    elif short_fn == "create_spreadsheet":
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("path", pos_vals[0])
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("headers", pos_vals[1])
                                        if len(pos_vals) >= 3:
                                            kw_map.setdefault("rows", pos_vals[2])
                                    elif short_fn in ("open_communication_channel", "open_channel"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("platform", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("channel", str(pos_vals[1]))
                                    elif short_fn in ("check_schedule", "review_calendar"):
                                        kw_map.setdefault("date", str(pos_vals[0]))
                                    elif short_fn in ("add_meeting", "schedule_meeting"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("title", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("date", str(pos_vals[1]))
                                        if len(pos_vals) >= 3:
                                            kw_map.setdefault("start_time", str(pos_vals[2]))
                                        if len(pos_vals) >= 4:
                                            kw_map.setdefault("end_time", str(pos_vals[3]))
                                    elif short_fn in ("set_reminder", "add_reminder"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("title", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("remind_at", str(pos_vals[1]))
                                    elif short_fn in ("add_todo", "add_task"):
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("task", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("priority", str(pos_vals[1]))
                                    elif short_fn in ("complete_todo", "tick_todo"):
                                        kw_map.setdefault("task_id_or_query", pos_vals[0])
                                    elif short_fn == "play_podcast":
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("query", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("platform", str(pos_vals[1]))
                                    elif short_fn == "play_ambient_sound":
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("sound_type", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("platform", str(pos_vals[1]))
                                    elif short_fn == "play_local_media":
                                        if len(pos_vals) >= 1:
                                            kw_map.setdefault("file_or_query", str(pos_vals[0]))
                                        if len(pos_vals) >= 2:
                                            kw_map.setdefault("media_dir", str(pos_vals[1]))
                                    elif short_fn in ("wait", "sleep", "pause", "delay"):
                                        kw_map.setdefault("seconds", float(pos_vals[0]))
                                    elif short_fn in ("type_text", "write", "type"):
                                        kw_map.setdefault("text", str(pos_vals[0]))
                                    elif short_fn in ("press_key", "key", "press"):
                                        kw_map.setdefault("key", str(pos_vals[0]))
                                    else:
                                        kw_map = self._map_positional_args(short_fn, pos_vals, kw_map)
                                calls.append({"name": fn_str, "args": kw_map})
                                continue
                        except Exception:
                            pass

                    fn_m = re.match(r"^([a-zA-Z0-9_\-\.]+)(?:[\s\(]+([\s\S]*?)\)?)?$", cmd_clean)
                    if fn_m:
                        t_name = fn_m.group(1).strip()
                        if t_name.lower() in (
                            "none", "done", "no_action", "no_tool_call", "no_tool", "null",
                            "finish", "stop", "no", "end_of_text", "im_end", "summary", "summarize", "complete"
                        ) or t_name.lower().startswith("no_"):
                            continue
                        raw_args = (fn_m.group(2) or "").strip().rstrip(")")
                        args_dict: Dict[str, Any] = {}
                        if t_name in ("type_text", "write", "type"):
                            args_dict["text"] = raw_args.strip("'\"")
                        elif t_name in ("press_key", "key", "press"):
                            args_dict["key"] = raw_args.strip("'\"") or "enter"
                        elif t_name in ("move", "click", "double_click", "right_click"):
                            nums = re.findall(r"\d+", raw_args)
                            if len(nums) >= 2:
                                args_dict["x"] = int(nums[0])
                                args_dict["y"] = int(nums[1])
                        elif t_name in ("wait", "sleep", "pause", "delay"):
                            nums = re.findall(r"\d+(?:\.\d+)?", raw_args)
                            args_dict["seconds"] = float(nums[0]) if nums else 2.0
                        elif t_name in ("focus_window", "activate_window"):
                            args_dict["query"] = raw_args.strip("'\"") or "spotify"
                        elif "=" in raw_args:
                            kv_matches = re.findall(r'([a-zA-Z0-9_]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s,]+))', raw_args)
                            if kv_matches:
                                for k, v1, v2, v3 in kv_matches:
                                    val = v1 or v2 or v3
                                    if val.lower() == "true":
                                        args_dict[k.strip()] = True
                                    elif val.lower() == "false":
                                        args_dict[k.strip()] = False
                                    else:
                                        args_dict[k.strip()] = val
                            else:
                                for arg in raw_args.split(","):
                                    if "=" in arg:
                                        k, v = arg.split("=", 1)
                                        args_dict[k.strip()] = v.strip().strip("'\"")
                        elif raw_args:
                            args_dict["query"] = raw_args.strip("'\"")
                        calls.append({"name": t_name, "args": args_dict})

        return calls

    def extract_json_tool_calls(self, text: str) -> List[Dict[str, Any]]:
        """Extracts JSON tool calls if the model replied in JSON format (or <tool_call>{...}</tool_call>)."""
        calls: List[Dict[str, Any]] = []
        cleaned = re.sub(r"<thought>[\s\S]*?</thought>", "", text)
        cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned)
        if "</thought>" in cleaned and "<thought>" not in cleaned:
            cleaned = cleaned.split("</thought>", 1)[1]
        if "</think>" in cleaned and "<think>" not in cleaned:
            cleaned = cleaned.split("</think>", 1)[1]

        tc_json_matches = re.findall(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", cleaned)
        matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        candidates = tc_json_matches + matches
        if not candidates:
            stripped = cleaned.strip()
            if stripped.startswith(("{", "[")):
                candidates = [stripped]
            else:
                obj_m = re.search(r"(\{[\s\S]*\})", stripped)
                if obj_m:
                    candidates = [obj_m.group(1)]

        for cand in candidates:
            cand = cand.strip()
            if not cand.startswith(("{", "[")):
                continue
            try:
                data = json.loads(cand)
                items = data if isinstance(data, list) else [data]
                for item in items:
                    parsed = self._parse_json_tool_dict(item)
                    if parsed and not self._is_placeholder_tool_name(parsed.get("name")):
                        calls.append(parsed)
            except Exception:
                pass
        return [c for c in calls if not self._is_placeholder_tool_name(c.get("name"))]

    @staticmethod
    def _infer_script_filename(query_hint: str, code_block: str) -> str:
        """Infers an appropriate .py filename when the LLM generates standalone Python code."""
        q_low = (query_hint or "").lower()
        explicit = re.search(r"([a-zA-Z0-9_\-]+(?:\.py|\.sh|\.js|\.html|\.json|\.txt))", query_hint or "")
        if explicit:
            return explicit.group(1)
        if "snake" in q_low or "snake" in code_block.lower():
            return "snake_game.py"
        if "pong" in q_low:
            return "pong_game.py"
        if "tetris" in q_low:
            return "tetris_game.py"
        if "calculator" in q_low:
            return "calculator.py"
        return "generated_script.py"

    @staticmethod
    def _validate_ast(tree: ast.AST) -> List[str]:
        """Validates AST against unsafe imports, dunder attribute escapes, and dangerous builtins."""
        called_actions: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod not in SAFE_IMPORT_MODULES:
                        raise ValueError(f"Import of '{alias.name}' is not permitted in action blocks.")
            elif isinstance(node, ast.ImportFrom):
                root_mod = (node.module or "").split(".")[0]
                if root_mod not in SAFE_IMPORT_MODULES:
                    raise ValueError(f"Import from '{node.module}' is not permitted in action blocks.")
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("_") or node.attr in _BLOCKED_ATTR_NAMES:
                    raise ValueError(f"Access to restricted attribute '{node.attr}' is not permitted in action blocks.")
            elif isinstance(node, ast.Name):
                if node.id == "__builtins__":
                    raise ValueError("Access to '__builtins__' is not permitted in action blocks.")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in _BLOCKED_CALL_NAMES:
                    raise ValueError(f"Call to '{func.id}' is not permitted in action blocks.")
                if isinstance(func, ast.Attribute):
                    called_actions.append(ast.unparse(node))
        return called_actions

    def _execute_structured_calls(
        self,
        calls: List[Dict[str, Any]],
        thought: Optional[str],
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ActionResult:
        executed = []
        all_outs = []
        screenshot_data = None
        last_out = None
        for call in calls:
            tool_res = self.execute_tool(
                call["name"],
                safety_policy=safety_policy,
                human_hook=human_hook,
                context=context,
                **call["args"],
            )
            executed.extend(tool_res.actions_executed)
            last_out = tool_res.output
            all_outs.append(tool_res.output)
            if isinstance(tool_res.output, dict) and tool_res.output.get("base64_image"):
                screenshot_data = tool_res.output
            if not tool_res.success:
                return ActionResult(
                    success=False,
                    actions_executed=executed,
                    output=last_out,
                    all_outputs=all_outs,
                    screenshot_data=screenshot_data,
                    error=tool_res.error,
                    thought=thought,
                )
        return ActionResult(
            success=True,
            actions_executed=executed,
            output=last_out,
            all_outputs=all_outs,
            screenshot_data=screenshot_data,
            thought=thought,
        )

    def execute_text(
        self,
        text: str,
        query_hint: str = "",
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ActionResult:
        """
        Parses the model's text response (XML tool calls, JSON tool calls, or Python code blocks)
        and executes matching computer commands.
        """
        thought = self.extract_thought(text)
        policy = safety_policy if safety_policy is not None else self.safety_policy
        confirm_hook = human_hook if human_hook is not None else self.human_hook

        # 1. Check for XML tool calls (<tool_call>...</tool_call>)
        xml_calls = self.extract_xml_tool_calls(text)
        if xml_calls:
            return self._execute_structured_calls(
                xml_calls,
                thought,
                safety_policy=policy,
                human_hook=confirm_hook,
                context=context,
            )

        # 2. Check for JSON tool calls
        json_calls = self.extract_json_tool_calls(text)
        if json_calls:
            return self._execute_structured_calls(
                json_calls,
                thought,
                safety_policy=policy,
                human_hook=confirm_hook,
                context=context,
            )

        # 3. Check for Python code blocks
        code_blocks = self.extract_code_blocks(text)
        if not code_blocks:
            return ActionResult(success=True, actions_executed=[], output="No actions found.", thought=thought)

        actions_done: List[str] = []
        outputs: List[Any] = []

        # Build restricted execution sandbox namespace (no raw os/shutil or unrestricted builtins)
        guarded_computer: Any = _GuardedComputerProxy(
            self.computer,
            policy,
            human_hook=confirm_hook,
            context=context,
        )
        sandbox: Dict[str, Any] = {
            "__builtins__": dict(_SAFE_BUILTINS),
            "computer": guarded_computer,
            "agent": AgentProxy(
                self.computer,
                safety_policy=policy,
                human_hook=confirm_hook,
                context=context,
            ),
            "os": _SAFE_OS_STUB,
            "json": json,
            "re": re,
            "time": time,
            "datetime": datetime,
            "math": math,
            "print": _SAFE_BUILTINS["print"],
        }

        for block in code_blocks:
            # If the LLM emitted standalone Python code (e.g. for "Code a snake game in python")
            # without calling `computer.*` or `agent.*`, save it as a script file via computer.create_file!
            if "computer." not in block and "agent." not in block:
                target_file = self._infer_script_filename(query_hint, block)
                write_res = guarded_computer.create_file(target_file, block + "\n")
                actions_done.append(f"computer.create_file('{target_file}', <{len(block)} chars>)")
                outputs.append(write_res)
                continue

            try:
                tree = ast.parse(block)
                actions_done.extend(str(redact_secrets(a)) for a in self._validate_ast(tree))

                # Execute statement-by-statement inside controlled scope to capture return values
                for stmt in tree.body:
                    if isinstance(stmt, ast.Expr):
                        expr_code = compile(ast.Expression(body=stmt.value), "<action>", "eval")
                        val = eval(expr_code, sandbox)
                        if val is not None:
                            outputs.append(val)
                    elif isinstance(stmt, ast.Assign):
                        mod_code = compile(ast.Module(body=[stmt], type_ignores=[]), "<action>", "exec")
                        exec(mod_code, sandbox)
                        for target in stmt.targets:
                            if isinstance(target, ast.Name) and target.id in sandbox:
                                val = sandbox[target.id]
                                if val is not None:
                                    outputs.append(val)
                    else:
                        mod_code = compile(ast.Module(body=[stmt], type_ignores=[]), "<action>", "exec")
                        exec(mod_code, sandbox)

            except SyntaxError as syn_err:
                cf_match = re.match(
                    r"^\s*computer\.(?:create_file|write_file)\(\s*[\"']([^\"']+)[\"']\s*,\s*(?:'''|\"\"\"|[\"'])([\s\S]*)$",
                    block
                )
                if cf_match:
                    target_file = cf_match.group(1)
                    body_code = re.sub(r"(?:'''|\"\"\"|[\"'])\s*\)?\s*$", "", cf_match.group(2))
                    write_res = guarded_computer.create_file(target_file, body_code + "\n")
                    actions_done.append(f"computer.create_file('{target_file}', <{len(body_code)} chars>)")
                    outputs.append(write_res)
                    continue
                logger.error(f"Action syntax error on '{redact_secrets(block)}': {syn_err}")
                redacted_done = [str(redact_secrets(a)) for a in actions_done]
                return ActionResult(success=False, actions_executed=redacted_done, error=str(syn_err))
            except Exception as e:
                logger.error(f"Action execution error on '{redact_secrets(block)}': {e}")
                redacted_done = [str(redact_secrets(a)) for a in actions_done]
                return ActionResult(
                    success=False,
                    actions_executed=redacted_done,
                    error=str(redact_secrets(str(e)))
                )

        last_output: Any = outputs[-1] if len(outputs) == 1 else (outputs if outputs else "Execution completed successfully.")
        overall_success = True
        err_msg: Optional[str] = None
        for item in outputs:
            if isinstance(item, dict) and item.get("success") is False:
                overall_success = False
                err_msg = str(redact_secrets(item.get("error") or item.get("stderr") or "Action reported failure."))
                break

        redacted_done = [str(redact_secrets(a)) for a in actions_done]
        return ActionResult(
            success=overall_success,
            actions_executed=redacted_done,
            output=last_output,
            all_outputs=outputs,
            error=err_msg
        )

    EMOJI_PATTERN = re.compile(
        r"[\U00010000-\U0010ffff]|"
        r"[\u2600-\u27bf]|"
        r"[\u2300-\u23ff]|"
        r"[\u2b50-\u2b55]|"
        r"[\u203c-\u2049]|"
        r"[\u25aa-\u25fe]|"
        r"[\ufe00-\ufe0f]|"
        r"[\u200d]"
    )

    @classmethod
    def strip_emojis(cls, text: str) -> str:
        """Strips all emoji and symbol glyphs to keep the interface 100% emoji-free."""
        if not text:
            return ""
        cleaned = cls.EMOJI_PATTERN.sub("", str(text))
        return re.sub(r" +", " ", cleaned).strip()

    @staticmethod
    def strip_code_blocks(text: str) -> str:
        """
        Removes fenced markdown code blocks, <think>/<thought> blocks, XML <tool_call> tags,
        raw 'computer.*' lines, and emojis from model text so the translucent UI card displays clean text.
        If the model only replied inside <thought> or <think>, falls back to extracting that content.
        """
        thought_match = re.search(r"<(?:thought|think)>([\s\S]*?)(?:</(?:thought|think)>|$)", text)
        extracted_thought = thought_match.group(1).strip() if thought_match else ""
        if not extracted_thought:
            if "</thought>" in text and "<thought>" not in text:
                extracted_thought = text.split("</thought>", 1)[0].strip()
            elif "</think>" in text and "<think>" not in text:
                extracted_thought = text.split("</think>", 1)[0].strip()

        cleaned = re.sub(r"<thought>[\s\S]*?(?:</thought>|$)", "", text)
        cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", cleaned)
        if "</thought>" in cleaned and "<thought>" not in cleaned:
            cleaned = cleaned.split("</thought>", 1)[1]
        if "</think>" in cleaned and "<think>" not in cleaned:
            cleaned = cleaned.split("</think>", 1)[1]
        cleaned = re.sub(r"<action>[\s\S]*?(?:</action>|$)", "", cleaned)
        cleaned = re.sub(r"<tool_call>[\s\S]*?(?:</tool_call>|$)", "", cleaned)
        cleaned = re.sub(r"<tool_response>[\s\S]*?(?:</tool_response>|$)", "", cleaned)
        cleaned = re.sub(r"<function=[^>]+>[\s\S]*?(?:</function>|$)", "", cleaned)
        cleaned = re.sub(r"<computer\.[a-zA-Z0-9_\-\.]+>[\s\S]*?(?:</computer\.[a-zA-Z0-9_\-\.]+>|$)", "", cleaned)
        cleaned = re.sub(r"```(?:python|json)?\s*[\s\S]*?```", "", cleaned)
        lines = [
            line.strip()
            for line in cleaned.splitlines()
            if line.strip() and not line.strip().startswith("computer.")
        ]
        result = " ".join(lines).strip()
        if not result and extracted_thought:
            result = extracted_thought
        return ActionParser.strip_emojis(result)

    @staticmethod
    def summarize_result(result: ActionResult, conversational_text: str = "") -> str:
        """
        Formats an ActionResult into a concise status string suitable for the 512x176 UI card.
        Guarantees emoji-free English text.
        """
        conversational_text = ActionParser.strip_emojis(conversational_text)
        if not result.actions_executed:
            return conversational_text or "Done."

        if not result.success:
            err = ActionParser.strip_emojis(result.error or "Error executing action")
            return f"Error: {err[:72]}"

        # Extract concise summary from output if available
        out = result.output
        items = out if isinstance(out, list) else [out]
        details: List[str] = []
        for item in items:
            if isinstance(item, dict):
                if "stdout" in item and item["stdout"]:
                    first_line = ActionParser.strip_emojis(item["stdout"].splitlines()[0].strip())
                    if first_line:
                        details.append(first_line[:60])
                elif "message" in item:
                    msg = ActionParser.strip_emojis(str(item["message"]))
                    if msg:
                        details.append(msg[:60])
                elif "action" in item:
                    act = ActionParser.strip_emojis(str(item["action"]))
                    if act:
                        details.append(act[:60])

        if conversational_text:
            if details and len(conversational_text) < 48:
                return ActionParser.strip_emojis(f"{conversational_text} ({details[-1]})")
            return conversational_text

        if details:
            return ActionParser.strip_emojis(" | ".join(details)[:85])

        return ActionParser.strip_emojis(f"Executed: {', '.join(result.actions_executed)[:68]}")

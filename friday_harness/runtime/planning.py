"""Docked-only planning and deterministic tool selection. No tool execution here."""
from __future__ import annotations

import re
from typing import Sequence

from friday_bridge.omni_adapter import TurnInputs

from .docked_plan import PLAN_CATEGORY, PLAN_GRAMMAR, PLAN_PROMPT, planner_messages


def needs_plan(text: str) -> bool:
    """Avoid an extra inference on replies and recognizable single actions."""
    return bool(re.search(
        r"\b(?:then|afterwards|followed by|luego|después)\b|"
        r"\b(?:and|y)\s+(?:summarize|save|write|read|compare|open|play|search|find|create|"
        r"edit|run|send|resume|guarda|abre|busca|reproduce)\b|"
        r"\b(?:play|reproduce|pon)\b.+\b(?:on|in|en)\s+(?:spotify|youtube)\b",
        text, re.I,
    ))


def plan_inputs(request: str) -> TurnInputs:
    # Validate before rendering. The connector passes already formatted ChatML through.
    planner_messages(request, [])
    prompt = (
        f"<|startoftext|><|im_start|>system\n{PLAN_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    return TurnInputs(
        text=prompt, system_prompt=PLAN_PROMPT, grammar=PLAN_GRAMMAR,
        temperature=0, max_new_tokens=96, request_speech_out=False,
        metadata={"context_mode": "docked", "phase": PLAN_CATEGORY, "selected_tools": []},
    )


TOOLS = {
    "desktop": {
        "open_app", "open_url", "focus_window", "take_screenshot", "click", "double_click",
        "right_click", "drag", "scroll", "hotkey", "press_key", "type_text", "wait",
    },
    "workspace": {
        "read_file", "open_file", "write_file", "edit_file", "move_file", "move_to_trash",
        "find_files", "search_text", "local_doc_search", "bash",
    },
    "research": {
        "search", "web_search", "get_web_content", "fetch_page", "local_doc_search", "memory_search",
    },
}


def route(goal: str, available: Sequence[str]) -> tuple[str, list[str]]:
    if re.search(r"\b(write|save|edit|move|delete|read|file|code|script|tests?|guarda|lee|archivo)\b"
                 r"|^open .+\.\w{1,8}$", goal, re.I):
        profile = "workspace"
    elif re.search(r"\b(search|web|research|summari[sz]e|compare|forecast|busca|resume|investiga)\b", goal, re.I):
        profile = "research"
    else:
        profile = "desktop"
    names = [n for n in available if n in TOOLS[profile] or n.startswith("mcp__")]
    return profile, names


def satisfies(goal: str, tool: str, args: dict) -> bool:
    """Only advance atomic prerequisites on a matching verified capability."""
    verbs = {
        "open_app": "open|launch|start|abre", "open_file": "open|abre", "open_url": "open|visit|abre",
        "focus_window": "focus|switch", "read_file": "read|load|lee",
        "write_file": "write|save|create|guarda", "edit_file": "edit|update|modify",
        "find_files": "find|locate|list", "get_web_content": "fetch|read|visit",
        "fetch_page": "fetch|read|visit", "local_doc_search": "find|search|look",
        "search": "search|find|look|research|busca", "web_search": "search|find|look|research|busca",
        "bash": "run|execute|test",
    }
    if tool not in verbs or not re.match(rf"(?:{verbs[tool]})\b", goal.lstrip("/"), re.I):
        return False
    if tool == "open_app":
        target = str(args.get("app_name", "")).strip().casefold()
        return bool(target and re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", goal.casefold()))
    if tool in {"read_file", "write_file", "open_file", "edit_file"}:
        files = re.findall(r"[\w-]+\.[a-zA-Z0-9]{1,8}\b", goal)
        path = str(args.get("path") or args.get("file_path") or "")
        return not files or path.replace("\\", "/").split("/")[-1] in files
    return True

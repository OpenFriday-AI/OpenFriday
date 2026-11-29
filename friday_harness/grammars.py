"""Constrained decoding schemas and GBNF grammars for llama-server.

Provides:
- ``PLANNER_JSON_SCHEMA`` and ``build_planner_json_schema(roles)`` for strict
  JSON Schema constrained planning output.
- ``build_xml_tool_grammar(allowed_tools)`` for llama.cpp GBNF constrained
  decoding of either plain text or a ``<tool_call>`` XML block calling one of
  the allowed tools.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Tuple

DEFAULT_PLANNER_ROLES: Tuple[str, ...] = (
    "workspace",
    "web",
    "personal",
    "media",
    "gui",
)

_TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")


def build_planner_json_schema(
    roles: Sequence[str] = DEFAULT_PLANNER_ROLES,
    *,
    min_items: int = 1,
    max_items: int = 6,
) -> Dict[str, Any]:
    """Build a JSON Schema constraining TaskPlanner output to valid step lists.

    Parameters
    ----------
    roles:
        Allowed canonical role identifiers for ``steps[].role``. Empty or
        whitespace-only entries are ignored; if none remain, falls back to
        ``DEFAULT_PLANNER_ROLES``.
    min_items:
        Minimum number of plan steps required (default: 1).
    max_items:
        Maximum number of plan steps permitted (default: 6).
    """
    cleaned_roles: List[str] = []
    seen = set()
    for role in roles:
        if not isinstance(role, str):
            continue
        norm = role.strip()
        if norm and norm not in seen:
            seen.add(norm)
            cleaned_roles.append(norm)

    if not cleaned_roles:
        cleaned_roles = list(DEFAULT_PLANNER_ROLES)

    return {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "minItems": min_items,
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "role": {"type": "string", "enum": cleaned_roles},
                        "verification": {"type": "string"},
                    },
                    "required": ["title", "description", "role"],
                },
            }
        },
        "required": ["steps"],
    }


PLANNER_JSON_SCHEMA: Dict[str, Any] = build_planner_json_schema(DEFAULT_PLANNER_ROLES)


def _sanitize_tool_names(allowed_tools: Sequence[str]) -> List[str]:
    """Return deduplicated, GBNF-safe tool names preserving input order."""
    sanitized: List[str] = []
    seen = set()
    for tool in allowed_tools:
        if not isinstance(tool, str):
            continue
        name = tool.strip()
        if not name or name in seen:
            continue
        if not _TOOL_NAME_RE.match(name):
            continue
        seen.add(name)
        sanitized.append(name)
    return sanitized


def _gbnf_escape_literal(value: str) -> str:
    """Escape a string for inclusion inside a double-quoted GBNF literal."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_xml_tool_grammar(allowed_tools: Sequence[str]) -> str:
    """Generate a llama.cpp GBNF grammar for plain text or an allowed XML tool call.

    Constrains assistant output (with an optional ``<think>`` / ``<thought>``
    prefix) to either:
    - Plain text (containing no ``<`` tag opener), OR
    - A valid ``<tool_call>`` XML block calling one of ``allowed_tools``:
      ``<tool_call>\\n<function=ALLOWED_TOOL>\\n(<parameter=...>...</parameter>\\n)*</function>\\n</tool_call>``

    If ``allowed_tools`` is empty (or contains no valid tool identifiers), the
    returned grammar cleanly constrains output to plain text only.
    """
    tools = _sanitize_tool_names(allowed_tools)

    common_rules = [
        'thought-prefix ::= ("<think>" thought-body "</think>" ws '
        '| "<thought>" thought-body "</thought>" ws '
        '| thought-body "</thought>" ws)',
        "thought-body ::= [^<]*",
        "plain-text ::= [^<]+",
        r"ws ::= [ \t\r\n]*",
    ]

    if not tools:
        return "\n".join(["root ::= thought-prefix? plain-text", *common_rules]) + "\n"

    tool_alts = " | ".join(f'"{_gbnf_escape_literal(t)}"' for t in tools)
    rules = [
        "root ::= thought-prefix? (tool-call | plain-text)",
        *common_rules,
        'tool-call ::= "<tool_call>\\n<function=" allowed-tool ">\\n" param-list "</function>\\n</tool_call>"',
        f"allowed-tool ::= {tool_alts}",
        "param-list ::= param*",
        'param ::= "<parameter=" param-name ">" param-value "</parameter>\\n"',
        "param-name ::= [a-zA-Z_][a-zA-Z0-9_-]*",
        'param-value ::= ([^<] | "<" [^/])*',
    ]
    return "\n".join(rules) + "\n"

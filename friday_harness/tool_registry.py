"""
Friday Harness - Core Toolset, Unified ToolRegistry & MCP Adapter Foundation
============================================================================
Provides a single source of truth for:
- Friday's trimmed Core Release Toolset (14 local/web/OS tools + 10 GUI tools)
- Full legacy toolset profile (for v1 benchmark and backward compatibility)
- Dynamic registration, schema normalization, argument validation, and
  fail-closed RiskTier classification for external MCP server tools.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

from .safety import RiskTier


_CORE_TOOL_SCHEMAS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "bash",
        "description": "Executes a shell command in the system terminal (bash, zsh, powershell).",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command to run"}},
            "required": ["command"],
        },
    },
    {
        "name": "click",
        "description": "Clicks or presses/releases a mouse button at the specified normalized screen coordinate.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized X coordinate (0-1000, left to right)"},
                "y": {"type": "integer", "description": "Normalized Y coordinate (0-1000, top to bottom)"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "clicks": {"type": "integer", "default": 1, "description": "Number of clicks (1 or 2)"},
                "action": {"type": "string", "enum": ["click", "down", "up"], "default": "click"},
                "modifier": {"type": "string", "enum": ["none", "shift", "ctrl", "alt", "cmd"], "default": "none"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "double_click",
        "description": "Double-clicks at the specified screen coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized X coordinate (0-1000, left to right)"},
                "y": {"type": "integer", "description": "Normalized Y coordinate (0-1000, top to bottom)"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "drag",
        "description": "Drags the mouse cursor from (from_x, from_y) to (to_x, to_y) in normalized 0-1000 screen coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "from_x": {"type": "integer", "description": "Normalized start X coordinate (0-1000, left to right)"},
                "from_y": {"type": "integer", "description": "Normalized start Y coordinate (0-1000, top to bottom)"},
                "to_x": {"type": "integer", "description": "Normalized target X coordinate (0-1000, left to right)"},
                "to_y": {"type": "integer", "description": "Normalized target Y coordinate (0-1000, top to bottom)"},
                "button": {"type": "string", "enum": ["left", "right", "middle"], "default": "left"},
                "modifier": {"type": "string", "enum": ["none", "shift", "ctrl", "alt", "cmd"], "default": "none"},
            },
            "required": ["from_x", "from_y", "to_x", "to_y"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replaces exact occurrences of old text with new text in a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to file"},
                "old_str": {"type": "string", "description": "Target text to be replaced"},
                "new_str": {"type": "string", "description": "Replacement text"},
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
    {
        "name": "find_files",
        "description": "Finds files matching a glob pattern sorted by most recently modified.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "default": "*"},
                "base_dir": {"type": "string"},
                "max_results": {"type": "integer", "default": 10},
            },
        },
    },
    {
        "name": "focus_window",
        "description": "Focuses an open desktop application window matching the query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "get_web_content",
        "description": "Fetches readable text content from a web URL.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "hotkey",
        "description": "Presses a keyboard shortcut combination such as ctrl+s.",
        "parameters": {
            "type": "object",
            "properties": {
                "keys": {"type": "string", "description": "Key combination separated by +, e.g. ctrl+s"}
            },
            "required": ["keys"],
        },
    },
    {
        "name": "move_file",
        "description": "Moves a file to a structured target directory.",
        "parameters": {
            "type": "object",
            "properties": {"src_path": {"type": "string"}, "dest_dir": {"type": "string"}},
            "required": ["src_path", "dest_dir"],
        },
    },
    {
        "name": "move_to_trash",
        "description": "Moves a file to the OS Trash non-destructively.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "trash_dir": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "open_app",
        "description": "Launches a desktop application or opens a URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "app_name": {"type": "string", "description": "Application name or URL (e.g. spotify, chrome)"}
            },
            "required": ["app_name"],
        },
    },
    {
        "name": "open_file",
        "description": "Opens a local file in its desktop application.",
        "parameters": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "app": {"type": "string", "default": "auto"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "open_url",
        "description": "Opens a URL in the desktop web browser.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "press_key",
        "description": "Presses a single key (enter, esc, tab) or a '+'-joined shortcut combo (ctrl+s, alt+tab).",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Key name or '+'-joined shortcut combo (e.g. enter, esc, ctrl+s)",
                }
            },
            "required": ["key"],
        },
    },
    {
        "name": "read_file",
        "description": "Reads contents of a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Path to file to read"}},
            "required": ["path"],
        },
    },
    {
        "name": "right_click",
        "description": "Right-clicks at the specified screen coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized X coordinate (0-1000, left to right)"},
                "y": {"type": "integer", "description": "Normalized Y coordinate (0-1000, top to bottom)"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "scroll",
        "description": "Scrolls vertically or horizontally at an optional normalized (x, y) target.",
        "parameters": {
            "type": "object",
            "properties": {
                "clicks": {"type": "integer", "default": 0, "description": "Vertical wheel clicks (negative down, positive up)"},
                "x": {"type": "integer", "description": "Optional normalized X coordinate (0-1000)"},
                "y": {"type": "integer", "description": "Optional normalized Y coordinate (0-1000)"},
                "dx": {"type": "integer", "default": 0, "description": "Horizontal scroll delta (negative left, positive right)"},
                "dy": {"type": "integer", "default": 0, "description": "Vertical scroll delta (negative down, positive up)"},
                "axis": {"type": "string", "enum": ["vertical", "horizontal"], "default": "vertical"},
            },
        },
    },
    {
        "name": "search",
        "description": "Performs a web search via the browser controller.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_text",
        "description": "Searches text or regex matches inside files under a directory, skipping binary and VCS directories.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Text or regex pattern to search for"},
                "path": {"type": "string", "default": ".", "description": "File or directory to search"},
                "file_pattern": {"type": "string", "default": "*", "description": "Filename glob filter, e.g. *.py"},
                "regex": {"type": "boolean", "default": False},
                "case_sensitive": {"type": "boolean", "default": False},
                "max_results": {"type": "integer", "default": 25},
            },
            "required": ["query"],
        },
    },
    {
        "name": "take_screenshot",
        "description": "Captures a screenshot of the active desktop canvas.",
        "parameters": {
            "type": "object",
            "properties": {"save_path": {"type": "string"}},
        },
    },
    {
        "name": "type_text",
        "description": "Types text into the active field.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Text to type"}},
            "required": ["text"],
        },
    },
    {
        "name": "wait",
        "description": "Waits up to the specified seconds or until a visual/speech trigger fires, then re-observes.",
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {"type": "number", "default": 0.5},
                "until": {"type": "string", "enum": ["timeout", "change", "speech"], "default": "timeout"},
            },
        },
    },
    {
        "name": "write_file",
        "description": "Writes text content to a file, creating or overwriting it.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Target file path"},
                "content": {"type": "string", "description": "Text content to write"},
            },
            "required": ["path", "content"],
        },
    },
)


# ---------------------------------------------------------------------------
# Core Release Toolset (orthogonal local primitives; SaaS deferred to MCP)
# ---------------------------------------------------------------------------

CORE_FILE_TOOLS: Tuple[str, ...] = (
    "find_files",
    "search_text",
    "read_file",
    "write_file",
    "edit_file",
    "move_file",
    "move_to_trash",
    "open_file",
)

CORE_EXECUTION_TOOLS: Tuple[str, ...] = (
    "bash",
)

CORE_WEB_OS_TOOLS: Tuple[str, ...] = (
    "search",
    "get_web_content",
    "open_url",
    "open_app",
    "focus_window",
)

CORE_GUI_TOOLS: Tuple[str, ...] = (
    "take_screenshot",
    "click",
    "double_click",
    "right_click",
    "type_text",
    "press_key",
    "hotkey",
    "scroll",
    "drag",
    "wait",
)

CORE_NON_GUI_TOOLS: Tuple[str, ...] = (
    CORE_FILE_TOOLS + CORE_EXECUTION_TOOLS + CORE_WEB_OS_TOOLS
)

CORE_TOOL_NAMES: Tuple[str, ...] = CORE_NON_GUI_TOOLS + CORE_GUI_TOOLS

# ---------------------------------------------------------------------------
# Friday Mode (Detached Live Skydive-Style Human I/O, Guidance & Stream Flow)
# ---------------------------------------------------------------------------

FRIDAY_MODE_EXTRA_TOOL_SCHEMAS: Tuple[Dict[str, Any], ...] = (
    {
        "name": "delegate_docked",
        "description": "Delegates multi-step file, web, terminal, or MCP orchestration work asynchronously to Docked Mode.",
        "parameters": {
            "type": "object",
            "properties": {
                "goal": {"type": "string", "description": "Concise task specification for Docked Mode"},
                "wait": {"type": "boolean", "default": False, "description": "Wait for result before continuing"},
            },
            "required": ["goal"],
        },
    },
    {
        "name": "draw_overlay",
        "description": "Draws temporary click-through vector annotations or keyframe animations on the desktop HUD in 0-1000 coordinates.",
        "parameters": {
            "type": "object",
            "properties": {
                "primitives": {
                    "type": "array",
                    "description": "List of vector primitives (path, circle, rect, arrow, text) in 0-1000 coordinates",
                    "items": {"type": "object"},
                },
                "frames": {
                    "type": "array",
                    "description": "Optional animation keyframes; each frame is an array of vector primitives",
                    "items": {"type": "array", "items": {"type": "object"}},
                },
                "fps": {"type": "number", "default": 4.0, "description": "Animation playback rate (1-15 fps)"},
                "ttl_ms": {"type": "integer", "default": 3000, "description": "Overlay lifetime in milliseconds"},
                "clear": {"type": "boolean", "default": False, "description": "Clear existing overlay drawings first"},
            },
        },
    },
    {
        "name": "inspect_region",
        "description": "Captures a lossless native-resolution zoom crop around normalized (x, y) for dense UI inspection.",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized center X coordinate (0-1000, left to right)"},
                "y": {"type": "integer", "description": "Normalized center Y coordinate (0-1000, top to bottom)"},
                "radius": {"type": "integer", "default": 160, "description": "Normalized half-width crop radius (40-400)"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "key_hold",
        "description": "Holds a keyboard key down for duration_ms milliseconds and then releases it.",
        "parameters": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "Key name to hold (e.g. w, space, shift)"},
                "duration_ms": {"type": "integer", "default": 300, "description": "Hold duration in milliseconds (50-5000)"},
            },
            "required": ["key"],
        },
    },
    {
        "name": "move_mouse",
        "description": "Moves the mouse cursor to normalized (x, y) without clicking (for hover tooltips, menus, handles).",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Normalized X coordinate (0-1000, left to right)"},
                "y": {"type": "integer", "description": "Normalized Y coordinate (0-1000, top to bottom)"},
            },
            "required": ["x", "y"],
        },
    },
)

FRIDAY_MODE_TOOL_NAMES: Tuple[str, ...] = (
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
)

_CORE_CATEGORY_BY_NAME: Dict[str, str] = {
    **{t: "files" for t in CORE_FILE_TOOLS},
    **{t: "execution" for t in CORE_EXECUTION_TOOLS},
    **{t: "web" for t in ("search", "get_web_content", "open_url")},
    **{t: "os" for t in ("open_app", "focus_window")},
    **{t: "gui" for t in CORE_GUI_TOOLS},
    "move_mouse": "gui",
    "key_hold": "gui",
    "inspect_region": "gui",
    "draw_overlay": "gui",
    "delegate_docked": "orchestration",
}

_BUILTIN_RISK_TIERS: Dict[str, RiskTier] = {
    "find_files": RiskTier.READ_ONLY,
    "search_text": RiskTier.READ_ONLY,
    "read_file": RiskTier.READ_ONLY,
    "search": RiskTier.READ_ONLY,
    "get_web_content": RiskTier.READ_ONLY,
    "take_screenshot": RiskTier.READ_ONLY,
    "wait": RiskTier.READ_ONLY,
    "inspect_region": RiskTier.READ_ONLY,
    "draw_overlay": RiskTier.READ_ONLY,
    "delegate_docked": RiskTier.READ_ONLY,
    "write_file": RiskTier.LOCAL_MUTATION,
    "edit_file": RiskTier.LOCAL_MUTATION,
    "move_file": RiskTier.LOCAL_MUTATION,
    "move_to_trash": RiskTier.LOCAL_MUTATION,
    "open_file": RiskTier.LOCAL_MUTATION,
    "open_url": RiskTier.LOCAL_MUTATION,
    "open_app": RiskTier.LOCAL_MUTATION,
    "focus_window": RiskTier.LOCAL_MUTATION,
    "click": RiskTier.LOCAL_MUTATION,
    "double_click": RiskTier.LOCAL_MUTATION,
    "right_click": RiskTier.LOCAL_MUTATION,
    "move_mouse": RiskTier.LOCAL_MUTATION,
    "type_text": RiskTier.LOCAL_MUTATION,
    "press_key": RiskTier.LOCAL_MUTATION,
    "key_hold": RiskTier.LOCAL_MUTATION,
    "hotkey": RiskTier.LOCAL_MUTATION,
    "scroll": RiskTier.LOCAL_MUTATION,
    "drag": RiskTier.LOCAL_MUTATION,
    "bash": RiskTier.LOCAL_MUTATION,
}

_SAFE_IDENT_RE = re.compile(r"[^a-z0-9_]+")


def sanitize_mcp_identifier(value: str) -> str:
    """Normalizes an MCP server or tool name into a safe LFM3 XML function identifier."""
    cleaned = _SAFE_IDENT_RE.sub("_", str(value or "").strip().lower()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid MCP identifier: {value!r}")
    return cleaned


def mcp_tool_name(server_name: str, raw_tool_name: str) -> str:
    """Constructs the canonical namespaced tool name `mcp__<server>__<tool>`."""
    return f"mcp__{sanitize_mcp_identifier(server_name)}__{sanitize_mcp_identifier(raw_tool_name)}"


@dataclass(frozen=True)
class MCPServerConfig:
    """Declarative configuration for an external MCP server (stdio or HTTP/SSE)."""

    name: str
    transport: str = "stdio"  # "stdio" | "streamable_http" | "sse"
    command: Optional[str] = None
    args: Tuple[str, ...] = ()
    url: Optional[str] = None
    env: Dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    timeout_sec: float = 30.0
    allowed_tools: Optional[Tuple[str, ...]] = None
    read_only_tools: Tuple[str, ...] = ()


class MCPClientProtocol(Protocol):
    """Minimal transport interface that future stdio/HTTP MCP clients implement."""

    def list_tools(self) -> List[Dict[str, Any]]:
        """Returns raw MCP tool descriptors (`name`, `description`, `inputSchema`, optional `annotations`)."""
        ...

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Invokes a remote MCP tool by its un-namespaced name and returns its result."""
        ...


@dataclass(frozen=True)
class ToolSpec:
    """Canonical definition of a built-in or MCP-registered Friday tool."""

    name: str
    description: str
    parameters: Dict[str, Any]
    category: str = "general"
    risk_tier: RiskTier = RiskTier.LOCAL_MUTATION
    source: str = "builtin"
    handler: Optional[Callable[..., Any]] = None
    example: Optional[str] = None
    raw_name: Optional[str] = None  # Original un-namespaced name for MCP tools

    def to_schema(self) -> Dict[str, Any]:
        """Returns the LFM3-native tool schema dict used inside `<tools>...</tools>`."""
        entry: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }
        if self.example:
            entry["example"] = self.example
        return entry

    def validate_args(self, args: Dict[str, Any]) -> Optional[str]:
        """Validates argument names against `parameters`. Returns an error string or None."""
        if not isinstance(args, dict):
            return f"Tool '{self.name}' expects a dict of arguments."
        params = self.parameters or {}
        required = set(params.get("required") or [])
        props = params.get("properties")
        missing = sorted(required - set(args.keys()))
        if missing:
            return f"Tool '{self.name}' missing required parameter(s): {', '.join(missing)}"
        if isinstance(props, dict) and params.get("additionalProperties", False) is False:
            unknown = sorted(set(args.keys()) - set(props.keys()))
            if unknown:
                return f"Tool '{self.name}' received unknown parameter(s): {', '.join(unknown)}"
        return None


def _normalize_parameters_schema(raw_schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Ensures every tool parameter schema is a valid JSON Schema object."""
    if not isinstance(raw_schema, dict) or not raw_schema:
        return {"type": "object", "properties": {}}
    if raw_schema.get("type") == "object" or "properties" in raw_schema:
        out = dict(raw_schema)
        out.setdefault("type", "object")
        out.setdefault("properties", {})
        return out
    return {"type": "object", "properties": dict(raw_schema)}


class ToolRegistry:
    """
    Unified registry for Friday's built-in tools and dynamically attached MCP tools.

    Profiles:
    - `"core"`: Trimmed 24-tool local release surface (14 non-GUI + 10 GUI) for Docked Mode.
    - `"friday_mode"`: Lean 7-tool pure desktop human-I/O & guidance surface for Friday Mode.
    """

    def __init__(self, *, profile: str = "core") -> None:
        if profile not in ("core", "friday_mode"):
            raise ValueError(
                f"Unsupported tool profile: {profile!r}. Expected 'core' or 'friday_mode'."
            )
        self.profile = profile
        self._tools: Dict[str, ToolSpec] = {}
        self._mcp_servers: Dict[str, List[str]] = {}
        self._load_builtins(profile)

    def _load_builtins(self, profile: str) -> None:
        raw_schemas = {
            entry["name"]: entry
            for entry in (*_CORE_TOOL_SCHEMAS, *FRIDAY_MODE_EXTRA_TOOL_SCHEMAS)
        }
        names = FRIDAY_MODE_TOOL_NAMES if profile == "friday_mode" else CORE_TOOL_NAMES
        for name in names:
            entry = raw_schemas.get(name)
            if entry is None:
                continue
            self._tools[name] = ToolSpec(
                name=name,
                description=str(entry.get("description") or f"Execute {name}."),
                parameters=_normalize_parameters_schema(entry.get("parameters")),
                category=_CORE_CATEGORY_BY_NAME.get(name, "general"),
                risk_tier=_BUILTIN_RISK_TIERS.get(name, RiskTier.LOCAL_MUTATION),
                source="builtin",
                example=entry.get("example"),
            )

    def register(self, spec: ToolSpec, *, replace: bool = False) -> None:
        if spec.name in self._tools and not replace:
            raise ValueError(f"Tool '{spec.name}' is already registered.")
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def list_specs(
        self,
        *,
        category: Optional[str] = None,
        include_gui: bool = True,
        source_prefix: Optional[str] = None,
    ) -> List[ToolSpec]:
        specs: List[ToolSpec] = []
        for name in sorted(self._tools):
            spec = self._tools[name]
            if not include_gui and spec.category == "gui":
                continue
            if category is not None and spec.category != category:
                continue
            if source_prefix is not None and not spec.source.startswith(source_prefix):
                continue
            specs.append(spec)
        return specs

    def list_names(
        self,
        *,
        category: Optional[str] = None,
        include_gui: bool = True,
        source_prefix: Optional[str] = None,
    ) -> List[str]:
        return [
            spec.name
            for spec in self.list_specs(
                category=category,
                include_gui=include_gui,
                source_prefix=source_prefix,
            )
        ]

    def get_schemas(
        self,
        names: Optional[Iterable[str]] = None,
        *,
        include_gui: bool = True,
    ) -> List[Dict[str, Any]]:
        if names is None:
            return [spec.to_schema() for spec in self.list_specs(include_gui=include_gui)]
        selected: List[Dict[str, Any]] = []
        for name in sorted(set(names)):
            spec = self._tools.get(name)
            if spec is not None:
                selected.append(spec.to_schema())
        return selected

    def to_native_tools_block(self, names: Optional[Iterable[str]] = None) -> str:
        """Renders selected (or all non-GUI) tools as an LFM3 `<tools>...</tools>` block."""
        schemas = self.get_schemas(names, include_gui=False) if names is None else self.get_schemas(names)
        if not schemas:
            return ""
        lines = [json.dumps(schema, ensure_ascii=False) for schema in schemas]
        return "<tools>\n" + "\n".join(lines) + "\n</tools>"

    def register_mcp_server(
        self,
        server_name: str,
        tools: Sequence[Dict[str, Any]],
        invoker: Callable[[str, Dict[str, Any]], Any],
        *,
        default_risk_tier: RiskTier = RiskTier.EXTERNAL_OR_HIGH_RISK,
        read_only_tools: Iterable[str] = (),
        allowed_tools: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """
        Registers tools exposed by an external MCP server under `mcp__<server>__<tool>`.

        Tools default to `RiskTier.EXTERNAL_OR_HIGH_RISK` (fail-closed confirmation)
        unless explicitly listed in `read_only_tools` or marked with MCP's
        `annotations.readOnlyHint == True`.
        """
        safe_server = sanitize_mcp_identifier(server_name)
        ro_set = {str(t).strip() for t in read_only_tools}
        allow_set = {str(t).strip() for t in allowed_tools} if allowed_tools is not None else None
        registered: List[str] = []

        # Replace any prior registration for the same server cleanly.
        self.unregister_mcp_server(safe_server)

        for descriptor in tools:
            raw_name = str(descriptor.get("name") or "").strip()
            if not raw_name:
                continue
            if allow_set is not None and raw_name not in allow_set:
                continue

            full_name = mcp_tool_name(safe_server, raw_name)
            annotations = descriptor.get("annotations") or {}
            is_read_only = (
                raw_name in ro_set
                or bool(isinstance(annotations, dict) and annotations.get("readOnlyHint") is True)
            )
            tier = RiskTier.READ_ONLY if is_read_only else default_risk_tier
            params = _normalize_parameters_schema(
                descriptor.get("inputSchema") or descriptor.get("parameters")
            )
            description = str(descriptor.get("description") or f"MCP tool {safe_server}.{raw_name}.")

            def _make_handler(target_name: str) -> Callable[..., Any]:
                def _call(**kwargs: Any) -> Any:
                    return invoker(target_name, kwargs)
                return _call

            self.register(
                ToolSpec(
                    name=full_name,
                    raw_name=raw_name,
                    description=description,
                    parameters=params,
                    category="mcp",
                    risk_tier=tier,
                    source=f"mcp:{safe_server}",
                    handler=_make_handler(raw_name),
                ),
                replace=True,
            )
            registered.append(full_name)

        self._mcp_servers[safe_server] = registered
        return registered

    def register_mcp_client(
        self,
        config: MCPServerConfig,
        client: MCPClientProtocol,
    ) -> List[str]:
        """Convenience wrapper to register tools from an `MCPClientProtocol` instance."""
        if not config.enabled:
            return []
        return self.register_mcp_server(
            config.name,
            client.list_tools(),
            client.call_tool,
            read_only_tools=config.read_only_tools,
            allowed_tools=config.allowed_tools,
        )

    def unregister_mcp_server(self, server_name: str) -> int:
        safe_server = sanitize_mcp_identifier(server_name)
        names = self._mcp_servers.pop(safe_server, [])
        removed = 0
        for name in names:
            if self.unregister(name):
                removed += 1
        return removed

    def execute_registered(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Validates arguments and invokes a registered handler-backed tool (e.g. MCP)."""
        spec = self._tools.get(tool_name)
        if spec is None or spec.handler is None:
            return {
                "success": False,
                "action": tool_name,
                "error": f"No handler registered for tool '{tool_name}'.",
            }
        err = spec.validate_args(args)
        if err:
            return {
                "success": False,
                "action": tool_name,
                "error": err,
            }
        result = spec.handler(**args)
        if isinstance(result, dict):
            out = dict(result)
            out.setdefault("success", True)
            out.setdefault("action", tool_name)
            return out
        return {
            "success": True,
            "action": tool_name,
            "output": result,
        }

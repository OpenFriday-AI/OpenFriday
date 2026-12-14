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

from .prompt import get_action_schema
from .safety import RiskTier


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

_CORE_CATEGORY_BY_NAME: Dict[str, str] = {
    **{t: "files" for t in CORE_FILE_TOOLS},
    **{t: "execution" for t in CORE_EXECUTION_TOOLS},
    **{t: "web" for t in ("search", "get_web_content", "open_url")},
    **{t: "os" for t in ("open_app", "focus_window")},
    **{t: "gui" for t in CORE_GUI_TOOLS},
}

_BUILTIN_RISK_TIERS: Dict[str, RiskTier] = {
    "find_files": RiskTier.READ_ONLY,
    "search_text": RiskTier.READ_ONLY,
    "read_file": RiskTier.READ_ONLY,
    "search": RiskTier.READ_ONLY,
    "get_web_content": RiskTier.READ_ONLY,
    "take_screenshot": RiskTier.READ_ONLY,
    "wait": RiskTier.READ_ONLY,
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
    "type_text": RiskTier.LOCAL_MUTATION,
    "press_key": RiskTier.LOCAL_MUTATION,
    "hotkey": RiskTier.LOCAL_MUTATION,
    "scroll": RiskTier.LOCAL_MUTATION,
    "drag": RiskTier.LOCAL_MUTATION,
    "bash": RiskTier.LOCAL_MUTATION,  # Command-level classification refined by SafetyPolicy.classify_bash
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
    - `"core"`: Trimmed 24-tool local release surface (14 non-GUI + 10 GUI).
    - `"legacy"`: Full 89+ built-in toolset for v1 benchmark compatibility.
    """

    def __init__(self, *, profile: str = "core") -> None:
        if profile not in ("core", "legacy"):
            raise ValueError(f"Unsupported tool profile: {profile!r}. Expected 'core' or 'legacy'.")
        self.profile = profile
        self._tools: Dict[str, ToolSpec] = {}
        self._mcp_servers: Dict[str, List[str]] = {}
        self._load_builtins(profile)

    def _load_builtins(self, profile: str) -> None:
        raw_schemas = {entry["name"]: entry for entry in get_action_schema()}
        allowed_names = CORE_TOOL_NAMES if profile == "core" else tuple(raw_schemas.keys())
        for name in allowed_names:
            entry = raw_schemas.get(name)
            if entry is None:
                continue
            self._tools[name] = ToolSpec(
                name=name,
                description=str(entry.get("description") or f"Execute {name}."),
                parameters=_normalize_parameters_schema(entry.get("parameters")),
                category=_CORE_CATEGORY_BY_NAME.get(name, "legacy"),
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

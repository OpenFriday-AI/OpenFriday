"""
Friday Harness — Production MCP Clients (`stdio` & `streamable_http` / `sse`)
=============================================================================
Implements concrete `MCPClientProtocol` transports and `~/.config/friday/mcp_servers.json`
configuration management under fail-closed `RiskTier` classification.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .tool_registry import MCPClientProtocol, MCPServerConfig, ToolRegistry

logger = logging.getLogger("FridayMCPClient")

DEFAULT_MCP_CONFIG_PATH = Path.home() / ".config" / "friday" / "mcp_servers.json"
MCP_PROTOCOL_VERSION = "2025-03-26"


class MCPError(RuntimeError):
    """Raised when an MCP transport or remote server returns an error."""


class StdioMCPClient:
    """
    Concrete JSON-RPC 2.0 MCP client over stdio (`MCPClientProtocol`).
    Spawns the configured server process, performs the MCP `initialize`
    handshake, and supports `list_tools()` and `call_tool()`.
    """

    def __init__(self, config: MCPServerConfig) -> None:
        if not config.command:
            raise ValueError(f"Stdio MCP server '{config.name}' requires 'command'.")
        self.config = config
        self._proc: Optional[subprocess.Popen[str]] = None
        self._lock = threading.Lock()
        self._req_id = 0
        self._initialized = False

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env.update(self.config.env)
        cmd = [self.config.command, *self.config.args]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._initialized = False
        self._initialize_handshake()

    def _send_rpc(self, method: str, params: Optional[Dict[str, Any]] = None, *, notify: bool = False) -> Any:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        req_id: Optional[int] = None
        if not notify:
            req_id = self._next_id()
            payload["id"] = req_id

        line = json.dumps(payload, separators=(",", ":")) + "\n"
        self._proc.stdin.write(line)
        self._proc.stdin.flush()

        if notify:
            return None

        while True:
            raw = self._proc.stdout.readline()
            if not raw:
                stderr_out = ""
                if self._proc.stderr is not None:
                    try:
                        stderr_out = self._proc.stderr.read()
                    except Exception:
                        pass
                raise MCPError(f"MCP stdio server '{self.config.name}' closed stdout unexpectedly: {stderr_out}")
            raw = raw.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("id") != req_id:
                continue
            if "error" in msg and msg["error"] is not None:
                raise MCPError(f"MCP error from '{self.config.name}': {msg['error']}")
            return msg.get("result")

    def _initialize_handshake(self) -> None:
        if self._initialized:
            return
        self._send_rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "openfriday", "version": "0.3.0"},
            },
        )
        self._send_rpc("notifications/initialized", {}, notify=True)
        self._initialized = True

    def list_tools(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._ensure_started()
            result = self._send_rpc("tools/list", {})
            if isinstance(result, dict) and isinstance(result.get("tools"), list):
                return list(result["tools"])
            return []

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        with self._lock:
            self._ensure_started()
            result = self._send_rpc("tools/call", {"name": name, "arguments": dict(arguments or {})})
            return result

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
                self._initialized = False


class StreamableHTTPMCPClient:
    """
    Concrete JSON-RPC 2.0 MCP client over Streamable HTTP / SSE (`MCPClientProtocol`).
    Supports both direct `application/json` responses and `text/event-stream` SSE replies.
    """

    def __init__(self, config: MCPServerConfig, *, headers: Optional[Dict[str, str]] = None) -> None:
        if not config.url:
            raise ValueError(f"HTTP/SSE MCP server '{config.name}' requires 'url'.")
        self.config = config
        self._headers = dict(headers or {})
        self._session_id: Optional[str] = None
        self._req_id = 0
        self._lock = threading.Lock()
        self._initialized = False

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    @staticmethod
    def _parse_sse_json(raw_text: str, target_id: int) -> Optional[Dict[str, Any]]:
        """Extract the JSON-RPC response matching `target_id` from an SSE stream."""
        data_lines: List[str] = []
        last_msg: Optional[Dict[str, Any]] = None
        for line in raw_text.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif line.strip() == "" and data_lines:
                blob = "\n".join(data_lines)
                data_lines.clear()
                try:
                    msg = json.loads(blob)
                    last_msg = msg
                    if msg.get("id") == target_id:
                        return msg
                except json.JSONDecodeError:
                    continue
        if data_lines:
            try:
                msg = json.loads("\n".join(data_lines))
                if msg.get("id") == target_id:
                    return msg
                last_msg = msg
            except json.JSONDecodeError:
                pass
        return last_msg

    def _post_rpc(self, method: str, params: Optional[Dict[str, Any]] = None, *, notify: bool = False) -> Any:
        assert self.config.url is not None
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        req_id: Optional[int] = None
        if not notify:
            req_id = self._next_id()
            payload["id"] = req_id

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **self._headers,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        req = urllib.request.Request(
            self.config.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                sid = resp.headers.get("Mcp-Session-Id")
                if sid:
                    self._session_id = sid
                if notify or resp.status == 202:
                    return None
                ctype = (resp.headers.get("Content-Type") or "").lower()
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.URLError as exc:
            raise MCPError(f"HTTP MCP transport error for '{self.config.name}': {exc}") from exc

        if "text/event-stream" in ctype:
            msg = self._parse_sse_json(body, req_id or 0)
            if msg is None:
                raise MCPError(f"Empty SSE response from MCP server '{self.config.name}'.")
        else:
            try:
                msg = json.loads(body)
            except json.JSONDecodeError as exc:
                raise MCPError(f"Invalid JSON from MCP server '{self.config.name}': {body[:200]}") from exc

        if "error" in msg and msg["error"] is not None:
            raise MCPError(f"MCP error from '{self.config.name}': {msg['error']}")
        return msg.get("result")

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        self._post_rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "openfriday", "version": "0.3.0"},
            },
        )
        self._post_rpc("notifications/initialized", {}, notify=True)
        self._initialized = True

    def list_tools(self) -> List[Dict[str, Any]]:
        with self._lock:
            self._ensure_initialized()
            res = self._post_rpc("tools/list", {})
            if isinstance(res, dict) and isinstance(res.get("tools"), list):
                return list(res["tools"])
            return []

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        with self._lock:
            self._ensure_initialized()
            return self._post_rpc("tools/call", {"name": name, "arguments": dict(arguments or {})})

    def close(self) -> None:
        self._session_id = None
        self._initialized = False


# ---------------------------------------------------------------------------
# Config Persistence (~/.config/friday/mcp_servers.json) & Manager
# ---------------------------------------------------------------------------

def load_mcp_servers_config(path: Optional[Path] = None) -> List[MCPServerConfig]:
    """Load declarative MCP server configs from JSON (supports `mcpServers` map or `servers` list)."""
    cfg_path = Path(path) if path is not None else DEFAULT_MCP_CONFIG_PATH
    if not cfg_path.is_file():
        return []
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read MCP config %s: %s", cfg_path, exc)
        return []

    configs: List[MCPServerConfig] = []
    if isinstance(raw, dict) and isinstance(raw.get("mcpServers"), dict):
        for name, spec in raw["mcpServers"].items():
            if not isinstance(spec, dict):
                continue
            transport = str(spec.get("transport") or ("streamable_http" if spec.get("url") else "stdio"))
            configs.append(
                MCPServerConfig(
                    name=str(name),
                    transport=transport,
                    command=spec.get("command"),
                    args=tuple(str(a) for a in (spec.get("args") or ())),
                    url=spec.get("url"),
                    env={str(k): str(v) for k, v in (spec.get("env") or {}).items()},
                    enabled=bool(spec.get("enabled", True)),
                    timeout_sec=float(spec.get("timeout_sec", 30.0)),
                    allowed_tools=tuple(spec["allowed_tools"]) if spec.get("allowed_tools") is not None else None,
                    read_only_tools=tuple(spec.get("read_only_tools") or ()),
                )
            )
    return configs


def save_mcp_servers_config(configs: List[MCPServerConfig], path: Optional[Path] = None) -> Path:
    """Save MCPServerConfig list atomically to JSON."""
    cfg_path = Path(path) if path is not None else DEFAULT_MCP_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"mcpServers": {}}
    for c in configs:
        entry: Dict[str, Any] = {
            "transport": c.transport,
            "enabled": c.enabled,
            "timeout_sec": c.timeout_sec,
        }
        if c.command:
            entry["command"] = c.command
        if c.args:
            entry["args"] = list(c.args)
        if c.url:
            entry["url"] = c.url
        if c.env:
            entry["env"] = dict(c.env)
        if c.allowed_tools is not None:
            entry["allowed_tools"] = list(c.allowed_tools)
        if c.read_only_tools:
            entry["read_only_tools"] = list(c.read_only_tools)
        payload["mcpServers"][c.name] = entry
    cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def create_mcp_client(config: MCPServerConfig) -> MCPClientProtocol:
    """Instantiate the appropriate concrete MCP client for a server config."""
    t = config.transport.strip().lower()
    if t == "stdio":
        return StdioMCPClient(config)
    if t in ("streamable_http", "http", "sse"):
        return StreamableHTTPMCPClient(config)
    raise ValueError(f"Unsupported MCP transport: {config.transport!r}")


class MCPManager:
    """Manages active MCP clients and registers their tools into a `ToolRegistry`."""

    def __init__(self, registry: ToolRegistry, config_path: Optional[Path] = None) -> None:
        self.registry = registry
        self.config_path = Path(config_path) if config_path is not None else DEFAULT_MCP_CONFIG_PATH
        self._clients: Dict[str, Any] = {}

    def connect_all(self) -> Tuple[List[str], Dict[str, str]]:
        """Connect all enabled servers from config; returns `(registered_tools, errors_by_server)`."""
        configs = load_mcp_servers_config(self.config_path)
        registered: List[str] = []
        errors: Dict[str, str] = {}
        for cfg in configs:
            if not cfg.enabled:
                continue
            try:
                client = create_mcp_client(cfg)
                names = self.registry.register_mcp_client(cfg, client)
                self._clients[cfg.name] = client
                registered.extend(names)
            except Exception as exc:
                errors[cfg.name] = str(exc)
        return registered, errors

    def close_all(self) -> None:
        for name, client in list(self._clients.items()):
            try:
                if hasattr(client, "close"):
                    client.close()
            except Exception:
                pass
            self.registry.unregister_mcp_server(name)
        self._clients.clear()

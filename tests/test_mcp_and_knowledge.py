"""Deterministic CI tests for MCP Transports, Knowledge-Delegation Tools, Sandbox & Updater."""

import base64
import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

from friday_harness.knowledge_tools import (
    local_doc_search,
    memory_search,
    register_knowledge_tools,
    web_search,
)
from friday_harness.mcp_client import (
    MCPManager,
    StdioMCPClient,
    StreamableHTTPMCPClient,
    load_mcp_servers_config,
    save_mcp_servers_config,
)
from friday_harness.runtime.memory import MemoryCore
from friday_harness.safety import RiskTier
from friday_harness.sandbox import SandboxConfig, SandboxProbe, build_sandboxed_command
from friday_harness.tool_registry import MCPServerConfig, ToolRegistry
from friday_harness.updater import (
    ArtifactEntry,
    ReleaseManifest,
    atomic_install_model,
    check_for_updates,
    compute_file_sha256,
    verify_manifest_signature,
)


def test_stdio_mcp_client_end_to_end_and_fail_closed_risk_tiers(tmp_path: Path):
    # Minimal mock MCP stdio server script
    server_script = tmp_path / "mock_mcp_stdio.py"
    server_script.write_text(
        """
import json, sys
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    method = req.get("method")
    if rid is None:
        continue
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2025-03-26", "capabilities": {}}}
    elif method == "tools/list":
        resp = {
            "jsonrpc": "2.0",
            "id": rid,
            "result": {
                "tools": [
                    {
                        "name": "read_ticket",
                        "description": "Read a ticket",
                        "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
                        "annotations": {"readOnlyHint": True},
                    },
                    {
                        "name": "post_comment",
                        "description": "Post a public comment",
                        "inputSchema": {"type": "object", "properties": {"body": {"type": "string"}}, "required": ["body"]},
                    },
                ]
            },
        }
    elif method == "tools/call":
        args = req["params"]["arguments"]
        resp = {"jsonrpc": "2.0", "id": rid, "result": {"echo": args, "tool": req["params"]["name"]}}
    else:
        resp = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not found"}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""".strip(),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "mcp_servers.json"
    cfg = MCPServerConfig(
        name="tracker",
        transport="stdio",
        command=sys.executable,
        args=(str(server_script),),
        enabled=True,
    )
    save_mcp_servers_config([cfg], cfg_path)
    loaded = load_mcp_servers_config(cfg_path)
    assert len(loaded) == 1
    assert loaded[0].name == "tracker"

    reg = ToolRegistry(profile="core")
    mgr = MCPManager(reg, config_path=cfg_path)
    try:
        registered, errors = mgr.connect_all()
        assert errors == {}
        assert "mcp__tracker__read_ticket" in registered
        assert "mcp__tracker__post_comment" in registered
        # Fail-closed RiskTier classification
        assert reg.get("mcp__tracker__read_ticket").risk_tier == RiskTier.READ_ONLY
        assert reg.get("mcp__tracker__post_comment").risk_tier == RiskTier.EXTERNAL_OR_HIGH_RISK

        res = reg.execute_registered("mcp__tracker__read_ticket", {"id": "T-123"})
        assert res["success"] is True
        assert res["echo"] == {"id": "T-123"}
    finally:
        mgr.close_all()


def test_streamable_http_and_sse_mcp_client():
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            rid = req.get("id")
            method = req.get("method")
            if rid is None:
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                body = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "sess-http-1")
                self.end_headers()
                self.wfile.write(body)
                return
            if method == "tools/list":
                msg = {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": {
                        "tools": [
                            {
                                "name": "ping",
                                "description": "Ping server",
                                "inputSchema": {"type": "object", "properties": {}},
                                "annotations": {"readOnlyHint": True},
                            }
                        ]
                    },
                }
                sse = f"event: message\ndata: {json.dumps(msg)}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(sse)
                return
            if method == "tools/call":
                body = json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"pong": True}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cfg = MCPServerConfig(
            name="remote",
            transport="streamable_http",
            url=f"http://127.0.0.1:{port}/mcp",
        )
        client = StreamableHTTPMCPClient(cfg)
        tools = client.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "ping"
        res = client.call_tool("ping", {})
        assert res == {"pong": True}
        client.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_knowledge_delegation_tools_citations_and_offline_honesty(tmp_path: Path):
    doc = tmp_path / "architecture.md"
    doc.write_text("OpenFriday uses LFM3-Omni-2B with 24 Core primitives.\n", encoding="utf-8")

    mem = MemoryCore(db_path=tmp_path / "mem.db")
    try:
        mem.put(tier="semantic", kind="fact", content="Project codename is Friday Mode.", provenance="user_stated")

        reg = ToolRegistry(profile="core")
        # Core profile keeps its 24 builtins intact
        assert len(reg.list_names()) == 24

        class _OfflineBrowser:
            def search(self, query, max_results=5, open_in_browser=False):
                return {"success": True, "results": []}

        register_knowledge_tools(reg, memory_core=mem, doc_roots=[tmp_path], browser=_OfflineBrowser())

        # Local doc search returns structured untrusted citations
        doc_res = local_doc_search("LFM3-Omni-2B primitives", roots=[tmp_path])
        assert doc_res["success"] is True
        assert doc_res["untrusted"] is True
        assert len(doc_res["citations"]) == 1
        assert "architecture.md#L1" in doc_res["citations"][0]["source"]

        # Memory search returns structured citations
        mem_res = memory_search("Friday Mode", memory_core=mem)
        assert mem_res["success"] is True
        assert mem_res["count"] == 1
        assert mem_res["citations"][0]["source"].startswith("memory://")

        # Offline web search reports offline honestly instead of hallucinating
        web_res = web_search("latest news", browser=_OfflineBrowser())
        assert web_res["success"] is False
        assert web_res["offline"] is True
        assert web_res["citations"] == []
    finally:
        mem.close()


def test_os_sandbox_command_builders(tmp_path: Path):
    cfg = SandboxConfig(workspace_root=tmp_path, allow_network=False)

    argv_linux, backend_linux = build_sandboxed_command(
        "echo hi", cfg, probe=SandboxProbe("Linux", "bwrap", "/usr/bin/bwrap", True)
    )
    assert backend_linux == "bwrap"
    assert argv_linux[0] == "/usr/bin/bwrap"
    assert "--unshare-net" in argv_linux

    argv_mac, backend_mac = build_sandboxed_command(
        "echo hi", cfg, probe=SandboxProbe("Darwin", "seatbelt", "/usr/bin/sandbox-exec", True)
    )
    assert backend_mac == "seatbelt"
    assert argv_mac[0] == "/usr/bin/sandbox-exec"


def test_decoupled_updater_signature_and_atomic_rollback(tmp_path: Path):
    manifest = ReleaseManifest.from_dict(
        {
            "schema_version": 1,
            "published_at": "2026-12-17T00:00:00Z",
            "app": {
                "kind": "app",
                "version": "0.3.0",
                "filename": "openfriday-0.3.0.deb",
                "url": "https://example.invalid/app.deb",
                "sha256": "a" * 64,
            },
            "models": [
                {
                    "kind": "model",
                    "version": "2026.12",
                    "filename": "LFM3-Omni-2B-Q4_K_M.gguf",
                    "url": "https://example.invalid/model.gguf",
                    "sha256": "b" * 64,
                }
            ],
            "signature_ed25519_b64": base64.b64encode(b"valid-sig").decode("ascii"),
        }
    )

    # Decoupled check: app update available while model already current -> zero model re-download
    status = check_for_updates(
        manifest,
        current_app_version="0.2.2",
        installed_model_versions={"LFM3-Omni-2B-Q4_K_M.gguf": "2026.12"},
    )
    assert status["app_update_available"] is True
    assert status["model_updates_available"] is False

    # Signature verification with deterministic verifier hook
    assert verify_manifest_signature(
        manifest, b"pubkey", verifier=lambda pk, payload, sig: sig == b"valid-sig"
    )
    assert not verify_manifest_signature(
        manifest, b"pubkey", verifier=lambda pk, payload, sig: False
    )

    # Atomic rollback when health check fails
    target = tmp_path / "LFM3-Omni-2B-Q4_K_M.gguf"
    target.write_bytes(b"old-working-model")
    staged = tmp_path / "staged.gguf"
    staged.write_bytes(b"new-broken-model")
    sha = compute_file_sha256(staged)

    ok, msg = atomic_install_model(staged, target, sha, health_check=lambda p: False)
    assert ok is False
    assert "rolled back" in msg.lower()
    assert target.read_bytes() == b"old-working-model"

"""
Phase 4 Tests — MCPManager Runtime Wiring & PerceptionService / GUI Grounding
"""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from friday_bridge.omni_adapter import FakeOmniAdapter, OmniChunk, TurnInputs
from friday_harness.mcp_client import load_mcp_servers_config, save_mcp_servers_config
from friday_harness.perception import AccessibilityProvider, AccessibleNode
from friday_harness.runtime.service import FridayRuntimeService
from friday_harness.tool_registry import MCPServerConfig


class _SequenceAdapter(FakeOmniAdapter):
    def __init__(self, responses: List[str]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.seen_inputs: List[TurnInputs] = []

    async def generate(self, session, inputs: TurnInputs, **kwargs):  # type: ignore[override]
        self.seen_inputs.append(inputs)
        reply = self._responses.pop(0) if self._responses else "Done."
        yield OmniChunk(kind="text", text=reply)
        yield OmniChunk(kind="done", text=reply)


def _write_fake_mcp_server(path: Path) -> Path:
    """Create a tiny local stdio JSON-RPC MCP server for deterministic CI tests."""
    code = textwrap.dedent(
        """\
        import json
        import sys

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            method = req.get("method")
            req_id = req.get("id")
            if method == "initialize":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake-mcp", "version": "1.0.0"},
                    },
                }
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "ping_status",
                                "description": "Read-only status check.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"target": {"type": "string"}},
                                    "required": ["target"],
                                },
                                "annotations": {"readOnlyHint": True},
                            },
                            {
                                "name": "post_update",
                                "description": "External write action requiring approval.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"message": {"type": "string"}},
                                    "required": ["message"],
                                },
                            },
                        ]
                    },
                }
            elif method == "tools/call":
                params = req.get("params") or {}
                name = params.get("name")
                args = params.get("arguments") or {}
                resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"called:{name}:{json.dumps(args, sort_keys=True)}"}]
                    },
                }
            else:
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": "Unknown method"}}
            sys.stdout.write(json.dumps(resp) + "\\n")
            sys.stdout.flush()
        """
    )
    path.write_text(code, encoding="utf-8")
    return path


def test_phase4a_mcp_manager_connect_policy_and_turn_execution(tmp_path: Path):
    async def _run() -> None:
        server_script = _write_fake_mcp_server(tmp_path / "fake_mcp.py")
        cfg_path = tmp_path / "mcp_servers.json"
        save_mcp_servers_config(
            [
                MCPServerConfig(
                    name="demo",
                    transport="stdio",
                    command=sys.executable,
                    args=(str(server_script),),
                    enabled=True,
                ),
            ],
            path=cfg_path,
        )
        loaded = load_mcp_servers_config(cfg_path)
        assert len(loaded) == 1 and loaded[0].name == "demo"

        adapter = _SequenceAdapter(
            responses=[
                (
                    "<tool_call>\n"
                    "<function=mcp__demo__ping_status>\n"
                    "<parameter=target>db</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                (
                    "<tool_call>\n"
                    "<function=mcp__demo__post_update>\n"
                    "<parameter=message>deploy ok</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                "Status checked and update posted.",
            ]
        )

        approvals: List[Dict[str, Any]] = []
        service = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
            mcp_config_path=cfg_path,
            enable_mcp=True,
        )

        def _approve(payload: Dict[str, Any]) -> None:
            approvals.append(payload)
            service.call_soon(service.resolve_approval, payload["approval_id"], True)

        service.set_callback("approval", _approve)
        service.start()
        try:
            assert "mcp__demo__ping_status" in service.registry
            assert "mcp__demo__post_update" in service.registry

            result = await service.submit_text("Check db status and post update")
            assert result["status"] == "completed"
            # Read-only MCP tool ran without approval; mutating MCP tool required approval
            assert len(approvals) == 1
            assert approvals[0]["tool"] == "mcp__demo__post_update"
            # MCP tools appeared in ContextBuilder tool block
            assert "mcp__demo__ping_status" in (adapter.seen_inputs[0].system_prompt or "")
        finally:
            service.shutdown()

    asyncio.run(_run())


def test_phase4b_perception_exclusions_invalidation_stale_click_and_accessibility(tmp_path: Path):
    async def _run() -> None:
        a11y_nodes = [
            AccessibleNode(
                node_id="btn-1",
                role="push_button",
                name="Submit",
                bbox=(100, 200, 180, 240),
                backend="atspi",
            )
        ]
        a11y = AccessibilityProvider(custom_tree_provider=lambda: a11y_nodes)
        adapter = FakeOmniAdapter()
        service = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
            enable_mcp=False,
            accessibility_provider=a11y,
        )
        service.start()
        try:
            # 1. Accessibility-first grounding query
            nodes, backend = service.perception.query_accessible_elements(query="submit")
            assert backend == "atspi"
            assert len(nodes) == 1 and nodes[0].name == "Submit"

            # 2. Normal frame accepted and bound to WorldState
            img1 = Image.new("RGB", (640, 480), color=(20, 40, 80))
            draw = ImageDraw.Draw(img1)
            draw.rectangle([50, 50, 200, 120], fill=(240, 240, 240))
            binding1 = await service.perception.ingest_frame(
                img1,
                window_id="win-editor",
                app_name="code",
                window_title="main.py",
                force=True,
            )
            assert binding1 is not None
            assert service.runtime.state.environment.frame_id == binding1.frame_id
            assert service.runtime.state.environment.coordinates_valid is True

            # 3. Idle screen change must NOT trigger model inference
            assert service.runtime._last_attention is not None
            assert service.runtime._last_attention.should_invoke_model is False

            # 4. Excluded app (1Password) NEVER enters buffer and invalidates coordinates
            img_secret = Image.new("RGB", (640, 480), color=(255, 0, 0))
            binding_secret = await service.perception.ingest_frame(
                img_secret,
                window_id="win-1p",
                app_name="1Password",
                window_title="Vault",
                force=True,
            )
            assert binding_secret is None
            assert service.perception.buffer.excluded_count >= 1
            assert service.runtime.state.environment.coordinates_valid is False

            # 5. Stale frame click is rejected fail-closed by ToolExecutor / PolicyBroker
            stale_click = service.tool_executor.build_proposal(
                task_id="t-gui",
                tool="click",
                args={"x": 120, "y": 80, "frame_id": binding1.frame_id, "window_id": "win-editor"},
            )
            res = await service.tool_executor.execute(stale_click)
            assert not res.executed and res.blocked
            snap = service.telemetry_collector.snapshot()
            assert (snap.stale_frame_rejections or 0) >= 1
        finally:
            service.shutdown()

    asyncio.run(_run())

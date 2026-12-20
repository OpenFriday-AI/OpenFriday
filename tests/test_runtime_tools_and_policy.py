"""
Phase 3 Tests — Runtime ToolExecutor, TurnRunner, Policy/Approvals, Knowledge Tools, Memory & Sandbox
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from friday_bridge.omni_adapter import FakeOmniAdapter, OmniChunk, SessionConfig, TurnInputs
from friday_harness.computer import FridayComputer
from friday_harness.runtime.policy import PolicyBroker, RiskClass, ToolProposal, map_risk_tier
from friday_harness.runtime.service import FridayRuntimeService
from friday_harness.runtime.tools import ToolExecutor, parse_tool_calls
from friday_harness.safety import RiskTier, SafetyPolicy
from friday_harness.sandbox import SandboxConfig, SandboxProbe
from friday_harness.terminal import TerminalController


class _SequenceFakeAdapter(FakeOmniAdapter):
    """FakeOmniAdapter that yields a scripted sequence of assistant replies across turns."""

    def __init__(self, responses: List[str]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.seen_inputs: List[TurnInputs] = []

    async def generate(self, session, inputs: TurnInputs, **kwargs):  # type: ignore[override]
        self.seen_inputs.append(inputs)
        reply = self._responses.pop(0) if self._responses else "Done."
        yield OmniChunk(kind="text", text=reply)
        yield OmniChunk(kind="done", text=reply)


# ---------------------------------------------------------------------------
# 1. Tool call parsing
# ---------------------------------------------------------------------------


def test_parse_tool_calls_xml_and_json_and_malformed():
    xml = (
        "Let me check.\n"
        "<tool_call>\n"
        "<function=memory_search>\n"
        "<parameter=query>project deadline</parameter>\n"
        "<parameter=limit>3</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    parsed = parse_tool_calls(xml)
    assert len(parsed) == 1
    assert parsed[0].tool == "memory_search"
    assert parsed[0].args == {"query": "project deadline", "limit": 3}
    assert parsed[0].format == "xml"

    json_wrapped = '<tool_call>{"name": "read_file", "arguments": {"path": "/tmp/a.txt"}}</tool_call>'
    parsed2 = parse_tool_calls(json_wrapped)
    assert len(parsed2) == 1
    assert parsed2[0].tool == "read_file"
    assert parsed2[0].args == {"path": "/tmp/a.txt"}

    standalone = '{"tool": "find_files", "args": {"pattern": "*.py"}}'
    parsed3 = parse_tool_calls(standalone)
    assert len(parsed3) == 1
    assert parsed3[0].tool == "find_files"

    # Malformed JSON must be rejected cleanly
    assert parse_tool_calls("<tool_call>{not valid json</tool_call>") == []
    assert parse_tool_calls("Just a normal conversational reply.") == []


# ---------------------------------------------------------------------------
# 2. Policy mapping & adversarial checks
# ---------------------------------------------------------------------------


def test_risk_tier_mapping_fails_closed():
    assert map_risk_tier(RiskTier.READ_ONLY) == RiskClass.READ_ONLY
    assert map_risk_tier(RiskTier.LOCAL_MUTATION) == RiskClass.REVERSIBLE_LOCAL
    assert map_risk_tier(RiskTier.LOCAL_MUTATION, source="mcp:slack") == RiskClass.EXTERNAL_COMMUNICATION
    assert map_risk_tier(RiskTier.DESTRUCTIVE_LOCAL) == RiskClass.DESTRUCTIVE_OR_SENSITIVE
    assert map_risk_tier(RiskTier.EXTERNAL_OR_HIGH_RISK) == RiskClass.EXTERNAL_COMMUNICATION
    assert map_risk_tier("unknown_tier") == RiskClass.BLOCKED


def test_adversarial_policy_blocks_unknown_stale_untrusted_catastrophic_and_replay(tmp_path: Path):
    async def _run() -> None:
        adapter = FakeOmniAdapter()
        service = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
        )
        service.start()
        try:
            ex = service.tool_executor

            # Unknown tool -> BLOCKED
            p_unknown = ex.build_proposal(task_id="t1", tool="totally_unknown_tool", args={})
            res = await ex.execute(p_unknown)
            assert not res.executed and res.blocked

            # Unknown field on known tool -> BLOCKED by schema validation
            p_bad_field = ex.build_proposal(
                task_id="t1", tool="memory_search", args={"query": "hi", "evil_flag": True}
            )
            res_bad = await ex.execute(p_bad_field)
            assert not res_bad.executed and res_bad.blocked

            # Untrusted source proposal -> BLOCKED
            p_untrusted = ex.build_proposal(
                task_id="t1", tool="memory_search", args={"query": "hi"}, source_trust="untrusted"
            )
            res_untrusted = await ex.execute(p_untrusted)
            assert not res_untrusted.executed and res_untrusted.blocked

            # Catastrophic bash -> BLOCKED before approval prompt
            approval_called = []
            service.set_callback("approval", lambda payload: approval_called.append(payload))
            p_cat = ex.build_proposal(task_id="t1", tool="bash", args={"command": "rm -rf /"})
            res_cat = await ex.execute(p_cat)
            assert not res_cat.executed and res_cat.blocked
            assert approval_called == []

            # Stale state_version -> BLOCKED
            p_stale = ToolProposal(
                task_id="t1",
                tool="write_file",
                args={"path": str(tmp_path / "x.txt"), "content": "hi"},
                expected_effect="write",
                state_version=0,  # stale
                idempotency_key="stale-1",
            )
            res_stale = await ex.execute(p_stale)
            assert not res_stale.executed and res_stale.blocked

            # Approval grant bound to exact args + one-shot replay prevention
            broker = service.runtime.policy
            p_bash = ToolProposal(
                task_id="t1",
                tool="bash",
                args={"command": "echo hello"},
                expected_effect="echo",
                state_version=service.runtime.state.version,
                idempotency_key="idem-replay-1",
            )
            grant = broker.issue_approval(p_bash, ttl_sec=30.0, granted_by="user")

            # Changed args with same grant -> BLOCKED
            p_changed = ToolProposal(
                task_id="t1",
                tool="bash",
                args={"command": "echo hacked"},
                expected_effect="echo",
                state_version=service.runtime.state.version,
                idempotency_key="idem-replay-2",
            )
            dec_changed = broker.evaluate(p_changed, service.runtime.state, grant_id=grant.grant_id)
            assert not dec_changed.allowed and dec_changed.blocked

            # Valid grant consumed once -> allowed
            dec_ok = broker.evaluate(p_bash, service.runtime.state, grant_id=grant.grant_id, consume_grant=True)
            assert dec_ok.allowed
            broker.mark_executed(p_bash.idempotency_key)

            # Replay same grant -> BLOCKED
            p_bash_2 = ToolProposal(
                task_id="t1",
                tool="bash",
                args={"command": "echo hello"},
                expected_effect="echo",
                state_version=service.runtime.state.version,
                idempotency_key="idem-replay-3",
            )
            dec_replay = broker.evaluate(p_bash_2, service.runtime.state, grant_id=grant.grant_id)
            assert not dec_replay.allowed and dec_replay.blocked

            # Duplicate idempotency key -> BLOCKED
            dec_dup = broker.evaluate(p_bash, service.runtime.state, grant_id=grant.grant_id)
            assert not dec_dup.allowed and dec_dup.blocked
        finally:
            service.shutdown()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. End-to-end multi-step TurnRunner with knowledge tool + single UI approval
# ---------------------------------------------------------------------------


def test_runtime_e2e_tool_turn_approval_and_memory_persistence(tmp_path: Path):
    async def _run() -> None:
        target_file = tmp_path / "hello.txt"
        adapter = _SequenceFakeAdapter(
            responses=[
                (
                    "<tool_call>\n"
                    "<function=memory_search>\n"
                    "<parameter=query>favorite color</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                (
                    "<tool_call>\n"
                    "<function=write_file>\n"
                    f"<parameter=path>{target_file}</parameter>\n"
                    "<parameter=content>blue</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                ),
                "Saved your favorite color (blue) to hello.txt.",
            ]
        )

        approvals_seen: List[Dict[str, Any]] = []
        computer_hook_calls: List[Any] = []

        def _legacy_hook(*args, **kwargs):
            computer_hook_calls.append((args, kwargs))
            return True

        computer = FridayComputer(
            safety_policy=SafetyPolicy(),
            human_hook=_legacy_hook,
        )

        service = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "runtime.db",
            project_root=tmp_path,
            computer=computer,
        )
        # Seed a semantic fact in MemoryCore so `memory_search` retrieves it
        service.runtime.memory.put(
            tier="semantic",
            kind="preference",
            content="User's favorite color is blue.",
            provenance="user_stated",
        )

        def _auto_approve(payload: Dict[str, Any]) -> None:
            approvals_seen.append(payload)
            service.call_soon(service.resolve_approval, payload["approval_id"], True)

        service.set_callback("approval", _auto_approve)
        service.start()
        try:
            # Knowledge tools registered at startup
            assert "memory_search" in service.registry
            assert "web_search" in service.registry
            assert "fetch_page" in service.registry
            assert "local_doc_search" in service.registry

            result = await service.submit_text("Save my favorite color to hello.txt")
            assert result["status"] == "completed"
            assert "blue" in result["text"].lower()
            assert target_file.exists()
            assert target_file.read_text(encoding="utf-8") == "blue"

            # Exactly ONE runtime approval prompt (for write_file); zero legacy double-prompts!
            assert len(approvals_seen) == 1
            assert approvals_seen[0]["tool"] == "write_file"
            assert computer_hook_calls == []

            # Tool output was wrapped as untrusted data when fed back to the model
            assert any("<untrusted_data" in (inp.text or "") for inp in adapter.seen_inputs[1:])

            # Episodic outcome summary persisted & searchable/exportable/deletable
            hits = service.search_memory("hello.txt")
            assert any(h["tier"] == "episodic" for h in hits)
            exported = service.export_memory()
            assert len(exported) >= 2
            assert service.delete_memory(hits[0]["id"]) is True
        finally:
            service.shutdown()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Sandbox wiring in TerminalController
# ---------------------------------------------------------------------------


def test_terminal_controller_sandbox_wiring_and_fallback(tmp_path: Path):
    import platform

    tc = TerminalController(
        sandbox_config=SandboxConfig(workspace_root=tmp_path, allow_network=False),
    )

    # Explicit fallback when OS sandbox binary is unavailable
    none_probe = SandboxProbe(platform_name=platform.system(), backend="none", binary_path=None, available=False)
    cmd = f'"{sys.executable}" -c "print(123)"' if sys.platform != "win32" else f"& '{sys.executable}' -c 'print(123)'"
    res = tc.run(cmd, sandbox_probe=none_probe)
    assert res["success"] is True
    assert "123" in res["stdout"]
    assert res["sandbox_backend"] == "none"

    # Catastrophic bash still blocked unconditionally even with sandbox configured
    cat = tc.run("rm -rf /", sandbox_probe=none_probe)
    assert cat["success"] is False
    assert cat["blocked_by_policy"] is True
    assert cat["sandbox_backend"] == "blocked"

    # When bwrap probe reports available, TerminalController passes bwrap argv with shell=False
    bwrap_probe = SandboxProbe(platform_name="Linux", backend="bwrap", binary_path="/usr/bin/bwrap", available=True)
    captured = {}

    class _FakeProc:
        returncode = 0

        def communicate(self, timeout=None):
            return ("sandboxed-ok\n", "")

    def _fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["shell"] = kwargs.get("shell")
        return _FakeProc()

    with patch("friday_harness.terminal.subprocess.Popen", side_effect=_fake_popen):
        res_bw = tc.run("echo hi", sandbox_probe=bwrap_probe)
    assert res_bw["success"] is True
    assert res_bw["sandbox_backend"] == "bwrap"
    assert captured["shell"] is False
    assert captured["argv"][0] == "/usr/bin/bwrap"
    assert "--unshare-net" in captured["argv"]

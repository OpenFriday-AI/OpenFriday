import json
from pathlib import Path

from friday_harness import (
    CORE_GUI_TOOLS,
    CORE_NON_GUI_TOOLS,
    CORE_TOOL_NAMES,
    FridayComputer,
    MCPServerConfig,
    RiskTier,
    SafetyPolicy,
    SubAgentRegistry,
    SubAgentRunner,
    ToolRegistry,
    mcp_tool_name,
)


def test_core_tool_profile_contains_only_trimmed_local_surface():
    reg = ToolRegistry(profile="core")
    names = set(reg.list_names())
    assert names == set(CORE_TOOL_NAMES)
    assert len(CORE_NON_GUI_TOOLS) == 14
    assert len(CORE_GUI_TOOLS) == 10
    # SaaS / commerce tools are excluded from core built-ins
    for excluded in ("send_email", "add_meeting", "join_video_call", "check_bank_balance", "pay_bill"):
        assert excluded not in reg
    # Legacy profile preserves the full v1 toolset
    legacy = ToolRegistry(profile="legacy")
    assert len(legacy.list_names()) > 80
    assert "send_email" in legacy and "search_text" in legacy


def test_search_text_tool_is_read_only_and_skips_git(tmp_path: Path):
    (tmp_path / "notes.py").write_text("alpha = 1\nTARGET_VALUE = 42\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("TARGET_VALUE = 99\n", encoding="utf-8")

    policy = SafetyPolicy()
    tier, _ = policy.classify_tool("search_text", {"query": "TARGET_VALUE"})
    assert tier == RiskTier.READ_ONLY

    comp = FridayComputer(headless=True, safety_policy=policy)
    res = comp.dispatch_tool("search_text", query="target_value", path=str(tmp_path), file_pattern="*.py")
    assert res["success"] is True
    assert res["total_matches"] == 1
    assert res["matches"][0]["line"] == 2
    assert res["matches"][0]["path"].endswith("notes.py")


def test_mcp_registration_safety_gating_and_dispatch():
    calls = []

    class FakeCalendarMCP:
        def list_tools(self):
            return [
                {
                    "name": "list-events",
                    "description": "Lists upcoming calendar events.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"date": {"type": "string"}},
                        "required": ["date"],
                    },
                    "annotations": {"readOnlyHint": True},
                },
                {
                    "name": "create_event",
                    "description": "Creates a new calendar event.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "start": {"type": "string"},
                        },
                        "required": ["title", "start"],
                    },
                },
            ]

        def call_tool(self, name, arguments):
            calls.append((name, arguments))
            return {"events": [f"{name}:{arguments}"]}

    reg = ToolRegistry(profile="core")
    cfg = MCPServerConfig(name="Google-Calendar", transport="stdio", command="gcal-mcp")
    added = reg.register_mcp_client(cfg, FakeCalendarMCP())
    list_name = mcp_tool_name("Google-Calendar", "list-events")
    create_name = mcp_tool_name("Google-Calendar", "create_event")
    assert added == [list_name, create_name]
    assert reg.get(list_name).risk_tier == RiskTier.READ_ONLY
    assert reg.get(create_name).risk_tier == RiskTier.EXTERNAL_OR_HIGH_RISK

    comp = FridayComputer(headless=True, safety_policy=SafetyPolicy(), tool_registry=reg)

    # Read-only MCP tool executes without human confirmation
    ro_res = comp.dispatch_tool(list_name, date="2026-12-14")
    assert ro_res["success"] is True
    assert calls == [("list-events", {"date": "2026-12-14"})]

    # Missing required argument is rejected cleanly
    bad_args = comp.dispatch_tool(list_name)
    assert bad_args["success"] is False
    assert "missing required parameter" in bad_args["error"].lower()

    # External write MCP tool fails closed without human confirmation
    blocked = comp.dispatch_tool(create_name, title="Sync", start="10:00")
    assert blocked["success"] is False
    assert blocked["requires_confirmation"] is True
    assert blocked["risk_tier"] == RiskTier.EXTERNAL_OR_HIGH_RISK.value

    # With explicit approval hook, write MCP tool executes
    comp_approved = FridayComputer(
        headless=True,
        safety_policy=SafetyPolicy(),
        human_hook=lambda action, args, tier, reason: True,
        tool_registry=reg,
    )
    ok = comp_approved.dispatch_tool(create_name, title="Sync", start="10:00")
    assert ok["success"] is True
    assert calls[-1] == ("create_event", {"title": "Sync", "start": "10:00"})

    # SubAgentRegistry(tool_profile="core") exposes trimmed roles + dynamic MCP role
    sub_reg = SubAgentRegistry(tool_profile="core", tool_registry=reg)
    roles = {s.role for s in sub_reg.list_specs()}
    assert roles == {"workspace", "web", "gui", "mcp"}
    mcp_spec = sub_reg.get("mcp")
    assert set(mcp_spec.allowed_tools) == {list_name, create_name}

    # Native <tools> block renders MCP schemas identically to built-ins
    extra = {s["name"]: s for s in reg.get_schemas([list_name])}
    block = SubAgentRunner._build_native_tools_block([list_name], extra_schemas=extra)
    assert block.startswith("<tools>\n") and block.endswith("\n</tools>")
    parsed = json.loads(block.splitlines()[1])
    assert parsed["name"] == list_name
    assert parsed["parameters"]["required"] == ["date"]

    # Unregister removes all tools for that server
    assert reg.unregister_mcp_server("Google-Calendar") == 2
    assert list_name not in reg and create_name not in reg


def test_headless_mode_never_spawns_host_browser_or_apps(monkeypatch):
    import subprocess

    monkeypatch.setenv("FRIDAY_HEADLESS", "1")

    def _forbid_popen(*args, **kwargs):
        raise AssertionError(f"subprocess.Popen must not be called in headless mode: {args}")

    monkeypatch.setattr(subprocess, "Popen", _forbid_popen)

    comp = FridayComputer(headless=True)
    assert comp.os.open_app("https://app.slack.com/client") is True
    assert comp.os.open_app("spotify") is True
    assert comp.os.open_folder("/tmp") is True
    res = comp.dispatch_tool("open_slack")
    assert res["success"] is True
    assert comp.os._spawned_processes == []

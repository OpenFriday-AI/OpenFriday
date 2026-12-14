# Guide 06: Core Release Toolset & MCP Integration Architecture

## Why We Trimmed the Built-in Toolset

Friday previously exposed **89 hardcoded tools across 11 specialist roles** to a 2B parameter model (`LFM3-Omni-2B`). Many of those tools were either:
- **Authenticated external SaaS integrations** (Email, Calendar, Slack/Discord/Teams/WhatsApp, Zoom/Meet) that require OAuth/API credentials and provider-specific maintenance.
- **High-risk or stubbed commerce/banking actions** (`check_bank_balance`, `pay_bill`, `checkout_order`, `lookup_password_entry`).
- **Overlapping thin wrappers** (5 separate search tools, 15 overlapping file tools, 11 bespoke document wrappers).

For a 2B local assistant, overlapping tools hurt first-try selection accuracy, inflate prompt length, and encourage hallucinated success when an external service is not actually connected.

---

## Core Release Toolset (`ToolRegistry(profile="core")`)

The core release surface keeps **24 orthogonal, cross-platform local primitives** (14 non-GUI + 10 GUI):

| Category | Tools | Default Risk Tier | Why Dedicated vs. `bash` |
| --- | --- | --- | --- |
| **Files (8)** | `find_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `move_file`, `move_to_trash`, `open_file` | Read-only (`find_files`, `search_text`, `read_file`) or `local_mutation` | Provably read-only auto-approval, cross-platform (Windows/macOS/Linux), avoids 2B shell-quoting bugs, bounded output, non-destructive trash. |
| **Execution (1)** | `bash` | Command-classified by `SafetyPolicy.classify_bash` | Running tests, Python scripts (CSV/JSON/presentations), git, builds, and long-tail automation. |
| **Web & OS (5)** | `search`, `get_web_content`, `open_url`, `open_app`, `focus_window` | `read_only` (search/fetch) or `local_mutation` | Grounded web lookup and app/window control without 10 redundant media/browser wrappers. |
| **GUI (10, visual mode only)** | `take_screenshot`, `click`, `double_click`, `right_click`, `type_text`, `press_key`, `hotkey`, `scroll`, `drag`, `wait` | `read_only` (`take_screenshot`, `wait`) or `local_mutation` (high-risk click targets escalated) | Exposed only to the `DesktopGUI` visual step runner. |

### Backward Compatibility (`profile="legacy"`)
- `ToolRegistry(profile="legacy")` and `SubAgentRegistry(tool_profile="legacy")` preserve the full 89-tool surface for frozen v1 benchmark reproduction (`scripts/verify_20_daily_tasks.py`) and existing tests.
- New release entrypoints and the v2 benchmark should opt into `ToolRegistry(profile="core")` + `SubAgentRegistry(tool_profile="core", tool_registry=registry)`.

---

## MCP Integration Architecture

All external SaaS integrations (Google Calendar, Gmail, Outlook, Slack, Discord, Zoom, Spotify, Linear, GitHub, etc.) are out of scope as hardcoded built-ins and belong behind **MCP (Model Context Protocol)**.

### 1. Namespacing & Schema Normalization
`ToolRegistry.register_mcp_server()` normalizes every MCP tool descriptor (`name`, `description`, `inputSchema`, `annotations`) into a `ToolSpec`:
- **Canonical name:** `mcp__<server>__<tool>` (sanitized to lowercase `[a-z0-9_]` so it always parses cleanly inside LFM3 `<function=...>` XML tags and GBNF grammars).
- **Schema:** `inputSchema` is normalized into standard JSON Schema (`{"type": "object", "properties": ...}`) and rendered inside `<tools>...</tools>` identically to built-in tools.
- **Argument validation:** `ToolSpec.validate_args()` checks required parameters and rejects undeclared parameters before calling the MCP server.

### 2. Fail-Closed Safety Policy
Every MCP tool passes through `FridayComputer.dispatch_tool()` -> `SafetyPolicy.authorize()`:
- **Default:** `RiskTier.EXTERNAL_OR_HIGH_RISK` (fails closed — requires explicit human confirmation via `HumanConfirmHook`).
- **Read-only opt-in:** A tool is classified as `RiskTier.READ_ONLY` only if:
  - the MCP tool descriptor sets `annotations.readOnlyHint == True`, **or**
  - the server config explicitly lists the tool in `MCPServerConfig.read_only_tools`.
- Unconnected services are **not** advertised in `<tools>`, so Friday honestly reports that the integration is not connected instead of fabricating results.

### 3. Transport Roadmap (`MCPClientProtocol`)
`friday_harness/tool_registry.py` defines `MCPServerConfig` and `MCPClientProtocol` (`list_tools()` and `call_tool(name, arguments)`):
- **Phase 1 (implemented):** In-process `ToolRegistry` + `MCPServerConfig` + `MCPClientProtocol` + `FridayComputer.attach_tool_registry()` + `SubAgentRegistry(tool_profile="core", tool_registry=...)`. Works today with mock/in-process MCP servers for testing and v2 evals.
- **Phase 2 (next):** Add `StdioMCPClient` (spawns local MCP server subprocesses over JSON-RPC stdio) and `StreamableHttpMCPClient` (connects to remote MCP endpoints with user-configured OAuth/tokens) loaded from `~/.friday/mcp_servers.json`.
- **Phase 3:** Per-server enable/disable toggle in the Friday UI, tool-level permission persistence, and dynamic top-K retrieval over connected MCP tools so connecting 5+ MCP servers never overflows LFM3-2B's context window.

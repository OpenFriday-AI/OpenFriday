# Guide 03: Prompting for a 2B Model — Dynamic Top-K Tool Retrieval, 1-Shot Micro-Examples, Unified XML Syntax & KV-Cache Stability

## Current LFM3 prompt contract

Use `assistant_prefix` in `friday_harness/role_prompts.py` for raw ChatML. The native open and close tokens are `<think>` (124901) and `</think>` (124902). An empty pair starts a direct answer. Either the thinking flag or an explicit reasoning prefill can open the block. Existing `prefill_thought` argument names remain compatible. The parser accepts old transcripts, while new grammar and prompts use native tags.

`FRIDAY_CORE` supplies the common assistant instructions. The compact bridge fallback preserves its tool inventory as signatures with one XML example. Preformatted ChatML passes through the bridge unchanged. Scoped Hermes calls use the selected tools. Specialist calls use `specialist_system` and the sorted native tools block shared with the offline assistant data builder. Keep user data and live observations out of the static identity. Keep JSON-only planning and verification separate from executor and GUI output grammars.

The shared identity measures 44 tokens. The fallback measured 264 tokens versus 1,090 previously. This measures prompt length only. Benchmark effects remain untested. For the trimmed 24-tool Core Release surface and MCP integration contract, see [Guide 07: Core Release Toolset & MCP Architecture](07_core_toolset_and_mcp_architecture.md). The following design notes describe the earlier motivation.

### Role handoff checks

The planner assigns each step to one role. The runner passes completed summaries, artifacts and verified facts to later specialists through the bounded, redacted shared blackboard. The next specialist receives its step and relevant prior context. It does not receive an unrestricted transcript of other roles.

The planned runner uses the same GUI availability decision for advertising and executing a visual handoff. It adds `handoff_to_gui` to eligible tool steps when enabled and a visual path is present. The GUI role and visual steps cannot hand off to themselves. Retrieval can still prune ordinary tools without removing them from the execution allowlist. Explicitly scoped tool lists stay intact. Direct runner users without a capability flag must supply the handoff explicitly.

Run the offline routing checks with `python -m pytest -q tests/test_native_prompts.py tests/test_role_profiles.py tests/test_guide01_planner_routing.py tests/test_planner_subagents.py tests/test_subagent_kv_and_state_delta.py`. The scripted media-to-GUI test checks that the original specialist actually saw the handoff schema. The multi-step email and document tests check that earlier verified results reach the next role. These use simulated model responses.

## Earlier design notes

> **Primary Files:**
> - `friday_harness/prompt_builder.py`
> - `friday_harness/subagents.py`
> - `friday_harness/agent_loop.py`
> - `friday_harness/action_parser.py`
> - New: `friday_harness/tool_retriever.py`

---

## 1. Problem Statement & Observed Failure Evidence

`LFM3-Omni-2B` operates best with **short, consistent, example-driven prompts** and **stable KV-cache prefixes**. Current live logs show four avoidable issues:

1. **Tool overload causes wrong-tool loops:**
   - In `task_09_spreadsheet_budget`, `DocWriter` had 11 tools in its prompt and called `read_spreadsheet` twice instead of `update_spreadsheet`, even though the instruction explicitly requested appending a row and summing a column.
2. **Missing 1-shot examples cause argument extraction errors:**
   - In `task_02_spotify_speak_now_iter2`, `MediaOps` called `open_spotify(query="speak now on spotify")` instead of `query="speak now"`.
   - Abstract prose rules ("Never use placeholder text", "Use exact paths") are routinely ignored by 2B models, whereas a single concrete 1-line example dramatically improves accuracy.
3. **Dual calling syntaxes split model capacity:**
   - Tool subagents use LFM3's native `<tool_call>\n<function=...>\n<parameter=...>` XML format.
   - Visual GUI loops (`run_visual_gui_task`) switch to Markdown Python blocks (` ```python\nagent.click(...)\n``` `).
   - Supporting two completely different output formats increases parse errors on a 2B model.
4. **KV-cache invalidation on every turn (10–23k prompt tokens per task):**
   - In `subagents.py::_build_step_prompt`, `ActiveWindow={env.active_window}` is embedded inside `<|im_start|>system`, and `Blackboard` changes across steps. Every time `ActiveWindow` changes (which happens after opening/focusing any app!), `llama-server` invalidates the entire KV cache and re-prefills the whole system prompt + tool schemas from scratch.

---

## 2. Target Architecture

### 2.1 Dynamic Top-K Tool Retrieval (`friday_harness/tool_retriever.py`)

Instead of injecting all 10–15 tools of a specialist into every prompt, rank candidate tools against the current step description + objective and inject **at most `K = 6` tools** (plus 1 escape hatch like `handoff_to_gui` or `bash` when applicable).

**Lightweight Zero-Dependency Scorer (fast, deterministic, < 2ms):**
- Each tool in a central `TOOL_CATALOG` has:
  - `name`: canonical name
  - `capability`: `"workspace" | "web" | "personal" | "media" | "gui"`
  - `description`: 1 concise sentence
  - `keywords`: weighted domain/action tokens (including bilingual ES/EN cues like `"correo"`, `"archivo"`, `"carpeta"`, `"reproducir"`, `"buscar"`)
  - `example`: 1-line concrete XML or call example
- `ToolRetriever.select_tools(query: str, candidate_tools: Sequence[str], top_k: int = 6) -> List[str]`:
  - Scores each candidate tool via token overlap + BM25-like IDF weighting on `name`, `description`, and `keywords`.
  - Always preserves any tool explicitly named or strongly tied to file extensions in `query` (e.g., `.csv` → `update_spreadsheet`, `read_spreadsheet`; `.png`/`.jpg` → `edit_image`; `git` → `git_status`, `git_commit`).
  - Returns top-K deduplicated tools in **canonical alphabetical order** (deterministic ordering maximizes KV-cache hit rate!).

### 2.2 1-Shot Micro-Examples in Tool Schemas

Add a concise `<example>` line to every tool definition in `HermesPromptBuilder._ALL_TOOL_SPECS` (or the unified `TOOL_CATALOG`). Keep each example under 120 characters so the total tool block stays under ~450 tokens for 6 tools:

```xml
<function>
<name>update_spreadsheet</name>
<description>Append rows to a CSV/spreadsheet and optionally compute a column sum row.</description>
<parameters>...</parameters>
<example>update_spreadsheet(path="/tmp/budget.csv", append_rows=[["Chair","Office",250]], sum_column="Cost")</example>
</function>
```

High-value examples to prioritize:
- `open_spotify`: show `query="Speak Now"` (NOT `"Speak Now on Spotify"`).
- `update_spreadsheet`: show `append_rows` + `sum_column` together.
- `draft_email`: show exact `to`, `subject`, `body` populated verbatim from user text.
- `send_chat_message`: show `draft_only=true`.
- `edit_image`: show `operation="resize", width=80, height=40`.
- `click_element` / `type_into_element`: show integer `id` from the SoM list.

### 2.3 Unify Tool-Call Syntax Across Tool & Visual Loops

Standardize on LFM3's native `<tool_call>` XML format for **both** tool subagents and `run_visual_gui_task`:
```xml
<tool_call>
<function=type_into_element>
<parameter=id>2</parameter>
<parameter=text>Speak Now</parameter>
<parameter=enter>true</parameter>
</tool_call>
```
- Update `FridayAgentLoop._extract_visual_actions(...)` to parse `<tool_call>` XML **first**, while retaining ` ```python\nagent.*``` ` parsing as a backward-compatible fallback for existing tests and mocks.
- Update `HermesPromptBuilder.build_visual_gui_messages(...)` to teach the unified XML tool schema when `tool_format="xml"` (default for live runs).

### 2.4 Actionable State-Delta Tool Responses

When a tool finishes, return a compact, structured summary that tells a 2B model **what changed and whether the goal is done yet**, rather than dumping raw Python dicts:

```json
{
  "ok": true,
  "state_change": "Opened Spotify search page for 'Speak Now' in browser.",
  "goal_complete": false,
  "next_hint": "Audio is not playing yet. Call handoff_to_gui(target_window='Spotify', goal=\"Click Play for 'Speak Now'\")."
}
```

Apply this pattern to tools that frequently cause premature stopping or loops:
- `open_spotify` / `open_youtube` (when URL opened only, `playing=False`)
- `read_spreadsheet` (when user asked to update/append/sum: `next_hint="File read only; call update_spreadsheet to modify."`)
- `open_slack` / `open_discord` (when user asked to draft/send a message: `next_hint="Channel opened; call send_chat_message to save draft."`)
- `check_email` (when user also asked to draft a reply: `next_hint="Inbox checked; call draft_email with the exact requested subject and body."`)

### 2.5 KV-Cache Prefix Stabilization (`llama-server`)

Restructure prompt assembly in `prompt_builder.py` and `subagents.py` so the prefix stays **byte-for-byte identical** across turns of a task:

| Prompt Section | Must Be Static Across Turns? | Contents |
|---|---|---|
| `<|im_start|>system` | **YES (100% static)** | Role identity, invariant rules, static OS/User/Home/Display facts, **alphabetically sorted** tool schemas with 1-shot examples |
| First `<|im_start|>user` | **YES (100% static)** | Task objective, step instruction, initial blackboard snapshot |
| Subsequent `<|im_start|>tool` / `<|im_start|>user` turns | Dynamic (appended at tail only) | Live `ActiveWindow`, latest `state_change` / `next_hint`, latest SoM element index, latest screenshot |

**Never** mutate `ActiveWindow` or `LastAuditNote` inside `<|im_start|>system` or earlier turns—always append them to the **newest** turn at the tail of the message list. This allows `llama-server` (`--cache-reuse` / slot prefix matching) to skip re-prefilling ~800–1,200 system tokens on every turn.

---

## 3. Step-by-Step Implementation Checklist

1. **Tool Catalog & Retriever (`friday_harness/tool_retriever.py`):**
   - [ ] Create `ToolRetriever` with bilingual EN/ES keyword weights and extension/entity boosts.
   - [ ] Wire `ToolRetriever.select_tools(..., top_k=6)` into `SubAgentRunner._build_step_prompt(...)` (while keeping `allowed_set` validation covering the full capability so valid calls outside top-K are never spuriously rejected).
2. **1-Shot Examples (`friday_harness/prompt_builder.py`):**
   - [ ] Add `<example>...</example>` to all core tools in `_ALL_TOOL_SPECS`.
   - [ ] Verify total prompt token budget stays `< 1,000` tokens for a 6-tool step prompt.
3. **KV-Cache Stability (`friday_harness/subagents.py`, `friday_harness/prompt_builder.py`):**
   - [ ] Move `ActiveWindow=...` out of the `system` message in `SubAgentRunner._build_step_prompt(...)` and `HermesPromptBuilder.assemble_system_prompt(...)` into the latest turn's observation/context block.
   - [ ] Sort tool names deterministically before rendering `<tools>...</tools>`.
4. **Unified XML Syntax (`friday_harness/agent_loop.py`, `friday_harness/prompt_builder.py`):**
   - [ ] Extend `_extract_visual_actions` to parse `<tool_call>` XML into canonical action calls while preserving `agent.*` Python fallback.
   - [ ] Add `tool_format: str = "xml"` option to `build_visual_gui_messages(...)`.
5. **State-Delta Tool Observations (`friday_harness/subagents.py`):**
   - [ ] Add a concise `_format_state_delta(tool_name, tool_output, audit_report, step_description)` helper that appends a 1-line `Next:` hint when a read/open tool was called for a write/play/draft goal.

---

## 4. Invariants & Edge Cases

- **Never Hide Safety-Gated Tools:** If the user asks to `"send email"` or `"pay bill"`, `ToolRetriever` MUST include `send_email` / `pay_bill` in top-K so the model emits the call and triggers `SafetyPolicy` / HITL confirmation (as tested in `test_friday_safety_hardening.py`).
- **Exact Prefix Match Test:** Verify programmatically that `turn_1_system == turn_2_system == turn_3_system` even when `env.active_window` changes between turns.
- **No Emoji Injection:** Ensure all `<example>` strings and `next_hint` messages contain zero emojis.

---

## 5. Verification & Acceptance Criteria

Run:
```bash
./test_venv/bin/python -m pytest -q tests/test_friday_harness.py tests/test_friday_harness_invariants.py tests/test_planner_subagents.py
```

Add new tests in `tests/test_tool_retriever_and_kv_cache.py`:
1. `ToolRetriever.select_tools("append row to budget.csv and sum Cost", workspace_tools, top_k=6)` always ranks `update_spreadsheet` in the top 2.
2. `ToolRetriever.select_tools("abrir correo y responder a sarah", personal_tools, top_k=6)` ranks `check_email` and `draft_email` in top 3 (bilingual check).
3. Changing `env.active_window` from `"Desktop"` to `"Firefox"` between turn 1 and turn 2 produces **byte-identical** `<|im_start|>system` blocks.
4. `_extract_visual_actions` parses both `<tool_call><function=click_element><parameter=id>3</parameter></function></tool_call>` and legacy ` ```python\nagent.click('Play')\n``` `.

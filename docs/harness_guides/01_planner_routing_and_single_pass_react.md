# Guide 01: Planner Simplification, Capability Consolidation, GUI Handoff & GBNF Decoding

> **Priority:** High (Execute right after Guide 04, or first if focusing on routing failures).
> **Primary Files:**
> - `friday_harness/planner.py`
> - `friday_harness/subagents.py`
> - `friday_harness/agent_loop.py`
> - `friday_bridge/inference_connector.py`
> - `lfm3_inference_engines/engines/llamacpp_engine.py`

---

## 1. Problem Statement & Observed Failure Evidence

`LFM3-Omni-2B` is a small local model. Every unnecessary planning step, role switch, or free-form JSON generation compounds error probability and token latency:

1. **Clause-splitting severs arguments from actions (`planner.py::_split_compound_clauses`):**
   - In `task_01_email_check_and_reply`, `"Check unread emails in Inbox and draft an email to sarah.connor@company.com with subject '...' and body '...'"` split `body '...'` into `step_3` (`DocWriter`), leaving `step_2` (`EmailAgent`) without the body text. `EmailAgent` hallucinated a generic body.
2. **Rigid static `execution_mode="tool"` misroutes GUI tasks:**
   - In `task_07_calendar_schedule`, `"Open Calendar, click Event Title Input and type 'Architecture Review'..."` became 8 `CalendarOps` (`mode="tool"`) steps. `CalendarOps` called `set_reminder("Select Event Title Input field")` and `add_todo("Enter the event title...")`, burning 122s and 18,770 tokens.
3. **11 overlapping specialist roles confuse routing:**
   - `task_18_edit_photo` routed `"Edit image photo.png ... using resize"` to `DesktopGUI` instead of `MediaOps`.
   - `task_02_spotify_playback` routed `"search for 'Kendrick Lamar'"` to `WebResearch` (DuckDuckGo) instead of Spotify.
4. **Unconstrained decoding causes parse retries:**
   - Both `TaskPlanner` (JSON steps) and `SubAgentRunner` (`<tool_call>`) rely on regex recovery after free-form generation, wasting turns when the 2B model emits prose or malformed syntax.

---

## 2. Target Architecture

### 2.1 Single-Pass ReAct Fast Path (Bypass Multi-Step Planner for Single-Intent Goals)

Add a lightweight intent-complexity classifier `TaskPlanner.should_plan(user_goal: str) -> bool`:
- **Return `False` (use single-pass execution)** when:
  - The goal contains a single action clause (no distinct multi-domain sequence), OR
  - All detected cues map to a single capability group (e.g., `"Open Speak Now on Spotify"`, `"Resize photo.png to 80x40"`, `"Update budget.csv by appending ... and summing Cost"`, `"Check git status and commit"`).
- **Return `True` (use `TaskPlanner`)** ONLY when:
  - The goal explicitly chains **2+ distinct domains or dependent phases** (e.g., *"Search the web for X, draft a markdown report, and email it to Y"*), OR
  - Explicit multi-step sequencing (`;`, `then`, `after that`) connects independent targets.

When `should_plan()` returns `False`:
- `FridayAgentLoop.run_planned(...)` creates a **1-step `TaskPlan`** (`planning_source="single_pass"`) assigned to the resolved capability group, with the **full verbatim `user_goal`** as `step.description`.
- Zero LLM planner call is made (saves 1–2s and ~600–1,000 prompt tokens) and zero clause-splitting corruption can occur.

### 2.2 Consolidate 11 Specialists into 5 Orthogonal Capabilities

Keep all existing role names in `SubAgentRegistry._ROLE_ALIASES` for backward compatibility, but consolidate the active routing surface from 11 narrow specs down to **5 broad, non-overlapping capability specs**:

| New Canonical Role | Name | Absorbs Legacy Roles | Core Scope |
|---|---|---|---|
| `workspace` | `WorkspaceAgent` | `files`, `code`, `documents`, `system` | Local files/folders, code editing, `bash`, git, packages, CSV/docs/reports, backups, image editing (`edit_image`) |
| `web` | `WebAgent` | `browser` | Web search, documentation/tutorials, news, URL fetching, browser DOM tasks |
| `personal` | `PersonalAgent` | `email`, `calendar`, `communications`, `daily_ops` | Email, calendar/todos/reminders, Slack/Discord/Teams/Zoom, password vault, shopping/banking (HITL-gated) |
| `media` | `MediaAgent` | `media` | Spotify, YouTube, podcasts, ambient sound, local players, MPRIS/audio verification, game launching |
| `gui` | `DesktopGUI` | `gui` | Visual/accessibility-grounded desktop control (`click`, `type_text`, `hotkey`, `open_app`, `focus_window`, SoM/AT-SPI2) |

**Important:** Because each capability now has a broader tool pool, pair this consolidation with **Guide 03's Dynamic Top-K Tool Retrieval** so the 2B model still sees **≤ 7 tools per turn**.

### 2.3 Explicit `handoff_to_gui` Negotiation (Dynamic Mode Switching)

Replace static plan-time guessing of `mode="tool"` vs. `mode="visual"` with a runtime handoff tool available to `media`, `web`, `personal`, and `workspace`:

```python
# Tool signature exposed to non-GUI agents:
handoff_to_gui(
    target_window: str,   # e.g., "Spotify", "Calendar", "Firefox"
    goal: str,            # Exact visual subgoal, e.g., "Click Play next to Speak Now"
    reason: str = ""      # Why tool-only execution cannot complete the step
)
```

**Runtime behavior in `SubAgentRunner` & `FridayAgentLoop.run_planned`:**
1. When a tool specialist invokes `handoff_to_gui(...)`, OR when a tool returns `{"needs_visual_handoff": True, "target_window": ..., "visual_goal": ...}`:
   - `SubAgentRunner` finalizes the current tool step with `status="done"` and sets `verified_facts["gui_handoff"] = {"target_window": ..., "goal": ..., "reason": ...}`.
   - `FridayAgentLoop.run_planned` dynamically inserts **one** `PlanStep(subagent_role="gui", execution_mode="visual", ...)` immediately after the current step (bounded to at most 1 handoff per root step to prevent loops).
2. Additionally, add a **GUI-intent pre-check** before routing to `personal`/`media`/`workspace`: if the user goal explicitly instructs UI widget manipulation (`click ... button`, `click ... input`, `type ... into ... field`, `press enter`), route directly to `gui` (`execution_mode="visual"`) instead of `CalendarOps` or `MediaOps`.

### 2.4 Constrained Decoding (GBNF / JSON Schema) on `llama-server`

`lfm3_inference_engines/engines/llamacpp_engine.py` communicates with `llama-server` via HTTP (`/v1/chat/completions` and `/completion`). Both endpoints natively support `response_format` (JSON Schema) and `grammar` (GBNF).

1. **Extend `LlamaCppInferenceEngine.generate(...)` and `InferenceConnector.generate(...)`** to accept optional:
   - `json_schema: Optional[Dict[str, Any]] = None`
   - `grammar: Optional[str] = None`
2. **Pass through to `llama-server`:**
   - On `/v1/chat/completions`: include `"response_format": {"type": "json_object", "schema": json_schema}` when `json_schema` is set, or `"grammar": grammar` when `grammar` is set.
   - On `/completion`: include `"grammar": grammar` or `"json_schema": json_schema`.
   - When running in `simulation` or `dry_run` mode, safely ignore both parameters.
3. **Apply to `TaskPlanner`:** Pass a strict JSON Schema requiring:
   ```json
   {
     "type": "object",
     "properties": {
       "steps": {
         "type": "array",
         "minItems": 1,
         "maxItems": 6,
         "items": {
           "type": "object",
           "properties": {
             "title": {"type": "string"},
             "description": {"type": "string"},
             "role": {"type": "string", "enum": ["workspace", "web", "personal", "media", "gui"]},
             "verification": {"type": "string"}
           },
           "required": ["title", "description", "role"]
         }
       }
     },
     "required": ["steps"]
   }
   ```
4. **Apply optional GBNF grammar to tool-calling turns** (behind a config flag `use_tool_grammar: bool = True` so it can be A/B benchmarked): constrain assistant output after `</think>` to either plain text OR a valid `<tool_call>\n<function=ALLOWED_TOOL>\n(<parameter=...>...</parameter>\n)*</function>\n</tool_call>` using ONLY the step's `allowed_tools`.

---

## 3. Step-by-Step Implementation Checklist

1. **Inference Layer (`llamacpp_engine.py`, `inference_connector.py`, `subagents.py::invoke_inference`):**
   - [ ] Add `json_schema` and `grammar` kwargs to `LlamaCppInferenceEngine.generate()`, `InferenceConnector.generate()`, and `invoke_inference()`'s `candidate_kwargs`.
   - [ ] Forward `json_schema` / `grammar` in the HTTP payload to `llama-server` when non-None.
   - [ ] Add a helper `build_xml_tool_grammar(allowed_tools: Sequence[str]) -> str` in `friday_harness/action_parser.py` (or a new `friday_harness/grammars.py`).
2. **Planner (`friday_harness/planner.py`):**
   - [ ] Implement `TaskPlanner.should_plan(user_goal: str) -> bool`.
   - [ ] Fix `_split_compound_clauses` so prepositional/argument continuations (`with subject ... and body ...`, `by appending ... and summing ...`, `using resize (width=..., height=...)`) are NEVER split into separate clauses.
   - [ ] Add GUI-widget pre-check so explicit UI manipulation instructions (`click X input`, `click Y button`) resolve to `role="gui"`, `execution_mode="visual"`.
   - [ ] Pass `PLANNER_JSON_SCHEMA` into `invoke_inference(...)` inside `TaskPlanner.plan(...)` and `TaskPlanner.replan(...)`.
3. **SubAgent Registry & Handoff (`friday_harness/subagents.py`, `friday_harness/agent_loop.py`):**
   - [ ] Define the 5 consolidated capability specs (`workspace`, `web`, `personal`, `media`, `gui`) while keeping `_ROLE_ALIASES` mapping all 11 legacy role names (`files`, `code`, `documents`, `system`, `browser`, `email`, `calendar`, `communications`, `daily_ops`, `media`, `gui`) to their canonical capability.
   - [ ] Ensure `SubAgentRegistry.get("email")`, `get("files")`, etc. still work without raising `KeyError` (preserves test compatibility).
   - [ ] Register `handoff_to_gui` in `ActionParser` / `SubAgentRunner` and wire dynamic visual step insertion in `FridayAgentLoop.run_planned(...)`.

---

## 4. Invariants & Edge Cases

- **Legacy Role Compatibility:** Existing unit tests in `tests/test_planner_subagents.py` may assert `registry.get("files")` or `step.subagent_role`. Keep a feature flag or compatibility layer (`consolidated_roles: bool = True` on `SubAgentRegistry`) if needed while migrating tests cleanly.
- **No Infinite Handoff Loops:** Track `handoff_count` per root step; never allow a `gui` step to hand off to `gui` again.
- **Preserving Verbatim Literals:** In single-pass mode, `step.description` MUST equal the exact `user_goal` string so emails, paths, CSV rows, and quotes are never dropped.

---

## 5. Verification & Acceptance Criteria

Run:
```bash
./test_venv/bin/python -m pytest -q tests/test_planner_subagents.py tests/test_media_visual_bridge.py tests/test_friday_harness.py
```

Add new unit tests covering:
1. `TaskPlanner.should_plan("Update budget.csv by appending ['Chair','Office',250] and summing Cost")` returns `False` (single-pass, no clause split).
2. `TaskPlanner.should_plan("Check unread emails in Inbox and draft an email to a@b.com with subject 'S' and body 'B'")` keeps `subject` and `body` intact inside the same email step.
3. `"Open Calendar, click Event Title Input and type 'Architecture Review'..."` resolves to `gui` (`execution_mode="visual"`), NOT `calendar` (`mode="tool"`).
4. `"Edit image photo.png to photo_small.png using resize (width=80, height=40)"` resolves to `workspace` (with `edit_image` in scope), NOT `gui`.
5. `handoff_to_gui(...)` dynamically appends a visual step and terminates cleanly if already handed off once.
6. `LlamaCppInferenceEngine` includes `response_format` / `grammar` in its payload when provided and omits them when `None`.

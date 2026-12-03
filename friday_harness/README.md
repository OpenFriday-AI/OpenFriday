# Friday Harness: Plan-and-Execute Subagent Engine, Safety & Computer Use

`friday_harness` is an offline-first desktop automation, planning, perception, and safety harness engineered for compact local foundation models such as **LiquidAI `LFM3-Omni-2B-Q4_K_M`**.

---

## 1. Architecture & Modules (26 Python Modules)

```text
friday_harness/
├── __init__.py           # Package exports
├── planner.py            # TaskPlanner, TaskPlan, PlanStep & bounded recovery replanning
├── subagents.py          # 11 specialist SubAgentSpecs, SharedBlackboard & 1-by-1 SubAgentRunner
├── events.py             # Typed, secret-redacted AgentEvent protocol & AgentEventEmitter
├── agent_loop.py         # FridayAgentLoop: run_planned() 1-by-1 subagent loop & legacy MEA loop
├── action_parser.py      # XML (<tool_call>, <computer.*>), JSON & AST sandbox executor
├── auditor.py            # Deterministic ground-truth disk, process & audio verification
├── safety.py             # 4-tier RiskTier policy, fail-closed HITL gating & secret redaction
├── ledger.py             # Symlink-safe WorkspaceSnapshot diffs & redacted RunLedger
├── prompt_builder.py     # Canonical tool specs, multi-domain detection & 3-tier prompt builder
├── prompt.py             # 89-tool JSON action schema catalog & compact prompt helper
├── computer.py           # FridayComputer master facade & tool dispatcher
├── display.py            # Screen capture, downsampling & physical<->model coordinate mapping
├── mouse.py              # Smooth movement, clicks, drag & drop, scroll (Wayland uinput / Win32 / macOS)
├── keyboard.py           # Clipboard fast-typing (sensitive-mode bypass) & OS key/hotkey mapping
├── clipboard.py          # Cross-platform copy/paste (wl-copy, xclip, pbcopy, clip)
├── os_control.py         # Cross-platform app launch, window focusing (KWin/X11/Win32/macOS) & notify
├── terminal.py           # Bounded shell runner with sanitized child env & process-group timeout
├── files.py              # Safe file I/O, Downloads organizer, rename/move & XDG Trash
├── browser.py            # Web search, tutorials, RSS news, AST math quick answers & docs
├── email_manager.py      # Checking, reading, sorting, spam cleanup & policy-gated drafting
├── documents.py          # Document search, notes, HTML/Markdown reports, CSV/XLSX & review
├── communications.py     # Discord, Microsoft Teams, WhatsApp, Slack, Telegram & video channels
├── calendar_todo.py      # Schedules, RFC-5545 .ics export, reminders & to-do lists
├── media.py              # Podcasts, ambient presets & local media player control
└── daily_tools.py        # Extended workflows: git, packages, backup, image editing, timers & more
```

---

## 2. Core Design Pillars

1. **Plan-and-Execute 1-by-1 Specialist Subagents (`planner.py`, `subagents.py`)**:
   - `TaskPlanner` decomposes user requests into ordered `PlanStep`s (compact LLM JSON planning with quote-safe multi-clause/cross-domain fallback and bounded once-per-step recovery replanning).
   - `SubAgentRunner` executes steps **sequentially 1-by-1** across 11 domain-scoped specialists (`FileOps`, `CodeAgent`, `EmailAgent`, `CalendarOps`, `DocWriter`, `BrowserAgent`, `MediaAgent`, `CommsAgent`, `DailyOps`, `SystemAgent`, `GuiAgent`)—matching single-slot local GPU inference (`llama-server -np 1`).
   - Each subagent runs in a strictly isolated step context (no future-step leakage) with only its scoped tools and a bounded, secret-redacted `SharedBlackboard` of verified prior-step outputs and artifacts.
   - Edit the system instructions in `friday_harness/roles/`. The planner and recovery planner use `Orchestrator.md`. The `gui` worker uses `ComputerAgent.md` for both text and visual turns, `code` uses `SoftwareEngineer.md`, and `files` uses `Helper.md`. Other built-in workers, including the consolidated roles, have profiles in the same directory. Restart Friday to load edits.
   - The registry owns tool permissions. To add a specialist, define its role, description and tools in a `SubAgentSpec`, load its profile into `instructions`, and register the spec. The planner builds its catalog and role schema from that registry.
   - A single literal path for a file read, folder creation or Git status request can go directly to its worker. Compound goals still get a plan. Pass `single_pass_fast_path=False` to request the full planning path for these commands.
2. **Native LFM3-Omni-2B Tool Protocol (`prompt.py`, `subagents.py`)**:
   - Uses LFM3-Omni-2B's native ChatML tool-calling format (`<tools>\n{json}\n</tools>`, `<|im_start|>tool\n<tool_response>...</tool_response><|im_end|>`, `<|im_start|>assistant\n<think></think>`) so the 2B model emits accurate `<tool_call><function=...>` blocks on Turn 1.
3. **Structured UI & Bridge Telemetry (`events.py`)**:
   - Emits typed, secret-redacted `AgentEvent` records (`task_started`, `phase_changed`, `plan_created`, `plan_updated`, `subagent_started`, `tool_started`, `audit_result`, `tool_finished`, `subagent_finished`, `approval_requested`, `approval_resolved`, `task_finished`) consumed identically by `friday_bridge` IPC and `Interface` (`TaskManager`, `CurrentTaskCard`, `HarnessCard`, `ApprovalCard`).
4. **Fail-Closed Safety & Deterministic Auditing (`safety.py`, `auditor.py`, `ledger.py`)**:
   - Classifies every tool call into 4 risk tiers (`READ_ONLY`, `LOCAL_MUTATION`, `DESTRUCTIVE_LOCAL`, `EXTERNAL_OR_HIGH_RISK`), gates high-risk actions behind an interactive `HumanConfirmHook`, verifies physical disk/process/audio state deterministically, and records redacted `RunLedger` reports.

---

## 3. Usage Example

```python
from friday_bridge.inference_connector import InferenceConnector
from friday_harness import FridayAgentLoop, FridayComputer, SafetyPolicy

computer = FridayComputer(scaling_preset="720P", safety_policy=SafetyPolicy())
inference = InferenceConnector(preferred_engine="llamacpp")
loop = FridayAgentLoop(computer=computer, inference=inference)

result = loop.run_planned(
    user_goal="Check unread emails in Inbox, take a note titled 'Inbox Summary', and add a todo 'Follow up with Sarah'",
    llm_planning=True,
    on_event=lambda ev: print(ev.event_type.value, ev.step_id, ev.subagent_name),
)
print(result["status"], result["final_text"])
```

---

## 4. Cross-Platform Feature Parity

| Feature | Linux | macOS | Windows |
| :--- | :--- | :--- | :--- |
| **Screenshot** | `spectacle` (KDE) / `grim` (Wayland) / PyAutoGUI | PyAutoGUI | PyAutoGUI |
| **Downsampling** | Lanczos via Pillow | Lanczos via Pillow | Lanczos via Pillow |
| **Mouse & Keyboard** | Wayland `/dev/uinput` / PyAutoGUI | PyAutoGUI / AppleScript `System Events` | PyAutoGUI |
| **Clipboard** | `wl-copy` / `xclip` / `xsel` / `pyperclip` | `pbcopy` / `pbpaste` | `clip` / `powershell` |
| **App Launching** | App handlers / `gtk-launch` / `xdg-open` | `open -a` / `open` | `os.startfile` / `cmd /c start` |
| **Terminal Runner** | `/bin/bash` with sanitized env & PGID timeout | `/bin/zsh` or `bash` | `powershell.exe` |

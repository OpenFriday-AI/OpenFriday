# Friday Harness Generalization — AI Agent Implementation Guides

> **Audience:** Autonomous AI coding agents modifying the Jarvis / OpenFriday codebase (`/home/neithanvv/Desktop/Projects/Jarvis`).
> **Target Model:** Local `LiquidAI LFM3-Omni-2B` (Q4_K_M / BF16 via `llama-server` on Vulkan/CPU).
> **Mission:** Evolve `friday_harness/` from brittle, task-specific heuristics into a **general-purpose, high-reliability desktop agent harness** tailored to a 2B-parameter multimodal model.

---

## Why These Guides Exist

Live evaluations (`logs/live_probes/planned_batch/batch_report.json`, `logs/live_probes/planned_visual_batch/batch_visual_report.json`, and `logs/live_probes/task_02_spotify_speak_now_iter2/probe_result.json`) show that most day-to-day task failures stem from **harness architecture friction**, not raw model inability:

| Failure Mode | Observed Evidence | Root Cause | Addressed In |
|---|---|---|---|
| Argument severing & misrouting | `task_01` split `body '...'` into `DocWriter`; `task_07` ran 8 `CalendarOps` tool steps for a GUI flow; `task_18` routed image resize to `DesktopGUI` | Fragile regex clause-splitting + 11 overlapping specialists + static `execution_mode` | [Guide 01](./01_planner_routing_and_single_pass_react.md) |
| Blind pixel-coordinate clicking | `task_02_spotify_speak_now_iter2` spent 98s & 22k tokens clicking `(792, 293)` without hitting Play | Raw `(x, y)` regression on 1024x576 screenshots without AT-SPI2 / Set-of-Marks | [Guide 02](./02_visual_grounding_som_atspi_and_dom.md) |
| Tool confusion & latency bloat | `task_09` called `read_spreadsheet` twice instead of `update_spreadsheet`; `task_02` searched `"speak now on spotify"`; 10–23k tokens/task | Large static tool dumps, no 1-shot examples, dual XML/Python syntaxes, broken KV-cache prefixes | [Guide 03](./03_prompting_tool_retrieval_and_kv_cache.md) |
| Verifier false-negatives & no repair | `task_12` failed on pre-move path; `task_05` & `task_16` failed as "uninformative"; `task_01` passed with hallucinated body | Naive path extraction, uncalibrated `tool_fact` checks, no content checks, no repair loop | [Guide 04](./04_verifier_calibration_and_repair_loop.md) |
| Benchmark overfitting & zero learning | Repeated regex patches for specific apps (`presentation`, `calendar`, `spotify`) | No held-out paraphrase/bilingual evals and no episodic recipe reuse | [Guide 05](./05_generalization_evals_and_episodic_memory.md) |

---

## Recommended Execution Order

Execute guides in this order to maximize reliability gains per change while keeping the test suite green at every step:

```mermaid
flowchart LR
    G4["04: Verifier Calibration & Repair Loop\n(Quickest ROI, unblocks evals)"] --> G1["01: Planner, Routing & GBNF\n(Eliminates misrouting & parse retries)"]
    G1 --> G3["03: Prompting, Top-K Tools & KV-Cache\n(Cuts tokens & improves tool accuracy)"]
    G3 --> G2["02: AT-SPI2, Set-of-Marks & DOM\n(Fixes real-world desktop & web GUI)"]
    G2 --> G5["05: Held-Out Evals & Episodic Memory\n(Measures & compounds generalization)"]
```

1. **[04_verifier_calibration_and_repair_loop.md](./04_verifier_calibration_and_repair_loop.md)** — Fix measurement first so evals stop producing false negatives/positives, and add a 1-turn repair loop.
2. **[01_planner_routing_and_single_pass_react.md](./01_planner_routing_and_single_pass_react.md)** — Bypass planner for single-intent tasks, consolidate 11 roles to 4–5 capabilities, add `handoff_to_gui`, and enable `llama-server` GBNF/JSON schema decoding.
3. **[03_prompting_tool_retrieval_and_kv_cache.md](./03_prompting_tool_retrieval_and_kv_cache.md)** — Add top-K tool retrieval, 1-shot schema micro-examples, unified `<tool_call>` XML syntax, state-delta tool responses, and KV-cache prefix stabilization.
4. **[02_visual_grounding_som_atspi_and_dom.md](./02_visual_grounding_som_atspi_and_dom.md)** — Introduce AT-SPI2 accessibility indexing, Set-of-Marks (SoM) overlays + OCR fallback, optional Playwright/CDP browser grounding, and MPRIS-first media control.
5. **[05_generalization_evals_and_episodic_memory.md](./05_generalization_evals_and_episodic_memory.md)** — Build seen vs. held-out paraphrase/bilingual eval suites and a local episodic recipe memory store.
6. **[06_docker_gui_sandbox.md](./06_docker_gui_sandbox.md)** — Isolated Docker GUI desktop sandbox (`Xvfb` + `openbox` + `Firefox ESR` + `AT-SPI2` + `tesseract` + virtual PulseAudio + `noVNC`) for unrestricted AI testing against host `llama-server`.

---

## Global Rules for AI Agents Working on These Guides

Every agent implementing any guide MUST obey these invariants (from `AGENTS.md` and `friday_harness/`):

1. **Preserve SafetyPolicy & HITL Gating:** Never bypass `SafetyPolicy`, `_GuardedComputerProxy`, or `HumanConfirmHook`. High-risk actions (`send_email`, `git_push`, `install_package`, `pay_bill`, `checkout_order`, `empty_trash`, live chat sends) MUST remain fail-closed.
2. **Preserve Secret Redaction & Zero-Emoji Contract:** All serialized plans, blackboard entries, events, and verifier reports MUST pass through `redact_secrets(...)` and `ActionParser.strip_emojis(...)`.
3. **Never Block the UI Thread:** All inference, OCR, AT-SPI2 traversal, and disk/network I/O MUST run inside background workers (`friday_bridge/` / `friday_harness/`), never on the Qt GUI thread.
4. **No Destructive Git or Filesystem Ops:** Never run `rm -rf`, `git reset --hard`, or commit model weights / cache artifacts.
5. **No New Hardcoded App-Specific Hacks:** Do NOT add new `if "spotify" in low:` or `if win_low == "calendar":` special cases to fix eval failures. Fix the underlying general primitive instead.
6. **Always Run Tests Inside the Docker Sandbox (Never on the Host GUI):** Tests in `tests/test_friday_harness.py` and `tests/test_media_visual_bridge.py` can launch real browser windows/URLs when run on a host with an active display. Always run `pytest` and live probes inside the isolated Docker GUI sandbox ([Guide 06](./06_docker_gui_sandbox.md)):
   ```bash
   ./docker/sandbox.sh up
   ./docker/sandbox.sh exec python -m pytest -q tests/
   ```
   All existing tests in `tests/test_friday_harness*.py`, `tests/test_planner_subagents.py`, `tests/test_verifier_subagent.py`, `tests/test_friday_safety_hardening.py`, and `tests/test_daily_20_workflows.py` must pass (or be cleanly updated when a guide intentionally supersedes an old contract, with explicit notes in the PR/summary).

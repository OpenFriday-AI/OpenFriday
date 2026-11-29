# Guide 04: Verifier Calibration, Closed-Loop Repair & General Perceptual Loop Detection

> **Priority:** Immediate / Highest ROI (Execute FIRST — eliminates false-negative eval failures and unlocks self-correction).
> **Primary Files:**
> - `friday_harness/verifier.py`
> - `friday_harness/agent_loop.py`
> - `friday_harness/auditor.py`

---

## 1. Problem Statement & Observed Failure Evidence

`logs/live_probes/planned_batch/batch_report.json` reveals four concrete defects in `VerificationSubAgent` and visual loop guards:

1. **False-negative on moved/renamed files (`task_12_organize_rename_move_files`):**
   - The agent created `Downloads/Finance`, renamed `invoice_raw.pdf` → `invoice_2026.pdf`, and moved it to `Downloads/Finance/invoice_2026.pdf` (100% correct).
   - `VerifierAgent` failed the task (`verdict="failed"`) because `_discover_artifact_paths` extracted `invoice_2026.pdf` as an expected file at `/tmp/.../invoice_2026.pdf` (pre-move path) and asserted it must exist on disk.
2. **False-negative on valid non-file tool outputs (`task_05_join_video_call`, `task_16_shop_compare_and_checkout`):**
   - Both `join_video_call` and `compare_prices` succeeded and passed `DeterministicAuditor` (`audit_passed=True`, `"Compared prices for 'Mechanical Keyboard' (2 offers)"`).
   - `VerifierAgent` rejected both with: `"Tool '...' produced empty/uninformative output"` because `tool_fact` checking looked for a non-empty string on a field that wasn't populated when `tool_history` stored structured dicts or step outputs.
3. **False-positive on hallucinated content (`task_01_email_check_and_reply`):**
   - `VerifierAgent` returned `passed=True` (`verdict="verified"`) even though the drafted email body was completely hallucinated (`"Dear Sarah, This is a follow-up..."`) instead of the exact quoted body requested by the user (`"Hi Sarah, I reviewed the slides and the latency metrics look solid."`).
4. **Open-loop verification & hardcoded visual app guards:**
   - When `VerifierAgent` catches a genuine miss (e.g., `task_09`: `"CSV 'budget.csv' is missing requested Total/Sum row"`), `FridayAgentLoop.run_planned` immediately aborts with `status="verification_failed"` instead of letting the executor fix it in 1 bounded repair turn.
   - Meanwhile, `FridayAgentLoop._validate_visual_action` contains hardcoded app-specific rules for `"presentation"`, `"calendar"`, `"add slide"`, etc., which do not generalize to arbitrary desktop apps.

---

## 2. Target Architecture

### 2.1 Post-Condition File Mutation Tracking (`verifier.py::_discover_artifact_paths`)

Track file mutations across `tool_history` as a simple **source → destination lineage map** before asserting `file_exists`:

1. Scan `tool_history` in execution order:
   - On `rename_file(path=src, new_name=...)` → record `superseded_paths.add(resolve(src))` and `final_dest[src] = resolve(new_path)`.
   - On `move_file(src_path=src, dest_dir=dst)` → record `superseded_paths.add(resolve(src))` and `final_dest[src] = resolve(dst / Path(src).name)`.
   - On `move_to_trash(path=src)` → record `superseded_paths.add(resolve(src))`.
2. **Transitive resolution:** If `A` was renamed to `B` and `B` was moved to `C`, mark both `A` and `B` as superseded intermediate paths, and verify ONLY `C` exists on disk.
3. **Bare filename resolution:** Never resolve a bare filename from the objective (like `'invoice_2026.pdf'`) to `workspace_root / filename` if a matching filename already exists at a verified destination inside `tool_history` (e.g., `workspace_root / "Downloads/Finance/invoice_2026.pdf"`).

### 2.2 Calibrate `tool_fact` Evidence Extraction (`verifier.py::verify`)

Fix the `"Tool '...' produced empty/uninformative output"` bug:
- When building `tool_fact` evidence for a tool call from `tool_history` / `SharedBlackboard`:
  - Inspect `entry.get("output")`, `entry.get("result")`, `entry.get("message")`, `entry.get("audit_reason")`, and `blackboard.facts.get(f"{step_id}_output")`.
  - A tool call with `ok=True` and `audit_passed=True` that returned structured fields (e.g., `offers`, `meeting_id_or_url`, `platform`, `url`, `message`, `status`) is **concrete evidence**, NOT empty output.
  - Only mark `tool_fact` as failed when the tool returned `success=False`, `audit_passed=False`, OR every payload field is empty/bare-pass (`""`, `"ok"`, `"done"`).

### 2.3 Contract-Based Quoted-Literal Content Verification (`verifier.py`)

Generalize content verification so it catches hallucinated bodies/messages across **all** artifact types (email drafts, chat drafts, markdown/text files, CSV rows, git commits):

1. Extract explicit literal requirements from `objective` using a general helper `_extract_literal_requirements(objective: str)`:
   - Quoted strings associated with `body '...'`, `saying '...'`, `message '...'`, `subject '...'`, `with message '...'`, `title '...'`.
   - Bracketed list literals like `['Chair', 'Office', 250]`.
2. For each verified text/EML/JSON/CSV artifact produced during the run:
   - **Email draft (`.eml`)**: If objective specified an explicit quoted `body`, normalize whitespace and verify that the drafted email body contains the requested literal (or ≥ 85% token overlap for minor punctuation differences). Fail with a specific, actionable message:
     `"Email draft body mismatch: expected 'Hi Sarah, I reviewed the slides...', got 'Dear Sarah, This is a follow-up...'"`.
   - **Chat draft (`.json`)**: Verify `payload["message"]` matches the requested quoted message.
   - **CSV (`.csv`)**: If objective included a row literal `['Chair', 'Office', 250]`, verify a matching row exists in the parsed CSV.
   - **Git commit**: Verify `last_commit_subject` matches the requested commit message.

### 2.4 Bounded 1-Turn Verifier-to-Executor Repair Loop (`agent_loop.py::run_planned`)

Transform `VerifierAgent` from a passive gate into a **closed-loop self-correction step**:

```mermaid
flowchart LR
    Exec["Execute Plan Steps"] --> Ver["VerifierAgent.verify()"]
    Ver -- "passed=True" --> Done["Complete"]
    Ver -- "passed=False & repair_attempts == 0" --> Repair["Inject 1 Bounded Repair Step\nwith exact failed check details"]
    Repair --> ReVer["VerifierAgent.verify()"]
    ReVer -- "passed=True" --> Done
    ReVer -- "passed=False" --> Fail["verification_failed"]
```

**Implementation rules:**
1. Allow at most `max_verification_repairs: int = 1` per run (prevents infinite loops and bounds latency).
2. Only trigger repair when `report.checks` has at least one **actionable failed check** (e.g., `csv_data`, `email_draft` content mismatch, `file_exists`, `visual_screenshot_verification`), NOT when the failure is a `secret_redaction_audit` violation or user cancellation.
3. Build a focused repair `PlanStep`:
   - `title`: `"Repair: <first failed check name>"`
   - `description`: `"Verification failed with the following discrepancy: <failed_check_details>. Fix this exact issue on the existing artifact/window without redoing already-completed work. Original goal: <objective>"`
   - `subagent_role`: inherit from the last executed step (or `"gui"` if `visual_screenshot_verification` failed).
4. Emit `PLAN_UPDATED` and `SUBAGENT_STARTED` events so the desktop UI reflects the repair transparently.

### 2.5 General Perceptual Screen-Diff Loop Detector (`agent_loop.py`)

In `run_visual_gui_task`, replace fragile app-specific heuristics in `_validate_visual_action` (e.g., hardcoded `if win_low == "presentation":`, `if win_low == "calendar":`) with a **general state-change detector**:

1. **Fast Perceptual Hash / Frame Diff (`_compute_frame_diff(b64_before, b64_after) -> float`):**
   - Downscale both images to `64x36` grayscale using Pillow and compute mean absolute pixel difference normalized to `[0.0, 1.0]` (takes `< 3 ms`, zero extra dependencies).
2. **Stagnation Detection:**
   - After each visual action (`click`, `click_element`, `type_text`, `hotkey`), compare the pre-action and post-action screenshots (and AT-SPI2 element count/focused element if Guide 02 is active).
   - If `frame_diff < 0.004` (essentially zero visual change) for **2 consecutive actions**:
     - Automatically inject a generic, app-agnostic reflection hint:
       `"Your last 2 actions produced no visible change on screen (diff=0.1%). The target may be unfocused, off-screen, or unclickable. Try a different element ID, scroll, use a keyboard shortcut (e.g., Ctrl+L / Enter / Tab), or call agent.fail() if blocked."`
   - If `frame_diff < 0.004` for **4 consecutive actions**, escalate cleanly instead of burning the remaining step budget.
3. Keep only **truly universal** guards in `_validate_visual_action` (e.g., don't type when no app window is open, don't emit CSS selectors, don't call `done()` before any action).

---

## 3. Step-by-Step Implementation Checklist

1. **Fix `friday_harness/verifier.py`:**
   - [ ] Add mutation-lineage tracking (`superseded_paths`) in `_discover_artifact_paths` so renamed/moved source paths are excluded from `file_exists` checks.
   - [ ] Fix `tool_fact` evidence extraction so structured tool outputs (`join_video_call`, `compare_prices`, etc.) pass when `ok=True` and `audit_passed=True` with concrete payload fields.
   - [ ] Add `_extract_literal_requirements(objective)` and enforce quoted-literal content checks on `.eml` drafts, chat drafts, and `.csv` rows.
2. **Add 1-Turn Repair Loop in `friday_harness/agent_loop.py`:**
   - [ ] Add `max_verification_repairs: int = 1` parameter to `run_planned(...)`.
   - [ ] On initial `VerificationReport.passed == False`, construct and execute 1 targeted repair step using the exact failed check details, then re-run `VerifierAgent.verify()`.
3. **Add General Perceptual Screen-Diff Detector in `friday_harness/agent_loop.py`:**
   - [ ] Implement `_compute_frame_diff(b64_a: str, b64_b: str) -> float` using Pillow.
   - [ ] Track `no_change_streak` in `run_visual_gui_task(...)` and inject the generic stagnation reflection hint at streak ≥ 2, escalating at streak ≥ 4.
   - [ ] Gradually deprecate hardcoded `presentation`/`calendar` branches in `_validate_visual_action` once tests are migrated to general checks.

---

## 4. Invariants & Edge Cases

- **Never Weaken Safety Checks:** `secret_redaction_audit` failures MUST always fail verification immediately with zero repair retries.
- **No False Repairs on Intentional Mock Failures:** Ensure unit tests in `tests/test_verifier_subagent.py` that assert `verification_failed` still pass when `max_verification_repairs=0` OR when the mock executor fails to fix the discrepancy on the repair turn.
- **Headless / Blank Screenshot Handling:** If `b64_before` or `b64_after` is empty/invalid in a unit test mock, `_compute_frame_diff` must return `1.0` (assume changed) so unit tests with dummy base64 strings never trigger false stagnation.

---

## 5. Verification & Acceptance Criteria

Run:
```bash
./test_venv/bin/python -m pytest -q tests/test_verifier_subagent.py tests/test_daily_20_workflows.py tests/test_friday_harness_invariants.py
```

Add new unit tests verifying all four observed regressions:
1. **Task 12 regression:** `create_folder` + `rename_file` + `move_file` → `VerifierAgent` passes and does NOT flag the pre-move path as missing.
2. **Task 05 / Task 16 regression:** `join_video_call` and `compare_prices` with `ok=True`, `audit_passed=True`, and concrete dict fields pass `tool_fact` verification.
3. **Task 01 regression:** Email draft with a hallucinated body fails verification with an explicit body-mismatch detail, and triggers 1 repair turn that re-drafts with the exact requested body and passes re-verification.
4. **Task 09 repair test:** If `DocWriter` only called `read_spreadsheet`, `VerifierAgent` catches missing row/Total and feeds the discrepancy into 1 repair turn where `update_spreadsheet` succeeds.
5. **Perceptual diff test:** Two identical PNG frames yield `frame_diff < 0.004` and inject the stagnation hint; two visually different frames yield `frame_diff > 0.05` and reset `no_change_streak = 0`.

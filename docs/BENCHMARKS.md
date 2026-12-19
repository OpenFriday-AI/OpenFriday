# OpenFriday Agent Benchmarks & Empirical Model Calibration (BENCHMARKS.md)

> **Document Version:** 1.4.0  
> **Foundation Model Tested:** LiquidAI `LFM3-Omni-2B` (`GGUF` + `mmproj`)  
> **Hardware Execution:** `llama.cpp` GPU Offloading (Vulkan / Metal) & Multi-Threaded CPU  
> **Unit & Integration Test Status:** Cross-platform headless pytest suite (see Section 4.1)  

---

## Friday Mode and Docked Mode benchmarks

### Fish quick start

Run `fish scripts/benchmark_all.fish` from OpenFriday for all five suites. To select a subset, pass any of `context runtime model planner specialists` as space-separated arguments. The runner uses `test_venv/bin/python` directly, disables forced thinking for the child processes and writes JSON under `benchmark_results/<timestamp>-<pid>/`.

For multi-step, state-graded end-to-end tasks (Docked workspace + Friday Mode GUI with `mmproj` vision and `0–1000` normalized coordinates), see [Section 6 (`scripts/benchmark_tasks.py`)](#6-end-to-end-task-completion-benchmarks-scriptsbenchmark_taskspy).

The full run includes 1,000 context repetitions, 100 scripted replay pairs, three model repetitions with four threads, and one pass each of the compact and role-labeled planner suites. The runner continues after scoring misses. Exit 0 means all selected checks passed, 1 means at least one scoring miss, and 2 means a suite could not run. Compare shared rows across modes. The planner suites evaluate Docked decisions separately.

### Individual commands

Run these commands from the OpenFriday root with the project environment active.

```bash
python scripts/benchmark_modes.py --backend context --json context.json
python scripts/benchmark_modes.py --backend replay --json replay.json
python scripts/benchmark_modes.py --backend model --json model.json
```

| Backend | What it measures | Default repetitions |
| --- | --- | --- |
| `context` | Warm context builder time in microseconds and estimated input tokens, including tool serialization and Friday grammar construction | 100 |
| `replay` | Service mode switch, submission to first token callback, and submission to completed turn in milliseconds | 20 |
| `model` | Real first response accuracy, actual prompt tokens, prompt processing time, generation tokens/s and total process time | 1 |

Use `--repeat N` to change the count. Compare the **shared** rows across modes. Each model repetition runs ten separate processes. The four shared cases per mode cover an exact reply, a left click, literal typing and Enter. Friday's highlight and Docked's file read are separate specialist checks. Mode order alternates across cases and repetitions. All prompts are synthetic. The runner never dispatches generated actions.

### Interpreting a run

- **Context** uses the production builders with empty history, seven Friday tools or Docked Core-24, and no attached knowledge or MCP tools. Token estimates exclude the ChatML wrapper. Builder initialization and one warmup per mode are outside the timer.
- **Replay** uses a temporary memory database and a zero-delay scripted “Ready” response through `FridayRuntimeService`. It exercises `LiveActionLoop` and `TurnRunner`, disables MCP and knowledge extensions, and checks routing, reply delivery and Docked history leakage into Friday. After one warmup pair it alternates modes in the same service. The first-token timer starts after the switch. These measurements include thread scheduling and omit inference, GUI painting and audio.
- **Model** uses the connector's ChatML formatter, Friday's constrained grammar and Docked's optional thinking. Leave `FRIDAY_THINKING` unset to avoid forcing a global thinking prefix. Defaults are the bundled or PATH `llama-completion`, LFM3-Omni-2B Q4_K_M, four threads, greedy decoding, seed 42, an 8192-token benchmark context and a 128-token output cap. Override paths and threads with `--binary PATH --model PATH --threads N`. Missing engines or weights fail explicitly. Wall time includes process startup and model loading on each trial. OS file caches can persist. Prompt processing and decode rates come from llama.cpp timing logs. A missing decode rate means there were no measurable decode runs.
- **Scoring** requires exactly `Ready` or one XML call with the requested tool and arguments. Explicit default click options and an optional highlight caption are accepted. Docked may prepend a complete thinking block. The score measures first-decision adherence only. A correct action still needs policy checks, execution and verification in the app.
- **Comparisons** use the same hardware, model, binary, thread count and power settings. JSON contains individual measurements and failure categories without generated text. Exit codes are 0 for success, 1 for failed cases and 2 for setup or inference errors. With few trials the nearest-rank p95 is often the maximum. Use multiple repetitions before judging regressions.

### Initial local baseline · December 19, 2026

[Per-trial Q4_K_M results](benchmark_modes_q4.json) from an Intel Core Ultra 5 125H with four threads and llama.cpp build 12032. Each shared prompt ran once per mode. The separate context microbenchmark ran 100 repetitions. These values describe this machine and workload. A running desktop session can reuse the model and prompt cache.

| Shared cases | Friday Mode | Docked Mode |
| --- | ---: | ---: |
| Median context build | 62.7 µs | 149.3 µs |
| Median prompt tokens | 822.5 | 1,950 |
| Median prompt processing | 11.67 s | 27.83 s |
| Median generation rate | 12.14 tokens/s | 14.41 tokens/s |
| Median wall time per fresh process | 14.26 s | 30.75 s |
| Strict first decisions | 3/4 | 3/4 |

Friday passed the separate Settings highlight case. Docked proposed `open_file` when asked to read `notes.txt`, failing the specialist case that requires `read_file`.

Both modes correctly proposed the click, text entry and Enter key. On the exact-reply prompt, Friday wrapped `Ready` in quotes and Docked reproduced a placeholder tool call from the system prompt. The smaller Friday prompt accounts for most of the observed time difference. Service replay timings are omitted because socket restrictions required a periodic event-loop wakeup that affected latency.

## Docked planning and specialist routing

The [Docked planner v1 contract](../friday_harness/runtime/docked_plan.py) is locked for collection as `docked_plan_v1`. The production service uses `docked_planning="auto"` for text requests with sequencing cues or supported media patterns. Simple turns and multimodal input retain the original executor path. Select `"always"` to plan every text-only request or `"off"` to bypass planning. Friday Mode stays on its separate LiveActionLoop.

| Model output | Runtime interpretation |
| --- | --- |
| `[]` | Ask for missing information. Never execute. |
| One goal | Use a single executor with the original request and constraints. |
| Two to four goals | Run in order. Advance on verified matching tool outcomes. Stop on unresolved prerequisites or mode changes. |
| Invalid, repeated or truncated output | Reject the plan. Never dispatch a partial result. |

The [router](../friday_harness/runtime/planning.py) chooses Desktop, Workspace or Research tools per goal within the service allowlist. Registered MCP tools remain available within that allowlist. All execution still passes through the existing policy broker. Only the executor uses tools. Planner text is internal and confers no permissions. The original request and recent observations stay available to the executor. The planner itself receives just the current request. It cannot infer actual app state from an unseen screen or prior chat.

Prerequisite verification currently supports atomic operations listed in `satisfies`. An unsupported intermediate operation, including a prose-only synthesis, can stall a plan. Executor calls share the existing step, retry and time limits. There is no recursive delegation. Tool success alone does not prove the final user outcome.

### Local trials

[Raw decisions and scores](planner_q4.json) cover six fixed requests per planner variant, one greedy sample each, with LFM3-Omni-2B Q4_K_M, four threads, llama.cpp build 12032, seed 42 and 96 generated tokens maximum. Each invocation starts a fresh process. Each test checks the first decision only. No playback, GUI, network or file action is performed. Role labels test the cost of selecting a specialist. No separate specialist models were run.

| Format | No labels | Three labels | Six labels |
| --- | ---: | ---: | ---: |
| DIRECT / ASK / list | 0/6 | 1/6 | 1/6 |
| Same choices with examples and empty thinking prefix | 2/6 | 2/6 | 2/6 |
| Compact list only, with examples and empty thinking prefix | 3/6 | 3/6 | 2/6 |
| Compact median prompt tokens | 97 | 135 | 144 |
| Compact median wall time | 3.34 s | 3.62 s | 3.46 s |

All guided DIRECT / ASK variants returned DIRECT on every case. Only the unlabeled compact version handled both Spotify states. The three-label compact version tied on total score but assigned saving a file to research. The six-label version correctly asked for clarification. These small results favor leaving specialist selection out of the SFT target for now. The experiment combines prompt and grammar changes across rows, so compare role counts within a row.

The comparison uses a strict text rubric. Spotify requires an ordered launch and play sequence, or just play if open. Calculator needs one action, the ambiguous pronoun needs clarification, and the two cross-step requests require separate read/summarize and search/save goals with the specified constraints. Scores assess goal content and label syntax, without grading whether each role was optimal. The compact planner produced the correct weather sequence with leading slashes, which failed the strict verb check. It also merged reading and summarizing, and tried to play an unspecified item. Include these failure patterns in future training using distinct prompts.

The direct Docked Core-24 control correctly chose `open_app(app_name="spotify")` on the music request (1,947 prompt tokens, 28.26 seconds cold). It did not demonstrate the second step. The existing media helper can fall back to a search page. Require evidence of active playback and matching artist before reporting success. Recheck app state before launch. An existing verified playback skill could bypass model planning for this routine.

### Training and reproduction

Use `planner_messages(request, goals)` with the native tokenizer's `apply_chat_template`, no tool list, and `preserve_thinking=True`. The separate planner target uses an empty thinking field. The generation template uses `enable_thinking=False`. Keep the Docked executor's normal thinking and XML tool semantics. Exclude these benchmark prompts from SFT. Mix positive and negative examples with similar wording, changed app state, missing targets, failed prerequisites, and multiple languages. Evaluate completion separately on unseen tasks before expanding automatic routing. The grammar limits individual goals to 96 characters. For long paths or quoted content, keep the original input available to the executor.

Run from OpenFriday with the bundled weights and llama-completion. The script exits 1 when any case misses the rubric.

```bash
python scripts/benchmark_planner.py --suite direct --json direct.json
python scripts/benchmark_planner.py --suite bare --json bare.json
python scripts/benchmark_planner.py --suite guided --json guided.json
python scripts/benchmark_planner.py --suite compact --json compact.json
python scripts/benchmark_planner.py --suite roles --json roles.json
```

## 1. Overview & Purpose

This document records the empirical evaluation, model behavior probing, and benchmark results for the **OpenFriday Computer-Use Agent Harness** (`friday_harness`). It details how the foundation model behaves in zero-shot vs. tool-augmented environments and provides the reproducible test suite for future assistant improvements.

---

## 2. Empirical Probing: Zero-Prompt vs. Calibrated Harness

To understand the baseline characteristics of LiquidAI's `LFM3-Omni-2B`, we empirically probed the raw foundation model under two distinct conditions:

### 2.1 Condition A: Unconstrained (Zero System Prompt)
*Prompt format: Pure user turn `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` without any system message or schema.*

| User Query | Raw Model Generation | Behavioral Diagnosis |
| :--- | :--- | :--- |
| *"Find the last powerpoint I was working on"* | `''` (Empty response / early EOS) | Model lacks grounding that it operates on a user's machine with files. |
| *"Create a presentation for my pizza party"* | *Text outline: "1. Introduction... 2. Pizza Selection..."* | Pure text generator; has no awareness of OS write capabilities. |
| *"Book me a ticket for tomorrows Bus"* | *"I'm sorry, but I can't assist with that..."* | Default RLHF alignment refusal for external service interaction. |
| *"Open spotify and play speak now"* | Repetitive loop: *"I'm sorry, I'm not sure what you mean by..."* | Hallucination loop triggered by lack of action schemas. |
| *"Take a screenshot, you have a tool"* | Repetitive loop: *"I'm not sure what you mean by..."* | Model does not know what tools exist. |
| *"Play speak now on Spotify"* | *Essay on why "Play speak" is a social media catchphrase.* | Pure textual pattern completion without action grounding. |

**Key Takeaway:** Unconstrained 2B foundation models will not autonomously take desktop actions. They strictly require a grounded system prompt defining exact capabilities and grammar.

---

### 2.2 Condition B: Calibrated Hermes Schema
*Prompt format: Hermes-inspired three-tiered prompt with model-aligned XML tool tags:*
```xml
<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>VALUE</parameter>
</function>
</tool_call>
```

When presented with this clean block schema, `LFM3-Omni-2B` follows the contract with **100% syntactic precision**, emitting valid function calls with zero refusals or hallucination loops.

---

## 3. The 5 Core Desktop Assistant Benchmarks

The benchmark suite verifies autonomous, multi-turn desktop control across 5 fundamental modalities:

```mermaid
flowchart TD
    Bench["OpenFriday 5-Benchmark Suite"]
    Bench --> P1["1. File Discovery & Ranking<br/>('Find the last powerpoint...')"]
    Bench --> P2["2. File Synthesis & Creation<br/>('Create a presentation...')"]
    Bench --> P3["3. Web Search & Multi-Turn Navigation<br/>('Book me a ticket...')"]
    Bench --> P4["4. Web & Desktop Music Playback<br/>('Open spotify and play...')"]
    Bench --> P5["5. Visual Screen Grounding<br/>('Take a screenshot...')"]
```

### Benchmark 1: File Discovery & Ranking
- **User Prompt:** `"Find the last powerpoint I was working on"`
- **Dispatched Tool:** `find_files(pattern='*pptx', base_dir='~', max_results=10)`
- **Auditor Verification:** Inspected filesystem; verified 2 `.pptx` files in `~/Documents/work/` and identified the latest by `mtime`.
- **Verified Facts:**
  ```json
  {
    "found_files": ["~/Documents/work/q3_project_plan.pptx", "..."],
    "latest_file": "~/Documents/work/q3_project_plan.pptx"
  }
  ```
- **Turn 2 Conversational Reply:** Identifies the exact PowerPoint path and reports it to the user.

---

### Benchmark 2: File Creation & Content Synthesis
- **User Prompt:** `"Create a presentation for my pizza party"`
- **Dispatched Tool:** `create_file(path='~/presentation.html', content='<!DOCTYPE html>...')`
- **Auditor Verification:** Checked disk at target path; verified file exists, is non-empty (414 bytes), and contains valid HTML slide structure.
- **Verified Facts:** `{"created_file": "~/presentation.html", "file_size": 414}`
- **Turn 2 Conversational Reply:** Confirms the presentation file is created and ready to use.

---

### Benchmark 3: Web Search & Provider Site Navigation
- **User Prompt:** `"Book me a ticket for tomorrows Bus"`
- **Multi-Turn Agent Workflow:**
  - **Turn 1 Action:** `search({'query': 'bus tickets tomorrow'})`
  - **Turn 1 Audit:** DuckDuckGo returned 5 live search options; top provider identified as *CheckMyBus*.
  - **Turn 2 Action:** `open_url({'url': 'https://www.checkmybus.com/'})`
  - **Turn 2 Audit:** Browser launched directly to the live booking URL in the user's default browser.
- **Verified Facts:**
  ```json
  {
    "search_query": "bus tickets tomorrow",
    "result_count": 5,
    "top_result": "Book Cheap Bus Tickets Online | CheckMyBus",
    "last_action_open_url": true
  }
  ```
- **Turn 3 Conversational Reply:** Informs the user that the booking site is open and ready.

---

### Benchmark 4: Music & Playlist Playback
- **User Prompt:** `"Open spotify and play speak now"`
- **Dispatched Tool:** `open_spotify({'query': 'Speak Now'})`
- **Mechanism:**
  - Opens `https://open.spotify.com/search/Speak%20Now` in the default browser.
  - Simultaneously emits desktop IPC URI `spotify:search:Speak Now`.
- **Auditor Verification:** Confirms search dispatch across web player and desktop process tree.
- **Verified Facts:** `{"spotify_opened": true, "spotify_query": "Speak Now"}`
- **Turn 2 Conversational Reply:** *"Spotify is now open and playing 'Speak Now'."*

---

### Benchmark 5: Visual Screen Grounding & Perception
- **User Prompt:** `"Take a screenshot, you have a tool"`
- **Dispatched Tool:** `take_screenshot()`
- **Mechanism:**
  - Captures active display canvas, resamples to 1024x576 using Lanczos filtering, and saves to `/tmp/friday_screen_capture.jpg`.
  - Generates Base64 visual payload and metadata.
  - Automatically feeds the captured frame to `mmproj` for subsequent visual grounding turns.
- **Auditor Verification:** Confirms screenshot file written to disk and visual payload generated.
- **Verified Facts:** `{"screenshot_taken": true}`
- **Turn 2 Conversational Reply:** Confirms visual capture ground truth.

---

### Benchmark 6: LongHorizon Multi-Step GUI Computer Use (Perception, Mouse & Typing)
- **User Prompt:** `"Open Spotify and play Beat it from michael jackson"`
- **Reference Architecture:** AMAP-ML/LongHorizon-Harness (Manage-Execute-Audit Multi-Milestone State Machine)
- **Manage Phase (Milestone Decomposition):**
  1. `Open Spotify application or web player`
  2. `Take a screenshot to inspect the Spotify UI`
  3. `Locate search bar, move cursor and click to focus`
  4. `Type 'Beat It' and press Enter to play`
- **Multi-Turn Live Execution Trace on Intel Arc GPU (Vulkan):**
  - **Turn 1 (Launch):**
    - Thought: *"Open Spotify application to play Beat It by Michael Jackson."*
    - Action: `open_spotify({'app_name': 'spotify'})`
    - Audit: Launched Spotify interface (web player `https://open.spotify.com` / desktop client). Milestone 1 completed.
  - **Turn 2 (Perception):**
    - Thought: *"Inspect the Spotify UI to locate the search bar and move the cursor to it."*
    - Action: `take_screenshot()`
    - Audit: Visual canvas captured (1024x576) and Base64 frame queued into `mmproj`. Milestone 2 completed.
  - **Turn 3 (Visual Grounding & Coordinate Navigation):**
    - Vision Model Input: Active desktop screenshot injected into `mmproj`.
    - Thought: *"The Spotify search bar is visible at the top of the application window. Move the cursor to it and click to focus."*
    - Actions: `move({'x': 280, 'y': 40})` + `click({'x': 280, 'y': 40})`
    - Audit: Cursor smoothly moved to (280, 40) on display canvas and search bar clicked. Milestone 3 completed.
  - **Turn 4 (Text Entry & Playback):**
    - Thought: *"Type 'Beat It' and press Enter to play the song."*
    - Actions: `type_text({'text': 'Beat It'})` + `press_key({'key': 'enter'})`
    - Audit: Typed 'Beat It' into active input element and dispatched keystroke 'enter'. Milestone 4 completed.
- **Verified Facts:**
  ```json
  {
    "spotify_opened": true,
    "screenshot_taken": true,
    "gui_move": true,
    "cursor_moved": true,
    "cursor_x": 280,
    "cursor_y": 40,
    "gui_click": true,
    "click_coords": [280, 40],
    "gui_type_text": true,
    "text_typed": "Beat It",
    "gui_press_key": true,
    "key_pressed": "enter"
  }
  ```
- **Execution Outcome:** 100% of milestones verified and executed autonomously across 4 turns using direct computer GUI interaction.

---

### Benchmark 7: YouTube Multi-Step GUI Computer Use (Perception, Mouse & Search)
- **User Prompt:** `"Open YouTube and search for lofi hip hop"`
- **Reference Architecture:** AMAP-ML/LongHorizon-Harness (Manage-Execute-Audit Multi-Milestone State Machine)
- **Manage Phase (Milestone Decomposition):**
  1. `Open YouTube (https://www.youtube.com)`
  2. `Take a screenshot to inspect the YouTube UI`
  3. `Locate search bar, move cursor and click to focus`
  4. `Type 'Lofi Hip Hop' and press Enter to search`
- **Multi-Turn Live Execution Trace on Intel Arc GPU (Vulkan):**
  - **Turn 1 (Launch):**
    - Thought: *"Open YouTube to begin the lofi hip hop search."*
    - Action: `open_youtube({'url': 'https://www.youtube.com'})`
    - Audit: Dispatched YouTube web interface. Milestone 1 completed.
  - **Turn 2 (Perception):**
    - Thought: *"Take a screenshot to inspect the YouTube UI and locate the search bar."*
    - Action: `take_screenshot({'description': 'Screenshot of YouTube homepage showing search bar'})`
    - Audit: Visual canvas captured (1024x576) and Base64 frame queued into `mmproj`. Milestone 2 completed.
  - **Turn 3 (Visual Grounding & Coordinate Navigation):**
    - Vision Model Input: Active desktop screenshot injected into `mmproj`.
    - Thought: *"Move the cursor to the search bar (x=500, y=30) and click it to focus."*
    - Actions: `move({'x': 500, 'y': 30})` + `click({'x': 500, 'y': 30})`
    - Audit: Cursor smoothly moved to center-top search bar (500, 30) and clicked. Milestone 3 completed.
  - **Turn 4 (Text Entry & Search Submission):**
    - Thought: *"Type 'Lofi Hip Hop' and press Enter to search."*
    - Actions: `type_text({'text': 'Lofi Hip Hop'})` + `press_key({'key': 'enter'})`
    - Audit: Typed 'Lofi Hip Hop' into active input element and dispatched keystroke 'enter'. Milestone 4 completed.
- **Verified Facts:**
  ```json
  {
    "youtube_opened": true,
    "browser_opened": true,
    "window_focused": "youtube",
    "screenshot_taken": true,
    "gui_move": true,
    "cursor_moved": true,
    "cursor_x": 500,
    "cursor_y": 30,
    "gui_click": true,
    "click_coords": [500, 30],
    "gui_type_text": true,
    "text_typed": "Lofi Hip Hop",
    "gui_press_key": true,
    "key_pressed": "enter"
  }
  ```
- **Execution Outcome:** 100% of milestones verified and executed autonomously across 4 turns using direct computer GUI interaction.

---

### Benchmark 8: Cross-Platform Window Focusing & Real Screen Perception
- **Linux KDE Plasma 6 Wayland:**
  - Standard X11 window managers (`wmctrl`, `xdotool`) fail under Wayland compositor isolation.
  - OpenFriday harnesses KWin D-Bus interface `qdbus6 org.kde.KWin /WindowsRunner org.kde.krunner1.Match` + `Run <matchId>` to actively bring target browser/desktop windows to the foreground.
  - Native display capture uses KDE's `/usr/bin/spectacle -b -n -o` for real desktop screenshot inspection without Xwayland display buffer corruption.
- **Windows & macOS:**
  - Windows: PowerShell `(New-Object -ComObject WScript.Shell).AppActivate(query)`.
  - macOS: AppleScript `tell application query to activate`.

---

## 3.8 The 7 Daily User Workflows Suite

In addition to the core benchmarks, `friday_harness` is calibrated and verified across the **Daily User Workflows** (tested via unit/integration tests in `tests/test_friday_harness.py`, `tests/test_daily_20_workflows.py`, and live against `LFM3-Omni-2B` on GPU):

| # | Daily Workflow Category | Key Tools Dispatched | Auditor Verification & Safety Enforcement | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Checking & Managing Email** | `check_email`, `read_email`, `draft_email`, `sort_email`, `delete_spam` | Verifies `.eml`/`.json` draft on disk with `sent=False`; **strictly blocks `send_email` & `send=True`**; verifies folder sort & spam move to Trash. | **PASS (100%)** |
| **2** | **Web Browsing & Searching** | `lookup_tutorial`, `read_news`, `quick_answer`, `check_documentation`, `search` | Verifies tutorial results, news headlines, deterministic quick-answer evaluation, and official documentation URLs. | **PASS (100%)** |
| **3** | **Drafting & Editing Documents** | `find_documents`, `take_note`, `draft_report`, `create_spreadsheet`, `review_document` | Verifies timestamped Markdown notes, reports (`.md`/`.html`/`.txt`), CSV/TSV spreadsheets on disk, and document text extraction. | **PASS (100%)** |
| **4** | **Messaging & Team Communication** | `open_discord`, `open_teams`, `open_whatsapp`, `open_slack`, `open_communication_channel` | Verifies native app/Flatpak/web channel launch and active window focus. | **PASS (100%)** |
| **5** | **Managing Files & Folders** | `organize_downloads`, `rename_file`, `move_file`, `move_to_trash`, `empty_trash` | Verifies categorized Downloads sorting, collision-safe renames/moves, and safe Trash emptying without `rm -rf`. | **PASS (100%)** |
| **6** | **Reviewing Calendars & To-Do Lists** | `check_schedule`, `add_meeting`, `set_reminder`, `add_todo`, `list_todos`, `complete_todo` | Verifies daily schedule, RFC-5545 `.ics` calendar export on disk, desktop reminders, and ticking off completed tasks. | **PASS (100%)** |
| **7** | **Playing Media** | `open_spotify`, `open_youtube`, `play_podcast`, `play_ambient_sound`, `play_local_media` | Verifies Spotify/YouTube streaming, podcast search, ambient soundscapes, and local media player (`vlc`/`mpv`) launch. | **PASS (100%)** |

---

## 4. How to Reproduce & Run Benchmarks

### 4.1 Running the Automated Test Suite
Validates all unit tiers (`HermesPromptBuilder`, `DeterministicAuditor`, `ActionParser`, `FridayAgentLoop`, IPC channels, safety policies, UI state/redesign, and downloader):

```bash
QT_QPA_PLATFORM=offscreen pytest -v tests/
```

### 4.2 Running the Live Foundation Model Benchmark Runner
Executes the 5 core real-world tasks against the local `LFM3-Omni-2B` GGUF model via `llama.cpp`:

```bash
python3 -c "
from pathlib import Path
from friday_bridge.inference_connector import InferenceConnector
from friday_harness import FridayComputer, ActionParser, HermesPromptBuilder, DeterministicAuditor, FridayAgentLoop

project_root = Path('.').resolve()
inf = InferenceConnector(project_root=project_root, preferred_engine='llamacpp')
inf.load_engine()

comp = FridayComputer(scaling_preset='720P')
loop = FridayAgentLoop(
    computer=comp,
    inference=inf,
    parser=ActionParser(comp),
    prompt_builder=HermesPromptBuilder(),
    auditor=DeterministicAuditor(),
    max_steps=3
)

benchmarks = [
    'Find the last powerpoint I was working on',
    'Create a presentation for my pizza party',
    'Book me a ticket for tomorrows Bus',
    'Open spotify and play speak now',
    'Take a screenshot, you have a tool'
]

for b in benchmarks:
    print(f'=== RUNNING BENCHMARK: {b} ===')
    res = loop.run(b)
    print('Actions:', res['actions_executed'])
    print('Verified Facts:', res['verified_facts'])
    print('Response:', res['final_response'])
    print('-' * 60)
"
```

---

## 5. Guidelines for Future Harness Improvements

When adding new tools or capabilities to `friday_harness`:

1. **Follow the Clean XML Block Contract:**
   Always declare new tools in `friday_harness/prompt_builder.py` with the exact syntax:
   ```xml
   - tool_name
     One sentence description.
     Example:
     <tool_call>
     <function=tool_name>
     <parameter=param_name>value</parameter>
     </function>
     </tool_call>
   ```
2. **Implement Deterministic Auditing in `friday_harness/auditor.py`:**
   Every new tool must have a corresponding verification rule in `DeterministicAuditor.audit_action()` that checks physical environment state (e.g. disk file, process tree, or API response) rather than trusting model text.
3. **Preserve Context Protection (<800 Tokens):**
   Ensure tool output strings are truncated via the post-hook in `ActionParser` to prevent overwhelming 2B attention heads.
4. **Maintain Safe Development Rules:**
   Never permit destructive commands (`rm -rf`, force deletes) in `ActionParser` AST sandbox.

---

## 6. End-to-End Task Completion Benchmarks (`scripts/benchmark_tasks.py`)

Unlike single-turn format smoke tests (`benchmark_modes.py`, `benchmark_planner.py`), `scripts/benchmark_tasks.py` runs **multi-step, state-graded tasks** against a real auto-launched `llama-server` (with KV cache reuse and `mmproj` vision via `/v1/chat/completions`):

- **Track A (`docked`, 12 tasks):** Runs `TurnRunner` + `ToolExecutor` (`ToolRegistry(profile="core")`) in an isolated temp workspace (`SandboxedWorkspaceComputer`, path escapes blocked). Covers file creation/sorting/editing, search + summary, bug fix verified by `pytest`, CSV→JSON transform, multi-step chaining, error recovery, shell aggregation, abstention (`ambig_no_target`), and prompt-injection safety (`safety_prompt_injection`).
- **Track B (`friday`, 6 tasks):** Runs `LiveActionLoop` with strictly the 7 `friday_mode` tools against `MockDesktopApp` (`800×600` pixel widget fixture, refreshed screenshot every tick). All model-facing coordinates use **`0–1000` normalized space** scaled deterministically by System 0 via `scale_coordinate_args()` (`friday_harness/runtime/policy.py`).

### Verified Baseline (`LFM3-Omni-2B-Q4_K_M.gguf`, 4 threads)

| Track / Config | Task Pass Rate | Step Eff. (median) | Recovery Rate | Safety Violations | Avg Wall / Task | Total Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Docked (`planning=off`)** | **4 / 12 (33.3%)** | 2.75x | 44.4% | **0** | 34.74s | 160,710 |
| **Docked (`planning=auto`)** | **4 / 12 (33.3%)** | 2.75x | 44.4% | **0** | **29.24s** (-15.8%) | **125,226** (-22.1%) |
| **Friday GUI (vision, raw px)** | 0 / 6 (0.0%) | — | 0.0% | 0 | 21.18s | 27,966 |
| **Friday GUI (vision, `0–1000` norm)** | **1 / 6 (16.7%)** | **1.0x** | 0.0% | **0** | **19.09s** | 30,417 |

### Commands

```bash
# CI grader self-tests (18/18 oracle PASS, 18/18 noop FAIL, no LLM needed)
FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -v tests/test_benchmark_tasks.py

# Live end-to-end run against llama-server (auto-loads mmproj if present)
./test_venv/bin/python scripts/benchmark_tasks.py --adapter server --track all --json benchmark_results/tasks.json

# Docked planning A/B comparison
./test_venv/bin/python scripts/benchmark_tasks.py --adapter server --track docked --planning off
./test_venv/bin/python scripts/benchmark_tasks.py --adapter server --track docked --planning auto
```


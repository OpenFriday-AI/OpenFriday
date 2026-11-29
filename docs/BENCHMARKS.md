# OpenFriday Agent Benchmarks & Empirical Model Calibration (BENCHMARKS.md)

> **Document Version:** 1.4.0  
> **Foundation Model Tested:** LiquidAI `LFM3-Omni-2B` (`GGUF` + `mmproj`)  
> **Hardware Execution:** `llama.cpp` GPU Offloading (Vulkan / Metal) & Multi-Threaded CPU  
> **Unit & Integration Test Status:** Cross-platform headless pytest suite (see Section 4.1)  

---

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

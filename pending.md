# Pending Next Steps

## 1. Interface Polish, Right-Edge Docking, Decluttering & Synth Wave Logo
- **Reliable Right-Side Docking**: Ensure `AssistantWindow` cleanly docks and stays anchored to the right edge of the active monitor across Linux Wayland/KDE/GNOME, X11, macOS, and Windows (handling multi-monitor geometry, DPI scaling, and panel insets cleanly).
- **Declutter the Sidebar**: Audit and trim redundant or noisy chrome across the header, `CurrentTaskCard`, `HarnessCard`, `TranscriptCard`, and `BottomInputBar` so the workspace feels sharper, calmer, and easier to scan at a glance while keeping high-signal plan/subagent/approval state prominent.
- **Upgrade the Synth Wave Logo (`AcousticWave`)**: Refine the 60 FPS circular synth-wave core (`Interface/friday_ui/ui/acoustic_wave.py`) for cleaner visual balance, smoother state transitions (`idle`, `listening`, `thinking`, `speaking`), and higher aesthetic polish.

## 2. Multi-Task Live Evaluation Suite & Iterative Harness / Prompt Refinement
- **Real-World Daily Task Benchmark Suite**: Build an automated live evaluation harness covering realistic end-to-end user requests across desktop apps, media, browser, files, email, documents, calendar, code, and system actions—explicitly including real app-interaction tasks such as `"Open speak now on spotify"` (which currently fails to complete end-to-end).
- **Investigate & Fix App / Media Execution Gaps**:
  - Diagnose why tasks like `"Open speak now on spotify"` fail (e.g., planner decomposition vs. `MediaAgent` / `GuiAgent` handoff, Spotify URI/search/playback controls via MPRIS/DBus or visual GUI loop, screen grounding, and audio playback verification).
  - Bridge tool-based subagents seamlessly with the visual GUI automation loop (`run_visual_gui_task`) when an app requires on-screen search/clicks to finish.
- **Iterative Harness & Prompt Tuning Loop**: Measure pass rate, latency, and step accuracy against the local `LFM3-Omni-2B` model, iteratively refining specialist prompts, tool schemas, planner decomposition, and deterministic auditors until the full multi-task suite passes reliably.

## 3. Live Visual Interaction Overlay (Bounding Boxes, Animations & Effects)
- **Desktop Visual Feedback Layer**: Upgrade `ActionHudOverlay` (or add a dedicated transparent click-through full-screen overlay) so the user can clearly see where the AI is looking, moving, and acting in real time:
  - **Target Rectangles / Highlights**: Draw clean monochrome/subtle animated bounding rectangles around target UI elements, active windows, or screen regions being inspected or interacted with.
  - **Cursor Motion & Click Effects**: Render smooth animated pointer trails, click ripple rings, focus pulses, and typing/drag indicators mapped accurately from model coordinates to physical screen coordinates (`display.model_to_physical`).
  - **Subagent Action Callouts**: Pair visual highlights with concise floating labels (e.g., `MediaAgent · Click Search`, `GuiAgent · Type "Speak Now"`) and clean fade-out transitions once each action is verified.

## 4. App, Tray & Launcher Logo Redesign
- **Replace the Legacy Icon (`Interface/data/icons/io.friday.assistant.svg`)**: Replace the old rounded-rectangle pink/blue waveform icon with a crisp, modern icon that matches OpenFriday's OLED monochrome / synth-wave identity across desktop launchers, taskbars, docks, and system trays (including crisp rendering at 16px, 24px, 32px, 48px, and 128px+).

## 5. Multi-Message Crash & Stability Verification
- **Verify Second-Message / Consecutive-Query Stability**: Manually stress-test sending 2nd, 3rd, and rapid back-to-back messages (including interrupting a running task with a new prompt, clicking `Stop`, and triggering HITL approvals) on the live desktop session to confirm the `QThread` `deleteLater()` / `SIGABRT` crash fix holds under real `llama-server` workloads.
- **Check Edge-Case Crash Paths**: Verify clean shutdown from tray/close (`aboutToQuit` -> `shutdown_workers`), audio-worker + harness-worker concurrency, and IPC (`bridge.py`) + in-process UI transitions without crashes or leaked background processes.

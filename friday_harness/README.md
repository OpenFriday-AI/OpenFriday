# Friday Harness — Persistent Runtime, Safety, Perception & Computer Use

`friday_harness` is the offline-first persistent runtime, policy broker, perception engine, and OS/GUI automation layer powering **OpenFriday**—both **Docked Mode** (`docked`, deliberative agent & orchestrator) and **Friday Mode** (`friday_mode`, isolated live-stream human-I/O motor loop)—on compact local multimodal models such as **LiquidAI `LFM3-Omni-2B-Q4_K_M`**.

[Docked planner v1](../docs/BENCHMARKS.md#docked-planning-and-specialist-routing) produces up to four goals for selected text requests. The runtime chooses Desktop, Workspace or Research tools per goal. Friday Mode bypasses the planner.

---

## 1. Architecture & Modules

```text
friday_harness/
├── runtime/
│   ├── service.py            # FridayRuntimeService: dedicated asyncio loop, scheduler pump, approvals, diagnostics
│   ├── runtime.py            # FridayRuntime: EventBus, WorldStateReducer, AttentionEngine, PriorityScheduler
│   ├── context.py            # ContextBuilder & LiveMotorContextBuilder: static Friday prefix & dynamic user-turn state
│   ├── live_loop.py          # LiveActionLoop: pinned frame snapshots, 1-3 action micro-batches, delta bbox, live steering
│   ├── tools.py              # ToolExecutor: XML/JSON tool parser, 0-1000 scaling, synthetic-input hooks & PolicyBroker
│   ├── turns.py              # TurnRunner: bounded multi-step tool loop (max 20 steps, 2 retries) & episodic summaries
│   ├── perception_service.py # PerceptionService: cached capture, HUD self-mute, window_id, <=2 FPS buffer & exclusions
│   ├── policy.py             # 5-tier fail-closed PolicyBroker, state-bound ApprovalGrants & exclusive GuiLease
│   ├── memory.py             # MemoryCore (SQLite WAL + FTS5) + volatile RAM SensoryRingBuffer
│   ├── scheduler.py          # Deterministic AttentionEngine & PriorityScheduler (<100 ms emergency stop)
│   ├── state.py              # Immutable WorldState & single-writer WorldStateReducer
│   └── events.py             # Priority-queued RuntimeEventBus with coalescing and never-drop safety events
├── input_monitor.py          # Cross-platform UserInputOverrideMonitor (Wayland /dev/input evdev + synthetic suppression)
├── grammars.py               # GBNF & JSON Schema builders (single-call default, optional 1-N micro-batch)
├── tool_registry.py          # Unified Core Toolset (24 local/GUI primitives) + dynamic MCP tool registration
├── knowledge_tools.py        # Structured read-only retrieval (memory_search, web_search, fetch_page, local_doc_search)
├── mcp_client.py             # Stdio & Streamable HTTP MCP clients + MCPManager & JSON config persistence
├── perception.py             # AdaptiveScreenBuffer (dHash + cursor mask + exclusions), CoordinateBinder, AccessibilityProvider
├── sandbox.py                # OS-level command sandboxing (Linux bwrap, macOS seatbelt, honest fallback)
├── paths.py                  # Canonical stdlib-only OS storage resolver (read-only install vs writable user dirs)
├── os_permissions.py         # Canonical stdlib-only OS permission doctor (Linux uaccess, macOS TCC, Windows ConsentStore)
├── telemetry.py              # Strictly opt-in Schema v2 RuntimeTelemetryCollector & TelemetryClient
├── updater.py                # Passive Ed25519 + SHA-256 release verification & atomic model rollback
├── computer.py               # FridayComputer facade & tool dispatcher
├── safety.py                 # RiskTier policy, catastrophic bash blocking & secret redaction
├── terminal.py               # Bounded shell runner with OS sandbox integration & sanitized env
├── files.py                  # Safe file I/O, search_text, rename/move & XDG Trash
├── browser.py                # Web search & page fetch helpers
├── grounding.py              # Visual/OCR/AT-SPI grounding fallback
├── display.py / mouse.py / keyboard.py / clipboard.py / os_control.py / media.py / documents.py
└── action_parser.py / auditor.py / verifier.py / events.py / ledger.py / metrics.py
```

---

## 2. Usage Example

```python
import asyncio
from friday_harness.runtime import FridayRuntimeService

async def main():
    service = FridayRuntimeService()
    service.start()
    try:
        result = await service.submit_text("Find all markdown files in this workspace")
        print(result["status"], result["text"])
    finally:
        service.shutdown()

asyncio.run(main())
```

---

## 3. Friday Mode (`friday_mode`) Skydive Runtime Notes (`v0.4.5`)

- **Cache-stable prefix:** `LiveMotorContextBuilder` keeps `FRIDAY_MODE_SYSTEM_PROMPT` + 7 tool schemas static in `system_prompt`; dynamic state (`app`, `title`, `frame`, `ui_changed`, `region=`, `accessibility_hint`, `<retrieved_memory_reference>`, `<session_history>`, `[INTERRUPTED]`, `[USER_UPDATE]`) lives in the user turn. `LlamaCppInferenceEngine` defaults `cache_prompt: true` and `id_slot: 0` on `/v1/chat/completions` (`llama-server` launched with `--cache-reuse 256` and persistent keep-alive HTTP/1.1).
- **Safe micro-batching & stagnation guard:** `build_xml_tool_grammar(..., max_tool_calls=3)` permits 1–3 sequential `<tool_call>` blocks (`click` → `type_text` → `press_key`). `LiveActionLoop` splits before any second coordinate-targeted action to re-observe fresh pixels, allows valid repeated actions when the UI changes, and stops via `no_progress_streak` only when actions produce zero visual change (plus `max_ticks` and `deadline_sec`).
- **Frame integrity, coordinate safety & HUD self-mute:** `BoundFrameSnapshot` pins `(frame_id, window_id)` before inference, and `PerceptionService` pauses background polling while `live_action_loop.is_active` so active tick frames cannot be overwritten mid-generation (focus and privacy-exclusion invalidations remain immediate). `ToolExecutor` validates `x`/`y`/`to_x`/`to_y` before scaling/binding and returns clean errors on malformed strings. `ActionHudOverlay` capture-mute uses a bounded Qt ack handshake.
- **Explicit Pause, Stop-to-Listening & clean pill UX:** Friday Mode pauses **only** when the user explicitly clicks Pause (`||`, emits `pause_requested`). Clicking Stop (`■`) during `Thinking`/`Speaking` cancels the active task (`user_stop_task`) and returns directly to `Listening` with the mic armed. Runtime `cognition.phase="interrupted"`, stale `emergency_stopped=True`, and late cancelled task events never flip the pill to `Paused` while `_friday_mode_user_paused` is `False`. The floating capsule displays minimal single-word states (`Listening`, `Thinking`, `Speaking`, `Paused`, `Safe Mode`) with no echoed transcripts or raw tool arguments (`ActionHudOverlay` renders target labels on screen); `FridayAnswerBubbleStack` computes explicit wrapped widths so Wayland bubbles never clip on the right. Physical input override (`UserInputOverrideMonitor`, Linux Wayland `/dev/input/event*` with `wmi`/`hotkeys` non-HID filtering, per-device `EVIOCGABS`-scaled thresholds, and synthetic-input suppression; polling fallback on macOS/Windows) immediately revokes `GuiLease` and yields the active motor action while keeping hands-free listening armed.
- **Full-phase barge-in & audio duplex plane (`stt_fallback` until `lfm3-rs`):** `speech.started` interrupts across `generating`, `settling`, `executing_tool`, and `speaking`. `AudioService` runs DSP off-loop on `FridayAudioDSP` with a bounded mic queue, FIFO-serialized `asyncio.Queue` dispatch (`_dispatch_consumer()`), selective stream activation (`native` / `output_only` / `stt_fallback`), `80 ms` (`AUDIO_PREFILL_STEP_BYTES`) incremental streaming when `incremental_audio_prefill=True`, single-submission audio handling (always draining stale `session._audio_buffer`), bounded `captured_utterances` (`deque`), wedged-abort worker pinning (`LlamaServerOmniAdapter`), `>= 128 ms` PBFDAF AEC (`speexdsp` auto-upgrade + Geigel double-talk detection), adaptive SNR/spectral-band VAD (`webrtcvad` auto-upgrade), DAC-aligned AEC reference tapping on `pop_chunk()`, and live 24 kHz orb lip-sync playback. Because `LlamaServerOmniAdapter` reports `audio_in_mode="buffered_clip"`, `incremental_audio_prefill=False`, and `speech_out_24k=False`, Friday Mode currently runs `audio_io_mode="stt_fallback"` (continuous `AudioCaptureWorker` + local-first Whisper `base`, `0.7 s` endpointing) and switches automatically to `"native"` (disarming Whisper) as soon as the backend advertises `audio_in_16k=True` and `incremental_audio_prefill=True`.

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

## 3. Friday Mode (`friday_mode`) Skydive Runtime Notes (`v0.4.3`)

- **Cache-stable prefix:** `LiveMotorContextBuilder` keeps `FRIDAY_MODE_SYSTEM_PROMPT` + 7 tool schemas static in `system_prompt`; dynamic state (`app`, `title`, `frame`, `ui_changed`, `region=`, `accessibility_hint`, `[INTERRUPTED]`, `[USER_UPDATE]`) lives in the user turn so KV/`ShortConv` prefix caching hits across ticks (`llama-server` launched with `--cache-reuse 256` and persistent keep-alive HTTP/1.1).
- **Safe micro-batching:** `build_xml_tool_grammar(..., max_tool_calls=3)` permits 1–3 sequential `<tool_call>` blocks (`click` → `type_text` → `press_key`). `LiveActionLoop` checks stop/override/steering before each step and automatically splits before any second coordinate-targeted action to re-observe fresh pixels.
- **Frame integrity & HUD self-mute:** `BoundFrameSnapshot` pins `(frame_id, window_id)` before inference so background captures cannot spoof stale coordinates. `PerceptionService` caches `DisplayController`/`OsController` and mutes `ActionHUD` with a bounded Qt ack handshake around desktop captures.
- **Live steering & human takeover:** `steer_friday_mode()` bypasses `_turn_lock`, trips `_abort_event` + synchronous socket shutdown across threads, and pivots on the next tick. `UserInputOverrideMonitor` watches physical input (Linux Wayland `/dev/input/event*` with per-device `EVIOCGABS`-scaled delta thresholds and synthetic-input suppression; polling fallback on macOS/Windows).
- **Full-phase barge-in & audio duplex plane:** `speech.started` interrupts across `generating`, `settling`, `executing_tool`, and `speaking`. `AudioService` runs DSP off-loop on `FridayAudioDSP` with a bounded mic queue, selective input/output stream activation negotiated from `CapabilityMatrix` (`native` / `output_only` / `stt_fallback`), `>= 128 ms` partitioned-block FDAF acoustic echo cancellation (`speexdsp` auto-upgrade + Geigel double-talk detection), adaptive SNR/spectral-band VAD (`webrtcvad` auto-upgrade), DAC-aligned AEC reference tapping on `pop_chunk()`, and live 24 kHz orb lip-sync playback handling.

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
│   ├── context.py            # ContextBuilder & LiveMotorContextBuilder: 32K / rolling contexts & frame binding
│   ├── live_loop.py          # LiveActionLoop: Friday Mode per-tick live vision, 7 desktop tools & HUD highlights
│   ├── tools.py              # ToolExecutor: XML/JSON tool parser, 0-1000 scaling, PolicyBroker & outcome verification
│   ├── turns.py              # TurnRunner: bounded multi-step tool loop (max 20 steps, 2 retries) & episodic summaries
│   ├── perception_service.py # PerceptionService: physical desktop frame capture, <=2 FPS buffer, exclusions & accessibility
│   ├── policy.py             # 5-tier fail-closed PolicyBroker, state-bound ApprovalGrants & exclusive GuiLease
│   ├── memory.py             # MemoryCore (SQLite WAL + FTS5) + volatile RAM SensoryRingBuffer
│   ├── scheduler.py          # Deterministic AttentionEngine & PriorityScheduler (<100 ms emergency stop)
│   ├── state.py              # Immutable WorldState & single-writer WorldStateReducer
│   └── events.py             # Priority-queued RuntimeEventBus with coalescing and never-drop safety events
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

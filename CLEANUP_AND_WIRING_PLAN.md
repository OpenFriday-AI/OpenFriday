# OpenFriday — Cleanup & Runtime Wiring Plan (`v0.4`)

> **Status:** Complete (Phases 0–7 implemented: all v0.3/v0.4 runtime modules wired, default flipped to `runtime`, ~34K lines of legacy modules & legacy-only tests retired, docs refreshed) · **Date:** 2026-12-18
> **Target:** Both **Friday Mode** and **Screen Mode** run on the same persistent
> `FridayRuntime`; all dormant v0.3 routines are wired; dead/legacy code is
> retired safely.
> **Companion docs:** `../FRIDAY_Autonomous_Cognitive_Architecture.md`,
> `../TECHNICAL_ARCHITECTURE.md`, `../PROGRESS.md`.

---

## 0. Naming & scope

The code currently uses `ui_mode = "docked" | "friday_mode"`. This plan maps
the product names as follows:

| Product name | Existing code anchor | Behavior |
| --- | --- | --- |
| **Screen Mode** | `ui_mode="docked"`, `DesktopAssistantWindow`, `_share_screen` / `screen_context_always_on` | Right-edge sidebar; text + push-to-talk; inline cards/approvals; opt-in or always-on screen context + live screen observation |
| **Friday Mode** | `ui_mode="friday_mode"`, `FridayModeController` + `FridayModePill` | Detached floating orb/pill + `ActionHudOverlay`; continuous hands-free voice; barge-in; live screen context while a task is active |

> **Assumption:** “Screen Mode” means the docked sidebar with screen-context
> awareness. If a separate always-on full-screen observation shell is intended,
> the same `PerceptionService` powers it; only the UI entry point changes.

Both modes must attach to **one** runtime instance, **one** `OmniAdapter`
session, **one** `MemoryCore`, **one** `PolicyBroker`, **one** audio pipeline,
and **one** perception service. Switching modes emits `mode.changed` and never
tears down/duplicates runtime state or an active task.

---

## 1. Verified current state (why this plan is needed)

### Production path today (legacy, still live)

- Entry points: `Interface/interface.py` (`friday-ui`) and
  `friday_bridge/cli.py` (`openfriday`).
- Desktop UI path:
  - `AudioCaptureWorker` (`Interface/friday_ui/core/workers.py:54`) →
    `WhisperTranscriber` (`workers.py:210-217`) → `transcription_ready`.
  - `HarnessExecutionWorker` (`workers.py:381`) → `FridayAgentLoop` +
    `SubAgentRegistry` + `InferenceConnector` + `FridayComputer` +
    `ActionParser`.
  - `DesktopAssistantWindow` (`Interface/friday_ui/ui/desktop_window.py`)
    creates `FridayModeController` at line 160 and drives UI only.
  - Spoken replies use `QTextToSpeech` (`desktop_window.py:773`), only when
    `Exchange.speak_reply` is true.
- `tool_profile` default is already `"core"` in both
  `workers.py:436` and `orchestrator.py:59`.

### Dormant v0.3 modules (test-only, not reachable from entry points)

| Module | Lines | Needed wiring |
| --- | ---: | --- |
| `friday_harness/runtime/*.py` (`events`, `state`, `scheduler`, `policy`, `memory`, `runtime`, `__init__`) | 2,535 | Core runtime loop, Qt bridge, tool/turn runner, approvals, persistence |
| `friday_bridge/omni_adapter.py` | 795 | Single model adapter for runtime (`LlamaServerOmniAdapter`, capability probe) |
| `friday_bridge/audio_pipeline.py` | 362 | Mic capture, AEC, VAD, 24 kHz playback, `BargeInController` |
| `friday_harness/perception.py` | 403 | `AdaptiveScreenBuffer`, `AccessibilityProvider`, `CoordinateBinder` |
| `friday_harness/knowledge_tools.py` | 416 | Register search/retrieval tools into `ToolRegistry` |
| `friday_harness/mcp_client.py` | 392 | `MCPManager.connect_all()` / config + Settings surface |
| `friday_harness/sandbox.py` | 113 | Wrap bash in `TerminalController` / runtime tool executor |
| `friday_harness/updater.py` | 226 | “Check for updates” UI/CLI + model manifest/rollback |
| `friday_harness/telemetry.py` | 726 | Instantiate `TelemetryClient` + `RuntimeTelemetryCollector` (strictly opt-in) |

### Truly dead code

- `friday_harness/episodic_memory.py` (1,031 lines): zero production imports;
  only referenced by `tests/test_episodic_memory.py`,
  `tests/test_episodic_memory_wiring.py`, and unused optional parameters in
  `agent_loop.py` / `subagents.py`. Superseded by `runtime/memory.py`.

### Concrete gaps / defects found while mapping

1. **Runtime is an island.** `FridayRuntime.run_turn()` streams chunks only; it
   never auto-queues a turn on `speech.ended`, never parses tool calls, never
   dispatches tools, and never routes approvals to the UI.
2. **No persistent scheduler loop.** `PriorityScheduler.run_next()`/`run_all()`
   are manual; there is no asyncio worker pumping the heap or waking on events.
3. **No context builder.** `ContextBudget` exists, but nothing assembles
   system prompt + tool schemas + memory + frame + history into `TurnInputs`
   while respecting the 32K budget.
4. **Reducer is missing tool/approval events.** `runtime/state.py` handles
   `user.stop`, `speech.*`, `frame.changed`, `cognition.*`, `mode.changed`,
   `ui.failed/recovered`, `task.*`, `memory.candidate` — but not
   `tool.proposed`, `tool.result`, `approval.required`, `approval.resolved`.
5. **Two policy systems aren’t bridged.** `PolicyBroker.classify()` uses its
   own hard-coded tool sets (`READ_ONLY_TOOLS`, etc.), while `ToolRegistry`
   stores `RiskTier` per tool. Without a mapping, core/MCP/knowledge tools
   classify as `BLOCKED` or mismatch legacy `SafetyPolicy`.
6. **GUI lease has no producer/consumer.** `PolicyBroker` can acquire/revoke
   the lease and validate coordinates, but nothing in the UI feeds
   `frame.changed` / `window.changed` / `user.input_override`, and GUI tools
   don’t include `frame_id`/`window_id` yet.
7. **Audio pipeline has no device I/O.** `AudioPlaybackPipeline` is an
   in-memory queue; nothing writes audio to the speaker or feeds the AEC
   reference, and nothing feeds mic blocks into `BargeInController`.
8. **Friday Mode does not actually speak.** `receive_transcription()` auto-submits
   in Friday Mode (`desktop_window.py:748`) while `_voice_draft` stays `False`,
   so `Exchange.speak_reply` (`desktop_window.py:672`) is `False`.
   Additionally `_speak_reply()` returns early when `not self.isVisible()`
   (`desktop_window.py:769`), and `enter_friday_mode()` hides the sidebar.
9. **Telemetry injection is partial.** `FridayModeController` accepts a
   `telemetry_collector`, but `desktop_window.py:160-164` never passes one.
10. **Screen context bypasses perception safeguards.** Screen capture uses
    per-request screenshots (`RequestContext` / `capture_agent_screen`); it does
    not use `AdaptiveScreenBuffer`, per-app exclusion, dHash suppression, or
    coordinate binding.
11. **Mode switch is visual only.** `enter_friday_mode()` / `exit_friday_mode()`
    hide/show the sidebar but never emit a runtime event or sync durable state.
12. **Schema dependency blocks cleanup.** `ToolRegistry._load_builtins()`
    imports `get_action_schema()` from `friday_harness/prompt.py`; the 89-tool
    legacy schema must be extracted before `prompt.py` can be retired.
13. **`knowledge_tools` depends on `browser.BrowserController`.** Keep
    `browser.py` (or extract its fetch helper) before deleting legacy domain
    wrappers.
14. **Updater is never called**; there is no UI/CLI surface for
    `check_for_updates()` or `atomic_install_model()`.

---

## 2. Target runtime architecture

```mermaid
flowchart TB
  subgraph Qt["Qt GUI thread (never blocks)"]
    DW["DesktopAssistantWindow<br/>(Screen Mode)"]
    FM["FridayModeController + Pill<br/>(Friday Mode)"]
    HUD["ActionHudOverlay"]
    AC["ApprovalCard / Pill approval"]
  end

  subgraph Bridge["RuntimeBridge (QObject in QThread)"]
    RB["queued signals/slots<br/>submit_text · submit_audio · stop · approve · set_mode"]
  end

  subgraph RT["FridayRuntimeService (dedicated asyncio loop thread)"]
    R["FridayRuntime<br/>EventBus · Reducer · Attention · Scheduler"]
    TR["TurnRunner<br/>generate → parse → propose → verify"]
    CB["ContextBuilder<br/>budget · memory · tools · frame"]
    TE["ToolExecutor<br/>ToolRegistry(core)+knowledge+MCP<br/>FridayComputer/ActionParser"]
    PB["PolicyBroker + GuiLease"]
    MEM["MemoryCore (SQLite WAL/FTS5)"]
    TEL["RuntimeTelemetryCollector"]
  end

  subgraph Ext["Peripherals"]
    OMNI["OmniAdapter<br/>(LlamaServerOmniAdapter / Fake)"]
    AUD["AudioService<br/>capture/VAD/AEC/24k playback/BargeIn"]
    PER["PerceptionService<br/>AdaptiveScreenBuffer · Accessibility · CoordinateBinder"]
    MCP["MCPManager"]
  end

  DW <--> RB
  FM <--> RB
  HUD <--> RB
  AC <--> RB
  RB --> R
  R --> TR
  TR --> CB
  TR --> TE
  TE --> PB
  TE --> MEM
  R --> PB
  TR --> OMNI
  R --> OMNI
  AUD --> R
  PER --> R
  TE --> MCP
  R --> TEL
```

### New/changed interfaces

- `friday_harness/runtime/service.py` — `FridayRuntimeService`:
  owns the asyncio loop, `FridayRuntime`, single `OmniAdapter`, persistent
  scheduler task, approval round-trip, and graceful start/shutdown.
- `friday_harness/runtime/context.py` — `ContextBuilder.build(...) -> TurnInputs`:
  system contract + `registry.to_native_tools_block()` + memory search
  (`UntrustedData.wrap_for_prompt()`) + latest frame binding + recent turns,
  trimmed against `ContextBudget`.
- `friday_harness/runtime/tools.py` — `ToolExecutor`: validates args against
  `ToolSpec`, builds `ToolProposal` (task id, state version, target,
  idempotency key), maps `RiskTier` → `PolicyBroker` risk, dispatches through
  `FridayComputer.dispatch_tool` / `ActionParser` with runtime policy as the
  single approval authority (no double-prompting), and verifies outcomes.
- `friday_harness/runtime/turns.py` — `TurnRunner`: consumes model output,
  parses XML/JSON tool calls, enforces step/retry/time budgets, emits
  `tool.proposed` / `tool.result` / `approval.required` / `task.*` events,
  loops tool results back to the same session, and records memory candidates.
- `Interface/friday_ui/core/runtime_bridge.py` — `RuntimeBridge(QObject)`:
  thread-safe Qt↔asyncio bridge with signals
  `state_changed(dict)`, `token_delta(str)`, `answer_complete(dict)`,
  `agent_event(dict)`, `approval_requested(dict)`, `degraded(dict)`,
  `error(str)` and slots `submit_text`, `submit_audio`,
  `set_ui_mode`, `set_screen_capture`, `resolve_approval`, `stop`,
  `emergency_stop`, `shutdown`.
- `friday_harness/runtime/state.py`: add handlers/validation for
  `tool.proposed`, `tool.result`, `approval.required`, `approval.resolved`,
  `approval.denied`, `memory.retrieved`, and `degraded.component`.
- `PolicyBroker` mapping helper (in `runtime/policy.py` or `tools.py`) from
  `tool_registry.RiskTier` and `source` (`builtin` / `mcp:*` / `knowledge`)
  to `RiskClass`, fail-closed for unknown names.

### Event protocol to emit from UI/peripherals

- Mode: `mode.changed` (`ui_mode: docked | friday_mode`, preserving task id).
- Input/voice: `speech.started`, `speech.ended`, `user.message`,
  `user.stop`, `user.input_override`.
- Screen: `frame.changed` (`frame_id`, binding fields), `window.changed`.
- Task/tools: `task.created`, `task.transitioned`, `tool.proposed`,
  `tool.result`, `approval.required`, `approval.resolved`, `memory.candidate`.
- UI health: `ui.failed` (`component`) / `ui.recovered`; when UI/HUD fails,
  runtime sets `unattended_allowed=False` and cancels active work.

---

## 3. Phased execution plan

Each phase has a hard exit gate. Keep the legacy path available behind one
transition flag until Phase 7:

```text
FRIDAY_RUNTIME_ENGINE=legacy   # default during Phases 2-6
FRIDAY_RUNTIME_ENGINE=runtime  # used by tests and opt-in builds
```

### Phase 0 — Baseline, capability probe, and guardrails *(no behavior change)*

- [ ] Record a clean baseline: run the full headless suite
  (`FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen pytest -q tests/ Interface/tests/`)
  and save counts/failures before touching code.
- [ ] Add `scripts/probe_omni_backend.py` (or reuse `omni_adapter.py` CLI
  probe) that prints `LlamaServerOmniAdapter.capabilities().to_dict()` on the
  target machine. Confirm honestly:
  `text`, `image`, buffered 16 kHz audio clip input,
  `full_duplex=False`, `incremental_audio_prefill=False`,
  `speech_out_24k=False` (expected on current `llama.cpp`).
- [ ] Add the `FRIDAY_RUNTIME_ENGINE` transition flag plumbing (config +
  env; default `legacy`) and document it in `CONTRIBUTING.md`.
- [ ] New `tests/test_entrypoint_wiring.py`: static import-reachability check
  that fails if a module intended to be wired is unreachable from
  `interface` / `friday_bridge.cli` after its phase exit gate (prevents a
  second “dormant module” regression).
- [ ] Add fixture scripts for tests: local fake stdio MCP server, fake
  model/desktop adapters already exist in `tests/`.

**Exit gate:** clean baseline recorded; capability matrix reproducible on the
target OS; no test regressions.

---

### Phase 1 — Cleanup A: delete truly dead code

- [ ] Delete `friday_harness/episodic_memory.py`.
- [ ] Delete `tests/test_episodic_memory.py` and
  `tests/test_episodic_memory_wiring.py`; remove any remaining references in
  test fixtures.
- [ ] Remove unused `episodic_memory` plumbing from
  `friday_harness/agent_loop.py` (params/fields around lines 98, 117, 1860,
  1887, 1934) and `friday_harness/subagents.py` (1285, 1298, 1686-1697) — or
  defer to Phase 7 if removing now creates churn; either way it is no longer
  created.
- [ ] Correct `PROGRESS.md` / `POST_LAUNCH_ROADMAP.md` statements that
  contradict code (e.g., “default runtime uses legacy” while code default is
  `core`). Do not rewrite README architecture claims until Phase 7.

**Exit gate:** no production or test imports of `episodic_memory`; full suite
green.

---

### Phase 2 — Wire runtime core + Qt bridge + dual-mode state continuity

Goal: text chat in **Screen Mode** and **Friday Mode** flows through
`FridayRuntime`/`OmniAdapter`, both attach to one runtime, and switching modes
preserves task/context.

- [ ] Implement `friday_harness/runtime/context.py` (`ContextBuilder`) with
  token budget checks against `omni_adapter.ContextBudget`; unit tests for
  trimming, tool blocks, untrusted memory framing.
- [ ] Implement `friday_harness/runtime/service.py`
  (`FridayRuntimeService`):
  - background asyncio loop; construct `FridayRuntime` with
    `LlamaServerOmniAdapter` (or `FakeOmniAdapter` in tests), `MemoryCore` on
    configured XDG path, `PolicyBroker` configured for core profile;
  - persistent scheduler loop task (`run_next` on wake, cancellation-safe);
  - `open_session(SessionConfig)` + capability matrix negotiation; store
    matrix; reject unsupported modes honestly;
  - public coroutines: `submit_text`, `submit_audio_utterance`,
    `set_ui_mode`, `resolve_approval`, `stop`, `emergency_stop`;
  - wire `memory.recover_tasks()` at startup and surface recovered tasks.
- [ ] Implement `Interface/friday_ui/core/runtime_bridge.py` and add a
  dedicated `QThread` in `Interface/interface.py` (next to the audio worker).
  Start/shutdown with the app; never touch Qt widgets from the runtime thread.
- [ ] Route `DesktopAssistantWindow` / `AssistantWindow` query submission via
  `RuntimeBridge` when `FRIDAY_RUNTIME_ENGINE=runtime`:
  - `submit_text` → runtime event `user.message`; token deltas update
    transcript/bubbles/AnswerBubbleStack; completion updates task cards and
    `exchange.status`.
  - `cancel_active_task` / `_on_friday_mode_emergency_stop` → runtime
    `stop` / `emergency_stop`.
- [ ] Mode continuity:
  - `enter_friday_mode()` and `exit_friday_mode()` call
    `RuntimeBridge.set_ui_mode(...)` → runtime `mode.changed`; no worker/session
    teardown.
  - `FridayModeController` binds its phase/caption/answer methods to runtime
    state updates rather than only local signals.
  - `user.stop` from either mode emits once and updates both UI shells.
- [ ] Add tests:
  - `tests/test_runtime_service.py`: service start/stop, fake text turn,
    scheduler loop, approval event hook, cancelled turn, memory task recovery.
  - `Interface/tests/test_runtime_bridge.py` (offscreen Qt): submit text in
    Screen Mode, switch to Friday Mode mid-flight, verify same task id/state,
    return to Screen Mode, verify answer rendered once.

**Exit gate:** with `FakeOmniAdapter`, Screen Mode text chat runs through the
runtime; mode switch mid-task loses no context; `user.stop` revokes authority
in `< 100 ms`; legacy path still default until Phase 7.

---

### Phase 3 — Wire tools, policy/approvals, memory, knowledge tools, sandbox

Goal: runtime can execute a bounded multi-step tool task with real approvals
and verification.

- [ ] Implement `friday_harness/runtime/tools.py` (`ToolExecutor`) and
  `turns.py` (`TurnRunner`):
  - parse model tool calls in the checkpoint’s documented format / validated
    JSON fallback; reject unknown tools/fields;
  - build `ToolProposal` with `state_version`, target, idempotency key;
  - map `ToolRegistry` `RiskTier` → `PolicyBroker.RiskClass`; fail closed on
    unknown/MCP tools;
  - run through `scheduler.execute_side_effect(...)`; use
    `ActionParser` / `FridayComputer.dispatch_tool` for execution;
  - verify outcome (exit code, file state, UI/audit evidence; reuse
    `Auditor`/`Verifier` where applicable); never report a click as task
    success;
  - enforce bounds (max 20 steps, 2 recovery retries, deadline, token budget,
    one GUI action at a time).
- [ ] Approval round-trip:
  - when `PolicyDecision.requires_approval`, emit `approval.required` with
    proposal id, tool, redacted args, target, `state_version`, expiry;
  - `DesktopAssistantWindow` shows existing `ApprovalCard`; Friday Mode shows
    pill approval + auto-peek sidebar as needed;
  - approval → `PolicyBroker.issue_approval(proposal, ttl_sec=...)` bound to
    exact args hash/target/state version; denial/timeout fails closed; changed
    args require fresh approval; duplicate idempotency key blocked.
  - avoid double-prompting: while runtime is authoritative, call
    `FridayComputer.dispatch_tool` with a pass-through policy context (or add
    an explicit `external_policy_checked=True` path) and test that only one UI
    approval appears.
- [ ] Wire `knowledge_tools.register_knowledge_tools(registry,
  memory_core=runtime.memory, doc_roots=configured_roots,
  browser=..., telemetry_collector=...)` at runtime startup. Ensure
  `memory_search` works and `web_search`/`fetch_page` degrade honestly offline.
- [ ] Wire `MemoryCore`:
  - configure DB path under XDG data/state dir;
  - persist task transitions (already in `FridayRuntime`), episodic outcome
    summaries on task completion, semantic memory candidates only via
    validation/consent; never persist raw screen/audio/secrets;
  - expose inspect/search inside `memory_search`; add export/delete hooks to
    Privacy UI or a new Memory section;
  - test restart recovery: in-flight task → `paused` + `needs_grant_renewal=True`.
- [ ] Wire `sandbox.build_sandboxed_command`:
  - add sandbox config to `TerminalController.run` (workspace root, allow
    network flag default false, explicit degradation when backend unavailable);
  - preserve `SafetyPolicy.is_catastrophic_bash` and runtime approval before
    execution; report `sandbox_backend` in tool result metadata.
- [ ] Add tests: `tests/test_runtime_tools_and_policy.py`,
  extend `test_memory_core.py`, `test_mcp_and_knowledge.py`,
  `test_friday_safety_hardening.py` (stale proposal after state bump,
  approval replay, changed args, duplicate idempotency, timeout, untrusted
  source proposal, sandbox argv per platform including fallback).

**Exit gate:** fake end-to-end task completes with approval → execution →
verification → durable outcome; all adversarial policy tests pass; no bypass
via legacy `SafetyPolicy` or `ActionParser` defaults.

---

### Phase 4 — Wire MCP clients + screen perception & GUI grounding

Split into 4A and 4B so each has its own gate.

#### 4A — MCP clients + Settings surface

- [ ] Instantiate `MCPManager(registry, config_path=...)` in runtime service;
  call `connect_all()` on startup off the GUI thread; surface server errors in
  `degraded` state/UI; `close_all()` on shutdown.
- [ ] Add Settings UI (server list/add/remove/enable/read-only allowed tools)
  persisted via `load_mcp_servers_config` / `save_mcp_servers_config`
  (`~/.config/friday/mcp_servers.json`).
- [ ] Ensure `mcp__<server>__<tool>` tools appear in `ContextBuilder` tool
  block, and policy requires approval unless read-only hint/config.
- [ ] Test with a local fake stdio MCP server (handshake, list, call, error,
  restart/close); never hit real SaaS in CI.

#### 4B — Perception service (screen awareness for Screen Mode + Friday Mode)

- [ ] Implement a `PerceptionService` producer using existing screen capture
  (`DisplayController` / `capture_agent_screen`) at ≤2 FPS while authorized,
  with active-window metadata; feed PIL frames into
  `AdaptiveScreenBuffer.ingest(...)` (exclusions applied before hashing/
  buffering) and update `WorldState` via `frame.changed` / `window.changed`.
- [ ] Wire `AdaptiveScreenBuffer.binder` (`CoordinateBinder`) so:
  - GUI tool proposals include `frame_id`, `window_id`;
  - `ToolExecutor` validates coordinates against the binder and
    `state.environment.coordinates_valid`;
  - focus/window/resize/display changes invalidate coordinates and emit events;
  - stale frames are rejected by `PolicyBroker` and recorded in telemetry.
- [ ] Wire `AccessibilityProvider.query_elements()` ahead of OCR/visual
  grounding in the GUI execution path; keep `grounding.py` (`ScreenGrounder`,
  OCR fallback) intact as fallback.
- [ ] UI/config:
  - Screen Mode `screen_context` toggle / `screen_context_always_on` becomes
    capture consent for the perception service (no implicit recording);
  - Friday Mode enables screen observation only during authorized interaction/
    active task;
  - Privacy UI exposes per-app exclusions (starting from `DEFAULT_EXCLUDED_APPS`
    + user list), clear indicator, pause and stop.
- [ ] Ensure idle screen changes never trigger model calls (already
  `AttentionEngine` rule) and verify via event-replay test.
- [ ] Tests: exclusion before buffer (excluded app never enters buffer or
  prompt), dHash/cursor masking, rate cap, coordinate invalidation on
  focus/resize/display change, stale-frame click rejected, accessibility-first
  grounding mocked on all platforms, Screen Mode and Friday Mode both produce
  grounded responses.

**Exit gates:** (4A) MCP tools callable end-to-end under policy; (4B) screen
context in both modes uses `perception.py` with exclusions enforced and stale
coordinates blocked.

---

### Phase 5 — Wire audio pipeline + make Friday Mode genuinely live-voice

- [ ] Implement `AudioService` (in `friday_bridge/audio_pipeline.py` or a
  sibling `audio_service.py`) with sounddevice I/O:
  - capture device 10–20 ms blocks → existing resample/VAD/AEC → feed
    `BargeInController.ingest_mic_block(pcm_raw)` on the runtime loop;
  - `speech.started` triggers barge-in/cancel + playback flush + GUI lease
    revoke; `speech.ended` buffers utterance and triggers `TurnRunner` with
    `TurnInputs(audio_16k_pcm=...)` (only when the adapter reports audio
    input support; otherwise explicit fallback);
  - output writer drains `AudioPlaybackPipeline.pop_chunk()` to the 24 kHz
    device stream; feed `pop_aec_reference()` back to capture; `flush()` on
    barge-in/stop; record `end_of_speech_to_first_audio_ms`.
- [ ] Capability-gated behavior (honest per spec):
  - `LlamaServerOmniAdapter` currently reports buffered utterance audio input
    and no 24 kHz speech out/full-duplex; until backend support exists, keep
    `WhisperTranscriber` for STT and `QTextToSpeech` for speech as an explicit
    **declared fallback** shown in UI status, not as the architecture.
  - When adapter supports `speech_out_24k`, route `OmniChunk(kind="audio_24k")`
    into playback; when it supports `audio_in`, stream buffered audio directly.
  - Never claim streaming/full-duplex unless capability probe confirms it.
- [ ] Wire Friday Mode (fixing today’s dead voice path):
  - orb click / pill play stops+resumes continuous listening;
  - auto-submitted spoken turns set spoken-reply intent (do not require
    `_voice_draft`);
  - remove the `self.isVisible()` early return in `_speak_reply` or move
    speech routing to runtime audio service so hidden sidebar doesn’t silence
    Friday Mode;
  - stop/emergency stop calls `runtime.emergency_stop` (<100 ms), flushes
    playback, marks assistant speech interrupted, preserves user’s new audio.
- [ ] Screen Mode voice: push-to-talk/dictation fills draft; optional voice
  replies when enabled.
- [ ] Wire `AudioCaptureWorker` replacement/reuse carefully: keep Qt thread
  separation; feed mic blocks via bridge or dedicated `QThread`; do not block
  GUI thread; update `Interface/interface.py` wiring.
- [ ] Tests: fake adapter barge-in cancellation + flush <100 ms, VAD/AEC unit
  tests, audio queue cap/flush, Friday Mode auto-voice E2E offscreen with fake
  audio, capability fallback path, device-unavailable degraded state.

**Exit gate:** Friday Mode voice loop works end-to-end with fake adapter and
real hardware smoke test; Screen Mode dictation works; stop/barge-in <100 ms
verified; fallback clearly labeled where backend lacks native speech/audio.

---

### Phase 6 — Wire telemetry, updater, observability

- [ ] Telemetry:
  - add `RuntimeTelemetryCollector` + `TelemetryClient` construction from
    `FridayConfig` (`telemetry_endpoint`, `telemetry_share_*`,
    `telemetry_install_id`); persist generated `install_id` through
    `ConfigManager`;
  - pass collector into `FridayRuntimeService`, `FridayModeController`
    (fix `desktop_window.py:160` missing argument), `BargeInController`,
    `knowledge_tools`, perception; wrap `TelemetryClient` error handling so
    failures never break runtime;
  - strictly opt-in: no network when endpoint empty or all share flags false;
    preserve local `RunLedger` saving independent from remote sharing;
  - record Schema v2 fields (latency, queue depth, dropped frames, loop depth,
    knowledge delegation, GUI grounding, stale-frame rejections, barge-in).
- [ ] Updater:
  - add Settings “Check for updates” action (passive on-demand only) and CLI
    command; call `check_for_updates` + `atomic_install_model` with signature/
    SHA-256 verification and health-check rollback hook;
  - align `scripts/download_models.py` model manifest fields with updater’s
    `ReleaseManifest`; document manifest generation/verification;
  - never run background periodic polls.
- [ ] Observability: expose p50/p95/p99-friendly counters in runtime state /
  diagnostics:
  capture-to-event, event-to-inference, prefill, EOS-to-first-audio,
  action-to-verified-state, cancellation latency, queue depth, dropped frames,
  token use, RAM/VRAM/thermal (best-effort cross-platform).
- [ ] Tests: telemetry gating (disabled = zero HTTP calls; enabled = v2 payload
  fields), install id persistence, updater signature rejection/acceptance and
  rollback, diagnostics snapshot shape.

**Exit gate:** telemetry opt-in behavior verified in tests; updater surfaces
work with fixture manifests; dead hooks (e.g. `FridayModeController` telemetry)
are actually fed.

---

### Phase 7 — Retire legacy, flip default, docs, final cleanup

Only start after Phases 2–6 gates pass and core daily tasks pass on the
runtime path.

- [ ] Flip `FRIDAY_RUNTIME_ENGINE` default from `legacy` to `runtime`; keep
  opt-out only for one release if needed.
- [ ] Remove obsolete/legacy code after parity:
  - `friday_harness/planner.py`, `subagents.py`, `role_prompts.py`,
    `roles/*.md` (15 role prompts), and the old `agent_loop.py` MEA loop;
  - legacy tool profile in `tool_registry.py` and 89-tool schema in
    `prompt.py`; **first move core tool schemas** into `tool_registry.py` (it
    currently imports `get_action_schema()` from `prompt.py`), then remove
    `prompt_builder.py` / unused prompt constants;
  - legacy domain wrappers (`daily_tools.py`, `email_manager.py`,
    `calendar_todo.py`, `communications.py`) and decouple/retain `browser.py`
    for `fetch_page` before removing its legacy-only parts;
  - Whisper/TTS fallback if native Omni audio passes capability gate (or keep
    optional documented fallback with `voice` extra);
  - legacy CLI daemon chain: either make `friday_bridge/cli.py` a thin
    headless client over `FridayRuntimeService` (remove `orchestrator.py`,
    `wake_word.py`, `interface_client.py`, `ipc_channel.py`) or drop the
    `openfriday` entry point if desktop-only is the product decision;
  - legacy tests marked `@pytest.mark.legacy`; remove stale tests together
    with removed modules.
- [ ] Remove transition flag and legacy branch in
  `workers.py`/`desktop_window.py`; ensure one code path per feature.
- [ ] Update docs:
  - `README.md`: How It Works, Project Layout, CLI section (reflect runtime);
  - `PROGRESS.md`: truthful checkboxes (mark runtime wired per phase);
  - `POST_LAUNCH_ROADMAP.md`: remove outdated “legacy default” statement;
  - `friday-mode.py` docstring (currently claims shared persistent runtime);
  - add runtime bridge/wiring section to `../TECHNICAL_ARCHITECTURE.md` if
    needed.
- [ ] Keep the entrypoint-wiring static test green; run full CI including
  macOS/Windows/headless matrix.
- [ ] Final acceptance benchmark: run `scripts/verify_20_daily_tasks_v2.py` (or
  successor) on runtime path and record task success separately from speed.

**Exit gate:** one runtime path in production; both Screen Mode and Friday
Mode E2E green; no intentionally wired module unreachable from entry points;
tests/docs consistent.

---

## 4. Module disposition matrix

| Module / area | Today | Action | Phase |
| --- | --- | --- | --- |
| `friday_harness/episodic_memory.py` | dead | delete + tests | 1 |
| `friday_harness/runtime/*` | test-only | wire via service/bridge/tools/turns | 2–3 |
| `friday_bridge/omni_adapter.py` | test-only | single runtime adapter + capability gate | 2 |
| `friday_harness/knowledge_tools.py` | test-only | register into runtime registry | 3 |
| `friday_harness/sandbox.py` | test-only | integrate into bash execution path | 3 |
| `friday_harness/mcp_client.py` | test-only | `MCPManager` at startup + Settings UI | 4A |
| `friday_harness/perception.py` | test-only | PerceptionService + GUI grounding | 4B |
| `friday_bridge/audio_pipeline.py` | test-only | AudioService + Friday Mode voice | 5 |
| `friday_harness/telemetry.py` | test-only | instantiate from config; pass collector | 6 |
| `friday_harness/updater.py` | test-only | Settings/CLI update checks + rollback | 6 |
| `friday_bridge/whisper_transcriber.py`, `QTextToSpeech` | live | declare fallback until native audio parity; then retire | 5 / 7 |
| `friday_harness/agent_loop.py`, `planner.py`, `subagents.py`, `role_prompts.py`, `roles/*.md` | live | replace with runtime TurnRunner; then delete | 7 |
| `friday_bridge/inference_connector.py` | live | keep as backend under `LlamaServerOmniAdapter`; don’t duplicate clients | 2 |
| `friday_harness/prompt.py` / `prompt_builder.py` | live | move core schemas to `tool_registry.py`, then retire unused prompt paths | 7 |
| legacy tool profile + domain controllers | opt-in/tested | remove after MCP + core + GUI parity | 7 |
| `friday_bridge/{cli,orchestrator,wake_word,interface_client,ipc_channel}.py` | CLI entry only | thin CLI over runtime or delete path | 7 |
| `friday_harness/grounding.py`, `events.py`, `safety.py`, `computer.py`, `action_parser.py`, `auditor.py`, `verifier.py` | live | keep (reused by runtime/tool executor) | — |

---

## 5. Risks & mitigations

| Risk | Mitigation |
| --- | --- |
| Runtime asyncio thread stalls UI or vice versa | Single dedicated loop thread; Qt queued signals only; bounded queues (`latest-frame` coalescing); no blocking calls in slots; offscreen bridge tests. |
| Double approval prompts (runtime `PolicyBroker` + legacy `SafetyPolicy`) | Make runtime the sole approval authority during execution; pass explicit pre-authorized context or single hook; test one prompt per action + fail-closed timeout. |
| Backend lacks native speech-in/out and incremental prefill | Capability matrix gates behavior; keep Whisper + `QTextToSpeech` as declared fallback; never claim full-duplex/streaming vision; measure real latency separately. |
| Privacy regression (screen/audio retention) | Exclusion list before buffering; volatile ring buffers only; no raw screen/audio in SQLite/event logs; explicit capture consent UI; tests assert excluded content never reaches buffer/prompt. |
| Policy mismatch (`RiskTier` vs `RiskClass`) | Explicit fail-closed mapping table + tests for every core/knowledge/MCP tool; unknown → `BLOCKED`. |
| Removing legacy too early breaks tasks | One transition flag until Phase 7; runtime parity benchmark on daily tasks before flipping; separate cleanup commits. |
| Stale frames / coordinate drift | Bind proposals to `(frame_id, window_id, state_version)`; invalidate on focus/resize/display; scheduler re-checks right before side effect. |
| Crash/restart loses task or repeats side effects | SQLite WAL task persistence + `recover_tasks()` → paused + `needs_grant_renewal`; idempotency keys; no blind replay of non-idempotent actions. |
| Cross-platform audio/perception/sandbox differences | Platform-guarded detection/probes; fake adapters in CI; degraded status shown instead of false success; keep existing Windows/macOS CI safeguards from `AGENTS.md`. |
| Context overflow with frames/audio/tools | `ContextBuilder` counts budget and trims from verified state; modality-boundary cache resets; cap frame/audio inclusion; benchmark memory pressure. |

---

## 6. Test plan summary

- **Unit:** already-present tests for runtime/omni/memory/perception/audio/MCP/
  knowledge/sandbox/updater/telemetry stay green; add context builder, tool
  executor, turn runner, policy mapping, perception service, audio device
  adapter fakes.
- **Integration (headless Qt offscreen):**
  - Screen Mode text → runtime → answer → task card.
  - Friday Mode auto-voice → runtime → spoken fallback/native audio.
  - Mode switch mid-task preserves task id/state/transcript in both directions.
  - Approval card + Friday Mode pill approval → grant consumed → tool executes.
  - Screen context exclusion/invalidation → stale click blocked.
  - Barge-in/stop `< 100 ms` under active fake generation.
  - Restart recovery of paused task; memory search/edit/delete.
- **Adversarial:** prompt injection in web/screen/tool output cannot grant
  tools/permissions; approval replay/changed args/expired grant; duplicate
  idempotency; out-of-scope paths; malformed model tool JSON.
- **Platform:** existing Linux/macOS/Windows headless CI matrix + manual
  hardware smoke checks for mic/speaker/screen capture/sandbox.
- **Guardrail:** static entrypoint-reachability test ensures no new dormant
  modules; transition flag removed in Phase 7.

---

## 7. Recommended commit slicing (reviewable PRs)

1. `phase1: remove dead episodic_memory module and tests`
2. `phase2a: add runtime context builder, service lifecycle, and fake-adapter tests`
3. `phase2b: add RuntimeBridge QThread and route text chat + mode switch through runtime`
4. `phase3a: runtime tool executor, schema validation, policy mapping, approvals`
5. `phase3b: wire memory core, knowledge tools, task recovery, sandbox`
6. `phase4a: wire MCPManager + Settings MCP config`
7. `phase4b: wire PerceptionService, AdaptiveScreenBuffer, Accessibility grounding, GUI binding`
8. `phase5a: AudioService device I/O + BargeInController loop`
9. `phase5b: Friday Mode live voice fixes + capability-gated fallback`
10. `phase6: telemetry/updater/observability wiring`
11. `phase7a: retire legacy planner/subagents/legacy toolset/CLI`
12. `phase7b: docs refresh + flip default + remove transition flag`

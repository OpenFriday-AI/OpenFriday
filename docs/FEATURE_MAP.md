# OpenFriday — Feature Map

> Living architectural index enforced by `scripts/lint_guardrails.py`. Update whenever adding or moving top-level modules.

| Feature / Subsystem | Code Paths | Core State / Contracts | Verify Command |
| :--- | :--- | :--- | :--- |
| **Runtime Core & Event Bus** | `friday_harness/runtime/{runtime,events,state,scheduler,flags,service}.py` | `WorldState`, `EventBus`, `AttentionScheduler`, `FridayRuntimeService` | `verify.py runtime` |
| **Policy & GUI Safety Lease** | `friday_harness/runtime/policy.py`, `friday_harness/{safety,sandbox,os_permissions,input_monitor,ledger,auditor,verifier}.py` | `PolicyBroker`, `GuiLease`, `RiskClass`, `scale_coordinate_args()` | `verify.py runtime` |
| **Friday Mode Live Motor Loop** | `friday_harness/runtime/{live_loop,context}.py`, `friday_harness/{grammars,action_parser}.py` | `LiveActionLoop`, `LiveMotorContextBuilder`, `BoundFrameSnapshot`, `SteeringMessage` | `verify.py contracts` |
| **Docked Mode & Task Graph** | `friday_harness/runtime/{turns,docked_plan,planning,tools}.py` | `TurnRunner`, `TaskGraph`, `ToolExecutor`, `ContextBuilder` | `verify.py runtime` |
| **Memory Core (SQLite WAL + FTS5)** | `friday_harness/runtime/memory.py` | `MemoryCore`, `SensoryRingBuffer` | `verify.py runtime` |
| **Tool Registry, Knowledge & MCP** | `friday_harness/{tool_registry,knowledge_tools,mcp_client}.py` | `ToolRegistry`, `FRIDAY_MODE_TOOL_NAMES`, `MCPManager` | `verify.py contracts` |
| **Perception, Display & OS I/O** | `friday_harness/{display,perception,grounding,mouse,keyboard,computer,os_control,clipboard,files,documents,browser,terminal,media,paths}.py`, `friday_harness/runtime/perception_service.py` | `DisplayController`, `AdaptiveScreenBuffer`, `CoordinateBinder`, `PerceptionService` | `verify.py capture-bench` |
| **Telemetry, Metrics & Updater** | `friday_harness/{telemetry,metrics,events,updater}.py` | `TelemetryV2Metrics`, `RuntimeTelemetryCollector`, `atomic_install_model()` | `verify.py runtime` |
| **OmniAdapter & Audio Pipeline** | `friday_bridge/{omni_adapter,realtime_client,inference_connector,audio_pipeline,audio_service,cli}.py`, `bridge.py`, `interactive.py`, `lfm3_inference_engines/` | `OmniAdapter`, `LlamaRealtimeClient`, `CapabilityMatrix`, `AudioCapturePipeline`, `AudioPlaybackPipeline`, `BargeInController` | `verify.py contracts` |
| **Desktop UI, Friday Orb & HUD** | `Interface/friday_ui/ui/{action_hud,friday_mode,desktop_window,desktop_view,desktop_components,desktop_theme,assistant_window,acoustic_wave,approval_card,harness_card,input_bar,settings_popover,task_tabs,theme_bridge,tray,ui_chips}.py` | `ActionHudOverlay`, `VectorCanvasLayer`, `FridayModeController`, `DesktopAssistantWindow` | `verify.py hud-smoke` |
| **Verification & Guardrails** | `scripts/{verify,lint_guardrails,check_permissions,check_updates,download_models,install_llama_cpp,probe_omni_backend,benchmark_modes,benchmark_planner,benchmark_tasks}.py` | `verify.py` JSON report, AST boundary & comment-ban checks | `verify.py all` |

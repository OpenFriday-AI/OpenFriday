"""
Persistent Async Runtime — Service Lifecycle & Thread Bridge
============================================================
Owns a dedicated asyncio loop thread, the single shared `FridayRuntime`
instance, `ContextBuilder`, persistent scheduler pump, capability negotiation,
approval round-trip, and graceful shutdown for the desktop UI.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from friday_bridge.audio_service import AudioService
from friday_bridge.omni_adapter import (
    CapabilityMatrix,
    OmniAdapter,
    OmniSession,
    SessionConfig,
)
from friday_harness.input_monitor import UserInputOverrideMonitor
from friday_harness.knowledge_tools import register_knowledge_tools
from friday_harness.mcp_client import MCPManager
from friday_harness.perception import DEFAULT_EXCLUDED_APPS
from friday_harness.safety import redact_secrets
from friday_harness.sandbox import SandboxConfig
from friday_harness.tool_registry import ToolRegistry
from friday_harness.updater import (
    ReleaseManifest,
    atomic_install_model,
    check_for_updates,
    verify_manifest_signature,
)

from .context import (
    ContextBuilder,
    LiveMotorContextBuilder,
)
from .events import EventPriority, RuntimeEvent
from .live_loop import LiveActionLoop
from .perception_service import PerceptionService
from .policy import (
    PolicyBroker,
    ToolProposal,
    canonical_args_hash,
)
from .runtime import FridayRuntime
from .state import InvalidStateTransitionError, TaskRecord, TaskStatus, WorldState
from .tools import ToolExecutor
from .turns import TurnRunner

logger = logging.getLogger("FridayRuntimeService")


class _AwaitableValue:
    """Synchronous value that can also be awaited (`x = service.start()` / `await service.start()`)."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __await__(self):
        async def _done():
            return self.value

        return _done().__await__()


@dataclass
class PendingApproval:
    approval_id: str
    proposal: ToolProposal
    future: asyncio.Future
    reason: str
    expires_at: float
    ttl_sec: float


@dataclass(frozen=True)
class ApprovalOutcome:
    approved: bool
    grant_id: Optional[str] = None
    proposal: Optional[ToolProposal] = None
    reason: str = ""


class FridayRuntimeService:
    """
    Shared persistent runtime service used by both Screen Mode (`docked`) and
    Friday Mode (`friday_mode`). Both UI shells attach to one service instance.
    """

    def __init__(
        self,
        *,
        adapter: Optional[OmniAdapter] = None,
        memory_db_path: Optional[Path] = None,
        policy_broker: Optional[PolicyBroker] = None,
        tool_registry: Optional[ToolRegistry] = None,
        telemetry_collector: Optional[Any] = None,
        telemetry_client: Optional[Any] = None,
        session_config: Optional[SessionConfig] = None,
        project_root: Optional[Path] = None,
        tool_profile: str = "core",
        max_history_turns: int = 16,
        memory_retrieval_limit: int = 4,
        system_contract: Optional[str] = None,
        tool_names: Optional[Iterable[str]] = None,
        auto_start: bool = False,
        on_state: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_token: Optional[Callable[[str], Any]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_approval_required: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_degraded: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_answer_complete: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_error: Optional[Callable[[str], Any]] = None,
        on_recovered_tasks: Optional[Callable[[List[Dict[str, Any]]], Any]] = None,
        on_audio: Optional[Callable[[bytes, Dict[str, Any]], Any]] = None,
        on_agent_event: Optional[Callable[[Dict[str, Any]], Any]] = None,
        knowledge_doc_roots: Optional[Iterable[Path]] = None,
        enable_knowledge_tools: bool = True,
        computer: Optional[Any] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        docked_planning: str = "auto",
        max_turn_steps: int = TurnRunner.DEFAULT_MAX_STEPS,
        max_turn_retries: int = TurnRunner.DEFAULT_MAX_RETRIES,
        turn_deadline_sec: float = TurnRunner.DEFAULT_DEADLINE_SEC,
        mcp_config_path: Optional[Path] = None,
        enable_mcp: bool = True,
        excluded_apps: Iterable[str] = DEFAULT_EXCLUDED_APPS,
        frame_capture_fn: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        accessibility_provider: Optional[Any] = None,
        perception_fps: float = 2.0,
        capture_mute_cb: Optional[Callable[[bool], Any]] = None,
        enable_input_monitor: bool = True,
        input_monitor: Optional[UserInputOverrideMonitor] = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        if adapter is None:
            from friday_bridge.omni_adapter import LlamaServerOmniAdapter

            adapter = LlamaServerOmniAdapter(project_root=self.project_root)
        self.adapter = adapter
        if memory_db_path is None:
            from friday_harness.paths import user_data_dir, user_state_dir

            if os.environ.get("XDG_STATE_HOME"):
                memory_db_path = user_state_dir() / "runtime_memory.db"
            else:
                memory_db_path = user_data_dir() / "runtime_memory.db"
        self.memory_db_path = Path(memory_db_path)
        self.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.policy_broker = policy_broker or PolicyBroker()
        self.registry = tool_registry or ToolRegistry(profile=tool_profile)
        if getattr(self.policy_broker, "_tool_registry", None) is None:
            self.policy_broker.set_tool_registry(self.registry)
        self.session_config = session_config or SessionConfig()
        self.max_history_turns = max(1, int(max_history_turns))
        self.memory_retrieval_limit = max(0, int(memory_retrieval_limit))
        self.tool_names = list(tool_names) if tool_names is not None else None
        self.knowledge_doc_roots = list(knowledge_doc_roots or ())
        self.enable_knowledge_tools = bool(enable_knowledge_tools)
        self.enable_mcp = bool(enable_mcp)
        self.mcp_manager = MCPManager(self.registry, config_path=mcp_config_path)
        self.mcp_registered_tools: List[str] = []
        self.mcp_errors: Dict[str, str] = {}
        self.sandbox_config = sandbox_config or SandboxConfig(
            workspace_root=self.project_root,
            allow_network=False,
        )

        self.runtime = FridayRuntime(
            adapter=self.adapter,
            memory_db_path=self.memory_db_path,
            policy_broker=self.policy_broker,
            telemetry_collector=telemetry_collector,
            telemetry_client=telemetry_client,
            tool_profile=tool_profile,
        )
        self.telemetry_collector = self.runtime.telemetry_collector
        self.telemetry_client = telemetry_client

        self.registered_knowledge_tools: List[str] = []
        if self.enable_knowledge_tools:
            try:
                self.registered_knowledge_tools = register_knowledge_tools(
                    self.registry,
                    memory_core=self.runtime.memory,
                    doc_roots=self.knowledge_doc_roots,
                    telemetry_collector=self.telemetry_collector,
                )
            except Exception:
                logger.debug("Failed to register knowledge tools at startup", exc_info=True)

        self.context_builder = ContextBuilder(
            registry=self.registry,
            memory=self.runtime.memory,
            system_contract=system_contract,
            max_memory_items=self.memory_retrieval_limit,
        )
        self.friday_mode_registry = ToolRegistry(profile="friday_mode")
        self.live_context_builder = LiveMotorContextBuilder(
            registry=self.friday_mode_registry,
        )

        self.perception = PerceptionService(
            runtime=self.runtime,
            active_fps=perception_fps,
            excluded_apps=excluded_apps,
            frame_capture_fn=frame_capture_fn,
            accessibility_provider=accessibility_provider,
            capture_mute_cb=capture_mute_cb,
        )

        self.audio_service = AudioService(
            runtime=self.runtime,
            on_utterance=self._on_audio_utterance,
            telemetry_collector=self.telemetry_collector,
        )

        self.enable_input_monitor = bool(enable_input_monitor)
        self.input_monitor = input_monitor or UserInputOverrideMonitor(
            on_override=self._on_os_input_override,
            should_report_fn=self._has_active_motor_control,
        )

        self.tool_executor = ToolExecutor(
            runtime=self.runtime,
            registry=self.registry,
            computer=computer,
            approval_requester=self._request_approval_for_tool,
            sandbox_config=self.sandbox_config,
            coordinate_binder=self.perception.binder,
            accessibility_provider=self.perception.accessibility,
            telemetry_collector=self.telemetry_collector,
            synthetic_input_cb=self.input_monitor.mark_synthetic_input,
        )
        self.turn_runner = TurnRunner(
            runtime=self.runtime,
            context_builder=self.context_builder,
            tool_executor=self.tool_executor,
            planning=docked_planning,
            max_steps=max_turn_steps,
            max_retries=max_turn_retries,
            deadline_sec=turn_deadline_sec,
        )
        self.live_action_loop = LiveActionLoop(
            runtime=self.runtime,
            context_builder=self.live_context_builder,
            tool_executor=self.tool_executor,
            perception=self.perception,
            docked_delegate_cb=self._delegate_docked_from_live,
            cancel_cb=self._abort_adapter_sync,
        )
        # Enable full-phase barge-in across generating, settling, tool exec, and speaking,
        # and prevent background perception polling from overwriting LiveActionLoop's pinned frame mid-tick.
        self.runtime.set_active_loop_probe(lambda: self.live_action_loop.is_active)
        self.perception.set_active_loop_probe(lambda: self.live_action_loop.is_active)

        self.capabilities: Optional[CapabilityMatrix] = None
        self.session: Optional[OmniSession] = None
        self.recovered_tasks: List[TaskRecord] = []
        self.degraded_capabilities: List[str] = []
        self.screen_capture_enabled: bool = False
        self.friday_output_mode: str = "voice"  # System-0 presentation toggle: "voice" | "text"
        self.audio_io_mode: str = "stt_fallback"  # "native" | "output_only" | "stt_fallback"
        self.last_answer: Optional[Dict[str, Any]] = None

        self._callbacks: Dict[str, Callable[..., Any]] = {}
        for name, cb in (
            ("state", on_state),
            ("token", on_token),
            ("event", on_event),
            ("approval", on_approval_required),
            ("degraded", on_degraded),
            ("answer", on_answer_complete),
            ("error", on_error),
            ("recovered", on_recovered_tasks),
            ("audio", on_audio),
            ("agent_event", on_agent_event),
        ):
            if cb is not None:
                self._callbacks[name] = cb

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._loop_ready = threading.Event()
        self._started = False
        self._stopping = False
        self._life_lock = threading.RLock()
        self._history: List[Tuple[str, str]] = []
        self._task_ui_modes: Dict[str, str] = {}
        self._turn_lock: Optional[asyncio.Lock] = None
        self._pump_task: Optional[asyncio.Task] = None
        self._active_turn_task: Optional[asyncio.Task] = None
        self._pending_approvals: Dict[str, PendingApproval] = {}
        self._event_hook_installed = False

        # Single-writer event hooks are attached immediately so events emitted
        # through the runtime are forwarded to UI bridges.
        self._install_runtime_hooks()

        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # Callback / event plumbing
    # ------------------------------------------------------------------

    def set_callback(self, name: str, callback: Optional[Callable[..., Any]]) -> None:
        if callback is None:
            self._callbacks.pop(name, None)
        else:
            self._callbacks[name] = callback

    def _notify(self, name: str, payload: Any) -> None:
        cb = self._callbacks.get(name)
        if cb is None:
            return
        try:
            res = cb(payload)
            if asyncio.iscoroutine(res):
                try:
                    running = asyncio.get_running_loop()
                except RuntimeError:
                    running = None
                if running is not None:
                    running.create_task(res)
                else:
                    res.close()
        except Exception:
            logger.debug("Runtime callback %r failed", name, exc_info=True)

    def _install_runtime_hooks(self) -> None:
        if self._event_hook_installed:
            return
        self.runtime.bus.subscribe(self._handle_runtime_event)
        self.runtime.on_state_change(self._handle_state_change)
        self._event_hook_installed = True

    def _handle_state_change(self, state: WorldState) -> None:
        self._notify("state", state.to_dict())

    def _handle_runtime_event(self, event: RuntimeEvent) -> None:
        try:
            log_dict = event.to_log_dict()
        except Exception:
            log_dict = {"kind": event.kind, "payload": dict(event.payload or {})}
        self._notify("event", log_dict)

        kind = event.kind
        p = event.payload or {}
        task_id = str(p.get("task_id") or event.task_id or "")
        evt_ui_mode = self._task_ui_modes.get(task_id, self.runtime.state.ui_mode)
        if kind == "tool.proposed":
            tool_name = str(p.get("tool") or "")
            tool_args = dict(p.get("args") or {}) if isinstance(p.get("args"), dict) else {}
            evt_payload: Dict[str, Any] = {
                "tool": tool_name,
                "args": tool_args,
                "proposal_id": str(p.get("proposal_id") or p.get("idempotency_key") or ""),
                "target": str(p.get("target") or ""),
            }
            if tool_name in (
                "click", "double_click", "right_click", "drag",
                "gui.click", "gui.double_click", "gui.right_click", "gui.drag",
            ):
                evt_payload["canvas_size"] = (1000, 1000)
                evt_payload["coordinate_space"] = "model"
            self._notify(
                "agent_event",
                {
                    "event_type": "tool_started",
                    "task_id": task_id,
                    "ui_mode": evt_ui_mode,
                    "payload": evt_payload,
                },
            )
        elif kind == "tool.result":
            self._notify(
                "agent_event",
                {
                    "event_type": "tool_finished",
                    "task_id": task_id,
                    "ui_mode": evt_ui_mode,
                    "payload": {
                        "tool": str(p.get("tool") or ""),
                        "success": bool(p.get("success", False)),
                        "output": p.get("output"),
                        "error": str(p.get("error") or ""),
                        "duration_ms": float(p.get("duration_ms") or 0.0),
                    },
                },
            )
        elif kind in ("degraded.component", "ui.failed"):
            self._notify("degraded", log_dict)

    # ------------------------------------------------------------------
    # Thread / loop ownership
    # ------------------------------------------------------------------

    @property
    def loop(self) -> Optional[asyncio.AbstractEventLoop]:
        return self._loop

    @property
    def started(self) -> bool:
        return self._started

    def _on_service_loop(self) -> bool:
        try:
            return asyncio.get_running_loop() is self._loop
        except RuntimeError:
            return False

    def _ensure_loop_thread(self) -> None:
        with self._life_lock:
            if self._thread is not None and self._thread.is_alive() and self._loop is not None:
                return
            self._loop_ready.clear()

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                self._loop_ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                    for task in pending:
                        task.cancel()
                    if pending:
                        with contextlib.suppress(Exception):
                            loop.run_until_complete(
                                asyncio.gather(*pending, return_exceptions=True)
                            )
                    loop.close()
                    self._loop = None

            self._thread = threading.Thread(target=_runner, name="FridayRuntimeLoop", daemon=True)
            self._thread.start()
            if not self._loop_ready.wait(timeout=5.0):
                raise RuntimeError("Friday runtime event loop failed to start.")
            # Wait until loop is actually running (run_forever schedule).
            time.sleep(0.005)

    def start(self, config: Optional[SessionConfig] = None) -> _AwaitableValue:
        """Start the background loop thread and open the shared runtime session."""
        with self._life_lock:
            if self._started:
                return _AwaitableValue(self.session)
            self._ensure_loop_thread()
            assert self._loop is not None
            fut = asyncio.run_coroutine_threadsafe(self._start_async(config), self._loop)
            try:
                self.session = fut.result(timeout=30.0)
            except Exception:
                with contextlib.suppress(Exception):
                    self._loop.call_soon_threadsafe(self._loop.stop)
                raise
            self._started = True
            self._stopping = False
            return _AwaitableValue(self.session)

    def open_session(self, config: Optional[SessionConfig] = None) -> _AwaitableValue:
        """Open the shared OmniAdapter session (alias of `start` with negotiation)."""
        if self._started and self.session is not None:
            return _AwaitableValue(self.session)
        return self.start(config)

    def _negotiate_session_config(
        self, caps: CapabilityMatrix, requested: SessionConfig
    ) -> Tuple[SessionConfig, List[str]]:
        degraded: List[str] = []
        enable_audio = bool(requested.enable_audio_in)
        if enable_audio and (not caps.audio_in_16k or caps.audio_in_mode == "none"):
            enable_audio = False
            degraded.append("audio_in_16k")
        enable_speech = bool(requested.enable_speech_out)
        if enable_speech and not caps.speech_out_24k:
            enable_speech = False
            degraded.append("speech_out_24k")
        if not caps.speech_out_24k:
            # Always honestly surface lack of native 24 kHz speech output.
            if "speech_out_24k" not in degraded:
                degraded.append("speech_out_24k")
        mode = str(requested.mode or "interactive").strip().lower()
        if mode not in ("ambient", "interactive", "delegated"):
            mode = "interactive"
            degraded.append("mode_requested")
        loop_depth = max(1, int(requested.loop_depth or 1))
        supported_depths = tuple(caps.loop_depths_supported or (1,))
        if loop_depth not in supported_depths:
            loop_depth = min(supported_depths) if supported_depths else 1
            degraded.append(f"loop_depth_{loop_depth}")
        max_ctx = max(2048, min(int(requested.max_context_tokens), int(caps.max_context_tokens)))
        if max_ctx < int(requested.max_context_tokens):
            degraded.append("context_tokens_clamped")
        negotiated = replace(
            requested,
            mode=mode,
            enable_audio_in=enable_audio,
            enable_speech_out=enable_speech,
            max_context_tokens=max_ctx,
            loop_depth=loop_depth,
        )
        return negotiated, degraded

    async def _start_async(self, config: Optional[SessionConfig]) -> OmniSession:
        self._turn_lock = asyncio.Lock()
        caps = await self.adapter.capabilities()
        self.capabilities = caps
        requested = config or self.session_config
        negotiated, degraded = self._negotiate_session_config(caps, requested)
        self.session_config = negotiated
        self.degraded_capabilities = degraded
        self.context_builder.budget = replace(
            self.context_builder.budget,
            max_context_tokens=negotiated.max_context_tokens,
        )

        session = await self.runtime.start(negotiated)
        self.session = session
        self.recovered_tasks = list(getattr(self.runtime, "recovered_tasks", ()) or ())
        if self.recovered_tasks:
            self._notify(
                "recovered",
                [
                    {
                        "task_id": t.id,
                        "goal": t.goal,
                        "status": t.status.value,
                        "needs_grant_renewal": bool(t.needs_grant_renewal),
                        "step_count": t.step_count,
                    }
                    for t in self.recovered_tasks
                ],
            )

        for comp in degraded:
            with contextlib.suppress(Exception):
                await self.runtime.emit(
                    "degraded.component",
                    {
                        "component": str(comp),
                        "reason": f"Backend capability unavailable/degraded: {comp}",
                        "critical": False,
                    },
                    source="runtime",
                    priority=EventPriority.FOREGROUND_TASK,
                )
        if self.capabilities is not None:
            self.telemetry_collector.record_runtime_health(
                queue_depth=self.runtime.bus.pending_count(),
                dropped_frames=self.runtime.bus.dropped_frames,
                mode=self.runtime.state.ui_mode,
                autonomy_mode=self.runtime.state.mode,
            )

        self._pump_task = asyncio.create_task(self._scheduler_pump())

        # Phase 4A: Connect configured MCP servers off the GUI thread
        if self.enable_mcp:
            try:
                mcp_tools, mcp_errors = await asyncio.to_thread(self.mcp_manager.connect_all)
                self.mcp_registered_tools = list(mcp_tools)
                self.mcp_errors = dict(mcp_errors)
                for srv_name, err_msg in self.mcp_errors.items():
                    with contextlib.suppress(Exception):
                        await self.runtime.emit(
                            "degraded.component",
                            {
                                "component": f"mcp:{srv_name}",
                                "reason": f"MCP server '{srv_name}' failed: {err_msg}",
                                "critical": False,
                            },
                            source="mcp",
                            priority=EventPriority.FOREGROUND_TASK,
                        )
            except Exception as exc:
                logger.debug("MCP connect_all failed: %s", exc, exc_info=True)

        # Phase 4B: Start consent-gated <=2 FPS perception loop
        self.perception.start_loop()
        return session

    async def _scheduler_pump(self) -> None:
        """Persistent scheduler loop pumping queued runtime jobs by priority."""
        try:
            while not self._stopping:
                try:
                    if self.runtime.scheduler.pending_jobs():
                        await self.runtime.scheduler.run_next()
                    else:
                        await asyncio.sleep(0.01)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Scheduler pump failed on one job")
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            return

    # ------------------------------------------------------------------
    # Proxy helpers
    # ------------------------------------------------------------------

    async def _run_on_loop(self, coro_func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        if not self._started:
            self.start()
        loop = self._loop
        if loop is None:
            raise RuntimeError("Friday runtime service is not running.")
        if self._on_service_loop():
            return await coro_func(*args, **kwargs)
        fut = asyncio.run_coroutine_threadsafe(coro_func(*args, **kwargs), loop)
        return await asyncio.wrap_future(fut)

    def call_soon(self, coro_func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Thread-safe fire-and-forget scheduling onto the service loop."""
        if not self._started:
            self.start()
        loop = self._loop
        if loop is None:
            raise RuntimeError("Friday runtime service is not running.")
        if self._on_service_loop():
            return asyncio.ensure_future(coro_func(*args, **kwargs))
        fut = asyncio.run_coroutine_threadsafe(coro_func(*args, **kwargs), loop)

        def _done(f: concurrent.futures.Future) -> None:
            try:
                f.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as exc:
                logger.exception("Runtime background task failed")
                self._notify("error", str(exc))

        fut.add_done_callback(_done)
        return fut

    # ------------------------------------------------------------------
    # Task helpers
    # ------------------------------------------------------------------

    async def _ensure_task_running(self, task_id: str, goal: str) -> None:
        existing = self.runtime.state.get_task(task_id)
        if existing is None:
            await self.runtime.create_task(task_id, goal or "Runtime turn")
            await self.runtime.emit(
                "task.transitioned",
                {"task_id": task_id, "status": TaskStatus.RUNNING.value},
                source="runtime",
                priority=EventPriority.FOREGROUND_TASK,
                task_id=task_id,
            )
            return
        status = existing.status
        if status == TaskStatus.CREATED:
            await self.runtime.emit(
                "task.transitioned",
                {"task_id": task_id, "status": TaskStatus.READY.value},
                source="runtime",
                priority=EventPriority.FOREGROUND_TASK,
                task_id=task_id,
            )
            status = TaskStatus.READY
        if status == TaskStatus.FAILED:
            await self.runtime.emit(
                "task.transitioned",
                {"task_id": task_id, "status": TaskStatus.READY.value},
                source="runtime",
                priority=EventPriority.FOREGROUND_TASK,
                task_id=task_id,
            )
            status = TaskStatus.READY
        if status in (TaskStatus.READY, TaskStatus.PAUSED):
            await self.runtime.emit(
                "task.transitioned",
                {"task_id": task_id, "status": TaskStatus.RUNNING.value},
                source="runtime",
                priority=EventPriority.FOREGROUND_TASK,
                task_id=task_id,
            )

    async def _transition_task(self, task_id: str, status: TaskStatus, **extra: Any) -> None:
        task = self.runtime.state.get_task(task_id)
        if task is None or task.status == status:
            return
        payload = {"task_id": task_id, "status": status.value, **extra}
        try:
            await self.runtime.emit(
                "task.transitioned",
                payload,
                source="runtime",
                priority=EventPriority.FOREGROUND_TASK,
                task_id=task_id,
            )
        except InvalidStateTransitionError:
            logger.debug(
                "Skipped illegal task transition %s -> %s for %s",
                task.status.value,
                status.value,
                task_id,
            )

    # ------------------------------------------------------------------
    # Public coroutines (safe to call from any event loop / thread)
    # ------------------------------------------------------------------

    async def submit_text(
        self,
        text: str,
        *,
        task_id: Optional[str] = None,
        max_new_tokens: int = 256,
        request_speech_out: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return await self._run_on_loop(
            self._submit_text_impl,
            text,
            task_id=task_id,
            max_new_tokens=max_new_tokens,
            request_speech_out=request_speech_out,
            metadata=metadata,
            **kwargs,
        )

    async def submit_audio_utterance(
        self,
        pcm_16k: Optional[bytes] = None,
        *,
        audio_path: Optional[str] = None,
        text: str = "",
        task_id: Optional[str] = None,
        max_new_tokens: int = 256,
        request_speech_out: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return await self._run_on_loop(
            self._submit_audio_impl,
            pcm_16k,
            audio_path=audio_path,
            text=text,
            task_id=task_id,
            max_new_tokens=max_new_tokens,
            request_speech_out=request_speech_out,
            metadata=metadata,
            **kwargs,
        )

    async def set_ui_mode(self, ui_mode: str) -> WorldState:
        return await self._run_on_loop(self._set_ui_mode_impl, ui_mode)

    def set_friday_output_mode(self, output_mode: str) -> str:
        """
        Toggle Friday Mode presentation between `'voice'` and `'text'`.

        Strictly a System-0 runtime/UI routing flag—never injected into the
        model's context window or system prompt.
        """
        norm = str(output_mode or "").strip().lower()
        if norm not in ("voice", "text"):
            raise ValueError(f"Unsupported Friday output mode: {output_mode!r}. Expected 'voice' or 'text'.")
        self.friday_output_mode = norm
        return self.friday_output_mode

    async def set_screen_capture(self, enabled: bool) -> WorldState:
        return await self._run_on_loop(self._set_screen_capture_impl, enabled)

    async def set_mode(self, mode: str) -> WorldState:
        """Set runtime autonomy mode (`ambient` | `interactive` | `delegated`)."""
        return await self._run_on_loop(self._set_mode_impl, mode)

    async def stop(self, reason: str = "user.stop") -> WorldState:
        return await self._run_on_loop(self._stop_impl, reason)

    async def emergency_stop(self, reason: str = "user_hotkey") -> Tuple[WorldState, float]:
        return await self._run_on_loop(self._emergency_stop_impl, reason)

    async def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        return await self._run_on_loop(self._resolve_approval_impl, approval_id, approved)

    async def request_approval(
        self,
        proposal: ToolProposal,
        *,
        reason: str = "",
        ttl_sec: float = 60.0,
    ) -> ApprovalOutcome:
        return await self._run_on_loop(
            self._request_approval_impl, proposal, reason=reason, ttl_sec=ttl_sec
        )

    # ------------------------------------------------------------------
    # Implementation coroutines (always execute on service loop)
    # ------------------------------------------------------------------

    def set_capture_mute_callback(self, cb: Optional[Callable[[bool], Any]]) -> None:
        """Attach/clear the HUD capture-mute hook used around desktop screen captures."""
        self.perception.set_capture_mute_callback(cb)

    def _has_active_motor_control(self) -> bool:
        """True only when Friday is actively driving desktop mouse/keyboard control."""
        return bool(
            self.live_action_loop.has_motor_activity
            or self.policy_broker.gui_lease.holder is not None
        )

    def _on_os_input_override(self, input_kind: str) -> None:
        """Thread-safe bridge from `UserInputOverrideMonitor` to `FridayRuntime`."""
        if self._stopping:
            return
        motor_active = self.live_action_loop.has_motor_activity
        lease_holder = self.policy_broker.gui_lease.holder
        if not (motor_active or lease_holder is not None):
            return
        logger.info(
            "FridayMode input override TRIGGERED kind=%s motor_active=%s lease_holder=%s",
            input_kind,
            motor_active,
            lease_holder,
        )
        # Immediately revoke GUI lease synchronously (<1 ms) even before event-loop hop.
        self.policy_broker.gui_lease.revoke(reason=f"user_{input_kind}_input")
        sess = self.runtime.session
        if sess is not None and not sess.closed:
            sess._abort_event.set()
        self.audio_service.flush_playback()
        loop = self._loop
        if loop is not None and self._started:
            if sess is not None and not sess.closed:
                with contextlib.suppress(Exception):
                    asyncio.run_coroutine_threadsafe(
                        self.runtime.adapter.cancel(sess),
                        loop,
                    )
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(
                    self.runtime.report_user_input_override(input_kind),
                    loop,
                )
        self._notify(
            "agent_event",
            {
                "event_type": "user_input_override",
                "task_id": "",
                "ui_mode": self.runtime.state.ui_mode,
                "payload": {"input_kind": input_kind, "reason": f"user_{input_kind}_input"},
            },
        )

    def _abort_adapter_sync(self) -> None:
        """Synchronously close any live backend SSE socket / subprocess from any thread."""
        conn = getattr(self.adapter, "_connector", None)
        if conn is not None and hasattr(conn, "abort_active"):
            with contextlib.suppress(Exception):
                conn.abort_active()

    def steer_friday_mode(
        self,
        text: str = "",
        *,
        audio_16k_pcm: Optional[bytes] = None,
        interrupt: bool = True,
    ) -> bool:
        """
        Immediately steer an active Friday Mode `LiveActionLoop` without waiting
        on `_turn_lock`. Thread-safe from Qt main thread, audio thread, or asyncio loop.
        """
        if not self.live_action_loop.is_active:
            return False
        delivered = self.live_action_loop.steer(
            text=text,
            audio_16k_pcm=audio_16k_pcm,
            interrupt=interrupt,
            loop=self._loop,
        )
        if delivered:
            self._notify(
                "agent_event",
                {
                    "event_type": "friday_steered",
                    "task_id": "",
                    "ui_mode": "friday_mode",
                    "payload": {"text": str(text or "")[:160], "interrupt": bool(interrupt)},
                },
            )
        return delivered

    def set_motor_profile(self, profile: str) -> str:
        """Switch live motor & capture pipeline between 'standard' and 'ultrafast'."""
        resolved = "ultrafast" if str(profile or "").lower() == "ultrafast" else "standard"
        self.live_action_loop.motor_profile = resolved
        self.live_action_loop.atomic_coord_batch = resolved == "ultrafast"
        self.live_action_loop.enable_accessibility_hints = resolved != "ultrafast"
        self.live_action_loop.post_action_settle_sec = 0.05 if resolved == "ultrafast" else 0.25
        if hasattr(self.computer, "display") and hasattr(self.computer.display, "set_motor_profile"):
            self.computer.display.set_motor_profile(resolved)
        if hasattr(self.computer, "mouse") and hasattr(self.computer.mouse, "set_motor_profile"):
            self.computer.mouse.set_motor_profile(resolved)
        return resolved

    async def _delegate_docked_from_live(self, goal: str, wait: bool = False) -> Dict[str, Any]:
        """Bridge Friday Mode `delegate_docked` requests to the Docked Mode TurnRunner/MCP stack."""
        clean_goal = str(goal or "").strip()
        if not clean_goal:
            return {"dispatched": False, "error": "Empty goal"}
        job_id = f"docked-bg-{int(time.monotonic_ns() % 1_000_000_000)}"
        self._notify(
            "agent_event",
            {
                "event_type": "friday_delegated_docked",
                "task_id": job_id,
                "ui_mode": "docked",
                "payload": {"goal": clean_goal[:240], "wait": bool(wait)},
            },
        )
        if not wait:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.create_task(
                    self.turn_runner.run(task_id=job_id, text=clean_goal),
                    name=f"friday-delegate-{job_id}",
                )
            return {"dispatched": True, "job_id": job_id, "async": True}
        res = await self.turn_runner.run(task_id=job_id, text=clean_goal)
        return {
            "dispatched": True,
            "job_id": job_id,
            "async": False,
            "status": res.status,
            "text": res.text[:500],
        }

    async def _negotiate_friday_audio_io(self) -> str:
        """
        Automatically bind `AudioService` device streams to match negotiated backend
        `CapabilityMatrix` when entering Friday Mode:
        - `native`: incremental 16 kHz audio input + 24 kHz LiquidCodec output (zero Whisper)
        - `output_only`: 24 kHz LiquidCodec output stream with AEC ref tap (Whisper dictation input)
        - `stt_fallback`: legacy dictation fallback while backend lacks streaming audio
        """
        caps = self.capabilities
        if caps is None:
            with contextlib.suppress(Exception):
                caps = await self.adapter.capabilities()
                self.capabilities = caps
        native_in = bool(caps and caps.audio_in_16k and caps.incremental_audio_prefill)
        native_out = bool(caps and caps.speech_out_24k)
        if native_in:
            self.audio_io_mode = "native"
            await self.audio_service.start_device_io(
                loop=self._loop, enable_input=True, enable_output=native_out
            )
        elif native_out:
            self.audio_io_mode = "output_only"
            await self.audio_service.start_device_io(
                loop=self._loop, enable_input=False, enable_output=True
            )
        else:
            self.audio_io_mode = "stt_fallback"
            self.audio_service.stop_device_io()
        self._notify(
            "agent_event",
            {
                "event_type": "audio_io_mode_changed",
                "task_id": "",
                "ui_mode": self.runtime.state.ui_mode,
                "payload": {
                    "mode": self.audio_io_mode,
                    "audio_in_16k": native_in,
                    "speech_out_24k": native_out,
                    "has_active_aec": self.audio_service.has_active_aec,
                    "aec_backend": self.audio_service.aec_backend,
                    "aec_tail_ms": self.audio_service.aec_tail_ms,
                    "vad_backend": self.audio_service.vad_backend,
                },
            },
        )
        return self.audio_io_mode

    async def _set_ui_mode_impl(self, ui_mode: str) -> WorldState:
        state = await self.runtime.switch_ui_mode(ui_mode)
        # Always reset the isolated Friday Mode rolling motor buffer on enter or exit.
        self.live_action_loop.reset_session()
        if state.ui_mode == "friday_mode":
            if self.enable_input_monitor:
                backend = self.input_monitor.start()
                if self.input_monitor.degraded_reason:
                    with contextlib.suppress(Exception):
                        await self.runtime.emit(
                            "degraded.component",
                            {
                                "component": "input_override_monitor",
                                "reason": self.input_monitor.degraded_reason,
                                "critical": False,
                            },
                            source="os_input",
                            priority=EventPriority.BACKGROUND_TASK,
                        )
                logger.info("Friday Mode input override monitor started: %s", backend)
            else:
                self.input_monitor.stop()
            await self._negotiate_friday_audio_io()
        else:
            self.input_monitor.stop()
            self.audio_service.stop_device_io()
            self.audio_io_mode = "stt_fallback"
        return state

    async def _set_mode_impl(self, mode: str) -> WorldState:
        return await self.runtime.emit(
            "mode.changed",
            {"ui_mode": self.runtime.state.ui_mode, "mode": mode},
            source="runtime",
            priority=EventPriority.LIVE_CONVERSATION,
        )

    async def _set_screen_capture_impl(self, enabled: bool) -> WorldState:
        self.screen_capture_enabled = bool(enabled)
        self.perception.set_consent(self.screen_capture_enabled)
        return await self.runtime.emit(
            "screen.capture",
            {"enabled": bool(enabled)},
            source="perception",
            priority=EventPriority.BACKGROUND_TASK,
        )

    async def reload_mcp_servers(self) -> Tuple[List[str], Dict[str, str]]:
        """Close and reconnect all configured MCP servers off the GUI thread."""
        return await self._run_on_loop(self._reload_mcp_servers_impl)

    async def _reload_mcp_servers_impl(self) -> Tuple[List[str], Dict[str, str]]:
        await asyncio.to_thread(self.mcp_manager.close_all)
        tools, errors = await asyncio.to_thread(self.mcp_manager.connect_all)
        self.mcp_registered_tools = list(tools)
        self.mcp_errors = dict(errors)
        return tools, errors

    async def feed_mic_block(self, pcm_raw: bytes) -> Any:
        """Feed one 10-20 ms microphone PCM block into `AudioService` / `BargeInController`."""
        return await self._run_on_loop(self.audio_service.feed_mic_block, pcm_raw)

    async def _on_audio_utterance(
        self,
        pcm_16k: bytes,
        *,
        audio_streamed: bool = False,
    ) -> None:
        """Auto-route completed voice utterances from `AudioService` into the runtime."""
        if (not pcm_16k and not audio_streamed) or self._stopping:
            return
        meta = {"source": "audio_service", "ui_mode": self.runtime.state.ui_mode}
        if audio_streamed:
            meta["audio_streamed"] = True
        with contextlib.suppress(Exception):
            await self._submit_audio_impl(
                None if audio_streamed else pcm_16k,
                audio_path=None,
                text="",
                task_id=None,
                max_new_tokens=256,
                request_speech_out=True,
                metadata=meta,
            )

    async def _stop_impl(self, reason: str) -> WorldState:
        logger.info("FridayRuntimeService stop requested reason=%s", reason)
        self._deny_pending_approvals(reason)
        self.audio_service.flush_playback()
        state = await self.runtime.emit(
            "user.stop",
            {"reason": reason},
            source="user",
            priority=EventPriority.EMERGENCY_STOP,
        )
        return state

    async def _emergency_stop_impl(self, reason: str) -> Tuple[WorldState, float]:
        logger.info("FridayRuntimeService emergency_stop requested reason=%s", reason)
        self._deny_pending_approvals(reason)
        self.audio_service.flush_playback()
        state, latency_ms = await self.runtime.trigger_emergency_stop(reason=reason)
        return state, float(latency_ms)

    async def _submit_audio_impl(
        self,
        pcm_16k: Optional[bytes],
        *,
        audio_path: Optional[str],
        text: str,
        task_id: Optional[str],
        max_new_tokens: int,
        request_speech_out: Optional[bool],
        metadata: Optional[Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        has_audio = bool(pcm_16k) or bool(audio_path)
        if not has_audio:
            return await self._submit_text_impl(
                text,
                task_id=task_id,
                max_new_tokens=max_new_tokens,
                request_speech_out=request_speech_out,
                metadata=metadata,
                **kwargs,
            )
        caps = self.capabilities or await self.adapter.capabilities()
        self.capabilities = caps
        if not caps.audio_in_16k or caps.audio_in_mode == "none":
            reason = (
                f"Backend '{caps.backend_name}' reports no 16 kHz audio input "
                "(audio_in_mode='none'); use text/STT fallback."
            )
            with contextlib.suppress(Exception):
                await self.runtime.emit(
                    "degraded.component",
                    {"component": "audio_in_16k", "reason": reason, "critical": False},
                    source="runtime",
                    priority=EventPriority.FOREGROUND_TASK,
                )
            if text.strip():
                return await self._submit_text_impl(
                    text,
                    task_id=task_id,
                    max_new_tokens=max_new_tokens,
                    request_speech_out=request_speech_out,
                    metadata=metadata,
                    **kwargs,
                )
            self._notify("degraded", {"component": "audio_in_16k", "reason": reason})
            return {
                "task_id": task_id or "",
                "text": "",
                "status": "failed",
                "error": reason,
                "degraded": True,
                "chunks": [],
                "audio_chunks": 0,
            }
        return await self._submit_text_impl(
            text,
            task_id=task_id,
            max_new_tokens=max_new_tokens,
            request_speech_out=request_speech_out,
            metadata=metadata,
            audio_16k_pcm=pcm_16k,
            audio_path=audio_path,
            **kwargs,
        )

    async def _submit_text_impl(
        self,
        text: str,
        *,
        task_id: Optional[str] = None,
        max_new_tokens: int = 256,
        request_speech_out: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
        audio_16k_pcm: Optional[bytes] = None,
        audio_path: Optional[str] = None,
        image_path: Optional[str] = None,
        image_base64: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if self._turn_lock is None:
            self._turn_lock = asyncio.Lock()
        clean_text = str(text or "").strip()
        meta = dict(metadata or {})
        task_id = str(task_id or meta.get("task_id") or f"task-{uuid.uuid4().hex[:10]}")
        meta["task_id"] = task_id
        if not clean_text and not audio_path and not audio_16k_pcm and not meta.get("audio_streamed"):
            return {
                "task_id": task_id,
                "text": "",
                "status": "failed",
                "error": "Empty input.",
                "chunks": [],
                "audio_chunks": 0,
            }

        requested_ui_mode = str(meta.get("ui_mode") or "").strip().lower()
        effective_ui_mode = (
            requested_ui_mode
            if requested_ui_mode in ("docked", "friday_mode")
            else self.runtime.state.ui_mode
        )
        # Live Skydive steering: when Friday Mode's motor loop is already active,
        # inject the new utterance directly into its steering inbox instead of
        # blocking behind `_turn_lock`!
        if effective_ui_mode == "friday_mode" and self.live_action_loop.is_active:
            self.runtime.scheduler.clear_stop()
            await self.runtime.emit(
                "user.message",
                {
                    "text": clean_text,
                    "task_id": task_id,
                    "metadata": meta,
                    "has_audio": bool(audio_16k_pcm or audio_path or meta.get("audio_streamed")),
                    "ui_mode": "friday_mode",
                    "steering": True,
                },
                source="user",
                priority=EventPriority.USER_INTERRUPTION,
                task_id=task_id,
            )
            steered = self.steer_friday_mode(
                clean_text,
                audio_16k_pcm=audio_16k_pcm,
                interrupt=bool(meta.get("interrupt", True)),
            )
            if steered:
                return {
                    "task_id": task_id,
                    "text": "",
                    "status": "steered",
                    "steered": True,
                    "error": "",
                    "chunks": [],
                    "audio_chunks": 0,
                    "ui_mode": "friday_mode",
                }

        async with self._turn_lock:
            started_ns = time.monotonic_ns()
            task_goal = clean_text or "Spoken request"
            requested_ui_mode = str(meta.get("ui_mode") or "").strip().lower()
            turn_ui_mode = (
                requested_ui_mode
                if requested_ui_mode in ("docked", "friday_mode")
                else self.runtime.state.ui_mode
            )
            is_friday_turn = turn_ui_mode == "friday_mode"
            self._task_ui_modes[task_id] = turn_ui_mode
            if len(self._task_ui_modes) > 128:
                self._task_ui_modes.pop(next(iter(self._task_ui_modes)), None)

            # Explicit new user turn always clears any prior emergency-stop latch.
            self.runtime.scheduler.clear_stop()

            await self._ensure_task_running(task_id, task_goal)
            await self.runtime.emit(
                "user.message",
                {
                    "text": clean_text,
                    "task_id": task_id,
                    "metadata": meta,
                    "has_audio": bool(audio_16k_pcm or audio_path or meta.get("audio_streamed")),
                    "ui_mode": turn_ui_mode,
                },
                source="user",
                priority=EventPriority.LIVE_CONVERSATION,
                task_id=task_id,
            )
            self._notify(
                "agent_event",
                {
                    "event_type": "task_started",
                    "task_id": task_id,
                    "ui_mode": turn_ui_mode,
                    "payload": {"objective": task_goal, "ui_mode": turn_ui_mode},
                },
            )

            speech_out = (
                bool(request_speech_out)
                if request_speech_out is not None
                else bool(self.session_config.enable_speech_out)
            )

            def _emit_token(tok: str) -> None:
                self._notify("token", tok)

            def _emit_audio(pcm: bytes, chunk_meta: Dict[str, Any]) -> None:
                self.audio_service.enqueue_playback_24k(pcm)
                self._notify(
                    "audio",
                    {
                        "data": pcm,
                        "task_id": task_id,
                        "sample_rate": 24_000,
                        "metadata": dict(chunk_meta or {}),
                    },
                )

            def _emit_tool_intent(tool_name: str) -> None:
                self._notify(
                    "agent_event",
                    {
                        "event_type": "tool_intent_started",
                        "task_id": task_id,
                        "ui_mode": turn_ui_mode,
                        "payload": {"tool": tool_name},
                    },
                )

            def _emit_highlight(payload: Dict[str, Any]) -> None:
                self._notify(
                    "agent_event",
                    {
                        "event_type": "hud_highlight",
                        "task_id": task_id,
                        "ui_mode": turn_ui_mode,
                        "payload": dict(payload or {}),
                    },
                )

            def _emit_friday_response(payload: Dict[str, Any]) -> None:
                self._notify(
                    "agent_event",
                    {
                        "event_type": "friday_response",
                        "task_id": task_id,
                        "ui_mode": turn_ui_mode,
                        "payload": dict(payload or {}),
                    },
                )

            current = asyncio.current_task()
            self._active_turn_task = current
            try:
                if is_friday_turn:
                    # Explicit user-initiated Friday Mode turn grants local motor scope
                    # (click/drag/scroll/type_text/press_key) for this task_id only;
                    # GuiLease, coordinate freshness, user override, and emergency stop
                    # remain strictly enforced by PolicyBroker.
                    self.policy_broker.grant_local_task_scope(task_id)
                    try:
                        turn_res = await self.live_action_loop.run(
                            task_id=task_id,
                            text=clean_text,
                            audio_16k_pcm=audio_16k_pcm,
                            audio_path=audio_path,
                            image_path=image_path,
                            image_base64=image_base64,
                            max_new_tokens=min(max_new_tokens, LiveMotorContextBuilder.DEFAULT_MAX_NEW_TOKENS),
                            request_speech_out=speech_out,
                            output_mode=self.friday_output_mode,
                            metadata=meta,
                            on_token=_emit_token,
                            on_audio=_emit_audio,
                            on_tool_intent=_emit_tool_intent,
                            on_highlight=_emit_highlight,
                            on_response=_emit_friday_response,
                        )
                    finally:
                        self.policy_broker.revoke_local_task_scope(task_id)
                else:
                    turn_res = await self.turn_runner.run(
                        task_id=task_id,
                        text=clean_text,
                        history=self._history[-self.max_history_turns :],
                        tool_names=self.tool_names,
                        audio_16k_pcm=audio_16k_pcm,
                        audio_path=audio_path,
                        image_path=image_path,
                        image_base64=image_base64,
                        max_new_tokens=max_new_tokens,
                        request_speech_out=speech_out,
                        metadata=meta,
                        on_token=_emit_token,
                        on_audio=_emit_audio,
                    )
            except asyncio.CancelledError:
                raise
            finally:
                if self._active_turn_task is current:
                    self._active_turn_task = None

            status = turn_res.status
            error_message = turn_res.error
            answer_text = turn_res.text
            chunks = turn_res.chunks
            audio_chunks = turn_res.audio_chunks

            if self.runtime.state.get_task(task_id) is not None:
                target_status = {
                    "completed": TaskStatus.COMPLETED,
                    "cancelled": TaskStatus.CANCELLED,
                    "failed": TaskStatus.FAILED,
                }[status]
                if status != "completed" and error_message:
                    await self._transition_task(task_id, target_status, error=error_message)
                else:
                    await self._transition_task(task_id, target_status)

            if status == "completed":
                await self.runtime.emit(
                    "task.completed",
                    {"task_id": task_id, "status": "done", "final_text": answer_text},
                    source="runtime",
                    priority=EventPriority.FOREGROUND_TASK,
                    task_id=task_id,
                )
            elif status == "cancelled":
                await self.runtime.emit(
                    "task.cancelled",
                    {"task_id": task_id, "status": "cancelled", "reason": "Cancelled by user."},
                    source="runtime",
                    priority=EventPriority.FOREGROUND_TASK,
                    task_id=task_id,
                )
            else:
                await self.runtime.emit(
                    "task.failed",
                    {
                        "task_id": task_id,
                        "status": "failed",
                        "final_text": answer_text,
                        "error": error_message,
                    },
                    source="runtime",
                    priority=EventPriority.FOREGROUND_TASK,
                    task_id=task_id,
                )

            duration_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0
            if status == "completed" and not is_friday_turn:
                self._history.append((clean_text or "[voice]", answer_text))
                self._history = self._history[-self.max_history_turns :]
            elif error_message:
                self._notify("error", error_message)

            self._notify(
                "agent_event",
                {
                    "event_type": "task_finished",
                    "task_id": task_id,
                    "ui_mode": turn_ui_mode,
                    "payload": {
                        "status": status,
                        "final_response": answer_text,
                        "final_text": answer_text,
                        "error": error_message,
                        "tool_calls": len(turn_res.tool_results),
                    },
                },
            )
            result: Dict[str, Any] = {
                "task_id": task_id,
                "text": answer_text,
                "status": status,
                "error": error_message,
                "chunks": chunks,
                "audio_chunks": len(audio_chunks),
                "tool_results": [r.to_dict() for r in turn_res.tool_results],
                "steps": len(turn_res.steps),
                "duration_ms": round(duration_ms, 3),
                "state_version": self.runtime.state.version,
                "ui_mode": turn_ui_mode,
                "metadata": dict(turn_res.metadata or {}),
            }
            self.last_answer = result
            self._notify("answer", result)
            return result

    async def _request_approval_for_tool(
        self, proposal: ToolProposal, reason: str
    ) -> ApprovalOutcome:
        return await self._request_approval_impl(proposal, reason=reason, ttl_sec=60.0)

    # ------------------------------------------------------------------
    # Memory inspection / export / deletion helpers
    # ------------------------------------------------------------------

    def search_memory(self, query: str, *, limit: int = 10) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self.runtime.memory.search(query, limit=limit)]

    def export_memory(self) -> List[Dict[str, Any]]:
        return self.runtime.memory.export_all()

    def delete_memory(self, record_id: str) -> bool:
        return self.runtime.memory.delete(record_id)

    # ------------------------------------------------------------------
    # Passive on-demand updater & observability diagnostics (Phase 6)
    # ------------------------------------------------------------------

    def check_updates_passive(
        self,
        manifest: Any,
        *,
        current_app_version: str = "0.5.0",
        installed_model_versions: Optional[Dict[str, str]] = None,
        public_key_bytes: Optional[bytes] = None,
        verifier: Optional[Callable[[bytes, bytes, bytes], bool]] = None,
    ) -> Dict[str, Any]:
        """Passive on-demand update check (never polls in background)."""
        parsed = (
            manifest
            if isinstance(manifest, ReleaseManifest)
            else ReleaseManifest.from_dict(dict(manifest))
        )
        if public_key_bytes is not None:
            sig_ok = verify_manifest_signature(parsed, public_key_bytes, verifier=verifier)
            if not sig_ok:
                return {
                    "verified": False,
                    "app_update_available": False,
                    "model_updates_available": False,
                    "error": "Manifest signature verification failed.",
                }
        res = check_for_updates(
            parsed,
            current_app_version=current_app_version,
            installed_model_versions=dict(installed_model_versions or {}),
        )
        return {"verified": public_key_bytes is not None, **res}

    def install_model_update(
        self,
        staged_file: Path,
        target_path: Path,
        expected_sha256: str,
        *,
        health_check: Callable[[Path], bool],
    ) -> Tuple[bool, str]:
        """Atomically verify, swap, health-check, or roll back a model artifact."""
        return atomic_install_model(
            Path(staged_file),
            Path(target_path),
            expected_sha256,
            health_check=health_check,
        )

    def diagnostics_snapshot(self) -> Dict[str, Any]:
        """Return a structured observability snapshot across runtime, perception, audio, and MCP."""
        snap = self.telemetry_collector.snapshot()
        state = self.runtime.state
        rss_mb: Optional[float] = None
        try:
            import resource
            import sys

            usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_mb = round(usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0, 2)
        except Exception:
            rss_mb = None

        return {
            "telemetry_v2": snap.to_dict(),
            "runtime": {
                "state_version": state.version,
                "ui_mode": state.ui_mode,
                "autonomy_mode": state.mode,
                "emergency_stopped": state.emergency_stopped,
                "degraded_components": list(state.degraded_components),
                "active_tasks": len([t for t in state.tasks if t.status.value in ("running", "waiting_approval")]),
                "recovered_tasks": len(self.recovered_tasks),
                "queue_depth": self.runtime.bus.pending_count(),
                "dropped_frames": self.runtime.bus.dropped_frames,
            },
            "capabilities": self.capabilities.to_dict() if self.capabilities is not None else None,
            "mcp": {
                "registered_tools": list(self.mcp_registered_tools),
                "errors": dict(self.mcp_errors),
            },
            "perception": {
                "consent_enabled": self.perception.consent_enabled,
                "accepted_frames": self.perception.buffer.accepted_count,
                "excluded_frames": self.perception.buffer.excluded_count,
                "suppressed_idle_frames": self.perception.buffer.suppressed_idle_count,
                "coordinates_valid": state.environment.coordinates_valid,
            },
            "audio": {
                "io_mode": self.audio_io_mode,
                "device_available": self.audio_service.device_available,
                "input_active": self.audio_service.input_active,
                "output_active": self.audio_service.output_active,
                "has_active_aec": self.audio_service.has_active_aec,
                "aec_backend": self.audio_service.aec_backend,
                "aec_tail_ms": self.audio_service.aec_tail_ms,
                "vad_backend": self.audio_service.vad_backend,
                "dropped_mic_blocks": self.audio_service.dropped_mic_blocks,
                "queued_playback_chunks": self.audio_service.playback.queued_chunks(),
                "flush_count": self.audio_service.playback.flush_count,
                "last_barge_in_ms": self.audio_service.barge_in.last_barge_in_ms,
                "last_eos_to_first_audio_ms": self.audio_service.barge_in.last_eos_to_first_audio_ms,
            },
            "live_loop": {
                "active": self.live_action_loop.is_active,
                "max_ticks": self.live_action_loop.max_ticks,
                "max_actions_per_tick": self.live_action_loop.max_actions_per_tick,
                "delta_frames_enabled": self.live_action_loop.enable_delta_frames,
                "last_settle_ms": round(self.live_action_loop.last_settle_ms, 2),
                "steering_pivots": self.live_action_loop.last_steering_pivots,
            },
            "input_monitor": {
                "running": self.input_monitor.running,
                "backend": self.input_monitor.backend,
                "override_count": self.input_monitor.override_count,
                "suppressed_synthetic_count": self.input_monitor.suppressed_synthetic_count,
                "degraded_reason": self.input_monitor.degraded_reason,
            },
            "system": {
                "rss_mb": rss_mb,
            },
        }

    # ------------------------------------------------------------------
    # Approvals
    # ------------------------------------------------------------------

    async def _resolve_approval_impl(self, approval_id: str, approved: bool) -> bool:
        pending = self._pending_approvals.get(str(approval_id))
        if pending is None:
            return False
        fut = pending.future
        if fut.done():
            return False
        fut.set_result(bool(approved))
        return True

    def _deny_pending_approvals(self, reason: str) -> None:
        for pending in list(self._pending_approvals.values()):
            fut = pending.future
            if not fut.done():
                with contextlib.suppress(Exception):
                    fut.set_result(False)

    async def _emit_approval_outcome(
        self,
        kind: str,
        pending: PendingApproval,
        *,
        approved: bool,
        reason: str = "",
    ) -> None:
        state_pending = self.runtime.state.pending_approval
        if not isinstance(state_pending, dict):
            return
        if str(state_pending.get("approval_id") or "") != pending.approval_id:
            return
        with contextlib.suppress(Exception):
            await self.runtime.emit(
                kind,
                {
                    "approval_id": pending.approval_id,
                    "request_id": pending.approval_id,
                    "approved": bool(approved),
                    "tool": pending.proposal.tool,
                    "task_id": pending.proposal.task_id,
                    "reason": reason,
                },
                source="user",
                priority=EventPriority.LIVE_CONVERSATION,
                task_id=pending.proposal.task_id or None,
            )
        evt_ui_mode = self._task_ui_modes.get(pending.proposal.task_id, self.runtime.state.ui_mode)
        self._notify(
            "agent_event",
            {
                "event_type": "approval_resolved",
                "task_id": pending.proposal.task_id,
                "ui_mode": evt_ui_mode,
                "payload": {
                    "approval_id": pending.approval_id,
                    "approved": bool(approved),
                    "reason": reason,
                },
            },
        )

    async def _request_approval_impl(
        self,
        proposal: ToolProposal,
        *,
        reason: str = "",
        ttl_sec: float = 60.0,
    ) -> ApprovalOutcome:
        ttl = max(0.05, float(ttl_sec))
        approval_id = f"apr-{uuid.uuid4().hex[:10]}"
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = self._loop  # type: ignore[assignment]
        future = loop.create_future()
        pending = PendingApproval(
            approval_id=approval_id,
            proposal=proposal,
            future=future,
            reason=reason,
            expires_at=time.time() + ttl,
            ttl_sec=ttl,
        )
        self._pending_approvals[approval_id] = pending

        def _safe_arg(value: Any, depth: int = 0) -> Any:
            if depth > 4:
                return redact_secrets(str(value))[:512]
            if isinstance(value, dict):
                return {str(k): _safe_arg(v, depth + 1) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_safe_arg(v, depth + 1) for v in value]
            if isinstance(value, (int, float, bool)) or value is None:
                return value
            return str(redact_secrets(str(value)))[:512]

        try:
            redacted_source = redact_secrets(dict(proposal.args or {}))
        except Exception:
            redacted_source = dict(proposal.args or {})
        redacted_args: Dict[str, Any] = {
            str(key): _safe_arg(value) for key, value in dict(redacted_source or {}).items()
        }
        evt_ui_mode = self._task_ui_modes.get(proposal.task_id, self.runtime.state.ui_mode)
        payload = {
            "approval_id": approval_id,
            "request_id": approval_id,
            "task_id": proposal.task_id,
            "ui_mode": evt_ui_mode,
            "tool": proposal.tool,
            "args": redacted_args,
            "args_hash": canonical_args_hash(proposal.args or {}),
            "target": proposal.target,
            "expected_effect": proposal.expected_effect,
            "reason": reason or f"Approve {proposal.tool}?",
            "state_version": self.runtime.state.version,
            "expires_at": pending.expires_at,
            "ttl_sec": ttl,
        }
        await self.runtime.emit(
            "approval.required",
            payload,
            source="policy",
            priority=EventPriority.LIVE_CONVERSATION,
            task_id=proposal.task_id or None,
        )
        self._notify("approval", payload)
        self._notify(
            "agent_event",
            {
                "event_type": "approval_requested",
                "task_id": proposal.task_id,
                "ui_mode": evt_ui_mode,
                "payload": payload,
            },
        )
        try:
            decision = await asyncio.wait_for(asyncio.shield(future), timeout=ttl)
        except asyncio.TimeoutError:
            self._pending_approvals.pop(approval_id, None)
            await self._emit_approval_outcome(
                "approval.expired", pending, approved=False, reason="Approval timed out."
            )
            return ApprovalOutcome(False, None, None, "Approval timed out.")
        except asyncio.CancelledError:
            self._pending_approvals.pop(approval_id, None)
            await self._emit_approval_outcome(
                "approval.denied", pending, approved=False, reason="Approval cancelled."
            )
            raise
        finally:
            self._pending_approvals.pop(approval_id, None)

        if not bool(decision):
            await self._emit_approval_outcome(
                "approval.denied", pending, approved=False, reason="Denied by user."
            )
            return ApprovalOutcome(False, None, None, "Denied by user.")

        await self._emit_approval_outcome(
            "approval.resolved", pending, approved=True, reason=reason or "Approved by user."
        )
        # Rebind proposal to the post-resolution state_version so the one-shot
        # approval grant is valid despite the state bump from `approval.resolved`.
        refreshed = replace(proposal, state_version=self.runtime.state.version)
        grant = self.policy_broker.issue_approval(
            refreshed, ttl_sec=max(5.0, ttl), granted_by="user"
        )
        return ApprovalOutcome(True, grant.grant_id, refreshed, "Approved by user.")

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def _shutdown_async(self, reason: str) -> None:
        self._stopping = True
        self._deny_pending_approvals(reason)
        with contextlib.suppress(Exception):
            self.input_monitor.stop()
        with contextlib.suppress(Exception):
            self.audio_service.stop_device_io()
        with contextlib.suppress(Exception):
            await self.perception.stop_loop()
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self.mcp_manager.close_all)
        if self._pump_task is not None and not self._pump_task.done():
            self._pump_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._pump_task
        self._pump_task = None
        with contextlib.suppress(Exception):
            await self.runtime.shutdown()
        self.session = None

    def shutdown(self, reason: str = "shutdown", timeout: float = 5.0) -> _AwaitableValue:
        """Stop the runtime service and join the background loop thread."""
        with self._life_lock:
            if not self._started and (self._thread is None or not self._thread.is_alive()):
                return _AwaitableValue(None)
            loop = self._loop
            thread = self._thread
            if loop is not None and self._started:
                fut = asyncio.run_coroutine_threadsafe(self._shutdown_async(reason), loop)
                with contextlib.suppress(Exception):
                    fut.result(timeout=timeout)
            if loop is not None:
                with contextlib.suppress(Exception):
                    loop.call_soon_threadsafe(loop.stop)
            if thread is not None:
                thread.join(timeout=timeout)
            self._thread = None
            self._loop = None
            self._started = False
            self._stopping = True
            return _AwaitableValue(None)

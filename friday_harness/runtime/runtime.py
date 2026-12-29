"""
Persistent Async Runtime — Unified FridayRuntime Orchestrator
=============================================================
Wires together the single-writer `RuntimeEventBus`, `WorldStateReducer`,
`AttentionEngine`, `PriorityScheduler`, `PolicyBroker`, `MemoryCore`, and
`OmniAdapter` so both **Docked Sidebar** and **Friday Mode** run on the exact
same persistent runtime without dropping context or active tasks.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from friday_bridge.omni_adapter import (
    OmniAdapter,
    OmniChunk,
    OmniSession,
    SessionConfig,
    TurnInputs,
)
from friday_harness.telemetry import RuntimeTelemetryCollector, TelemetryClient

from .events import EventPriority, RuntimeEvent, RuntimeEventBus
from .memory import MemoryCore
from .policy import PolicyBroker, PolicyDecision, ToolProposal
from .scheduler import AttentionDecision, AttentionEngine, PriorityScheduler
from .state import TaskRecord, TaskStatus, WorldState, WorldStateReducer


class FridayRuntime:
    """
    Authoritative persistent runtime shared across Docked Mode and Friday Mode.
    """

    def __init__(
        self,
        *,
        adapter: OmniAdapter,
        memory_db_path: Optional[Path] = None,
        policy_broker: Optional[PolicyBroker] = None,
        max_queue_per_priority: int = 64,
        telemetry_collector: Optional[RuntimeTelemetryCollector] = None,
        telemetry_client: Optional[TelemetryClient] = None,
        tool_profile: str = "core",
    ) -> None:
        self.adapter = adapter
        self.bus = RuntimeEventBus(max_queue_per_priority=max_queue_per_priority)
        self.reducer = WorldStateReducer()
        self.policy = policy_broker or PolicyBroker()
        self.attention = AttentionEngine()
        self.scheduler = PriorityScheduler(self.policy)
        self.memory = MemoryCore(db_path=memory_db_path)
        self.telemetry_collector = telemetry_collector or RuntimeTelemetryCollector(
            tool_profile=tool_profile
        )
        self.telemetry_client = telemetry_client

        self._session: Optional[OmniSession] = None
        self._last_attention: Optional[AttentionDecision] = None
        self._last_event_ns: Optional[int] = None
        self._barge_in_callbacks: List[Callable[[], Any]] = []
        self._state_listeners: List[Callable[[WorldState], Any]] = []
        self._active_loop_probe: Optional[Callable[[], bool]] = None
        self.recovered_tasks: List[TaskRecord] = []

        # Single-writer subscription: every dispatched event updates WorldState
        self.bus.subscribe(self._on_event)
        self.scheduler.register_cancel_callback(self._cancel_active_session)

    @property
    def state(self) -> WorldState:
        return self.reducer.state

    @property
    def session(self) -> Optional[OmniSession]:
        return self._session

    def on_state_change(self, listener: Callable[[WorldState], Any]) -> None:
        self._state_listeners.append(listener)

    def on_barge_in(self, callback: Callable[[], Any]) -> None:
        self._barge_in_callbacks.append(callback)

    def set_active_loop_probe(self, probe: Optional[Callable[[], bool]]) -> None:
        """Register a probe returning True while a live sensory-motor loop is active (any phase)."""
        self._active_loop_probe = probe

    async def start(self, config: Optional[SessionConfig] = None) -> OmniSession:
        """Open the OmniAdapter session and recover any persisted tasks from SQLite."""
        self._session = await self.adapter.open_session(config or SessionConfig())
        self.recovered_tasks = await self.recover_tasks()
        return self._session

    async def shutdown(self) -> None:
        await self.scheduler.emergency_stop(reason="shutdown")
        if self._session is not None and not self._session.closed:
            await self.adapter.close(self._session)
        self.memory.close()

    async def _cancel_active_session(self) -> None:
        if self._session is not None and not self._session.closed:
            await self.adapter.cancel(self._session)

    async def _on_event(self, event: RuntimeEvent) -> None:
        now_ns = time.monotonic_ns()
        self._last_event_ns = now_ns
        if event.monotonic_ns > 0:
            self.telemetry_collector.record_latency(
                "capture_to_event_ms",
                max(0.0, (now_ns - event.monotonic_ns) / 1_000_000.0),
            )

        # 1. Immediate authority revocation for emergency stop or user input override
        if event.kind == "user.stop":
            await self.scheduler.emergency_stop(reason=str(event.payload.get("reason") or "user.stop"))
        elif event.kind in ("user.message", "speech.ended"):
            # Explicit new user input resumes the runtime cleanly after any prior stop.
            self.scheduler.clear_stop()
        elif event.kind == "user.input_override":
            self.policy.gui_lease.revoke(reason=str(event.payload.get("reason") or "user_input"))
        elif event.kind == "speech.started":
            # Full-phase barge-in: interrupt if generating OR if the live motor loop is active
            # (e.g. during post-action settle, tool execution, or speaking).
            loop_active = bool(self._active_loop_probe and self._active_loop_probe())
            if self.state.cognition.active_job is not None or loop_active:
                await self._trigger_barge_in()

        # 2. Apply single-writer state reducer
        new_state = self.reducer.apply(event)

        # Record non-blocking O(1) runtime health metrics
        self.telemetry_collector.record_runtime_health(
            queue_depth=self.bus.pending_count(),
            dropped_frames=self.bus.dropped_frames,
            mode=new_state.ui_mode,
            autonomy_mode=new_state.mode,
        )

        # 3. Persist durable task transitions to SQLite prospective_tasks
        if event.kind in (
            "task.created",
            "task.transitioned",
            "user.stop",
            "user.input_override",
            "approval.required",
            "approval.resolved",
            "approval.granted",
            "approval.denied",
            "approval.expired",
        ):
            for t in new_state.tasks:
                self.memory.save_prospective_task(
                    task_id=t.id,
                    goal=t.goal,
                    status=t.status.value,
                    step_count=t.step_count,
                    max_steps=t.max_steps,
                    retry_count=t.retry_count,
                    max_retries=t.max_retries,
                    needs_grant_renewal=t.needs_grant_renewal,
                    last_error=t.last_error,
                )

        # 4. Evaluate deterministic attention rules
        self._last_attention = self.attention.evaluate(event, new_state)

        # 5. Notify UI / observers
        for listener in list(self._state_listeners):
            res = listener(new_state)
            if asyncio.iscoroutine(res):
                await res

    async def _trigger_barge_in(self) -> None:
        start_ns = time.monotonic_ns()
        await self._cancel_active_session()
        self.policy.gui_lease.revoke(reason="barge_in")
        for cb in list(self._barge_in_callbacks):
            try:
                res = cb()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass
        cancel_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        self.telemetry_collector.record_barge_in(cancel_ms=cancel_ms)

    async def emit(
        self,
        kind: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        source: str = "runtime",
        priority: EventPriority = EventPriority.FOREGROUND_TASK,
        task_id: Optional[str] = None,
        privacy_class: str = "internal",
    ) -> WorldState:
        """Publish and immediately dispatch a single typed event."""
        evt = RuntimeEvent(
            kind=kind,
            source=source,
            payload=dict(payload or {}),
            priority=priority,
            session_id=self._session.session_id if self._session else "",
            task_id=task_id,
            state_version=self.state.version,
            privacy_class=privacy_class,
        )
        self.bus.publish(evt)
        await self.bus.drain()
        return self.state

    async def switch_ui_mode(self, ui_mode: str) -> WorldState:
        """Switch between `'docked'` and `'friday_mode'` without dropping context or tasks."""
        return await self.emit(
            "mode.changed",
            {"ui_mode": ui_mode, "mode": self.state.mode},
            source="ui",
            priority=EventPriority.LIVE_CONVERSATION,
        )

    async def report_ui_failure(self, component: str = "action_hud") -> WorldState:
        """HUD/Control UI failure contract: immediately disable unattended execution."""
        return await self.emit(
            "ui.failed",
            {"component": component},
            source="ui",
            priority=EventPriority.EMERGENCY_STOP,
        )

    async def trigger_emergency_stop(self, reason: str = "user_hotkey") -> Tuple[WorldState, float]:
        """Trigger emergency stop and return `(new_state, revocation_latency_ms)`."""
        state = await self.emit(
            "user.stop",
            {"reason": reason},
            source="user",
            priority=EventPriority.EMERGENCY_STOP,
        )
        return state, (self.scheduler.last_stop_latency_ms or 0.0)

    async def report_user_input_override(self, input_kind: str = "mouse") -> WorldState:
        """Immediately revoke GUI lease on user mouse/keyboard input."""
        return await self.emit(
            "user.input_override",
            {"reason": f"user_{input_kind}_input"},
            source="os_input",
            priority=EventPriority.USER_INTERRUPTION,
        )

    async def create_task(self, task_id: str, goal: str, *, max_steps: int = 20, max_retries: int = 2) -> WorldState:
        await self.emit(
            "task.created",
            {"task_id": task_id, "goal": goal, "max_steps": max_steps, "max_retries": max_retries},
            source="runtime",
            priority=EventPriority.FOREGROUND_TASK,
            task_id=task_id,
        )
        return await self.emit(
            "task.transitioned",
            {"task_id": task_id, "status": TaskStatus.READY.value},
            source="runtime",
            priority=EventPriority.FOREGROUND_TASK,
            task_id=task_id,
        )

    async def recover_tasks(self) -> List[TaskRecord]:
        """
        Crash/restart recovery: reload non-terminal prospective tasks from SQLite.
        Any task that was in-flight (`running`, `verifying`, `waiting_approval`,
        `waiting_event`) is recovered into `paused` with `needs_grant_renewal=True`
        so side effects are reconciled and expired grants renewed before resuming.
        """
        persisted = self.memory.list_prospective_tasks()
        recovered: List[TaskRecord] = []
        in_flight = {
            TaskStatus.RUNNING.value,
            TaskStatus.VERIFYING.value,
            TaskStatus.WAITING_APPROVAL.value,
            TaskStatus.WAITING_EVENT.value,
        }
        existing_ids = {t.id for t in self.state.tasks}
        new_tasks = list(self.state.tasks)

        for row in persisted:
            tid = row["task_id"]
            if tid in existing_ids:
                continue
            raw_status = row["status"]
            if raw_status in (TaskStatus.COMPLETED.value, TaskStatus.CANCELLED.value):
                continue
            needs_renewal = bool(row["needs_grant_renewal"]) or (raw_status in in_flight)
            rec_status = TaskStatus.PAUSED if raw_status in in_flight else TaskStatus(raw_status)
            rec = TaskRecord(
                id=tid,
                goal=row["goal"],
                status=rec_status,
                step_count=row["step_count"],
                max_steps=row["max_steps"],
                retry_count=row["retry_count"],
                max_retries=row["max_retries"],
                created_at=row["created_at"],
                updated_at=time.time(),
                needs_grant_renewal=needs_renewal,
                last_error=row["last_error"],
            )
            new_tasks.append(rec)
            recovered.append(rec)
            self.memory.save_prospective_task(
                task_id=rec.id,
                goal=rec.goal,
                status=rec.status.value,
                step_count=rec.step_count,
                max_steps=rec.max_steps,
                retry_count=rec.retry_count,
                max_retries=rec.max_retries,
                needs_grant_renewal=rec.needs_grant_renewal,
                last_error=rec.last_error,
            )

        if recovered:
            self.reducer._state = replace(
                self.reducer.state,
                version=self.reducer.state.version + 1,
                tasks=tuple(new_tasks),
            )
        return recovered

    async def execute_proposal(
        self,
        proposal: ToolProposal,
        executor: Callable[[ToolProposal], Awaitable[Dict[str, Any]]],
        *,
        grant_id: Optional[str] = None,
    ) -> Tuple[PolicyDecision, Optional[Dict[str, Any]]]:
        """Run a ToolProposal through the pre-side-effect guard and PolicyBroker."""
        start_ns = time.monotonic_ns()
        decision, result = await self.scheduler.execute_side_effect(
            proposal,
            get_state=lambda: self.state,
            executor=executor,
            grant_id=grant_id,
        )
        elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        is_gui = proposal.tool.startswith("gui.") or proposal.tool in (
            "click",
            "double_click",
            "right_click",
            "drag",
            "scroll",
            "type_text",
            "keypress",
            "observe",
        )
        stale_frame = (not decision.allowed) and ("stale" in decision.reason.lower())
        if is_gui or stale_frame:
            grounded = bool(decision.allowed and (result is None or result.get("success", True)))
            self.telemetry_collector.record_gui_action(
                grounded=grounded,
                stale_frame=stale_frame,
                action_to_verified_ms=elapsed_ms if decision.allowed else None,
            )
        elif decision.allowed:
            self.telemetry_collector.record_latency("action_to_verified_state_ms", elapsed_ms)
        return decision, result

    async def run_turn(
        self,
        inputs: TurnInputs,
        *,
        loop_depth: int = 1,
        on_chunk: Optional[Callable[[OmniChunk], Any]] = None,
    ) -> List[OmniChunk]:
        """Run one OmniAdapter generation turn tracked in WorldState."""
        if self._session is None:
            await self.start()
        assert self._session is not None

        self.scheduler.clear_stop()
        self.telemetry_collector.set_loop_depth(loop_depth)
        turn_start_ns = time.monotonic_ns()
        if self._last_event_ns is not None:
            self.telemetry_collector.record_latency(
                "event_to_inference_ms",
                max(0.0, (turn_start_ns - self._last_event_ns) / 1_000_000.0),
            )

        job_id = f"turn-{self._session.turn_count + 1}"
        await self.emit(
            "cognition.started",
            {"job_id": job_id, "phase": "generating"},
            source="runtime",
            priority=EventPriority.LIVE_CONVERSATION,
        )

        chunks: List[OmniChunk] = []
        interrupted = False
        first_chunk_recorded = False
        try:
            async for chunk in self.adapter.generate(
                self._session, inputs, mode=self.state.mode, loop_depth=loop_depth
            ):
                if not first_chunk_recorded:
                    first_chunk_recorded = True
                    self.telemetry_collector.record_latency(
                        "prefill_ms",
                        (time.monotonic_ns() - turn_start_ns) / 1_000_000.0,
                    )
                chunks.append(chunk)
                if on_chunk is not None:
                    res = on_chunk(chunk)
                    if asyncio.iscoroutine(res):
                        await res
                if chunk.kind == "cancelled":
                    interrupted = True
                    break
        finally:
            turn_duration_ms = (time.monotonic_ns() - turn_start_ns) / 1_000_000.0
            await self.emit(
                "cognition.interrupted" if interrupted else "cognition.finished",
                {"job_id": job_id},
                source="runtime",
                priority=EventPriority.LIVE_CONVERSATION,
            )
            if self.telemetry_client is not None:
                self.telemetry_client.send_runtime_snapshot(
                    self.telemetry_collector,
                    task_category="friday_mode" if self.state.ui_mode == "friday_mode" else "docked",
                    success=not interrupted,
                    duration_ms=round(turn_duration_ms, 3),
                )
        return chunks

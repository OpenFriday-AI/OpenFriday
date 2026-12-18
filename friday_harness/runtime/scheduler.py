"""
Persistent Async Runtime — Deterministic Attention Engine & Priority Scheduler
==============================================================================
Implements `TECHNICAL_ARCHITECTURE.md` Section 4.3:

- Deterministic attention rules (no separate decision model):
  explicit user request, authorized timer, task completion, tool result,
  relevant app change, or active task failure.
- Debounce & cooldown suppression; **idle screen changes alone never trigger
  model calls**.
- Strict priority ordering:
  `emergency stop > user interruption/barge-in > live conversation >
   foreground task > background task > memory consolidation`
- Pre-side-effect cancellation & policy re-check immediately before every
  action.
- `< 100 ms` emergency stop & authority revocation with watchdog.
- Delegated mode bounds (max 20 steps, max 2 recovery retries, 10-min limit).
"""

from __future__ import annotations

import asyncio
import heapq
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from .events import EventPriority, RuntimeEvent
from .policy import PolicyBroker, PolicyDecision, ToolProposal
from .state import WorldState


@dataclass(frozen=True)
class AttentionDecision:
    should_invoke_model: bool
    priority: EventPriority
    reason: str
    debounced: bool = False


class AttentionEngine:
    """
    Deterministic trigger evaluator with debounce and cooldown.
    Idle `frame.changed` events never trigger model inference.
    """

    def __init__(
        self,
        *,
        debounce_sec: float = 0.25,
        app_change_cooldown_sec: float = 1.0,
    ) -> None:
        self._debounce_ns = int(debounce_sec * 1_000_000_000)
        self._app_cooldown_ns = int(app_change_cooldown_sec * 1_000_000_000)
        self._last_trigger_ns: Dict[str, int] = {}

    def evaluate(self, event: RuntimeEvent, state: WorldState) -> AttentionDecision:
        kind = event.kind
        now = event.monotonic_ns

        if kind == "user.stop":
            return AttentionDecision(False, EventPriority.EMERGENCY_STOP, "Emergency stop handled deterministically.")

        if kind in ("speech.started", "user.input_override"):
            return AttentionDecision(False, EventPriority.USER_INTERRUPTION, "User interruption handled deterministically.")

        if kind in ("user.message", "speech.ended"):
            return AttentionDecision(True, EventPriority.LIVE_CONVERSATION, "Explicit user request.")

        if kind == "frame.changed":
            # Idle screen changes alone NEVER trigger model calls.
            return AttentionDecision(
                False,
                EventPriority.BACKGROUND_TASK,
                "Idle/passive frame change suppressed (never triggers model alone).",
            )

        if kind in ("tool.result", "task.completed", "task.failed"):
            return AttentionDecision(True, EventPriority.FOREGROUND_TASK, f"Active task event: {kind}.")

        if kind == "timer.fired":
            if not event.payload.get("authorized", False):
                return AttentionDecision(False, EventPriority.BACKGROUND_TASK, "Unauthorized timer ignored.")
            return AttentionDecision(True, EventPriority.BACKGROUND_TASK, "Authorized timer trigger.")

        if kind == "window.changed":
            has_running_task = any(t.status.value == "running" for t in state.tasks)
            if not has_running_task:
                return AttentionDecision(False, EventPriority.BACKGROUND_TASK, "Window change while idle ignored.")
            last = self._last_trigger_ns.get(kind, 0)
            if (now - last) < self._app_cooldown_ns:
                return AttentionDecision(False, EventPriority.FOREGROUND_TASK, "Window change debounced.", debounced=True)
            self._last_trigger_ns[kind] = now
            return AttentionDecision(True, EventPriority.FOREGROUND_TASK, "Relevant window change during active task.")

        if kind == "memory.candidate":
            last = self._last_trigger_ns.get(kind, 0)
            if (now - last) < self._debounce_ns:
                return AttentionDecision(
                    False, EventPriority.MEMORY_CONSOLIDATION, "Memory candidate debounced.", debounced=True
                )
            self._last_trigger_ns[kind] = now
            return AttentionDecision(False, EventPriority.MEMORY_CONSOLIDATION, "Queued for low-priority consolidation.")

        return AttentionDecision(False, EventPriority.BACKGROUND_TASK, f"No model trigger for '{kind}'.")


@dataclass(order=True)
class _ScheduledItem:
    priority: int
    seq: int
    job_id: str = field(compare=False)
    coro_factory: Callable[[], Awaitable[Any]] = field(compare=False)
    task_id: Optional[str] = field(default=None, compare=False)
    cancelled: bool = field(default=False, compare=False)


class PriorityScheduler:
    """
    Deterministic priority scheduler enforcing:
    `EMERGENCY_STOP > USER_INTERRUPTION > LIVE_CONVERSATION >
     FOREGROUND_TASK > BACKGROUND_TASK > MEMORY_CONSOLIDATION`

    Includes pre-side-effect cancellation & policy re-checks and `< 100 ms`
    emergency stop / authority revocation.
    """

    DEFAULT_MAX_STEPS = 20
    DEFAULT_MAX_RETRIES = 2
    DEFAULT_SESSION_LIMIT_SEC = 600.0

    def __init__(self, policy_broker: PolicyBroker) -> None:
        self.policy = policy_broker
        self._heap: List[_ScheduledItem] = []
        self._seq: int = 0
        self._active_task: Optional[asyncio.Task[Any]] = None
        self._active_job_id: Optional[str] = None
        self._stop_event = asyncio.Event()
        self._cancel_callbacks: List[Callable[[], Any]] = []
        self.last_stop_latency_ms: Optional[float] = None
        self.execution_order: List[str] = []

    def register_cancel_callback(self, cb: Callable[[], Any]) -> None:
        self._cancel_callbacks.append(cb)

    def enqueue(
        self,
        priority: EventPriority,
        coro_factory: Callable[[], Awaitable[Any]],
        *,
        job_id: Optional[str] = None,
        task_id: Optional[str] = None,
    ) -> str:
        self._seq += 1
        jid = job_id or f"job-{uuid.uuid4().hex[:8]}"
        item = _ScheduledItem(
            priority=int(priority),
            seq=self._seq,
            job_id=jid,
            coro_factory=coro_factory,
            task_id=task_id,
        )
        heapq.heappush(self._heap, item)
        return jid

    def pending_jobs(self) -> List[str]:
        return [item.job_id for item in sorted(self._heap) if not item.cancelled]

    async def emergency_stop(self, reason: str = "user_stop") -> float:
        """
        Immediately revoke GUI lease, cancel queued background/foreground jobs,
        cancel active asyncio task, and invoke registered adapter cancel hooks.
        Returns elapsed revocation latency in milliseconds.
        """
        start_ns = time.monotonic_ns()
        self._stop_event.set()

        # 1. Revoke GUI authority & all pending approvals immediately
        self.policy.gui_lease.revoke(reason=reason)
        self.policy.revoke_all_grants()

        # 2. Mark queued non-emergency items cancelled
        for item in self._heap:
            if item.priority > int(EventPriority.EMERGENCY_STOP):
                item.cancelled = True
        self._heap.clear()

        # 3. Invoke synchronous/async cancel callbacks (e.g. OmniAdapter.cancel, audio flush)
        for cb in list(self._cancel_callbacks):
            try:
                res = cb()
                if asyncio.iscoroutine(res):
                    await asyncio.wait_for(res, timeout=0.05)
            except Exception:
                pass

        # 4. Cancel active task without blocking > 50 ms
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self._active_task), timeout=0.05)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass

        elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
        self.last_stop_latency_ms = elapsed_ms
        return elapsed_ms

    def clear_stop(self) -> None:
        self._stop_event.clear()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    async def run_next(self) -> Optional[Tuple[str, Any]]:
        """Execute the single highest-priority non-cancelled job."""
        while self._heap:
            item = heapq.heappop(self._heap)
            if item.cancelled:
                continue
            if self._stop_event.is_set() and item.priority > int(EventPriority.USER_INTERRUPTION):
                continue
            self._active_job_id = item.job_id
            self.execution_order.append(item.job_id)
            task = asyncio.create_task(item.coro_factory())
            self._active_task = task
            try:
                result = await task
                return item.job_id, result
            finally:
                self._active_task = None
                self._active_job_id = None
        return None

    async def run_all(self) -> List[Tuple[str, Any]]:
        results: List[Tuple[str, Any]] = []
        while self._heap:
            res = await self.run_next()
            if res is None:
                break
            results.append(res)
        return results

    async def execute_side_effect(
        self,
        proposal: ToolProposal,
        get_state: Callable[[], WorldState],
        executor: Callable[[ToolProposal], Awaitable[Dict[str, Any]]],
        *,
        grant_id: Optional[str] = None,
    ) -> Tuple[PolicyDecision, Optional[Dict[str, Any]]]:
        """
        Pre-side-effect guard: re-checks stop flag and PolicyBroker immediately
        before executing any side effect, rejecting stale proposals.
        """
        if self._stop_event.is_set():
            decision = PolicyDecision(
                allowed=False,
                risk_class=self.policy.classify(proposal),
                reason="Blocked: scheduler stop/cancellation active before side effect.",
                blocked=True,
            )
            return decision, None

        state = get_state()
        decision = self.policy.evaluate(proposal, state, grant_id=grant_id, consume_grant=True)
        if not decision.allowed:
            return decision, None

        # Re-check cancellation one final time right before invoking executor
        if self._stop_event.is_set():
            return (
                PolicyDecision(
                    allowed=False,
                    risk_class=decision.risk_class,
                    reason="Blocked: cancelled immediately before side effect.",
                    blocked=True,
                ),
                None,
            )

        result = await executor(proposal)
        self.policy.mark_executed(proposal.idempotency_key)
        return decision, result

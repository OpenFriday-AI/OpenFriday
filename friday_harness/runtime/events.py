"""
Persistent Async Runtime — Typed Event Bus & Envelope
=====================================================
Single-writer, bounded-queue typed event bus with:
- Strict 6-level priority ordering (`EMERGENCY_STOP` > `USER_INTERRUPTION` >
  `LIVE_CONVERSATION` > `FOREGROUND_TASK` > `BACKGROUND_TASK` > `MEMORY_CONSOLIDATION`)
- Latest-frame coalescing for `frame.changed` (never queues stale frames)
- Never-drop guarantee for `user.stop` and `approval.*` events
- Media-by-reference invariant (strips raw large binary payloads from durable logs)
- Deterministic event recording and replay for CI verification
"""

from __future__ import annotations

import asyncio
import enum
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Deque, Dict, List, Optional, Tuple


class EventPriority(enum.IntEnum):
    """Strict priority order (lower integer = higher urgency)."""

    EMERGENCY_STOP = 0
    USER_INTERRUPTION = 1
    LIVE_CONVERSATION = 2
    FOREGROUND_TASK = 3
    BACKGROUND_TASK = 4
    MEMORY_CONSOLIDATION = 5


# Event kinds that must NEVER be dropped even under severe queue pressure.
NEVER_DROP_EVENT_KINDS = frozenset(
    {
        "user.stop",
        "user.input_override",
        "approval.required",
        "approval.granted",
        "approval.denied",
        "approval.expired",
        "ui.failed",
    }
)

# Event kinds coalesced to latest-only semantics (stale updates overwritten).
COALESCED_EVENT_KINDS = frozenset(
    {
        "frame.changed",
    }
)

# Canonical core event kinds from TECHNICAL_ARCHITECTURE.md Section 4.2.
CORE_EVENT_KINDS = frozenset(
    {
        "speech.started",
        "speech.ended",
        "frame.changed",
        "window.changed",
        "display.changed",
        "user.stop",
        "user.input_override",
        "user.message",
        "tool.proposed",
        "tool.result",
        "approval.required",
        "approval.granted",
        "approval.denied",
        "approval.expired",
        "task.created",
        "task.transitioned",
        "task.completed",
        "task.failed",
        "task.cancelled",
        "cognition.started",
        "cognition.finished",
        "cognition.interrupted",
        "memory.candidate",
        "mode.changed",
        "ui.failed",
        "ui.recovered",
        "timer.fired",
    }
)


def _sanitize_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure large binary blobs are referenced by ID, never embedded in durable event logs."""
    out: Dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, (bytes, bytearray)):
            if len(v) > 1024:
                out[k] = f"[BINARY_REF_REQUIRED:{len(v)}_bytes]"
            else:
                out[k] = f"[BYTES:{len(v)}]"
        elif isinstance(v, str) and len(v) > 65_536:
            out[k] = f"[TRUNCATED_STR:{len(v)}_chars]"
        elif isinstance(v, dict):
            out[k] = _sanitize_payload(v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class RuntimeEvent:
    """Immutable typed event envelope (TECHNICAL_ARCHITECTURE.md Section 4.2)."""

    kind: str
    source: str
    payload: Dict[str, Any] = field(default_factory=dict)
    priority: EventPriority = EventPriority.FOREGROUND_TASK
    session_id: str = ""
    task_id: Optional[str] = None
    state_version: int = 0
    privacy_class: str = "internal"  # "public" | "internal" | "sensitive" | "excluded"
    event_id: str = field(default_factory=lambda: f"evt-{uuid.uuid4().hex[:12]}")
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    wall_time: float = field(default_factory=time.time)

    def to_log_dict(self) -> Dict[str, Any]:
        """Serialize to a safe durable dict (media blobs stripped)."""
        return {
            "event_id": self.event_id,
            "kind": self.kind,
            "source": self.source,
            "monotonic_ns": self.monotonic_ns,
            "wall_time": self.wall_time,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "priority": int(self.priority),
            "state_version": self.state_version,
            "payload": _sanitize_payload(self.payload),
            "privacy_class": self.privacy_class,
        }


EventHandler = Callable[[RuntimeEvent], Optional[Awaitable[None]]]


class RuntimeEventBus:
    """
    Bounded-queue, priority-ordered, single-writer typed event bus.

    Guarantees:
    - Zero unbounded queues for normal events (per-priority capacity limits).
    - `frame.changed` events coalesce to the latest frame only (`dropped_frames` counted).
    - `user.stop` and `approval.*` events are NEVER dropped (dedicated protected lane).
    - Deterministic FIFO order within each priority level.
    """

    def __init__(
        self,
        *,
        max_queue_per_priority: int = 64,
        history_limit: int = 512,
    ) -> None:
        self._max_per_priority = max(1, int(max_queue_per_priority))
        self._protected_queue: Deque[RuntimeEvent] = deque()
        self._queues: Dict[EventPriority, Deque[RuntimeEvent]] = {
            p: deque() for p in EventPriority
        }
        self._coalesced: Dict[str, RuntimeEvent] = {}
        self._subscribers: List[Tuple[Optional[str], EventHandler]] = []
        self._history: Deque[RuntimeEvent] = deque(maxlen=max(1, history_limit))
        self._notify = asyncio.Event()
        self._dispatch_lock = asyncio.Lock()

        # Telemetry counters
        self.published_count: int = 0
        self.dispatched_count: int = 0
        self.dropped_frames: int = 0
        self.dropped_low_priority: int = 0

    def subscribe(self, handler: EventHandler, *, kind: Optional[str] = None) -> None:
        """Register a sync or async subscriber (for all events or a specific kind)."""
        self._subscribers.append((kind, handler))

    def unsubscribe(self, handler: EventHandler) -> None:
        self._subscribers = [(k, h) for k, h in self._subscribers if h is not handler]

    def publish(self, event: RuntimeEvent) -> bool:
        """
        Enqueue an event synchronously (non-blocking).

        Returns True if accepted/coalesced, False if dropped due to backpressure.
        Never drops `user.stop`, `user.input_override`, `approval.*`, or `ui.failed`.
        """
        self.published_count += 1

        # 1. Never-drop lane for emergency stop & approval events
        if event.kind in NEVER_DROP_EVENT_KINDS or event.priority == EventPriority.EMERGENCY_STOP:
            self._protected_queue.append(event)
            self._notify.set()
            return True

        # 2. Latest-frame coalescing lane
        if event.kind in COALESCED_EVENT_KINDS:
            if event.kind in self._coalesced:
                self.dropped_frames += 1
            self._coalesced[event.kind] = event
            self._notify.set()
            return True

        # 3. Bounded per-priority queue
        q = self._queues[event.priority]
        if len(q) >= self._max_per_priority:
            # Drop oldest in this low-priority lane to keep queue bounded
            q.popleft()
            self.dropped_low_priority += 1
        q.append(event)
        self._notify.set()
        return True

    def pending_count(self) -> int:
        total = len(self._protected_queue) + len(self._coalesced)
        for q in self._queues.values():
            total += len(q)
        return total

    def _pop_next(self) -> Optional[RuntimeEvent]:
        # Protected lane first (ordered by priority then arrival)
        if self._protected_queue:
            return self._protected_queue.popleft()

        # Priority lanes 0..5, interleaving coalesced events at their priority
        for prio in EventPriority:
            q = self._queues[prio]
            if q:
                return q.popleft()
            # Check if a coalesced event matches this priority
            for kind, evt in list(self._coalesced.items()):
                if evt.priority == prio:
                    del self._coalesced[kind]
                    return evt

        if self._coalesced:
            kind = next(iter(self._coalesced))
            return self._coalesced.pop(kind)
        return None

    async def dispatch_one(self) -> Optional[RuntimeEvent]:
        """Dispatch the single highest-priority pending event in strict order."""
        async with self._dispatch_lock:
            event = self._pop_next()
            if event is None:
                self._notify.clear()
                return None

            self._history.append(event)
            self.dispatched_count += 1

            for filter_kind, handler in list(self._subscribers):
                if filter_kind is not None and filter_kind != event.kind:
                    continue
                res = handler(event)
                if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                    await res
            return event

    async def drain(self, max_events: int = 1000) -> List[RuntimeEvent]:
        """Dispatch all currently pending events (up to `max_events`) in priority order."""
        processed: List[RuntimeEvent] = []
        for _ in range(max_events):
            evt = await self.dispatch_one()
            if evt is None:
                break
            processed.append(evt)
        return processed

    async def wait_for_event(self, timeout: Optional[float] = None) -> bool:
        """Wait until at least one event is pending."""
        if self.pending_count() > 0:
            return True
        try:
            await asyncio.wait_for(self._notify.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    def history(self) -> List[RuntimeEvent]:
        return list(self._history)

    async def replay(self, events: List[RuntimeEvent]) -> List[RuntimeEvent]:
        """Deterministically replay a recorded sequence of events one by one."""
        replayed: List[RuntimeEvent] = []
        for evt in events:
            self.publish(evt)
            out = await self.dispatch_one()
            if out is not None:
                replayed.append(out)
        return replayed

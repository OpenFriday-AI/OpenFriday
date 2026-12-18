"""
Persistent Async Runtime — Immutable Versioned World State & Reducer
====================================================================
Single-writer immutable `WorldState` snapshot (`state_version`) updated only
through `WorldStateReducer.apply(event)` with strict validation of task
lifecycle transitions.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, FrozenSet, Optional, Tuple

from .events import RuntimeEvent


class TaskStatus(str, enum.Enum):
    """Durable task lifecycle states (TECHNICAL_ARCHITECTURE.md Section 4.7)."""

    CREATED = "created"
    READY = "ready"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    WAITING_EVENT = "waiting_event"
    PAUSED = "paused"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


VALID_TASK_TRANSITIONS: Dict[TaskStatus, FrozenSet[TaskStatus]] = {
    TaskStatus.CREATED: frozenset({TaskStatus.READY, TaskStatus.CANCELLED, TaskStatus.FAILED}),
    TaskStatus.READY: frozenset({TaskStatus.RUNNING, TaskStatus.PAUSED, TaskStatus.CANCELLED, TaskStatus.FAILED}),
    TaskStatus.RUNNING: frozenset(
        {
            TaskStatus.WAITING_APPROVAL,
            TaskStatus.WAITING_EVENT,
            TaskStatus.PAUSED,
            TaskStatus.VERIFYING,
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.WAITING_APPROVAL: frozenset({TaskStatus.RUNNING, TaskStatus.PAUSED, TaskStatus.CANCELLED, TaskStatus.FAILED}),
    TaskStatus.WAITING_EVENT: frozenset({TaskStatus.RUNNING, TaskStatus.PAUSED, TaskStatus.CANCELLED, TaskStatus.FAILED}),
    TaskStatus.PAUSED: frozenset({TaskStatus.READY, TaskStatus.RUNNING, TaskStatus.CANCELLED, TaskStatus.FAILED}),
    TaskStatus.VERIFYING: frozenset({TaskStatus.COMPLETED, TaskStatus.RUNNING, TaskStatus.FAILED, TaskStatus.CANCELLED}),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.FAILED: frozenset({TaskStatus.READY}),  # Explicit retry/recovery
    TaskStatus.CANCELLED: frozenset(),
}


class InvalidStateTransitionError(ValueError):
    """Raised when an event attempts an illegal WorldState or TaskStatus transition."""


@dataclass(frozen=True)
class UserState:
    speaking: bool = False
    override: bool = False
    last_input_monotonic_ns: int = 0


@dataclass(frozen=True)
class EnvironmentState:
    display_id: str = "primary"
    window_id: str = ""
    window_title: str = ""
    app_name: str = ""
    frame_id: str = ""
    frame_monotonic_ns: int = 0
    dimensions: Tuple[int, int] = (1920, 1080)
    scale: float = 1.0
    origin: Tuple[int, int] = (0, 0)
    coordinates_valid: bool = False


@dataclass(frozen=True)
class CognitionState:
    active_job: Optional[str] = None
    phase: str = "idle"  # "idle" | "listening" | "prefilling" | "generating" | "speaking" | "interrupted"
    interrupted: bool = False


@dataclass(frozen=True)
class TaskRecord:
    id: str
    goal: str
    status: TaskStatus = TaskStatus.CREATED
    step_count: int = 0
    max_steps: int = 20
    retry_count: int = 0
    max_retries: int = 2
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    needs_grant_renewal: bool = False
    last_error: Optional[str] = None


@dataclass(frozen=True)
class WorldState:
    """Versioned immutable world state snapshot."""

    version: int = 0
    ui_mode: str = "docked"  # "docked" | "friday_mode"
    mode: str = "interactive"  # "ambient" | "interactive" | "delegated"
    user: UserState = field(default_factory=UserState)
    environment: EnvironmentState = field(default_factory=EnvironmentState)
    cognition: CognitionState = field(default_factory=CognitionState)
    tasks: Tuple[TaskRecord, ...] = ()
    permissions: Tuple[str, ...] = ("project.read",)
    memory_refs: Tuple[str, ...] = ()
    degraded_components: Tuple[str, ...] = ()
    unattended_allowed: bool = True
    emergency_stopped: bool = False

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        for t in self.tasks:
            if t.id == task_id:
                return t
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "ui_mode": self.ui_mode,
            "mode": self.mode,
            "user": {
                "speaking": self.user.speaking,
                "override": self.user.override,
                "last_input_monotonic_ns": self.user.last_input_monotonic_ns,
            },
            "environment": {
                "display_id": self.environment.display_id,
                "window_id": self.environment.window_id,
                "window_title": self.environment.window_title,
                "app_name": self.environment.app_name,
                "frame_id": self.environment.frame_id,
                "dimensions": list(self.environment.dimensions),
                "scale": self.environment.scale,
                "origin": list(self.environment.origin),
                "coordinates_valid": self.environment.coordinates_valid,
            },
            "cognition": {
                "active_job": self.cognition.active_job,
                "phase": self.cognition.phase,
                "interrupted": self.cognition.interrupted,
            },
            "tasks": [
                {
                    "id": t.id,
                    "status": t.status.value,
                    "goal": t.goal,
                    "step_count": t.step_count,
                    "retry_count": t.retry_count,
                    "needs_grant_renewal": t.needs_grant_renewal,
                }
                for t in self.tasks
            ],
            "permissions": list(self.permissions),
            "memory_refs": list(self.memory_refs),
            "degraded_components": list(self.degraded_components),
            "unattended_allowed": self.unattended_allowed,
            "emergency_stopped": self.emergency_stopped,
        }


class WorldStateReducer:
    """
    Single-writer deterministic reducer for `WorldState`.
    Rejects invalid state transitions cleanly without corrupting state.
    """

    def __init__(self, initial_state: Optional[WorldState] = None) -> None:
        self._state: WorldState = initial_state or WorldState()

    @property
    def state(self) -> WorldState:
        return self._state

    def apply(self, event: RuntimeEvent) -> WorldState:
        """Apply one typed event and return the new immutable `WorldState`."""
        s = self._state
        kind = event.kind
        p = event.payload
        next_version = s.version + 1

        if kind == "user.stop":
            # Cancel/pause active tasks and mark emergency stop + user override
            updated_tasks = tuple(
                replace(t, status=TaskStatus.CANCELLED, updated_at=event.wall_time)
                if t.status in (TaskStatus.RUNNING, TaskStatus.WAITING_APPROVAL, TaskStatus.WAITING_EVENT, TaskStatus.VERIFYING)
                else t
                for t in s.tasks
            )
            self._state = replace(
                s,
                version=next_version,
                user=replace(s.user, override=True, last_input_monotonic_ns=event.monotonic_ns),
                cognition=CognitionState(active_job=None, phase="interrupted", interrupted=True),
                tasks=updated_tasks,
                emergency_stopped=True,
            )
            return self._state

        if kind == "user.input_override":
            updated_tasks = tuple(
                replace(t, status=TaskStatus.PAUSED, updated_at=event.wall_time)
                if t.status == TaskStatus.RUNNING
                else t
                for t in s.tasks
            )
            self._state = replace(
                s,
                version=next_version,
                user=replace(s.user, override=True, last_input_monotonic_ns=event.monotonic_ns),
                tasks=updated_tasks,
            )
            return self._state

        if kind == "speech.started":
            self._state = replace(
                s,
                version=next_version,
                user=replace(s.user, speaking=True, last_input_monotonic_ns=event.monotonic_ns),
                cognition=replace(
                    s.cognition,
                    phase="interrupted" if s.cognition.active_job else "listening",
                    interrupted=bool(s.cognition.active_job),
                ),
                emergency_stopped=False,
            )
            return self._state

        if kind == "speech.ended":
            self._state = replace(
                s,
                version=next_version,
                user=replace(s.user, speaking=False),
            )
            return self._state

        if kind == "frame.changed":
            dims = tuple(p.get("dimensions", s.environment.dimensions))
            origin = tuple(p.get("origin", s.environment.origin))
            self._state = replace(
                s,
                version=next_version,
                environment=EnvironmentState(
                    display_id=str(p.get("display_id", s.environment.display_id)),
                    window_id=str(p.get("window_id", s.environment.window_id)),
                    window_title=str(p.get("window_title", s.environment.window_title)),
                    app_name=str(p.get("app_name", s.environment.app_name)),
                    frame_id=str(p.get("frame_id", "")),
                    frame_monotonic_ns=int(p.get("monotonic_ns", event.monotonic_ns)),
                    dimensions=(int(dims[0]), int(dims[1])),
                    scale=float(p.get("scale", s.environment.scale)),
                    origin=(int(origin[0]), int(origin[1])),
                    coordinates_valid=bool(p.get("frame_id")),
                ),
            )
            return self._state

        if kind in ("window.changed", "display.changed"):
            # Focus, resize, or display changes immediately invalidate coordinates.
            dims = tuple(p.get("dimensions", s.environment.dimensions))
            origin = tuple(p.get("origin", s.environment.origin))
            self._state = replace(
                s,
                version=next_version,
                environment=replace(
                    s.environment,
                    display_id=str(p.get("display_id", s.environment.display_id)),
                    window_id=str(p.get("window_id", s.environment.window_id)),
                    window_title=str(p.get("window_title", s.environment.window_title)),
                    app_name=str(p.get("app_name", s.environment.app_name)),
                    dimensions=(int(dims[0]), int(dims[1])),
                    scale=float(p.get("scale", s.environment.scale)),
                    origin=(int(origin[0]), int(origin[1])),
                    coordinates_valid=False,
                ),
            )
            return self._state

        if kind == "cognition.started":
            self._state = replace(
                s,
                version=next_version,
                cognition=CognitionState(
                    active_job=str(p.get("job_id") or ""),
                    phase=str(p.get("phase") or "generating"),
                    interrupted=False,
                ),
                emergency_stopped=False,
            )
            return self._state

        if kind == "cognition.finished":
            self._state = replace(
                s,
                version=next_version,
                cognition=CognitionState(active_job=None, phase="idle", interrupted=False),
            )
            return self._state

        if kind == "cognition.interrupted":
            self._state = replace(
                s,
                version=next_version,
                cognition=CognitionState(active_job=None, phase="interrupted", interrupted=True),
            )
            return self._state

        if kind == "mode.changed":
            ui_mode = str(p.get("ui_mode", s.ui_mode))
            if ui_mode not in ("docked", "friday_mode"):
                raise InvalidStateTransitionError(f"Invalid ui_mode: {ui_mode!r}")
            autonomy_mode = str(p.get("mode", s.mode))
            if autonomy_mode not in ("ambient", "interactive", "delegated"):
                raise InvalidStateTransitionError(f"Invalid autonomy mode: {autonomy_mode!r}")
            if autonomy_mode == "delegated" and not s.unattended_allowed:
                raise InvalidStateTransitionError(
                    "Cannot enter delegated mode while control UI/HUD is degraded."
                )
            self._state = replace(s, version=next_version, ui_mode=ui_mode, mode=autonomy_mode)
            return self._state

        if kind == "ui.failed":
            comp = str(p.get("component") or "control_ui")
            degraded = tuple(sorted(set(s.degraded_components) | {comp}))
            new_mode = "interactive" if s.mode == "delegated" else s.mode
            self._state = replace(
                s,
                version=next_version,
                mode=new_mode,
                degraded_components=degraded,
                unattended_allowed=False,
            )
            return self._state

        if kind == "ui.recovered":
            comp = str(p.get("component") or "control_ui")
            degraded = tuple(c for c in s.degraded_components if c != comp)
            self._state = replace(
                s,
                version=next_version,
                degraded_components=degraded,
                unattended_allowed=(len(degraded) == 0),
            )
            return self._state

        if kind == "task.created":
            tid = str(p.get("task_id") or event.task_id or "")
            goal = str(p.get("goal") or "")
            if not tid:
                raise InvalidStateTransitionError("task.created requires task_id")
            if s.get_task(tid) is not None:
                raise InvalidStateTransitionError(f"Task '{tid}' already exists")
            rec = TaskRecord(
                id=tid,
                goal=goal,
                status=TaskStatus.CREATED,
                max_steps=int(p.get("max_steps", 20)),
                max_retries=int(p.get("max_retries", 2)),
                created_at=event.wall_time,
                updated_at=event.wall_time,
            )
            self._state = replace(s, version=next_version, tasks=s.tasks + (rec,))
            return self._state

        if kind == "task.transitioned":
            tid = str(p.get("task_id") or event.task_id or "")
            raw_status = p.get("status")
            try:
                target_status = TaskStatus(str(raw_status))
            except ValueError as exc:
                raise InvalidStateTransitionError(f"Unknown task status: {raw_status!r}") from exc

            existing = s.get_task(tid)
            if existing is None:
                raise InvalidStateTransitionError(f"Unknown task_id: {tid!r}")
            if target_status not in VALID_TASK_TRANSITIONS[existing.status]:
                raise InvalidStateTransitionError(
                    f"Illegal task transition for '{tid}': {existing.status.value} -> {target_status.value}"
                )

            updated = replace(
                existing,
                status=target_status,
                step_count=int(p.get("step_count", existing.step_count)),
                retry_count=int(p.get("retry_count", existing.retry_count)),
                needs_grant_renewal=bool(p.get("needs_grant_renewal", existing.needs_grant_renewal)),
                last_error=p.get("error", existing.last_error),
                updated_at=event.wall_time,
            )
            new_tasks = tuple(updated if t.id == tid else t for t in s.tasks)
            self._state = replace(s, version=next_version, tasks=new_tasks)
            return self._state

        if kind == "memory.candidate":
            ref = str(p.get("memory_id") or "")
            if ref and ref not in s.memory_refs:
                self._state = replace(s, version=next_version, memory_refs=s.memory_refs + (ref,))
            else:
                self._state = replace(s, version=next_version)
            return self._state

        # Default: advance version monotonically for observed events
        self._state = replace(s, version=next_version)
        return self._state

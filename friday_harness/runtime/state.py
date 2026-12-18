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
    active_tool: Optional[Dict[str, Any]] = None
    last_tool_result: Optional[Dict[str, Any]] = None
    pending_approval: Optional[Dict[str, Any]] = None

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
            "active_tool": dict(self.active_tool) if isinstance(self.active_tool, dict) else None,
            "last_tool_result": (
                dict(self.last_tool_result) if isinstance(self.last_tool_result, dict) else None
            ),
            "pending_approval": (
                dict(self.pending_approval) if isinstance(self.pending_approval, dict) else None
            ),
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
                user=replace(s.user, speaking=False, override=False, last_input_monotonic_ns=event.monotonic_ns),
                emergency_stopped=False,
            )
            return self._state

        if kind == "user.message":
            self._state = replace(
                s,
                version=next_version,
                user=replace(s.user, override=False, last_input_monotonic_ns=event.monotonic_ns),
                emergency_stopped=False,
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

        if kind == "tool.proposed":
            tool = str(p.get("tool") or "").strip()
            if not tool:
                raise InvalidStateTransitionError("tool.proposed requires a non-empty tool name")
            proposal_id = str(
                p.get("proposal_id")
                or p.get("idempotency_key")
                or p.get("id")
                or event.event_id
            )
            try:
                proposal_state_version = int(p.get("state_version", event.state_version))
            except (TypeError, ValueError):
                proposal_state_version = event.state_version
            active_tool = {
                "proposal_id": proposal_id,
                "tool": tool,
                "task_id": str(p.get("task_id") or event.task_id or ""),
                "args_hash": str(p.get("args_hash") or ""),
                "target": str(p.get("target") or ""),
                "state_version": proposal_state_version,
                "status": "proposed",
            }
            self._state = replace(s, version=next_version, active_tool=active_tool)
            return self._state

        if kind == "tool.result":
            active = s.active_tool if isinstance(s.active_tool, dict) else {}
            tool = str(p.get("tool") or active.get("tool") or "").strip()
            if not tool:
                raise InvalidStateTransitionError("tool.result requires a tool name")
            success = bool(p.get("success", False))
            try:
                duration_ms = float(p.get("duration_ms", 0.0) or 0.0)
            except (TypeError, ValueError):
                duration_ms = 0.0
            last_result = {
                "proposal_id": str(p.get("proposal_id") or active.get("proposal_id") or ""),
                "tool": tool,
                "task_id": str(p.get("task_id") or event.task_id or active.get("task_id") or ""),
                "success": success,
                "error": str(p.get("error") or ""),
                "duration_ms": max(0.0, duration_ms),
            }
            self._state = replace(
                s,
                version=next_version,
                active_tool=None,
                last_tool_result=last_result,
            )
            return self._state

        if kind == "approval.required":
            approval_id = str(p.get("approval_id") or p.get("request_id") or p.get("id") or "").strip()
            if not approval_id:
                raise InvalidStateTransitionError("approval.required requires approval_id")
            tool = str(p.get("tool") or "").strip()
            if not tool:
                raise InvalidStateTransitionError("approval.required requires a tool name")
            pending = {
                "approval_id": approval_id,
                "tool": tool,
                "args_hash": str(p.get("args_hash") or ""),
                "target": str(p.get("target") or ""),
                "reason": str(p.get("reason") or ""),
                "task_id": str(p.get("task_id") or event.task_id or ""),
                "expires_at": p.get("expires_at"),
                "state_version": int(p.get("state_version", s.version)),
            }
            task_id = pending["task_id"]
            new_tasks = s.tasks
            task = s.get_task(task_id) if task_id else None
            if task is not None and task.status == TaskStatus.RUNNING:
                updated_task = replace(task, status=TaskStatus.WAITING_APPROVAL, updated_at=event.wall_time)
                new_tasks = tuple(updated_task if t.id == task_id else t for t in s.tasks)
            self._state = replace(
                s,
                version=next_version,
                tasks=new_tasks,
                pending_approval=pending,
            )
            return self._state

        if kind in (
            "approval.resolved",
            "approval.granted",
            "approval.denied",
            "approval.expired",
        ):
            approval_id = str(
                p.get("approval_id") or p.get("request_id") or p.get("id") or ""
            ).strip()
            pending = s.pending_approval if isinstance(s.pending_approval, dict) else None
            if pending is None:
                raise InvalidStateTransitionError(
                    f"{kind} has no matching pending approval request."
                )
            if approval_id and pending.get("approval_id") and approval_id != pending.get("approval_id"):
                raise InvalidStateTransitionError(
                    f"Unknown approval_id {approval_id!r} (pending is {pending.get('approval_id')!r})."
                )
            if kind in ("approval.denied", "approval.expired"):
                approved = False
            elif kind == "approval.granted":
                approved = True
            else:
                approved = bool(p.get("approved", True))
            task_id = str(pending.get("task_id") or "")
            new_tasks = s.tasks
            task = s.get_task(task_id) if task_id else None
            if task is not None and task.status == TaskStatus.WAITING_APPROVAL:
                err = task.last_error
                if not approved:
                    err = str(p.get("reason") or f"Approval {kind.split('.')[-1]} for {pending.get('tool')}")
                updated_task = replace(
                    task,
                    status=TaskStatus.RUNNING,
                    last_error=err,
                    updated_at=event.wall_time,
                )
                new_tasks = tuple(updated_task if t.id == task_id else t for t in s.tasks)
            self._state = replace(
                s,
                version=next_version,
                tasks=new_tasks,
                pending_approval=None,
            )
            return self._state

        if kind == "memory.retrieved":
            raw_ids = p.get("memory_ids")
            if raw_ids is None:
                raw_ids = [p.get("memory_id")] if p.get("memory_id") else list(p.get("ids") or ())
            if not isinstance(raw_ids, (list, tuple, set)):
                raise InvalidStateTransitionError("memory.retrieved requires a list of memory_ids")
            refs = list(s.memory_refs)
            for item in raw_ids:
                ref = str(item or "").strip()
                if ref and ref not in refs:
                    refs.append(ref)
            self._state = replace(s, version=next_version, memory_refs=tuple(refs))
            return self._state

        if kind == "degraded.component":
            comp = str(p.get("component") or "").strip()
            if not comp:
                raise InvalidStateTransitionError("degraded.component requires a component name")
            degraded = set(s.degraded_components)
            if bool(p.get("recovered", False)):
                degraded.discard(comp)
            else:
                degraded.add(comp)
            remaining = tuple(sorted(degraded))
            critical = bool(p.get("critical", False)) or comp in (
                "action_hud",
                "control_ui",
                "hud",
                "ui",
            )
            unattended = s.unattended_allowed
            if critical and not bool(p.get("recovered", False)):
                unattended = False
            elif bool(p.get("recovered", False)) and len(remaining) == 0:
                unattended = True
            new_mode = "interactive" if (s.mode == "delegated" and not unattended) else s.mode
            self._state = replace(
                s,
                version=next_version,
                mode=new_mode,
                degraded_components=remaining,
                unattended_allowed=unattended,
            )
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

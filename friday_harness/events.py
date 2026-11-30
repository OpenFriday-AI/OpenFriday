"""
Friday Harness - Typed, Secret-Redacted Agent Event Bus
=======================================================
Defines the structured event protocol used by the planner, subagent runner,
MEA agent loop, and UI bridge to observe execution state safely.
"""

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .safety import redact_secrets

logger = logging.getLogger("FridayAgentEvents")

_MAX_BASE64_CHARS = 64 * 1024
_BASE64_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,[A-Za-z0-9+/=\s]+$")
_BASE64_RAW_RE = re.compile(r"^[A-Za-z0-9+/=\r\n]+$")
_BASE64_HINT_KEYS = frozenset({
    "base64",
    "b64",
    "base64_image",
    "image_base64",
    "screenshot_b64",
    "audio_b64",
    "raw_image",
    "image_data",
})


class AgentPhase(str, Enum):
    """Lifecycle phases for a Friday agent task."""

    IDLE = "idle"
    PLANNING = "planning"
    EXECUTING = "executing"
    TOOL_RUNNING = "tool_running"
    AUDITING = "auditing"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class AgentEventType(str, Enum):
    """Typed event identifiers emitted during task planning and execution."""

    TASK_STARTED = "task_started"
    PHASE_CHANGED = "phase_changed"
    PLAN_CREATED = "plan_created"
    PLAN_UPDATED = "plan_updated"
    SUBAGENT_STARTED = "subagent_started"
    SUBAGENT_FINISHED = "subagent_finished"
    PLAYBACK_STATE = "playback_state"
    TOOL_STARTED = "tool_started"
    TOOL_LOG = "tool_log"
    TOOL_FINISHED = "tool_finished"
    AUDIT_RESULT = "audit_result"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_RESOLVED = "approval_resolved"
    TOKEN_DELTA = "token_delta"
    CONTEXT_UPDATED = "context_updated"
    TASK_FINISHED = "task_finished"


def _is_large_base64(value: str, parent_key: Optional[str] = None) -> bool:
    """Returns True when a string exceeds 64KB and looks like raw/data-URI base64."""
    if len(value) <= _MAX_BASE64_CHARS:
        return False
    if _BASE64_DATA_URI_RE.match(value[:2048]):
        return True
    key_norm = str(parent_key or "").strip().lower()
    if key_norm in _BASE64_HINT_KEYS or "base64" in key_norm or key_norm.endswith("_b64"):
        return True
    sample_head = value[:2048]
    sample_tail = value[-2048:]
    if " " not in sample_head and _BASE64_RAW_RE.match(sample_head) and _BASE64_RAW_RE.match(sample_tail):
        return True
    return False


def _prepare_value(
    value: Any,
    *,
    event_type: AgentEventType,
    parent_key: Optional[str] = None,
    preserve_screenshot_keys: Optional[List[tuple]] = None,
) -> Any:
    """Normalizes Enums/Paths/dataclasses and strips oversized base64 blobs before redaction."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return _prepare_value(
            asdict(value),
            event_type=event_type,
            parent_key=parent_key,
            preserve_screenshot_keys=preserve_screenshot_keys,
        )
    if isinstance(value, str):
        if _is_large_base64(value, parent_key=parent_key):
            return f"[STRIPPED_BASE64:{len(value)}_chars]"
        return value
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k.value if isinstance(k, Enum) else k)
            if (
                event_type == AgentEventType.CONTEXT_UPDATED
                and k_str == "screenshot_b64"
                and isinstance(v, str)
            ):
                if preserve_screenshot_keys is not None:
                    placeholder = f"__PRESERVED_SCREENSHOT_B64_{len(preserve_screenshot_keys)}__"
                    preserve_screenshot_keys.append((placeholder, v))
                    out[k_str] = placeholder
                else:
                    out[k_str] = v
                continue
            out[k_str] = _prepare_value(
                v,
                event_type=event_type,
                parent_key=k_str,
                preserve_screenshot_keys=preserve_screenshot_keys,
            )
        return out
    if isinstance(value, list):
        return [
            _prepare_value(
                item,
                event_type=event_type,
                parent_key=parent_key,
                preserve_screenshot_keys=preserve_screenshot_keys,
            )
            for item in value
        ]
    if isinstance(value, tuple):
        return [
            _prepare_value(
                item,
                event_type=event_type,
                parent_key=parent_key,
                preserve_screenshot_keys=preserve_screenshot_keys,
            )
            for item in value
        ]
    return value


def _restore_placeholders(value: Any, lookup: Dict[str, str]) -> Any:
    """Restores explicitly preserved screenshot_b64 strings after secret redaction."""
    if not lookup:
        return value
    if isinstance(value, str):
        return lookup.get(value, value)
    if isinstance(value, dict):
        return {k: _restore_placeholders(v, lookup) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_placeholders(item, lookup) for item in value]
    return value


@dataclass
class AgentEvent:
    """Structured, secret-redacted telemetry event emitted by Friday Harness."""

    event_type: AgentEventType
    task_id: str
    timestamp: float = field(default_factory=time.time)
    phase: Optional[AgentPhase] = None
    step_id: Optional[str] = None
    subagent_role: Optional[str] = None
    subagent_name: Optional[str] = None
    trace_id: Optional[str] = None
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes event to a JSON-safe, secret-redacted dictionary."""
        ev_type = (
            self.event_type
            if isinstance(self.event_type, AgentEventType)
            else AgentEventType(str(self.event_type))
        )
        phase_val = self.phase.value if isinstance(self.phase, Enum) else self.phase

        preserved: List[tuple] = []
        prepared_payload = _prepare_value(
            self.payload or {},
            event_type=ev_type,
            preserve_screenshot_keys=preserved,
        )
        redacted_payload = redact_secrets(prepared_payload)
        if preserved:
            redacted_payload = _restore_placeholders(redacted_payload, dict(preserved))

        return {
            "event_type": ev_type.value,
            "task_id": str(self.task_id),
            "timestamp": float(self.timestamp),
            "phase": phase_val,
            "step_id": self.step_id,
            "subagent_role": self.subagent_role,
            "subagent_name": self.subagent_name,
            "trace_id": self.trace_id,
            "payload": redacted_payload if isinstance(redacted_payload, dict) else {"value": redacted_payload},
        }

    def to_json(self) -> str:
        """Serializes event to a compact, secret-redacted JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


class AgentEventEmitter:
    """Safe event dispatcher wrapping optional UI/telemetry callbacks."""

    def __init__(self, on_event: Optional[Callable[[AgentEvent], None]] = None):
        self._listeners: List[Callable[[AgentEvent], None]] = []
        if on_event is not None:
            self._listeners.append(on_event)

    def add_listener(self, callback: Callable[[AgentEvent], None]) -> None:
        """Registers an additional event callback."""
        if callback is not None and callback not in self._listeners:
            self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[AgentEvent], None]) -> None:
        """Unregisters an event callback if present."""
        if callback in self._listeners:
            self._listeners.remove(callback)

    def emit(self, event: AgentEvent) -> AgentEvent:
        """Delivers an event to all registered listeners, swallowing callback errors."""
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as exc:
                logger.debug("AgentEventEmitter listener error on %s: %s", event.event_type, exc)
        return event

    def emit_event(
        self,
        event_type: AgentEventType,
        task_id: str,
        *,
        phase: Optional[AgentPhase] = None,
        step_id: Optional[str] = None,
        subagent_role: Optional[str] = None,
        subagent_name: Optional[str] = None,
        trace_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> AgentEvent:
        """Constructs and emits an AgentEvent in a single call."""
        event = AgentEvent(
            event_type=event_type,
            task_id=task_id,
            phase=phase,
            step_id=step_id,
            subagent_role=subagent_role,
            subagent_name=subagent_name,
            trace_id=trace_id,
            payload=dict(payload) if payload is not None else {},
        )
        return self.emit(event)

"""
Task session, subtask progress, tool trace, approval request, and context models
for Friday UI, plus the canonical TaskManager.apply_agent_event reducer.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

try:
    from PyQt6.QtCore import QObject, pyqtSignal
except ImportError:
    from PySide6.QtCore import QObject, Signal as pyqtSignal

_SUBTASK_WEIGHTS = {
    "done": 1.0,
    "skipped": 1.0,
    "active": 0.45,
    "failed": 1.0,
    "blocked": 0.25,
    "pending": 0.0,
}

_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U00002300-\U000023FF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F3FB-\U0001F3FF"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)

_THOUGHT_TAG_RE = re.compile(r"<(?:thought|think)>[\s\S]*?(?:</(?:thought|think)>|$)", re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>[\s\S]*?(?:</tool_call>|$)", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?(?:```|$)")


def _clean_text(raw: Any) -> str:
    """Remove emojis while preserving readable plain text."""
    if raw is None:
        return ""
    return _EMOJI_RE.sub("", str(raw)).strip()


def _sanitize_stream_text(raw_stream: str) -> str:
    """Strip internal reasoning tags, tool-call XML, code fences, and emojis from stream buffer."""
    if not raw_stream:
        return ""
    cleaned = _THOUGHT_TAG_RE.sub("", raw_stream)
    cleaned = _TOOL_CALL_TAG_RE.sub("", cleaned)
    cleaned = _CODE_FENCE_RE.sub("", cleaned)
    # Remove any partial trailing opening tag such as "<thought" or "<tool_call"
    cleaned = re.sub(r"<(?:thought|think|tool_call|function|parameter)[^>]*$", "", cleaned, flags=re.IGNORECASE)
    return _clean_text(cleaned)


def _tool_verb(tool_name: str, running: bool) -> str:
    """Map canonical tool name to a concise human-readable verb."""
    norm = (tool_name or "").strip().lower()
    if norm.startswith(("computer.", "agent.")):
        norm = norm.split(".", 1)[1]
    if any(k in norm for k in ("read_file", "find_files", "list_dir", "search_files", "inspect", "check_email")):
        return "Reading" if running else "Analyzed"
    if any(k in norm for k in ("write_file", "create_file", "edit_file", "save_")):
        return "Writing" if running else "Updated"
    if any(k in norm for k in ("delete_", "remove_")):
        return "Removing" if running else "Removed"
    if any(k in norm for k in ("open_app", "open_", "launch", "focus_window")):
        return "Opening" if running else "Opened"
    if any(k in norm for k in ("search", "web_", "fetch", "browse")):
        return "Searching" if running else "Searched"
    if any(k in norm for k in ("bash", "shell", "terminal", "run_command", "exec")):
        return "Running" if running else "Ran"
    if any(k in norm for k in ("click", "move", "type", "press", "hotkey", "scroll", "screenshot")):
        return "Acting" if running else "Executed"
    return "Running" if running else "Ran"


def _format_tool_detail(tool_name: str, args: Dict[str, Any]) -> str:
    """Extract a concise display detail (path, command, query, or tool call) from tool args."""
    norm = _clean_text(tool_name) or "tool"
    if not isinstance(args, dict) or not args:
        return norm
    for key in ("command", "cmd"):
        if args.get(key):
            return f">_ {_clean_text(args[key])}"
    for key in ("path", "file_path", "filename", "target_path", "directory", "url", "app_name", "query"):
        if args.get(key):
            return _clean_text(args[key])
    first_pairs = []
    for k, v in list(args.items())[:2]:
        v_str = _clean_text(v)
        if len(v_str) > 36:
            v_str = v_str[:33] + "..."
        first_pairs.append(f"{k}={v_str}")
    if first_pairs:
        return f"{norm}({', '.join(first_pairs)})"
    return norm


def _format_args_pretty(tool_name: str, args: Dict[str, Any]) -> str:
    """Render redacted tool call and arguments cleanly for the expandable monospace drawer."""
    clean_name = _clean_text(tool_name) or "tool"
    if not isinstance(args, dict) or not args:
        return f"{clean_name}()"
    try:
        serialized = json.dumps(args, ensure_ascii=False, indent=2, default=str)
    except Exception:
        serialized = str(args)
    return f"{clean_name}\n{_clean_text(serialized)}"


class SubTaskStatus(Enum):
    """Lifecycle status for an individual task plan step."""

    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


@dataclass
class SubTaskItem:
    """Single step within a task execution plan."""

    id: str
    title: str
    status: SubTaskStatus = SubTaskStatus.PENDING
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    detail: str = ""
    audit_passed: Optional[bool] = None
    subagent_role: str = ""
    subagent_name: str = ""
    audit_reason: str = ""
    attempts: int = 0
    result_summary: str = ""


@dataclass
class ToolTraceItem:
    """Recorded tool invocation or system action trace inside a task."""

    id: str
    verb: str
    detail: str
    full_text: str = ""
    has_arrow: bool = False
    is_expanded: bool = False
    success: bool = True
    duration_s: float = 0.0
    audit_reason: str = ""
    trace_id: str = ""
    step_id: str = ""
    subagent_name: str = ""
    subagent_role: str = ""
    status: str = "done"  # running | done | failed | blocked
    audit_passed: Optional[bool] = None
    started_at: Optional[float] = None


@dataclass
class ApprovalRequest:
    """Pending human-in-the-loop safety confirmation request."""

    request_id: str
    task_id: str = ""
    step_id: str = ""
    subagent_name: str = ""
    subagent_role: str = ""
    action: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    risk_tier: str = "destructive_local"
    reason: str = ""
    timeout_s: float = 60.0
    created_at: float = field(default_factory=time.time)


@dataclass
class TaskContextInfo:
    """Desktop and screen context associated with a task session."""

    active_window: str = "Desktop"
    target_app: str = ""
    target_file: str = ""
    screen_resolution: str = "1024x576"
    cursor_x: Optional[int] = None
    cursor_y: Optional[int] = None
    screenshot_b64: str = ""


@dataclass
class TaskSession:
    """Complete state of a single Friday task tab/session."""

    task_id: str
    title: str
    user_query: str
    created_at: float
    is_pinned: bool = False
    status: str = "idle"
    progress_pct: float = 0.0
    subtasks: List[SubTaskItem] = field(default_factory=list)
    tool_steps: List[ToolTraceItem] = field(default_factory=list)
    transcript: str = ""
    context: TaskContextInfo = field(default_factory=TaskContextInfo)
    elapsed_s: float = 0.0
    phase: str = "idle"
    active_subagent_role: str = ""
    active_subagent_name: str = ""
    active_step_id: str = ""
    plan_version: int = 1
    pending_approval: Optional[ApprovalRequest] = None
    raw_stream_buffer: str = ""

    def recompute_progress(self) -> float:
        """Recompute and store 0..100 completion percentage from subtask statuses."""
        if not self.subtasks:
            self.progress_pct = 100.0 if self.status in ("done", "failed") else 0.0
            return self.progress_pct

        total = sum(
            _SUBTASK_WEIGHTS.get(item.status.value, 0.0)
            for item in self.subtasks
        )
        pct = (total / len(self.subtasks)) * 100.0
        self.progress_pct = round(max(0.0, min(100.0, pct)), 2)
        return self.progress_pct


def _coerce_subtask_status(raw: Any) -> SubTaskStatus:
    """Convert a SubTaskStatus or string representation into SubTaskStatus."""
    if isinstance(raw, SubTaskStatus):
        return raw
    if isinstance(raw, str):
        normalized = raw.strip().lower()
        for member in SubTaskStatus:
            if member.value == normalized:
                return member
    return SubTaskStatus.PENDING


def _derive_title(query: str, explicit_title: str = "") -> str:
    """Generate a concise single-line title from explicit title or user query."""
    clean_title = _clean_text(explicit_title or "")
    if clean_title:
        return clean_title
    clean_query = _clean_text(" ".join((query or "").split()))
    if not clean_query:
        return "Untitled Task"
    if len(clean_query) <= 48:
        return clean_query
    return clean_query[:45].rstrip() + "..."


def _build_subtask_item(entry: Union[str, SubTaskItem, Dict[str, Any]], index: int) -> SubTaskItem:
    """Normalize a string, dict, or SubTaskItem into a SubTaskItem instance."""
    if isinstance(entry, SubTaskItem):
        return entry
    if isinstance(entry, dict):
        status = _coerce_subtask_status(entry.get("status"))
        now = time.time()
        started_at = entry.get("started_at")
        finished_at = entry.get("finished_at")
        if status == SubTaskStatus.ACTIVE and started_at is None:
            started_at = now
        elif status in (SubTaskStatus.DONE, SubTaskStatus.FAILED, SubTaskStatus.BLOCKED, SubTaskStatus.SKIPPED):
            if started_at is None:
                started_at = now
            if finished_at is None:
                finished_at = now
        return SubTaskItem(
            id=str(entry.get("id") or f"sub-{index}-{uuid.uuid4().hex[:6]}"),
            title=_clean_text(entry.get("title") or f"Step {index + 1}") or f"Step {index + 1}",
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            detail=_clean_text(entry.get("detail") or ""),
            audit_passed=entry.get("audit_passed"),
            subagent_role=_clean_text(entry.get("subagent_role") or ""),
            subagent_name=_clean_text(entry.get("subagent_name") or ""),
            audit_reason=_clean_text(entry.get("audit_reason") or ""),
            attempts=int(entry.get("attempts", 0) or 0),
            result_summary=_clean_text(entry.get("result_summary") or ""),
        )
    return SubTaskItem(
        id=f"sub-{index}-{uuid.uuid4().hex[:6]}",
        title=_clean_text(entry) or f"Step {index + 1}",
    )


def _merge_subtasks(
    existing: List[SubTaskItem],
    incoming_entries: List[Union[str, SubTaskItem, Dict[str, Any]]],
) -> List[SubTaskItem]:
    """
    Stably upsert incoming subtasks against existing subtasks, preserving IDs,
    started_at, finished_at, subagent metadata, and audit fields.
    """
    by_id: Dict[str, SubTaskItem] = {item.id: item for item in existing}
    by_title: Dict[str, SubTaskItem] = {}
    for item in existing:
        norm_t = item.title.strip().lower()
        if norm_t and norm_t not in by_title:
            by_title[norm_t] = item

    now = time.time()
    result: List[SubTaskItem] = []

    for idx, raw in enumerate(incoming_entries):
        if isinstance(raw, SubTaskItem):
            prev = by_id.get(raw.id) or by_title.get(raw.title.strip().lower())
            if prev is not None:
                if raw.started_at is None and prev.started_at is not None:
                    raw.started_at = prev.started_at
                if raw.finished_at is None and prev.finished_at is not None:
                    raw.finished_at = prev.finished_at
                if not raw.subagent_role and prev.subagent_role:
                    raw.subagent_role = prev.subagent_role
                if not raw.subagent_name and prev.subagent_name:
                    raw.subagent_name = prev.subagent_name
                if raw.audit_passed is None and prev.audit_passed is not None:
                    raw.audit_passed = prev.audit_passed
                if not raw.audit_reason and prev.audit_reason:
                    raw.audit_reason = prev.audit_reason
            result.append(raw)
            continue

        if isinstance(raw, dict):
            req_id = str(raw.get("id") or "").strip()
            raw_title = _clean_text(raw.get("title") or "")
            prev = (by_id.get(req_id) if req_id else None) or (
                by_title.get(raw_title.lower()) if raw_title else None
            )
            if prev is None and not req_id and idx < len(existing):
                cand = existing[idx]
                if not raw_title or cand.title.strip().lower() == raw_title.lower():
                    prev = cand

            new_status = _coerce_subtask_status(
                raw.get("status") if "status" in raw else (prev.status if prev else SubTaskStatus.PENDING)
            )
            stable_id = req_id or (prev.id if prev is not None else f"sub-{idx}-{uuid.uuid4().hex[:6]}")
            title = raw_title or (prev.title if prev is not None else f"Step {idx + 1}")

            started_at = raw.get("started_at")
            if started_at is None and prev is not None:
                started_at = prev.started_at
            if new_status == SubTaskStatus.ACTIVE and started_at is None:
                started_at = now

            finished_at = raw.get("finished_at")
            if finished_at is None and prev is not None:
                finished_at = prev.finished_at
            if new_status in (
                SubTaskStatus.DONE,
                SubTaskStatus.FAILED,
                SubTaskStatus.BLOCKED,
                SubTaskStatus.SKIPPED,
            ):
                if started_at is None:
                    started_at = now
                if finished_at is None:
                    finished_at = now
            elif new_status in (SubTaskStatus.PENDING, SubTaskStatus.ACTIVE):
                # Re-activated/replanned step shouldn't keep stale finished_at unless explicitly supplied
                if "finished_at" not in raw:
                    finished_at = None

            detail = _clean_text(raw.get("detail") or "") or (prev.detail if prev else "")
            audit_passed = raw.get("audit_passed")
            if audit_passed is None and prev is not None:
                audit_passed = prev.audit_passed
            subagent_role = _clean_text(raw.get("subagent_role") or "") or (prev.subagent_role if prev else "")
            subagent_name = _clean_text(raw.get("subagent_name") or "") or (prev.subagent_name if prev else "")
            audit_reason = _clean_text(raw.get("audit_reason") or "") or (prev.audit_reason if prev else "")
            attempts = int(raw.get("attempts", 0) or 0) or (prev.attempts if prev else 0)
            result_summary = _clean_text(raw.get("result_summary") or "") or (prev.result_summary if prev else "")

            result.append(
                SubTaskItem(
                    id=stable_id,
                    title=title,
                    status=new_status,
                    started_at=started_at,
                    finished_at=finished_at,
                    detail=detail,
                    audit_passed=audit_passed,
                    subagent_role=subagent_role,
                    subagent_name=subagent_name,
                    audit_reason=audit_reason,
                    attempts=attempts,
                    result_summary=result_summary,
                )
            )
            continue

        # Plain string subtask
        title_str = _clean_text(raw) or f"Step {idx + 1}"
        prev = by_title.get(title_str.lower())
        if prev is not None:
            result.append(prev)
        else:
            result.append(_build_subtask_item(title_str, idx))

    return result


def _build_tool_trace(entry: Union[ToolTraceItem, Dict[str, Any]]) -> ToolTraceItem:
    """Normalize a dict or ToolTraceItem into a ToolTraceItem instance."""
    if isinstance(entry, ToolTraceItem):
        return entry
    trace_id = str(entry.get("trace_id") or "")
    item_id = str(entry.get("id") or trace_id or f"tool-{uuid.uuid4().hex[:8]}")
    success = bool(entry.get("success", True))
    raw_status = str(entry.get("status") or "").strip().lower()
    if raw_status not in ("running", "done", "failed", "blocked"):
        raw_status = "done" if success else "failed"
    return ToolTraceItem(
        id=item_id,
        verb=_clean_text(entry.get("verb") or "Run") or "Run",
        detail=_clean_text(entry.get("detail") or ""),
        full_text=_clean_text(entry.get("full_text") or ""),
        has_arrow=bool(entry.get("has_arrow", False)),
        is_expanded=bool(entry.get("is_expanded", False)),
        success=success,
        duration_s=float(entry.get("duration_s", 0.0) or 0.0),
        audit_reason=_clean_text(entry.get("audit_reason") or ""),
        trace_id=trace_id or item_id,
        step_id=str(entry.get("step_id") or ""),
        subagent_name=_clean_text(entry.get("subagent_name") or ""),
        subagent_role=_clean_text(entry.get("subagent_role") or ""),
        status=raw_status,
        audit_passed=entry.get("audit_passed"),
        started_at=entry.get("started_at"),
    )


def _build_approval_request(data: Dict[str, Any], default_task_id: str = "") -> ApprovalRequest:
    """Normalize an approval payload dict into an ApprovalRequest dataclass."""
    raw_args = data.get("args")
    args_dict = dict(raw_args) if isinstance(raw_args, dict) else ({"value": raw_args} if raw_args is not None else {})
    timeout_val = data.get("timeout_s", 60.0)
    try:
        timeout_s = max(1.0, float(timeout_val))
    except (TypeError, ValueError):
        timeout_s = 60.0
    return ApprovalRequest(
        request_id=str(data.get("request_id") or f"confirm-{uuid.uuid4().hex[:8]}"),
        task_id=str(data.get("task_id") or default_task_id or ""),
        step_id=str(data.get("step_id") or ""),
        subagent_name=_clean_text(data.get("subagent_name") or ""),
        subagent_role=_clean_text(data.get("subagent_role") or ""),
        action=_clean_text(data.get("action") or "action"),
        args=args_dict,
        risk_tier=str(data.get("risk_tier") or "destructive_local").strip().lower(),
        reason=_clean_text(data.get("reason") or "Confirmation required before executing action."),
        timeout_s=timeout_s,
        created_at=float(data.get("created_at") or time.time()),
    )


class TaskManager(QObject):
    """Manages active, pinned, and recent TaskSession instances for the UI."""

    tasks_changed = pyqtSignal()
    active_task_changed = pyqtSignal(str)
    task_updated = pyqtSignal(str)

    MAX_RECENT_UNPINNED = 6

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._tasks: Dict[str, TaskSession] = {}
        self._active_task_id: Optional[str] = None
        self._external_id_map: Dict[str, str] = {}

    def bind_external_task_id(self, external_id: str, internal_id: str) -> None:
        """Map an external harness/IPC task_id to an existing TaskSession id."""
        ext = (external_id or "").strip()
        if ext and internal_id in self._tasks:
            self._external_id_map[ext] = internal_id

    def resolve_task(self, task_id: str) -> Optional[TaskSession]:
        """Look up a TaskSession by direct ID or external ID mapping."""
        tid = (task_id or "").strip()
        if not tid:
            return None
        if tid in self._tasks:
            return self._tasks[tid]
        mapped = self._external_id_map.get(tid)
        if mapped:
            return self._tasks.get(mapped)
        return None

    def create_task(
        self,
        query: str,
        title: str = "",
        subtasks: Optional[List[Union[str, SubTaskItem, Dict[str, Any]]]] = None,
        task_id: Optional[str] = None,
    ) -> TaskSession:
        """Create a new TaskSession, select it as active, and emit change signals."""
        resolved_id = (task_id or "").strip() or f"task-{uuid.uuid4().hex[:10]}"
        if resolved_id in self._tasks:
            resolved_id = f"{resolved_id}-{uuid.uuid4().hex[:4]}"
        subtask_items = [
            _build_subtask_item(item, idx)
            for idx, item in enumerate(subtasks or [])
        ]
        clean_query = _clean_text(query or "")
        initial_status = "running" if (clean_query or subtask_items) else "idle"

        session = TaskSession(
            task_id=resolved_id,
            title=_derive_title(clean_query, title),
            user_query=clean_query,
            created_at=time.time(),
            status=initial_status,
            phase="planning" if initial_status == "running" else "idle",
            subtasks=subtask_items,
        )
        session.recompute_progress()

        self._tasks[resolved_id] = session
        self._active_task_id = resolved_id

        self.tasks_changed.emit()
        self.active_task_changed.emit(resolved_id)
        return session

    def get_active_task(self) -> Optional[TaskSession]:
        """Return the currently selected TaskSession, or None if none is active."""
        if not self._active_task_id:
            return None
        return self._tasks.get(self._active_task_id)

    def get_task(self, task_id: str) -> Optional[TaskSession]:
        """Return a TaskSession by ID, or None if not found."""
        return self._tasks.get(task_id)

    def select_task(self, task_id: str) -> bool:
        """Select an existing task as the active task."""
        if task_id not in self._tasks:
            return False
        if self._active_task_id != task_id:
            self._active_task_id = task_id
            self.active_task_changed.emit(task_id)
        return True

    def toggle_pin(self, task_id: str) -> bool:
        """Toggle a task's pinned state and return its new pinned boolean (False if missing)."""
        task = self._tasks.get(task_id)
        if task is None:
            return False
        task.is_pinned = not task.is_pinned
        self.task_updated.emit(task_id)
        self.tasks_changed.emit()
        return task.is_pinned

    def remove_task(self, task_id: str) -> bool:
        """Remove a task by ID and select a fallback active task if needed."""
        if task_id not in self._tasks:
            return False
        del self._tasks[task_id]
        for ext_k in [k for k, v in self._external_id_map.items() if v == task_id]:
            self._external_id_map.pop(ext_k, None)

        if self._active_task_id == task_id:
            remaining = list(self._tasks.keys())
            self._active_task_id = remaining[-1] if remaining else None
            self.active_task_changed.emit(self._active_task_id or "")

        self.tasks_changed.emit()
        return True

    def upsert_tool_trace(
        self,
        task_id: str,
        *,
        trace_id: Optional[str] = None,
        verb: Optional[str] = None,
        detail: Optional[str] = None,
        full_text: Optional[str] = None,
        has_arrow: Optional[bool] = None,
        success: Optional[bool] = None,
        duration_s: Optional[float] = None,
        audit_reason: Optional[str] = None,
        audit_passed: Optional[bool] = None,
        is_expanded: Optional[bool] = None,
        step_id: Optional[str] = None,
        subagent_name: Optional[str] = None,
        subagent_role: Optional[str] = None,
        status: Optional[str] = None,
        started_at: Optional[float] = None,
        emit_signal: bool = True,
    ) -> Optional[ToolTraceItem]:
        """
        Append a ToolTraceItem or update an existing one in-place by trace_id/id.
        Never overwrites or wipes prior tool steps on the task.
        """
        task = self._tasks.get(task_id)
        if task is None:
            return None

        key = (trace_id or "").strip()
        existing: Optional[ToolTraceItem] = None
        if key:
            for item in task.tool_steps:
                if item.trace_id == key or item.id == key:
                    existing = item
                    break

        if existing is not None:
            if verb is not None:
                existing.verb = _clean_text(verb) or existing.verb
            if detail is not None:
                existing.detail = _clean_text(detail)
            if full_text is not None:
                existing.full_text = _clean_text(full_text)
            if has_arrow is not None:
                existing.has_arrow = bool(has_arrow)
            if success is not None:
                existing.success = bool(success)
            if duration_s is not None:
                existing.duration_s = max(0.0, float(duration_s))
            if audit_reason is not None and audit_reason:
                existing.audit_reason = _clean_text(audit_reason)
            if audit_passed is not None:
                existing.audit_passed = bool(audit_passed)
            if is_expanded is not None:
                existing.is_expanded = bool(is_expanded)
            if step_id:
                existing.step_id = str(step_id)
            if subagent_name:
                existing.subagent_name = _clean_text(subagent_name)
            if subagent_role:
                existing.subagent_role = _clean_text(subagent_role)
            if status:
                existing.status = str(status).strip().lower()
            if started_at is not None and existing.started_at is None:
                existing.started_at = started_at
            if existing.full_text or existing.audit_reason:
                existing.has_arrow = True
            if emit_signal:
                self.task_updated.emit(task_id)
            return existing

        resolved_id = key or f"tool-{uuid.uuid4().hex[:8]}"
        resolved_success = True if success is None else bool(success)
        resolved_status = (status or ("done" if resolved_success else "failed")).strip().lower()
        clean_full = _clean_text(full_text or "")
        clean_audit = _clean_text(audit_reason or "")
        item = ToolTraceItem(
            id=resolved_id,
            verb=_clean_text(verb or "Run") or "Run",
            detail=_clean_text(detail or ""),
            full_text=clean_full,
            has_arrow=bool(has_arrow) if has_arrow is not None else bool(clean_full or clean_audit),
            is_expanded=bool(is_expanded) if is_expanded is not None else False,
            success=resolved_success,
            duration_s=max(0.0, float(duration_s or 0.0)),
            audit_reason=clean_audit,
            trace_id=resolved_id,
            step_id=str(step_id or ""),
            subagent_name=_clean_text(subagent_name or ""),
            subagent_role=_clean_text(subagent_role or ""),
            status=resolved_status,
            audit_passed=audit_passed,
            started_at=started_at,
        )
        task.tool_steps.append(item)
        if emit_signal:
            self.task_updated.emit(task_id)
        return item

    def update_active_from_payload(self, payload: Dict[str, Any]) -> TaskSession:
        """Apply a structured payload update to the active task, creating one if absent."""
        task = self.get_active_task()
        created = False
        if task is None:
            query = str(payload.get("user_query") or payload.get("query") or "")
            title = str(payload.get("title") or "")
            task = self.create_task(query=query, title=title)
            created = True

        metadata_changed = False
        if "title" in payload and payload["title"]:
            new_title = _clean_text(str(payload["title"]))
            if new_title and new_title != task.title:
                task.title = new_title
                metadata_changed = True

        query_val = payload.get("user_query", payload.get("query"))
        if query_val is not None:
            task.user_query = _clean_text(str(query_val))

        if "status" in payload and payload["status"]:
            new_status = str(payload["status"]).strip().lower()
            if new_status != task.status:
                task.status = new_status
                metadata_changed = True

        if "phase" in payload and payload["phase"]:
            task.phase = str(payload["phase"]).strip().lower()

        if "plan_version" in payload and payload["plan_version"] is not None:
            try:
                task.plan_version = max(1, int(payload["plan_version"]))
            except (TypeError, ValueError):
                pass

        if "transcript" in payload and payload["transcript"] is not None:
            task.transcript = _clean_text(str(payload["transcript"]))

        if "elapsed_s" in payload and payload["elapsed_s"] is not None:
            task.elapsed_s = float(payload["elapsed_s"])

        if "subtasks" in payload and isinstance(payload["subtasks"], list):
            task.subtasks = _merge_subtasks(task.subtasks, payload["subtasks"])

        if "tool_steps" in payload and isinstance(payload["tool_steps"], list):
            if payload.get("replace_tool_steps", False):
                task.tool_steps = [_build_tool_trace(item) for item in payload["tool_steps"]]
            else:
                for raw_step in payload["tool_steps"]:
                    built = _build_tool_trace(raw_step)
                    self.upsert_tool_trace(
                        task.task_id,
                        trace_id=built.trace_id or built.id,
                        verb=built.verb,
                        detail=built.detail,
                        full_text=built.full_text,
                        has_arrow=built.has_arrow,
                        success=built.success,
                        duration_s=built.duration_s,
                        audit_reason=built.audit_reason,
                        audit_passed=built.audit_passed,
                        is_expanded=built.is_expanded if isinstance(raw_step, dict) and "is_expanded" in raw_step else None,
                        step_id=built.step_id,
                        subagent_name=built.subagent_name,
                        subagent_role=built.subagent_role,
                        status=built.status,
                        started_at=built.started_at,
                        emit_signal=False,
                    )
        elif "tool_step" in payload and payload["tool_step"] is not None:
            built = _build_tool_trace(payload["tool_step"])
            self.upsert_tool_trace(
                task.task_id,
                trace_id=built.trace_id or built.id,
                verb=built.verb,
                detail=built.detail,
                full_text=built.full_text,
                has_arrow=built.has_arrow,
                success=built.success,
                duration_s=built.duration_s,
                audit_reason=built.audit_reason,
                audit_passed=built.audit_passed,
                step_id=built.step_id,
                subagent_name=built.subagent_name,
                subagent_role=built.subagent_role,
                status=built.status,
                started_at=built.started_at,
                emit_signal=False,
            )

        if "context" in payload and payload["context"] is not None:
            ctx_val = payload["context"]
            if isinstance(ctx_val, TaskContextInfo):
                task.context = ctx_val
            elif isinstance(ctx_val, dict):
                for field_name in (
                    "active_window",
                    "target_app",
                    "target_file",
                    "screen_resolution",
                    "cursor_x",
                    "cursor_y",
                    "screenshot_b64",
                ):
                    if field_name in ctx_val:
                        val = ctx_val[field_name]
                        if isinstance(val, str) and field_name != "screenshot_b64":
                            val = _clean_text(val)
                        setattr(task.context, field_name, val)

        if task.subtasks:
            task.recompute_progress()
        elif "progress_pct" in payload and payload["progress_pct"] is not None:
            task.progress_pct = round(max(0.0, min(100.0, float(payload["progress_pct"]))), 2)
        else:
            task.recompute_progress()

        self.task_updated.emit(task.task_id)
        if metadata_changed and not created:
            self.tasks_changed.emit()
        return task

    def apply_agent_event(self, event_dict: Dict[str, Any]) -> Optional[TaskSession]:
        """
        Canonical reducer for typed Milestone 2 AgentEvent dictionaries.
        Handles task lifecycle, planning, 1-by-1 subagent execution, live tool
        traces, deterministic auditing, HITL approval state, streaming tokens,
        and desktop context updates cleanly and idempotently.
        """
        if not isinstance(event_dict, dict):
            return None

        ev_type = str(event_dict.get("event_type") or "").strip().lower()
        if not ev_type:
            return None

        ext_task_id = str(event_dict.get("task_id") or "").strip()
        ts = float(event_dict.get("timestamp") or time.time())
        phase = str(event_dict.get("phase") or "").strip().lower()
        step_id = str(event_dict.get("step_id") or "").strip()
        sub_role = _clean_text(event_dict.get("subagent_role") or "")
        sub_name = _clean_text(event_dict.get("subagent_name") or "")
        trace_id = str(event_dict.get("trace_id") or "").strip()
        payload = event_dict.get("payload")
        if not isinstance(payload, dict):
            payload = {}

        task = self.resolve_task(ext_task_id) if ext_task_id else self.get_active_task()
        created = False
        metadata_changed = False

        if task is None:
            objective = _clean_text(
                payload.get("objective") or payload.get("user_query") or payload.get("title") or ""
            )
            title = _clean_text(payload.get("title") or "")
            task = self.create_task(query=objective, title=title, task_id=ext_task_id or None)
            if ext_task_id and task.task_id != ext_task_id:
                self._external_id_map[ext_task_id] = task.task_id
            created = True
        elif ext_task_id and self._active_task_id != task.task_id and ev_type in (
            "task_started",
            "plan_created",
            "approval_requested",
        ):
            self.select_task(task.task_id)

        if phase:
            task.phase = phase

        def _find_subtask(sid: str) -> Optional[SubTaskItem]:
            if not sid:
                return None
            for s in task.subtasks:
                if s.id == sid:
                    return s
            return None

        if ev_type == "task_started":
            obj = _clean_text(payload.get("objective") or "")
            if obj:
                task.user_query = obj
                new_t = _derive_title(obj)
                if new_t != task.title:
                    task.title = new_t
                    metadata_changed = True
            if task.status != "running":
                task.status = "running"
                metadata_changed = True
            task.phase = phase or "planning"
            task.pending_approval = None
            task.raw_stream_buffer = ""

        elif ev_type == "phase_changed":
            new_phase = phase or str(payload.get("phase") or "").strip().lower()
            if new_phase:
                task.phase = new_phase
            if step_id:
                task.active_step_id = step_id
            if sub_role:
                task.active_subagent_role = sub_role
            if sub_name:
                task.active_subagent_name = sub_name
            phase_status_map = {
                "completed": "done",
                "failed": "failed",
                "blocked": "blocked",
                "cancelled": "cancelled",
                "planning": "running",
                "executing": "running",
                "tool_running": "running",
                "auditing": "running",
                "awaiting_approval": "running",
            }
            mapped_st = phase_status_map.get(task.phase)
            if mapped_st and mapped_st != task.status:
                task.status = mapped_st
                metadata_changed = True

        elif ev_type in ("plan_created", "plan_updated"):
            if payload.get("title"):
                new_t = _clean_text(payload["title"])
                if new_t and new_t != task.title:
                    task.title = new_t
                    metadata_changed = True
            if payload.get("user_query"):
                task.user_query = _clean_text(payload["user_query"])
            if payload.get("plan_version") is not None:
                try:
                    task.plan_version = max(1, int(payload["plan_version"]))
                except (TypeError, ValueError):
                    pass
            if isinstance(payload.get("subtasks"), list):
                task.subtasks = _merge_subtasks(task.subtasks, payload["subtasks"])
            if task.status == "idle":
                task.status = "running"
                metadata_changed = True
            task.recompute_progress()

        elif ev_type == "subagent_started":
            task.phase = phase or "executing"
            if task.status != "running":
                task.status = "running"
                metadata_changed = True
            task.active_step_id = step_id
            task.active_subagent_role = sub_role
            task.active_subagent_name = sub_name
            task.raw_stream_buffer = ""

            sub = _find_subtask(step_id)
            if sub is None and step_id:
                sub = SubTaskItem(
                    id=step_id,
                    title=_clean_text(payload.get("title") or payload.get("description") or step_id),
                    status=SubTaskStatus.ACTIVE,
                    started_at=ts,
                    subagent_role=sub_role,
                    subagent_name=sub_name,
                    attempts=int(payload.get("attempt", 1) or 1),
                )
                task.subtasks.append(sub)
            elif sub is not None:
                sub.status = SubTaskStatus.ACTIVE
                if sub.started_at is None:
                    sub.started_at = ts
                sub.finished_at = None
                if sub_role:
                    sub.subagent_role = sub_role
                if sub_name:
                    sub.subagent_name = sub_name
                if payload.get("attempt") is not None:
                    sub.attempts = int(payload.get("attempt") or 1)
            task.recompute_progress()

        elif ev_type == "subagent_finished":
            raw_st = str(payload.get("status") or "done").strip().lower()
            sub_status_map = {
                "done": SubTaskStatus.DONE,
                "failed": SubTaskStatus.FAILED,
                "blocked": SubTaskStatus.BLOCKED,
                "skipped": SubTaskStatus.SKIPPED,
                "cancelled": SubTaskStatus.FAILED,
            }
            resolved_sub_st = sub_status_map.get(raw_st, SubTaskStatus.FAILED)
            sub = _find_subtask(step_id)
            if sub is not None:
                sub.status = resolved_sub_st
                if sub.started_at is None:
                    sub.started_at = ts
                sub.finished_at = ts
                if payload.get("audit_passed") is not None:
                    sub.audit_passed = bool(payload.get("audit_passed"))
                if payload.get("audit_reason"):
                    sub.audit_reason = _clean_text(payload["audit_reason"])
                if payload.get("summary"):
                    sub.result_summary = _clean_text(payload["summary"])
                    sub.detail = sub.result_summary
                elif sub.audit_reason:
                    sub.detail = sub.audit_reason
                if sub_role and not sub.subagent_role:
                    sub.subagent_role = sub_role
                if sub_name and not sub.subagent_name:
                    sub.subagent_name = sub_name

            if task.active_step_id == step_id:
                task.active_step_id = ""
                task.active_subagent_role = ""
                task.active_subagent_name = ""

            dur = float(payload.get("duration_s", 0.0) or 0.0)
            if dur > 0.0:
                task.elapsed_s = max(task.elapsed_s + dur, time.time() - task.created_at)
            task.recompute_progress()

        elif ev_type == "tool_started":
            task.phase = phase or "tool_running"
            tool_name = _clean_text(payload.get("tool") or "tool")
            args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
            tid = trace_id or f"{step_id or 'tool'}-{len(task.tool_steps) + 1}"
            self.upsert_tool_trace(
                task.task_id,
                trace_id=tid,
                verb=_tool_verb(tool_name, running=True),
                detail=_format_tool_detail(tool_name, args),
                full_text=_format_args_pretty(tool_name, args),
                has_arrow=True,
                success=True,
                step_id=step_id or task.active_step_id,
                subagent_name=sub_name or task.active_subagent_name,
                subagent_role=sub_role or task.active_subagent_role,
                status="running",
                started_at=ts,
                emit_signal=False,
            )

        elif ev_type == "tool_log":
            log_line = _clean_text(payload.get("line") or payload.get("message") or payload.get("text") or "")
            if log_line:
                tid = trace_id or (task.tool_steps[-1].trace_id if task.tool_steps else f"log-{uuid.uuid4().hex[:6]}")
                existing_trace = next((t for t in task.tool_steps if t.trace_id == tid or t.id == tid), None)
                if existing_trace and existing_trace.full_text:
                    combined = f"{existing_trace.full_text}\n{log_line}".strip()
                else:
                    combined = log_line
                self.upsert_tool_trace(
                    task.task_id,
                    trace_id=tid,
                    full_text=combined,
                    has_arrow=True,
                    step_id=step_id or task.active_step_id,
                    subagent_name=sub_name or task.active_subagent_name,
                    subagent_role=sub_role or task.active_subagent_role,
                    emit_signal=False,
                )

        elif ev_type == "audit_result":
            task.phase = phase or "auditing"
            passed = payload.get("passed")
            reason = _clean_text(payload.get("reason") or "")
            tid = trace_id or (task.tool_steps[-1].trace_id if task.tool_steps else "")
            if tid:
                self.upsert_tool_trace(
                    task.task_id,
                    trace_id=tid,
                    audit_passed=bool(passed) if passed is not None else None,
                    audit_reason=reason,
                    has_arrow=True,
                    emit_signal=False,
                )
            sub = _find_subtask(step_id)
            if sub is not None:
                if passed is not None:
                    sub.audit_passed = bool(passed)
                if reason:
                    sub.audit_reason = reason

        elif ev_type == "tool_finished":
            tool_name = _clean_text(payload.get("tool") or "")
            actions = payload.get("actions") if isinstance(payload.get("actions"), list) else []
            success = bool(payload.get("success", True))
            audit_passed = payload.get("audit_passed")
            audit_reason = _clean_text(payload.get("audit_reason") or "")
            duration_s = float(payload.get("duration_s", 0.0) or 0.0)
            output_str = _clean_text(payload.get("output") or "")

            tid = trace_id or (task.tool_steps[-1].trace_id if task.tool_steps else f"tool-{uuid.uuid4().hex[:8]}")
            existing_trace = next((t for t in task.tool_steps if t.trace_id == tid or t.id == tid), None)
            effective_ok = bool(success and audit_passed is not False)
            final_trace_status = (
                "blocked"
                if (existing_trace is not None and existing_trace.status == "blocked")
                else ("done" if effective_ok else "failed")
            )

            body_parts: List[str] = []
            if actions:
                body_parts.append("\n".join(_clean_text(a) for a in actions if _clean_text(a)))
            elif existing_trace is not None and existing_trace.full_text:
                body_parts.append(existing_trace.full_text)
            if output_str:
                body_parts.append(f"Output: {output_str}")
            full_text = "\n".join(p for p in body_parts if p).strip()

            detail_override: Optional[str] = None
            if existing_trace is None or not existing_trace.detail:
                detail_override = _clean_text(actions[0]) if actions else tool_name

            self.upsert_tool_trace(
                task.task_id,
                trace_id=tid,
                verb=_tool_verb(tool_name, running=False) if tool_name else None,
                detail=detail_override,
                full_text=full_text if full_text else None,
                has_arrow=bool(full_text or audit_reason),
                success=effective_ok,
                duration_s=duration_s,
                audit_passed=bool(audit_passed) if audit_passed is not None else None,
                audit_reason=audit_reason or None,
                step_id=step_id or task.active_step_id,
                subagent_name=sub_name or task.active_subagent_name,
                subagent_role=sub_role or task.active_subagent_role,
                status=final_trace_status,
                emit_signal=False,
            )
            if duration_s > 0.0:
                task.elapsed_s = max(task.elapsed_s, sum(max(0.0, t.duration_s) for t in task.tool_steps))

        elif ev_type == "approval_requested":
            task.phase = "awaiting_approval"
            req_data = dict(payload)
            req_data.setdefault("task_id", task.task_id)
            if step_id and not req_data.get("step_id"):
                req_data["step_id"] = step_id
            if sub_name and not req_data.get("subagent_name"):
                req_data["subagent_name"] = sub_name
            if sub_role and not req_data.get("subagent_role"):
                req_data["subagent_role"] = sub_role
            task.pending_approval = _build_approval_request(req_data, default_task_id=task.task_id)

        elif ev_type == "approval_resolved":
            approved = bool(payload.get("approved", False))
            task.pending_approval = None
            task.phase = "tool_running" if approved else "blocked"
            if not approved and trace_id:
                self.upsert_tool_trace(
                    task.task_id,
                    trace_id=trace_id,
                    status="blocked",
                    success=False,
                    audit_reason=_clean_text(payload.get("reason") or "Denied by user"),
                    emit_signal=False,
                )

        elif ev_type == "token_delta":
            delta = str(payload.get("delta") or "")
            if delta:
                task.raw_stream_buffer += delta
                visible = _sanitize_stream_text(task.raw_stream_buffer)
                if visible:
                    task.transcript = visible

        elif ev_type == "context_updated":
            for field_name in (
                "active_window",
                "target_app",
                "target_file",
                "screen_resolution",
                "cursor_x",
                "cursor_y",
                "screenshot_b64",
            ):
                if field_name in payload:
                    val = payload[field_name]
                    if isinstance(val, str) and field_name != "screenshot_b64":
                        val = _clean_text(val)
                    setattr(task.context, field_name, val)

        elif ev_type == "task_finished":
            raw_st = str(payload.get("status") or "").strip().lower()
            overall_ok = payload.get("success")
            if raw_st in ("complete", "completed", "done") or (not raw_st and overall_ok is True):
                new_status = "done"
                new_phase = "completed"
            elif raw_st == "blocked":
                new_status = "blocked"
                new_phase = "blocked"
            elif raw_st == "cancelled":
                new_status = "cancelled"
                new_phase = "cancelled"
            else:
                new_status = "failed"
                new_phase = "failed"

            if task.status != new_status:
                task.status = new_status
                metadata_changed = True
            task.phase = new_phase
            task.pending_approval = None
            task.active_subagent_role = ""
            task.active_subagent_name = ""
            task.active_step_id = ""

            final_text = _sanitize_stream_text(str(payload.get("final_text") or payload.get("final_response") or ""))
            if final_text:
                task.transcript = final_text
            if payload.get("plan_version") is not None:
                try:
                    task.plan_version = max(1, int(payload["plan_version"]))
                except (TypeError, ValueError):
                    pass
            if task.elapsed_s <= 0.0:
                task.elapsed_s = max(0.0, time.time() - task.created_at)
            task.recompute_progress()
            if new_status == "done":
                task.progress_pct = 100.0

        self.task_updated.emit(task.task_id)
        if metadata_changed and not created:
            self.tasks_changed.emit()
        return task

    def sync_subtask_status(
        self,
        task_id: str,
        index: int,
        status: SubTaskStatus,
        detail: str = "",
    ) -> None:
        """Update a subtask's status and timestamps by index and recompute progress."""
        task = self._tasks.get(task_id)
        if task is None or not (0 <= index < len(task.subtasks)):
            return

        resolved_status = _coerce_subtask_status(status)
        item = task.subtasks[index]
        now = time.time()

        item.status = resolved_status
        if resolved_status == SubTaskStatus.ACTIVE and item.started_at is None:
            item.started_at = now
        elif resolved_status in (
            SubTaskStatus.DONE,
            SubTaskStatus.FAILED,
            SubTaskStatus.BLOCKED,
            SubTaskStatus.SKIPPED,
        ):
            if item.started_at is None:
                item.started_at = now
            item.finished_at = now

        if detail:
            item.detail = _clean_text(detail)

        task.recompute_progress()
        self.task_updated.emit(task_id)

    def add_tool_trace(
        self,
        task_id: str,
        verb: str,
        detail: str,
        full_text: str = "",
        has_arrow: bool = False,
        success: bool = True,
        duration_s: float = 0.0,
        audit_reason: str = "",
        is_expanded: bool = False,
        trace_id: Optional[str] = None,
        step_id: str = "",
        subagent_name: str = "",
        subagent_role: str = "",
        status: Optional[str] = None,
    ) -> Optional[ToolTraceItem]:
        """Append (or upsert by trace_id) a ToolTraceItem on the given task and emit task_updated."""
        return self.upsert_tool_trace(
            task_id,
            trace_id=trace_id,
            verb=verb,
            detail=detail,
            full_text=full_text,
            has_arrow=has_arrow,
            success=success,
            duration_s=duration_s,
            audit_reason=audit_reason,
            is_expanded=is_expanded,
            step_id=step_id,
            subagent_name=subagent_name,
            subagent_role=subagent_role,
            status=status,
            emit_signal=True,
        )

    def list_tabs(self) -> List[TaskSession]:
        """Return tasks for the tab strip: active + all pinned + up to 6 recent unpinned."""
        ordered = list(self._tasks.values())
        pinned = [task for task in ordered if task.is_pinned]
        unpinned_recent = sorted(
            (task for task in ordered if not task.is_pinned),
            key=lambda task: task.created_at,
            reverse=True,
        )[: self.MAX_RECENT_UNPINNED]

        tabs: List[TaskSession] = []
        seen_ids = set()

        for task in pinned:
            tabs.append(task)
            seen_ids.add(task.task_id)

        active = self.get_active_task()
        if active is not None and active.task_id not in seen_ids:
            tabs.append(active)
            seen_ids.add(active.task_id)

        for task in unpinned_recent:
            if task.task_id not in seen_ids:
                tabs.append(task)
                seen_ids.add(task.task_id)

        return tabs

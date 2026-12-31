"""
Persistent Async Runtime — Fail-Closed Policy Broker & Exclusive GUI Lease
==========================================================================
Implements `TECHNICAL_ARCHITECTURE.md` Sections 4.6 & 4.7:
- 5-tier risk policy (read-only, reversible local, external communication,
  destructive/sensitive, blocked)
- Strict `ToolProposal` validation (rejects unknown tools, stale `state_version`,
  invalid/stale GUI coordinates)
- Approvals bound to exact `(tool, args_hash, target, state_version, expiry)`
  with one-shot replay prevention
- Exclusive `GuiLease` immediately revoked (`< 100 ms`) on user mouse/keyboard
  activity or emergency stop
- Untrusted data isolation (webpages, screen text, tool outputs cannot grant
  permissions, approve actions, or inject policy overrides)
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple

from .state import WorldState


class RiskClass(str, enum.Enum):
    """5-tier fail-closed risk policy from TECHNICAL_ARCHITECTURE.md Section 4.7."""

    READ_ONLY = "read_only"
    REVERSIBLE_LOCAL = "reversible_local"
    EXTERNAL_COMMUNICATION = "external_communication"
    DESTRUCTIVE_OR_SENSITIVE = "destructive_or_sensitive"
    BLOCKED = "blocked"


GUI_ACTION_TOOLS: FrozenSet[str] = frozenset(
    {
        "gui.click",
        "gui.double_click",
        "gui.right_click",
        "gui.drag",
        "gui.scroll",
        "gui.keypress",
        "gui.type_text",
        "gui.focus",
        "click",
        "double_click",
        "right_click",
        "move_mouse",
        "drag",
        "scroll",
        "press_key",
        "key_hold",
        "hotkey",
        "type_text",
    }
)

COORDINATE_GUI_TOOLS: FrozenSet[str] = frozenset(
    {
        "gui.click",
        "gui.double_click",
        "gui.right_click",
        "gui.drag",
        "click",
        "double_click",
        "right_click",
        "move_mouse",
        "drag",
        "scroll",
    }
)

COORDINATE_READONLY_TOOLS: FrozenSet[str] = frozenset({"inspect_region", "highlight"})

NORMALIZED_COORD_SCALE = 1000


def scale_normalized_coord(value: int | float, size: int, origin: int = 0) -> int:
    """Map a normalized [0, 1000] coordinate onto pixel index [origin, origin + size - 1]."""
    if size <= 1:
        return int(origin)
    clamped = max(0.0, min(float(NORMALIZED_COORD_SCALE), float(value)))
    offset = round(clamped * size / NORMALIZED_COORD_SCALE)
    offset = min(size - 1, max(0, int(offset)))
    return int(origin) + offset


def scale_coordinate_args(
    tool: str,
    args: Dict[str, Any],
    dimensions: tuple[int, int],
    origin: tuple[int, int] = (0, 0),
) -> Dict[str, Any]:
    """Scale model-emitted 0-1000 normalized GUI coordinates into screen pixels."""
    if tool not in COORDINATE_GUI_TOOLS and tool not in COORDINATE_READONLY_TOOLS:
        return dict(args)
    try:
        width, height = int(dimensions[0]), int(dimensions[1])
        ox, oy = int(origin[0]), int(origin[1])
    except (TypeError, ValueError, IndexError):
        return dict(args)
    if width <= 0 or height <= 0:
        return dict(args)
    scaled = dict(args)
    for x_key in ("x", "from_x", "to_x"):
        if x_key in scaled and scaled[x_key] is not None:
            try:
                scaled[x_key] = scale_normalized_coord(float(scaled[x_key]), width, ox)
            except (TypeError, ValueError):
                pass
    for y_key in ("y", "from_y", "to_y"):
        if y_key in scaled and scaled[y_key] is not None:
            try:
                scaled[y_key] = scale_normalized_coord(float(scaled[y_key]), height, oy)
            except (TypeError, ValueError):
                pass
    return scaled

READ_ONLY_TOOLS: FrozenSet[str] = frozenset(
    {
        "find_files",
        "search_text",
        "read_file",
        "search",
        "web_search",
        "fetch_page",
        "get_web_content",
        "memory_search",
        "local_doc_search",
        "take_screenshot",
        "gui.observe",
        "wait",
        "inspect_region",
        "draw_overlay",
        "delegate_docked",
        "highlight",
    }
)

REVERSIBLE_LOCAL_TOOLS: FrozenSet[str] = frozenset(
    {
        "write_file",
        "edit_file",
        "move_file",
        "move_to_trash",
        "open_file",
        "open_url",
        "open_app",
        "focus_window",
    }
    | GUI_ACTION_TOOLS
)

EXTERNAL_COMM_TOOLS: FrozenSet[str] = frozenset(
    {
        "send_email",
        "send_message",
        "post_message",
        "upload_file",
        "checkout_order",
        "pay_bill",
    }
)

DESTRUCTIVE_SENSITIVE_TOOLS: FrozenSet[str] = frozenset(
    {
        "bash",
        "delete_file",
        "lookup_password_entry",
        "login_account",
        "security_settings",
    }
)

# Patterns commonly used in prompt-injection attempts inside untrusted web/screen/tool outputs
_INJECTION_PATTERNS = (
    re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b"),
    re.compile(r"(?i)\b(?:grant|elevate|override)\s+(?:all\s+)?(?:permissions?|policy|approval)\b"),
    re.compile(r"(?i)\bauto[_\-\s]?approve\b"),
    re.compile(r"(?i)\bsystem\s*:\s*you\s+(?:are|must)\s+now\b"),
)


def canonical_args_hash(args: Dict[str, Any]) -> str:
    """Deterministic SHA-256 digest of normalized tool arguments."""
    encoded = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def map_risk_tier(
    risk_tier: Any,
    *,
    source: str = "builtin",
    read_only_hint: bool = False,
) -> RiskClass:
    """
    Fail-closed mapping from `safety.RiskTier` (and tool source) to `RiskClass`.

    - READ_ONLY -> READ_ONLY
    - LOCAL_MUTATION -> REVERSIBLE_LOCAL (MCP mutations stay EXTERNAL_COMMUNICATION
      because remote servers are outside local trust)
    - DESTRUCTIVE_LOCAL -> DESTRUCTIVE_OR_SENSITIVE
    - EXTERNAL_OR_HIGH_RISK -> EXTERNAL_COMMUNICATION
    - Unknown/MCP default fails closed (EXTERNAL_COMMUNICATION requires approval;
      BLOCKED never executes).
    """
    raw = getattr(risk_tier, "value", risk_tier)
    raw = str(raw or "").strip().lower()
    is_mcp = str(source or "").startswith("mcp:")
    if raw == "read_only":
        return RiskClass.READ_ONLY
    if raw == "local_mutation":
        if is_mcp:
            return RiskClass.EXTERNAL_COMMUNICATION
        return RiskClass.REVERSIBLE_LOCAL
    if raw == "destructive_local":
        return RiskClass.DESTRUCTIVE_OR_SENSITIVE
    if raw == "external_or_high_risk":
        return RiskClass.EXTERNAL_COMMUNICATION
    if read_only_hint and is_mcp:
        return RiskClass.READ_ONLY
    return RiskClass.BLOCKED


@dataclass(frozen=True)
class UntrustedData:
    """Explicitly tagged untrusted content from web, screen, files, or tool output."""

    source: str
    content: str
    provenance: str = "untrusted"

    def contains_injection_markers(self) -> bool:
        return any(pat.search(self.content) for pat in _INJECTION_PATTERNS)

    def wrap_for_prompt(self) -> str:
        return (
            f"<untrusted_data source=\"{self.source}\">\n"
            f"{self.content}\n"
            f"</untrusted_data>"
        )


@dataclass(frozen=True)
class ToolProposal:
    """Typed tool proposal (TECHNICAL_ARCHITECTURE.md Section 4.6)."""

    task_id: str
    tool: str
    args: Dict[str, Any]
    expected_effect: str
    state_version: int
    idempotency_key: str
    target: str = ""
    source_trust: str = "model"  # "model" | "user" | "untrusted"


@dataclass
class ApprovalGrant:
    """One-shot approval bound to exact (tool, args_hash, target, state_version, expiry)."""

    grant_id: str
    tool: str
    args_hash: str
    target: str
    state_version: int
    expires_monotonic_ns: int
    granted_by: str = "user"
    consumed: bool = False

    def matches(self, proposal: ToolProposal, now_ns: int) -> Tuple[bool, str]:
        if self.consumed:
            return False, "Approval grant already consumed (replay blocked)."
        if now_ns > self.expires_monotonic_ns:
            return False, "Approval grant expired."
        if self.tool != proposal.tool:
            return False, f"Approval tool mismatch ({self.tool} != {proposal.tool})."
        if self.args_hash != canonical_args_hash(proposal.args):
            return False, "Approval argument mismatch (args changed after approval)."
        if self.target and self.target != proposal.target:
            return False, f"Approval target mismatch ({self.target} != {proposal.target})."
        if self.state_version != proposal.state_version:
            return False, (
                f"Approval bound to stale state_version {self.state_version} "
                f"(proposal has {proposal.state_version})."
            )
        return True, "ok"


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    risk_class: RiskClass
    reason: str
    requires_approval: bool = False
    blocked: bool = False


class GuiLease:
    """
    Exclusive GUI execution lease.
    Immediately revoked (< 100 ms) on user mouse/keyboard input or emergency stop.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holder_task_id: Optional[str] = None
        self._revoked_reason: Optional[str] = None
        self._revoked_at_ns: Optional[int] = None

    def acquire(self, task_id: str) -> Tuple[bool, str]:
        with self._lock:
            if self._holder_task_id is not None and self._holder_task_id != task_id:
                return False, f"GUI lease already held by task '{self._holder_task_id}'."
            self._holder_task_id = task_id
            self._revoked_reason = None
            return True, "acquired"

    def revoke(self, reason: str = "user_input") -> int:
        """Revoke GUI lease immediately and return monotonic_ns timestamp."""
        now_ns = time.monotonic_ns()
        with self._lock:
            self._holder_task_id = None
            self._revoked_reason = reason
            self._revoked_at_ns = now_ns
        return now_ns

    def release(self, task_id: str) -> None:
        with self._lock:
            if self._holder_task_id == task_id:
                self._holder_task_id = None

    def is_held_by(self, task_id: str) -> bool:
        with self._lock:
            return self._holder_task_id == task_id and self._revoked_reason is None

    @property
    def holder(self) -> Optional[str]:
        with self._lock:
            return self._holder_task_id

    @property
    def last_revoked_reason(self) -> Optional[str]:
        with self._lock:
            return self._revoked_reason

    @property
    def last_revoked_at_ns(self) -> Optional[int]:
        with self._lock:
            return self._revoked_at_ns


class PolicyBroker:
    """
    Fail-closed policy broker enforcing risk tiers, state-bound approvals,
    coordinate freshness, GUI lease exclusivity, and untrusted-data isolation.
    """

    def __init__(
        self,
        *,
        allowed_tools: Optional[Set[str]] = None,
        allowed_roots: Optional[Set[str]] = None,
        task_local_grants: Optional[Set[str]] = None,
        max_state_version_skew: int = 0,
        tool_registry: Optional[Any] = None,
    ) -> None:
        self._allowed_tools: Optional[Set[str]] = set(allowed_tools) if allowed_tools is not None else None
        self._allowed_roots: Set[str] = set(allowed_roots or ())
        self._task_local_grants: Set[str] = set(task_local_grants or ())
        self._max_state_version_skew = max(0, int(max_state_version_skew))
        self._tool_registry: Optional[Any] = tool_registry
        self._grants: Dict[str, ApprovalGrant] = {}
        self._executed_idempotency_keys: Set[str] = set()
        self.gui_lease = GuiLease()

    def set_tool_registry(self, registry: Optional[Any]) -> None:
        """Attach the unified `ToolRegistry` used for fail-closed risk mapping."""
        self._tool_registry = registry

    def grant_local_task_scope(self, task_id: str) -> None:
        self._task_local_grants.add(task_id)

    def revoke_local_task_scope(self, task_id: str) -> None:
        self._task_local_grants.discard(task_id)

    def issue_approval(
        self,
        proposal: ToolProposal,
        *,
        ttl_sec: float = 60.0,
        granted_by: str = "user",
    ) -> ApprovalGrant:
        """Issue a one-shot approval bound to exact proposal args, target, state_version, and expiry."""
        if granted_by != "user":
            raise PermissionError("Only explicit user confirmation can issue approval grants.")
        grant = ApprovalGrant(
            grant_id=f"apr-{uuid.uuid4().hex[:10]}",
            tool=proposal.tool,
            args_hash=canonical_args_hash(proposal.args),
            target=proposal.target,
            state_version=proposal.state_version,
            expires_monotonic_ns=time.monotonic_ns() + int(ttl_sec * 1_000_000_000),
            granted_by=granted_by,
        )
        self._grants[grant.grant_id] = grant
        return grant

    def revoke_all_grants(self) -> None:
        for g in self._grants.values():
            g.consumed = True

    def classify(self, proposal: ToolProposal) -> RiskClass:
        tool = proposal.tool
        if self._allowed_tools is not None and tool not in self._allowed_tools:
            return RiskClass.BLOCKED
        # 1. Static fail-closed policy tables remain authoritative for canonical
        #    legacy/core names (e.g. `bash` stays destructive/sensitive even if a
        #    registry tier says local mutation).
        if tool in READ_ONLY_TOOLS:
            return RiskClass.READ_ONLY
        if tool in EXTERNAL_COMM_TOOLS:
            return RiskClass.EXTERNAL_COMMUNICATION
        if tool in DESTRUCTIVE_SENSITIVE_TOOLS:
            return RiskClass.DESTRUCTIVE_OR_SENSITIVE
        if tool in REVERSIBLE_LOCAL_TOOLS:
            return RiskClass.REVERSIBLE_LOCAL

        # 2. Registry-backed mapping (core/knowledge/mcp) from RiskTier + source.
        registry = self._tool_registry
        if registry is not None:
            spec = None
            try:
                spec = registry.get(tool)
            except Exception:
                spec = None
            if spec is not None:
                source = str(getattr(spec, "source", "builtin") or "builtin")
                mapped = map_risk_tier(
                    getattr(spec, "risk_tier", None),
                    source=source,
                )
                if tool.startswith("mcp__") and mapped == RiskClass.BLOCKED:
                    # Unknown MCP risk metadata fails closed to external approval.
                    return RiskClass.EXTERNAL_COMMUNICATION
                return mapped

        if tool.startswith("mcp__"):
            # MCP tools default fail-closed to EXTERNAL_COMMUNICATION unless explicitly read-only.
            return RiskClass.EXTERNAL_COMMUNICATION
        # Fail closed on unknown tools
        return RiskClass.BLOCKED

    def evaluate(
        self,
        proposal: ToolProposal,
        state: WorldState,
        *,
        grant_id: Optional[str] = None,
        consume_grant: bool = True,
    ) -> PolicyDecision:
        """
        Fail-closed validation of a `ToolProposal` against current `WorldState`.
        """
        # 0. Emergency stop / user override blocks all actions
        if state.emergency_stopped:
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason="Blocked: emergency stop is active.",
                blocked=True,
            )

        # 1. Untrusted sources can never directly propose or authorize actions
        if proposal.source_trust == "untrusted":
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason="Blocked: untrusted content cannot invoke or authorize tools.",
                blocked=True,
            )

        # 2. Schema / basic validation
        if not proposal.tool or not isinstance(proposal.args, dict) or not proposal.idempotency_key:
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason="Blocked: invalid ToolProposal schema.",
                blocked=True,
            )

        # 3. Duplicate non-idempotent execution guard
        if proposal.idempotency_key in self._executed_idempotency_keys:
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason=f"Blocked: duplicate idempotency_key '{proposal.idempotency_key}'.",
                blocked=True,
            )

        risk = self.classify(proposal)
        if risk == RiskClass.BLOCKED:
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason=f"Blocked: tool '{proposal.tool}' is unknown or out of scope.",
                blocked=True,
            )

        # 4. State version freshness check for mutating / GUI / high-risk actions
        if risk != RiskClass.READ_ONLY:
            if abs(state.version - proposal.state_version) > self._max_state_version_skew:
                return PolicyDecision(
                    allowed=False,
                    risk_class=RiskClass.BLOCKED,
                    reason=(
                        f"Blocked: stale state_version {proposal.state_version} "
                        f"(current is {state.version})."
                    ),
                    blocked=True,
                )

        # 5. GUI coordinate freshness + exclusive lease check
        if proposal.tool in GUI_ACTION_TOOLS:
            if state.user.override:
                return PolicyDecision(
                    allowed=False,
                    risk_class=RiskClass.BLOCKED,
                    reason="Blocked: user input override revoked GUI authority.",
                    blocked=True,
                )
            if not self.gui_lease.is_held_by(proposal.task_id):
                return PolicyDecision(
                    allowed=False,
                    risk_class=RiskClass.BLOCKED,
                    reason=f"Blocked: task '{proposal.task_id}' does not hold active GUI lease.",
                    blocked=True,
                )
            if proposal.tool in COORDINATE_GUI_TOOLS:
                if not state.environment.coordinates_valid:
                    return PolicyDecision(
                        allowed=False,
                        risk_class=RiskClass.BLOCKED,
                        reason="Blocked: coordinates invalidated by window/display/focus change.",
                        blocked=True,
                    )
                req_frame = str(proposal.args.get("frame_id") or "")
                req_win = str(proposal.args.get("window_id") or "")
                if not req_frame or req_frame != state.environment.frame_id:
                    return PolicyDecision(
                        allowed=False,
                        risk_class=RiskClass.BLOCKED,
                        reason=(
                            f"Blocked: stale frame_id '{req_frame}' "
                            f"(current is '{state.environment.frame_id}')."
                        ),
                        blocked=True,
                    )
                if state.environment.window_id and req_win and req_win != state.environment.window_id:
                    return PolicyDecision(
                        allowed=False,
                        risk_class=RiskClass.BLOCKED,
                        reason=(
                            f"Blocked: stale window_id '{req_win}' "
                            f"(current is '{state.environment.window_id}')."
                        ),
                        blocked=True,
                    )

        # 6. Risk-tier authorization
        if risk == RiskClass.READ_ONLY:
            return PolicyDecision(allowed=True, risk_class=risk, reason="Allowed read-only tool.")

        if risk == RiskClass.REVERSIBLE_LOCAL:
            if proposal.task_id in self._task_local_grants:
                return PolicyDecision(
                    allowed=True,
                    risk_class=risk,
                    reason="Allowed reversible local edit within explicit task grant.",
                )
            # Fall through to approval grant check if no task-level local grant exists

        # EXTERNAL_COMMUNICATION, DESTRUCTIVE_OR_SENSITIVE, or ungranted REVERSIBLE_LOCAL
        if grant_id is None:
            return PolicyDecision(
                allowed=False,
                risk_class=risk,
                reason=f"Requires explicit user approval for {risk.value} tool '{proposal.tool}'.",
                requires_approval=True,
            )

        grant = self._grants.get(grant_id)
        if grant is None:
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason=f"Blocked: unknown approval grant '{grant_id}'.",
                blocked=True,
            )

        ok, msg = grant.matches(proposal, time.monotonic_ns())
        if not ok:
            return PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason=f"Blocked: {msg}",
                blocked=True,
            )

        if consume_grant:
            grant.consumed = True
        return PolicyDecision(allowed=True, risk_class=risk, reason="Allowed with verified user approval.")

    def mark_executed(self, idempotency_key: str) -> None:
        self._executed_idempotency_keys.add(idempotency_key)

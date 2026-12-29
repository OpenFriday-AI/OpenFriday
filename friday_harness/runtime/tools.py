"""
Persistent Async Runtime — Tool Call Parser & Policy-Checked ToolExecutor
=========================================================================
Parses structured model tool calls (LFM3 XML `<tool_call>` blocks and validated
JSON fallback), validates arguments against `ToolRegistry`, enforces fail-closed
`PolicyBroker` + `PriorityScheduler.execute_side_effect` + single-authority
approval round-trips, executes tools off the event loop, verifies outcomes, and
wraps all returned observations as `UntrustedData`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from friday_harness.safety import SafetyPolicy, redact_secrets
from friday_harness.sandbox import SandboxConfig
from friday_harness.tool_registry import ToolRegistry, ToolSpec

from .events import EventPriority
from .policy import (
    COORDINATE_GUI_TOOLS,
    GUI_ACTION_TOOLS,
    PolicyDecision,
    RiskClass,
    ToolProposal,
    UntrustedData,
    scale_coordinate_args,
)
from .runtime import FridayRuntime

logger = logging.getLogger("FridayRuntimeTools")

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_XML_FUNCTION_RE = re.compile(
    r"<function\s*=\s*([A-Za-z0-9_.:-]+)\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([A-Za-z0-9_.-]+)\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_GUI_METADATA_ARGS = frozenset({"frame_id", "window_id"})


@dataclass(frozen=True)
class ParsedToolCall:
    """Normalized tool invocation extracted from model output."""

    tool: str
    args: Dict[str, Any]
    raw: str = ""
    format: str = "xml"  # "xml" | "json"


def _coerce_xml_value(raw_value: str) -> Any:
    """Coerce an XML parameter string into JSON primitives when unambiguous."""
    text = raw_value.strip()
    if not text:
        return ""
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null" or low == "none":
        return None
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        try:
            return json.loads(text)
        except Exception:
            return text
    if re.fullmatch(r"-?(?:0|[1-9]\d*)", text):
        try:
            return int(text)
        except ValueError:
            return text
    if re.fullmatch(r"-?(?:0|[1-9]\d*)\.\d+", text):
        try:
            return float(text)
        except ValueError:
            return text
    return text


def _parse_json_tool_obj(obj: Any, raw: str) -> Optional[ParsedToolCall]:
    if not isinstance(obj, dict):
        return None
    tool = obj.get("name") or obj.get("tool") or obj.get("function")
    if isinstance(tool, dict):
        # OpenAI-style {"function": {"name": "...", "arguments": ...}}
        args_val = tool.get("arguments", tool.get("args", {}))
        tool = tool.get("name")
    else:
        args_val = obj.get("arguments", obj.get("args", obj.get("parameters", {})))
    if not isinstance(tool, str) or not tool.strip():
        return None
    if isinstance(args_val, str):
        try:
            args_val = json.loads(args_val)
        except Exception:
            return None
    if not isinstance(args_val, dict):
        return None
    return ParsedToolCall(tool=tool.strip(), args=dict(args_val), raw=raw, format="json")


def parse_tool_calls(text: str) -> List[ParsedToolCall]:
    """
    Extract structured tool calls from model output.

    Supports:
    1. LFM3 XML blocks:
       `<tool_call><function=TOOL><parameter=K>V</parameter></function></tool_call>`
    2. JSON inside `<tool_call>{...}</tool_call>`
    3. Validated JSON fallback when the response is a standalone JSON tool object
       (or a single fenced ```json {...} ``` block).
    """
    if not text or not text.strip():
        return []
    calls: List[ParsedToolCall] = []

    for match in _TOOL_CALL_BLOCK_RE.finditer(text):
        inner = match.group(1).strip()
        raw_block = match.group(0)
        if not inner:
            continue
        fn_match = _XML_FUNCTION_RE.search(inner)
        if fn_match:
            tool_name = fn_match.group(1).strip()
            body = fn_match.group(2)
            args: Dict[str, Any] = {}
            for p_match in _XML_PARAM_RE.finditer(body):
                k = p_match.group(1).strip()
                v = _coerce_xml_value(p_match.group(2))
                if k:
                    args[k] = v
            if tool_name:
                calls.append(ParsedToolCall(tool=tool_name, args=args, raw=raw_block, format="xml"))
            continue

        # JSON inside <tool_call>...</tool_call>
        try:
            parsed = json.loads(inner)
        except Exception:
            continue
        if isinstance(parsed, list):
            for item in parsed:
                call = _parse_json_tool_obj(item, raw_block)
                if call is not None:
                    calls.append(call)
        else:
            call = _parse_json_tool_obj(parsed, raw_block)
            if call is not None:
                calls.append(call)

    if calls:
        return calls

    # Standalone JSON or single fenced JSON fallback
    stripped = text.strip()
    candidates: List[str] = []
    if stripped.startswith("{") and stripped.endswith("}"):
        candidates.append(stripped)
    else:
        fence = _JSON_FENCE_RE.search(stripped)
        if fence and stripped.replace(fence.group(0), "").strip() == "":
            candidates.append(fence.group(1).strip())

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except Exception:
            continue
        call = _parse_json_tool_obj(parsed, cand)
        if call is not None:
            calls.append(call)

    return calls


def strip_tool_calls(text: str) -> str:
    """Remove `<tool_call>...</tool_call>` blocks to leave human-readable prose."""
    return _TOOL_CALL_BLOCK_RE.sub("", text or "").strip()


@dataclass
class ToolExecutionResult:
    """Structured, verified outcome of one tool proposal execution."""

    proposal: ToolProposal
    decision: PolicyDecision
    executed: bool
    success: bool
    verified: bool
    output: Any = None
    error: str = ""
    duration_ms: float = 0.0
    requires_approval: bool = False
    blocked: bool = False
    sandbox_backend: str = ""
    verification_note: str = ""
    untrusted_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.proposal.tool,
            "task_id": self.proposal.task_id,
            "idempotency_key": self.proposal.idempotency_key,
            "executed": self.executed,
            "success": self.success,
            "verified": self.verified,
            "output": self.output,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
            "requires_approval": self.requires_approval,
            "blocked": self.blocked,
            "risk_class": self.decision.risk_class.value,
            "sandbox_backend": self.sandbox_backend,
            "verification_note": self.verification_note,
        }


def _infer_target(tool: str, args: Dict[str, Any]) -> str:
    for key in ("path", "file_path", "destination", "dest", "url", "app_name", "command", "cmd", "query", "to"):
        val = args.get(key)
        if val is not None and str(val).strip():
            return str(redact_secrets(str(val)))[:240]
    if tool in COORDINATE_GUI_TOOLS and ("x" in args or "y" in args):
        return f"({args.get('x')},{args.get('y')})@{args.get('frame_id', '')}"
    return tool


def _redact_payload(value: Any, depth: int = 0) -> Any:
    if depth > 4:
        return str(redact_secrets(str(value)))[:512]
    if isinstance(value, dict):
        return {str(k): _redact_payload(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_payload(v, depth + 1) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(redact_secrets(str(value)))[:2048]


class ToolExecutor:
    """
    Executes `ToolProposal`s through `PolicyBroker` + `PriorityScheduler`
    with schema validation, single-authority approvals, OS sandboxing for bash,
    outcome verification, and `UntrustedData` output wrapping.
    """

    def __init__(
        self,
        *,
        runtime: FridayRuntime,
        registry: ToolRegistry,
        computer: Optional[Any] = None,
        approval_requester: Optional[Callable[[ToolProposal, str], Awaitable[Any]]] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        coordinate_binder: Optional[Any] = None,
        accessibility_provider: Optional[Any] = None,
        telemetry_collector: Optional[Any] = None,
        synthetic_input_cb: Optional[Callable[[float], Any]] = None,
    ) -> None:
        self.runtime = runtime
        self.registry = registry
        self._computer = computer
        self.approval_requester = approval_requester
        self.sandbox_config = sandbox_config
        self.coordinate_binder = coordinate_binder
        self.accessibility_provider = accessibility_provider
        self.telemetry_collector = telemetry_collector or runtime.telemetry_collector
        self._synthetic_input_cb = synthetic_input_cb

    def set_synthetic_input_callback(self, cb: Optional[Callable[[float], Any]]) -> None:
        self._synthetic_input_cb = cb

    @property
    def computer(self) -> Any:
        if self._computer is None:
            from friday_harness.computer import FridayComputer

            self._computer = FridayComputer(tool_registry=self.registry)
        return self._computer

    def set_computer(self, computer: Any) -> None:
        self._computer = computer

    def set_coordinate_binder(self, binder: Any) -> None:
        self.coordinate_binder = binder

    def set_accessibility_provider(self, provider: Any) -> None:
        self.accessibility_provider = provider

    def build_proposal(
        self,
        *,
        task_id: str,
        tool: str,
        args: Dict[str, Any],
        expected_effect: str = "",
        target: str = "",
        idempotency_key: Optional[str] = None,
        source_trust: str = "model",
    ) -> ToolProposal:
        clean_tool = str(tool or "").strip()
        clean_args = dict(args or {})
        state = self.runtime.state

        # Attach latest frame/window metadata for coordinate GUI tools when omitted
        # ONLY if coordinates are currently valid; stale/invalid state stays rejected.
        if clean_tool in COORDINATE_GUI_TOOLS and state.environment.coordinates_valid:
            if not clean_args.get("frame_id") and state.environment.frame_id:
                clean_args["frame_id"] = state.environment.frame_id
            if not clean_args.get("window_id") and state.environment.window_id:
                clean_args["window_id"] = state.environment.window_id

        return ToolProposal(
            task_id=str(task_id or "task-unknown"),
            tool=clean_tool,
            args=clean_args,
            expected_effect=expected_effect or f"Execute {clean_tool}",
            state_version=state.version,
            idempotency_key=idempotency_key or f"idem-{uuid.uuid4().hex[:12]}",
            target=target or _infer_target(clean_tool, clean_args),
            source_trust=source_trust,
        )

    def _validate_args(self, spec: Optional[ToolSpec], proposal: ToolProposal) -> Optional[str]:
        if spec is None:
            return None  # PolicyBroker will fail closed on unknown tools.
        args_for_spec = dict(proposal.args or {})
        if proposal.tool in COORDINATE_GUI_TOOLS:
            for meta_key in _GUI_METADATA_ARGS:
                args_for_spec.pop(meta_key, None)
        return spec.validate_args(args_for_spec)

    def _validate_gui_coordinates(self, proposal: ToolProposal) -> Optional[str]:
        if proposal.tool not in COORDINATE_GUI_TOOLS:
            return None
        binder = self.coordinate_binder
        if binder is None:
            return None
        frame_id = str(proposal.args.get("frame_id") or "")
        window_id = str(proposal.args.get("window_id") or "")
        x = proposal.args.get("x")
        y = proposal.args.get("y")
        if x is None or y is None:
            return None
        env = self.runtime.state.environment
        raw_coords = {
            key: proposal.args.get(key)
            for key in ("x", "y", "to_x", "to_y")
            if key in proposal.args and proposal.args.get(key) is not None
        }
        for key, raw_val in raw_coords.items():
            if isinstance(raw_val, bool):
                return f"Invalid coordinate '{key}': expected a number (0-1000), got {raw_val!r}."
            try:
                float(raw_val)
            except (TypeError, ValueError):
                return f"Invalid coordinate '{key}': expected a single number (0-1000), got {raw_val!r}."

        if env.coordinates_valid:
            scaled_xy = scale_coordinate_args(
                proposal.tool,
                {"x": x, "y": y},
                env.dimensions,
                env.origin,
            )
            px, py = scaled_xy["x"], scaled_xy["y"]
        else:
            px, py = x, y
        try:
            ok, msg = binder.validate_action(
                frame_id=frame_id,
                window_id=window_id or None,
                x=int(round(float(px))),
                y=int(round(float(py))),
            )
        except Exception as exc:
            return f"Invalid coordinates for {proposal.tool}: {exc}"
        if not ok:
            if self.telemetry_collector is not None:
                with contextlib.suppress(Exception):
                    self.telemetry_collector.record_gui_action(grounded=False, stale_frame=True)
            return msg
        return None

    async def _dispatch_underlying(self, proposal: ToolProposal) -> Dict[str, Any]:
        spec = self.registry.get(proposal.tool)
        if spec is not None and spec.handler is not None:
            return await asyncio.to_thread(self.registry.execute_registered, proposal.tool, dict(proposal.args))

        exec_args = dict(proposal.args or {})
        coords_scaled = False
        if proposal.tool in COORDINATE_GUI_TOOLS:
            for meta_key in _GUI_METADATA_ARGS:
                exec_args.pop(meta_key, None)
            env = self.runtime.state.environment
            if env.coordinates_valid:
                exec_args = scale_coordinate_args(
                    proposal.tool,
                    exec_args,
                    env.dimensions,
                    env.origin,
                )
                coords_scaled = True

        comp = self.computer
        policy_ctx: Dict[str, Any] = {
            "external_policy_checked": True,
            "task_id": proposal.task_id,
            "coordinates_already_scaled": coords_scaled,
        }
        if self.sandbox_config is not None:
            policy_ctx["sandbox_config"] = self.sandbox_config

        def _invoke() -> Dict[str, Any]:
            is_gui = proposal.tool in GUI_ACTION_TOOLS and self._synthetic_input_cb is not None
            # Clipboard-based type_text (wl-copy/xclip + sleep + Ctrl+V + sleep + restore)
            # and drags routinely exceed 250 ms; keep suppression covering both execution
            # and asynchronous Wayland/X11 event delivery.
            pre_ms = 550.0 if proposal.tool in ("type_text", "press_key", "drag") else 350.0
            post_ms = 450.0 if proposal.tool in ("type_text", "press_key", "drag") else 300.0
            if is_gui:
                with contextlib.suppress(Exception):
                    self._synthetic_input_cb(pre_ms)
            try:
                with comp.policy_context(
                    safety_policy=getattr(comp, "safety_policy", None),
                    human_hook=None,
                    context=policy_ctx,
                ):
                    res = comp.dispatch_tool(proposal.tool, **exec_args)
            finally:
                if is_gui:
                    with contextlib.suppress(Exception):
                        self._synthetic_input_cb(post_ms)
            if isinstance(res, dict):
                return res
            return {"success": bool(res), "action": proposal.tool, "output": res}

        return await asyncio.to_thread(_invoke)

    def _verify_outcome(
        self,
        proposal: ToolProposal,
        raw_result: Optional[Dict[str, Any]],
    ) -> Tuple[bool, bool, str, str]:
        """
        Verify tool execution outcome.
        Returns `(success, verified, error, verification_note)`.
        Never reports a bare GUI click/type as verified task completion on its own.
        """
        if not isinstance(raw_result, dict):
            return False, False, "Tool returned no structured result.", "unverified"

        if raw_result.get("blocked_by_policy"):
            return (
                False,
                False,
                str(raw_result.get("error") or raw_result.get("stderr") or "Blocked by safety policy."),
                "blocked_by_policy",
            )

        success = bool(raw_result.get("success", False))
        error = str(raw_result.get("error") or "")

        if proposal.tool in ("bash", "run_command"):
            rc = raw_result.get("return_code")
            if rc is not None and int(rc) != 0:
                success = False
                if not error:
                    error = str(raw_result.get("stderr") or f"Command exited with code {rc}.")
            return success, success, error, f"exit_code={rc}"

        if proposal.tool in ("write_file", "edit_file", "move_file"):
            target_path = (
                proposal.args.get("path")
                or proposal.args.get("file_path")
                or proposal.args.get("destination")
                or proposal.args.get("dest")
            )
            if success and target_path:
                exists = Path(str(target_path)).expanduser().exists()
                return (
                    exists,
                    exists,
                    "" if exists else f"Verification failed: '{target_path}' does not exist on disk.",
                    "file_exists" if exists else "file_missing",
                )
            return success, success, error, "file_op"

        if proposal.tool in GUI_ACTION_TOOLS:
            # A GUI input event alone is never verified task completion; caller
            # must observe resulting state (e.g. screenshot/accessibility/file check).
            note = (
                "GUI input dispatched; visual/state verification still required "
                "(a click alone is not task success)."
            )
            return success, False, error, note

        return success, success, error, "tool_result"

    async def execute(
        self,
        proposal: ToolProposal,
        *,
        grant_id: Optional[str] = None,
    ) -> ToolExecutionResult:
        """
        Validate, authorize (including UI approval round-trip if required),
        execute via `PriorityScheduler.execute_side_effect`, verify, and emit
        runtime events for one `ToolProposal`.
        """
        started_ns = time.monotonic_ns()
        spec = self.registry.get(proposal.tool)

        # 1. Schema validation (reject unknown/missing fields before execution)
        arg_err = self._validate_args(spec, proposal)
        if arg_err is not None:
            decision = PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason=f"Blocked: {arg_err}",
                blocked=True,
            )
            return await self._finalize_failure(proposal, decision, arg_err, started_ns)

        # 2. Catastrophic bash hard-block even before asking user for approval
        if proposal.tool in ("bash", "run_command"):
            cmd = str(proposal.args.get("command") or proposal.args.get("cmd") or "")
            is_cat, cat_reason = SafetyPolicy.is_catastrophic_bash(cmd)
            if is_cat:
                decision = PolicyDecision(
                    allowed=False,
                    risk_class=RiskClass.BLOCKED,
                    reason=f"Blocked: {cat_reason}",
                    blocked=True,
                )
                return await self._finalize_failure(proposal, decision, decision.reason, started_ns)

        # 3. Coordinate binder freshness check (if perception binder attached)
        coord_err = self._validate_gui_coordinates(proposal)
        if coord_err is not None:
            decision = PolicyDecision(
                allowed=False,
                risk_class=RiskClass.BLOCKED,
                reason=f"Blocked: {coord_err}",
                blocked=True,
            )
            return await self._finalize_failure(proposal, decision, decision.reason, started_ns)

        # 4. Emit `tool.proposed` (note: this bumps WorldState.version by 1;
        #    rebind proposal only if it was freshly built against pre-emit state)
        pre_emit_version = self.runtime.state.version
        await self.runtime.emit(
            "tool.proposed",
            {
                "task_id": proposal.task_id,
                "tool": proposal.tool,
                "args": _redact_payload(proposal.args),
                "target": proposal.target,
                "expected_effect": proposal.expected_effect,
                "idempotency_key": proposal.idempotency_key,
                "state_version": proposal.state_version,
            },
            source="runtime",
            priority=EventPriority.FOREGROUND_TASK,
            task_id=proposal.task_id,
        )

        # If caller created proposal at the current state version right before
        # execute(), keep it aligned with the `tool.proposed` state bump; if
        # caller intentionally passed an older/stale state_version, preserve it
        # so PolicyBroker's stale-state rejection stays enforceable!
        active_proposal = (
            replace(proposal, state_version=self.runtime.state.version)
            if proposal.state_version == pre_emit_version and grant_id is None
            else proposal
        )

        # 5. Acquire exclusive GUI lease for GUI actions
        acquired_gui_lease = False
        if active_proposal.tool in GUI_ACTION_TOOLS:
            ok_lease, lease_reason = self.runtime.policy.gui_lease.acquire(active_proposal.task_id)
            if not ok_lease:
                decision = PolicyDecision(
                    allowed=False,
                    risk_class=RiskClass.BLOCKED,
                    reason=f"Blocked: {lease_reason}",
                    blocked=True,
                )
                return await self._finalize_failure(active_proposal, decision, decision.reason, started_ns)
            acquired_gui_lease = True

        try:
            # 6. Pre-check policy without consuming grant yet
            pre_decision = self.runtime.policy.evaluate(
                active_proposal,
                self.runtime.state,
                grant_id=grant_id,
                consume_grant=False,
            )

            active_grant_id = grant_id
            if not pre_decision.allowed:
                if pre_decision.requires_approval and self.approval_requester is not None:
                    outcome = await self.approval_requester(active_proposal, pre_decision.reason)
                    if not getattr(outcome, "approved", False):
                        reason = str(getattr(outcome, "reason", "") or "Approval denied.")
                        denied_decision = PolicyDecision(
                            allowed=False,
                            risk_class=pre_decision.risk_class,
                            reason=reason,
                            requires_approval=True,
                            blocked=False,
                        )
                        return await self._finalize_failure(
                            active_proposal, denied_decision, reason, started_ns
                        )
                    active_grant_id = getattr(outcome, "grant_id", None)
                    refreshed = getattr(outcome, "proposal", None)
                    if isinstance(refreshed, ToolProposal):
                        active_proposal = refreshed
                else:
                    return await self._finalize_failure(
                        active_proposal, pre_decision, pre_decision.reason, started_ns
                    )

            # 7. Execute through PriorityScheduler.execute_side_effect
            #    (atomic pre-side-effect stop/policy re-check + grant consumption + idempotency mark)
            decision, raw_result = await self.runtime.scheduler.execute_side_effect(
                active_proposal,
                lambda: self.runtime.state,
                self._dispatch_underlying,
                grant_id=active_grant_id,
            )

            if not decision.allowed:
                return await self._finalize_failure(
                    active_proposal, decision, decision.reason, started_ns
                )

            success, verified, error, verification_note = self._verify_outcome(active_proposal, raw_result)
            duration_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0
            redacted_out = _redact_payload(raw_result)
            sandbox_backend = (
                str(raw_result.get("sandbox_backend") or "") if isinstance(raw_result, dict) else ""
            )

            summary_json = json.dumps(redacted_out, ensure_ascii=False, default=str)[:3000]
            untrusted_summary = UntrustedData(
                source=f"tool:{active_proposal.tool}",
                content=summary_json,
            ).wrap_for_prompt()

            if self.telemetry_collector is not None:
                with contextlib.suppress(Exception):
                    self.telemetry_collector.record_latency("action_to_verified_state_ms", duration_ms)

            await self.runtime.emit(
                "tool.result",
                {
                    "task_id": active_proposal.task_id,
                    "tool": active_proposal.tool,
                    "idempotency_key": active_proposal.idempotency_key,
                    "success": success,
                    "verified": verified,
                    "output": redacted_out,
                    "error": error,
                    "duration_ms": round(duration_ms, 3),
                    "sandbox_backend": sandbox_backend,
                    "verification_note": verification_note,
                },
                source="runtime",
                priority=EventPriority.FOREGROUND_TASK,
                task_id=active_proposal.task_id,
            )

            return ToolExecutionResult(
                proposal=active_proposal,
                decision=decision,
                executed=True,
                success=success,
                verified=verified,
                output=redacted_out,
                error=error,
                duration_ms=duration_ms,
                requires_approval=False,
                blocked=False,
                sandbox_backend=sandbox_backend,
                verification_note=verification_note,
                untrusted_summary=untrusted_summary,
            )
        finally:
            if acquired_gui_lease:
                self.runtime.policy.gui_lease.release(active_proposal.task_id)

    async def _finalize_failure(
        self,
        proposal: ToolProposal,
        decision: PolicyDecision,
        error: str,
        started_ns: int,
    ) -> ToolExecutionResult:
        duration_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0
        untrusted = UntrustedData(
            source=f"tool:{proposal.tool}",
            content=json.dumps({"success": False, "error": error}, ensure_ascii=False),
        ).wrap_for_prompt()
        await self.runtime.emit(
            "tool.result",
            {
                "task_id": proposal.task_id,
                "tool": proposal.tool,
                "idempotency_key": proposal.idempotency_key,
                "success": False,
                "verified": False,
                "output": None,
                "error": error,
                "duration_ms": round(duration_ms, 3),
                "blocked": decision.blocked,
                "requires_approval": decision.requires_approval,
            },
            source="runtime",
            priority=EventPriority.FOREGROUND_TASK,
            task_id=proposal.task_id,
        )
        return ToolExecutionResult(
            proposal=proposal,
            decision=decision,
            executed=False,
            success=False,
            verified=False,
            output=None,
            error=error,
            duration_ms=duration_ms,
            requires_approval=decision.requires_approval,
            blocked=decision.blocked,
            untrusted_summary=untrusted,
        )

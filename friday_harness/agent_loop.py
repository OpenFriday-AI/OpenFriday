"""
Friday Harness - Manage-Execute-Audit (MEA) Agent Loop
======================================================
Synthesizes NousResearch/hermes-agent tiered prompts with AMAP-ML/LongHorizon-Harness
explicit state management and deterministic ground truth auditing.
Tailored for local LiquidAI LFM3-Omni-2B on Intel Arc GPU (Vulkan).
"""

import ast
import base64
import hashlib
import json
import os
import re
import time
import urllib.request
import logging
import uuid
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List, Set, Tuple, Union

from .computer import FridayComputer
from .os_control import OsController
from .action_parser import ActionParser, ActionResult
from .prompt_builder import HermesPromptBuilder, EnvironmentSnapshot, TaskContract
from .auditor import DeterministicAuditor, AuditReport
from .safety import SafetyPolicy, HumanConfirmHook, redact_secrets
from .ledger import RunLedger, WorkspaceSnapshot
from .metrics import (
    RunMetricsCollector,
    TrajectoryRecorder,
    classify_task_category,
    extract_response_usage,
    is_thinking_enabled,
    normalize_failure_reason,
    normalize_prefilled_assistant_text,
)
from .events import (
    AgentEvent,
    AgentEventEmitter,
    AgentEventType,
    AgentPhase,
    attach_overlay_metadata,
    build_overlay_metadata,
)
from .planner import PlanStep, PlanStepStatus, TaskPlan, TaskPlanner, _clean_title
from .subagents import SharedBlackboard, SubAgentRegistry, SubAgentRunner, SubAgentStepResult
from .verifier import VerificationSubAgent

logger = logging.getLogger("FridayAgentLoop")


class FridayAgentLoop:
    """
    Coordinates Manage-Execute-Audit (MEA) multi-turn interactions:
    1. Manager: Maintains durable task objective and verified facts.
    2. Executor: Prompts LFM3-Omni with Hermes-tiered prompt (<800 tokens).
    3. Auditor: Independently verifies ground truth (files, processes, search outputs).
    4. Feedback: Injects structured observations or failure recovery notes.
    """

    _AUDIO_KEYWORDS = ("play", "spotify", "sound", "music", "song", "track", "podcast", "ambient")
    _SCREENSHOT_TOOL_ALIASES = frozenset({
        "take_screenshot",
        "screenshot",
        "capture_screen",
        "capture_desktop",
    })
    _ACTIONABLE_VERIFIER_CHECK_PREFIXES = frozenset({
        "csv_data",
        "email_draft",
        "chat_draft",
        "chat_draft_required",
        "file_exists",
        "dir_exists",
        "visual_screenshot_verification",
        "git_repo_verification",
        "archive_contents",
        "image_metadata",
        "command_execution_verified",
    })
    _POSITIONAL_ARG_MAP: Dict[str, Tuple[str, ...]] = ActionParser._POSITIONAL_ARG_MAP

    def __init__(
        self,
        computer: FridayComputer,
        inference: Any,  # InferenceConnector
        parser: Optional[ActionParser] = None,
        prompt_builder: Optional[HermesPromptBuilder] = None,
        auditor: Optional[DeterministicAuditor] = None,
        max_steps: int = 10,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        run_dir: Optional[Union[str, Path]] = None,
        workspace_root: Optional[Union[str, Path]] = None,
        use_thought_prefill: bool = True,
        max_new_tokens: int = 512,
        episodic_memory: Optional[Any] = None,
    ):
        self.computer = computer
        self.inference = inference
        self.safety_policy = safety_policy if safety_policy is not None else SafetyPolicy()
        self.human_hook = human_hook
        self.run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else None
        self.workspace_root = Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
        self.parser = parser or ActionParser(
            self.computer,
            safety_policy=self.safety_policy,
            human_hook=self.human_hook,
            workspace_root=self.workspace_root,
        )
        self.prompt_builder = prompt_builder or HermesPromptBuilder()
        self.auditor = auditor or DeterministicAuditor()
        self.max_steps = max_steps
        self.use_thought_prefill = bool(use_thought_prefill)
        self.max_new_tokens = max(64, int(max_new_tokens))
        self.episodic_memory: Optional[Any] = episodic_memory
        self._last_vision_usage: Optional[Dict[str, Any]] = None

    def _build_metrics_collector(
        self,
        *,
        run_id: str,
        task_text: str,
        loop_depth: int,
        metrics_collector: Optional[RunMetricsCollector] = None,
        category: Optional[str] = None,
        role: Optional[str] = None,
    ) -> RunMetricsCollector:
        """Creates or reuses a RunMetricsCollector populated with runtime provenance."""
        if metrics_collector is not None:
            return metrics_collector
        model_id = getattr(self.inference, "model", None) or os.environ.get("FRIDAY_MODEL_ID")
        adapter_id = getattr(self.inference, "adapter_id", None) or os.environ.get("FRIDAY_ADAPTER_ID")
        quantization = getattr(self.inference, "quantization", None) or os.environ.get("FRIDAY_QUANTIZATION")
        loop_cd = os.environ.get("FRIDAY_LOOP_CD")
        raw_loop_depth = os.environ.get("FRIDAY_LOOP_DEPTH")
        resolved_loop_depth = loop_depth
        if raw_loop_depth is not None and raw_loop_depth.strip() != "":
            try:
                resolved_loop_depth = int(raw_loop_depth.strip())
            except ValueError:
                pass
        prompt_hash = hashlib.sha256(str(task_text or "").encode("utf-8")).hexdigest()[:16] if task_text else None
        resolved_category = category or classify_task_category(role=role, task_text=task_text)
        return RunMetricsCollector(
            run_id=run_id,
            model_id=str(model_id) if model_id is not None else None,
            adapter_id=str(adapter_id) if adapter_id is not None else None,
            loop_depth=resolved_loop_depth,
            quantization=str(quantization) if quantization is not None else None,
            loop_cd=str(loop_cd) if loop_cd is not None else None,
            prompt_hash=prompt_hash,
            category=resolved_category,
        )

    @staticmethod
    def _resolve_failure_reason(
        *,
        overall_ok: bool,
        status: str = "",
        schema_parse_errors: int = 0,
        tool_errors: int = 0,
        stuck_escalated: bool = False,
        escalation_reason: Optional[str] = None,
        verif_report: Any = None,
        final_audit: Optional[Dict[str, Any]] = None,
        max_steps_reached: bool = False,
        run_error: Optional[str] = None,
    ) -> str:
        """Maps run outcome signals into one of the canonical failure_reason values."""
        if overall_ok:
            return "none"
        if verif_report is not None and getattr(verif_report, "passed", True) is False:
            return "verifier_rejected"
        if status == "verification_failed":
            return "verifier_rejected"
        if stuck_escalated:
            return "loop_stuck"
        if escalation_reason:
            low = str(escalation_reason).lower()
            if any(k in low for k in ("repeat", "stuck", "alternating", "no visual change", "consecutive turns without")):
                return "loop_stuck"
            if any(k in low for k in ("verif", "audit", "rejected", "missing_constraints")):
                return "verifier_rejected"
            if any(k in low for k in ("parse", "schema", "no executable tool call")):
                return "schema_parse_error"
            if any(k in low for k in ("blocked", "policy", "permission", "tool")):
                return "tool_execution_error"
            return normalize_failure_reason(escalation_reason)
        if status == "blocked":
            return "tool_execution_error"
        if max_steps_reached:
            return "max_rounds_or_token_cap"
        if schema_parse_errors > 0 and tool_errors == 0:
            return "schema_parse_error"
        if tool_errors > 0:
            return "tool_execution_error"
        if isinstance(final_audit, dict) and final_audit.get("status") not in (None, "complete"):
            if final_audit.get("missing_constraints") or final_audit.get("integrity") not in (None, "clean"):
                return "verifier_rejected"
        if run_error:
            return normalize_failure_reason(run_error)
        return "other_error"

    @staticmethod
    def _flush_telemetry(
        ledger: Optional[RunLedger],
        metrics: Optional[RunMetricsCollector],
        trajectory: Optional[TrajectoryRecorder],
        messages: List[Dict[str, Any]],
        metadata: Dict[str, Any],
    ) -> None:
        """Safely flushes metrics.json and trajectory.jsonl without masking run errors."""
        if ledger is None:
            return
        if metrics is not None:
            try:
                metrics.flush(ledger)
            except Exception as exc:
                logger.debug("Metrics flush skipped due to error: %s", exc)
        if trajectory is not None:
            try:
                trajectory.record_and_flush(ledger, messages, metadata)
            except Exception as exc:
                logger.debug("Trajectory flush skipped due to error: %s", exc)

    @staticmethod
    def strip_reasoning_tags(text: str) -> str:
        """Removes <think>...</think> and <thought>...</thought> blocks to extract visible text."""
        if not text:
            return ""
        cleaned = re.sub(r"<thought>[\s\S]*?(?:</thought>|$)", "", text)
        cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", cleaned)
        if "</thought>" in cleaned and "<thought>" not in cleaned:
            cleaned = cleaned.split("</thought>", 1)[1]
        if "</think>" in cleaned and "<think>" not in cleaned:
            cleaned = cleaned.split("</think>", 1)[1]
        return cleaned.strip()

    @staticmethod
    def _literal_or_unparse(node: ast.AST) -> Any:
        try:
            return ast.literal_eval(node)
        except Exception:
            return ast.unparse(node)

    @classmethod
    def _map_call_args(cls, fn_name: str, pos_vals: List[Any], kw_map: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        norm = fn_name.strip()
        for prefix in ("computer.", "agent."):
            if norm.startswith(prefix):
                norm = norm[len(prefix):]
        alias_map = {
            "type": "type_text",
            "write": "type_text",
            "press": "press_key",
            "key": "press_key",
            "open": "open_app",
        }
        mapped_name = alias_map.get(norm, norm)
        args = dict(kw_map)
        if mapped_name == "hotkey" and pos_vals and "keys" not in args:
            args["keys"] = [str(v) for v in pos_vals]
            return mapped_name, args
        if mapped_name in ("move", "click", "double_click", "right_click") and pos_vals:
            if isinstance(pos_vals[0], str):
                args.setdefault("target", pos_vals[0])
            elif len(pos_vals) >= 2:
                args.setdefault("x", pos_vals[0])
                args.setdefault("y", pos_vals[1])
            return mapped_name, args
        param_names = cls._POSITIONAL_ARG_MAP.get(norm) or cls._POSITIONAL_ARG_MAP.get(mapped_name)
        if param_names and pos_vals:
            for idx, val in enumerate(pos_vals):
                if idx < len(param_names):
                    args.setdefault(param_names[idx], val)
        elif pos_vals and "query" not in args:
            args["query"] = pos_vals[0]
        return mapped_name, args

    def _extract_python_calls_for_audit(self, raw_text: str, action_res: ActionResult) -> List[Dict[str, Any]]:
        """Extracts structured tool calls from Python code blocks for auditing."""
        calls: List[Dict[str, Any]] = []
        blocks = self.parser.extract_code_blocks(raw_text)
        for block in blocks:
            if "computer." not in block and "agent." not in block:
                continue
            try:
                tree = ast.parse(block)
            except SyntaxError:
                cf_m = re.match(r"^\s*computer\.(?:create_file|write_file)\(\s*[\"']([^\"']+)[\"']", block)
                if cf_m:
                    calls.append({"name": "create_file", "args": {"path": cf_m.group(1)}})
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    fn_unparsed = ast.unparse(node.func).strip()
                    if not fn_unparsed.startswith(("computer.", "agent.")):
                        continue
                    pos_vals = [self._literal_or_unparse(a) for a in node.args]
                    kw_map = {kw.arg: self._literal_or_unparse(kw.value) for kw in node.keywords if kw.arg}
                    tool_name, mapped_args = self._map_call_args(fn_unparsed, pos_vals, kw_map)
                    if fn_unparsed.startswith("agent.type") and mapped_args.get("enter"):
                        calls.append({"name": "type_text", "args": mapped_args})
                        calls.append({"name": "press_key", "args": {"key": "enter"}})
                    else:
                        calls.append({"name": tool_name, "args": mapped_args})
        if not calls and action_res.actions_executed:
            for act in action_res.actions_executed:
                m = re.match(r"^(?:computer\.|agent\.)?([a-zA-Z0-9_\.]+)\(([\s\S]*)\)$", act.strip())
                if m:
                    t_name = m.group(1)
                    arg_str = m.group(2).strip()
                    args_dict: Dict[str, Any] = {}
                    if t_name in ("create_file", "write_file"):
                        p_m = re.match(r"^['\"]([^'\"]+)['\"]", arg_str)
                        if p_m:
                            args_dict["path"] = p_m.group(1)
                    calls.append({"name": t_name, "args": args_dict})
        return calls

    @classmethod
    def _parse_visual_action_call(cls, action_str: str) -> Tuple[str, Dict[str, Any]]:
        """Parses a single agent.*/computer.* call string into (tool_name, args_dict)."""
        try:
            node = ast.parse(action_str.strip(), mode="eval").body
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                fn_unparsed = ast.unparse(node.func).strip()
                pos_vals = [cls._literal_or_unparse(a) for a in node.args]
                kw_map = {kw.arg: cls._literal_or_unparse(kw.value) for kw in node.keywords if kw.arg}
                return cls._map_call_args(fn_unparsed, pos_vals, kw_map)
        except Exception:
            pass
        m = re.match(r"^(?:agent|computer)\.([a-zA-Z0-9_]+)\(([\s\S]*)\)$", action_str.strip())
        if m:
            return cls._map_call_args(m.group(1), [], {"raw": m.group(2)})
        return action_str.strip(), {}

    @staticmethod
    def _check_policy_denial(action_res: ActionResult) -> Optional[Dict[str, Any]]:
        """Returns the first policy denial / confirmation requirement dict from ActionResult, if any."""
        candidates: List[Any] = []
        if action_res.all_outputs:
            candidates.extend(action_res.all_outputs)
        if action_res.output is not None:
            candidates.append(action_res.output)
        for item in candidates:
            if isinstance(item, dict) and (item.get("blocked_by_policy") or item.get("requires_confirmation")):
                return item
        return None

    @staticmethod
    def _commit_audit_report(contract: TaskContract, audit_rep: AuditReport) -> None:
        """Applies AuditReport verified facts and counters onto TaskContract."""
        if audit_rep.passed and audit_rep.verified_facts:
            if audit_rep.verified_facts.get("wait_tick"):
                contract.verified_facts["total_waits"] = contract.verified_facts.get("total_waits", 0) + 1
            if audit_rep.verified_facts.get("gui_click"):
                contract.verified_facts["total_clicks"] = contract.verified_facts.get("total_clicks", 0) + 1
            if audit_rep.verified_facts.get("screenshot_taken"):
                contract.verified_facts["total_screenshots"] = contract.verified_facts.get("total_screenshots", 0) + 1
            if audit_rep.verified_facts.get("cursor_moved") or audit_rep.verified_facts.get("gui_move"):
                contract.verified_facts["total_moves"] = contract.verified_facts.get("total_moves", 0) + 1
            contract.verified_facts.update(audit_rep.verified_facts)
            if audit_rep.verified_facts.get("audio_verified") or audit_rep.verified_facts.get("playback_verified"):
                if contract.verified_facts.get("podcast_opened"):
                    contract.verified_facts["podcast_playing"] = True
                if contract.verified_facts.get("ambient_opened"):
                    contract.verified_facts["ambient_playing"] = True
                if contract.verified_facts.get("local_media_launched"):
                    contract.verified_facts["local_media_playing"] = True
        elif not audit_rep.passed:
            if audit_rep.verified_facts:
                contract.verified_facts.update(audit_rep.verified_facts)
            if audit_rep.suggested_recovery:
                contract.last_audit_note = f"{audit_rep.reason} | Suggested recovery: {audit_rep.suggested_recovery}"
            else:
                contract.last_audit_note = audit_rep.reason

    def _advance_contract_milestones(
        self,
        contract: TaskContract,
        step: int,
        on_progress: Optional[Callable[[TaskContract], None]] = None,
    ) -> None:
        """Advances TaskContract milestones backed by audited verified facts."""
        while contract.milestones and contract.current_milestone_idx < len(contract.milestones):
            active_m = contract.milestones[contract.current_milestone_idx]
            if self.auditor.evaluate_milestone_progress(active_m, contract.verified_facts):
                contract.advance_milestone()
                logger.info(f"MEA step {step}: Milestone completed -> '{active_m}'. Next: '{contract.current_subtask}'")
                if on_progress:
                    try:
                        on_progress(contract)
                    except Exception as e:
                        logger.debug("on_progress callback error: %s", e)
            else:
                break

    def run(
        self,
        prompt: str,
        on_token: Optional[Callable[[str], None]] = None,
        on_step: Optional[Callable[[int, str, Optional[ActionResult], Optional[AuditReport]], None]] = None,
        abort_event: Optional[Any] = None,
        auto_capture_screen: bool = False,
        strict_audio_audit: bool = True,
        on_plan: Optional[Callable[[TaskContract], None]] = None,
        on_progress: Optional[Callable[[TaskContract], None]] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        run_dir: Optional[Union[str, Path]] = None,
        workspace_root: Optional[Union[str, Path]] = None,
        prefill_thought: Optional[bool] = None,
        max_new_tokens: Optional[int] = None,
        on_event: Optional[Callable[[AgentEvent], None]] = None,
        enable_subagents: bool = False,
        llm_planning: bool = False,
        task_id: Optional[str] = None,
        metrics_collector: Optional[RunMetricsCollector] = None,
        save_traces_mode: Optional[str] = None,
        save_logs: bool = True,
        save_metrics: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes the MEA cycle:
        - Manager creates TaskContract with verified facts.
        - Executor generates tool calls in bounded context.
        - Auditor checks physical environment ground truth.
        - Enforces SafetyPolicy fail-closed gating, stuck-loop detection, and RunLedger logging.
        When `enable_subagents=True`, delegates directly to `run_planned(...)`.
        """
        if enable_subagents:
            use_prefill_opt = self.use_thought_prefill if prefill_thought is None else bool(prefill_thought)
            return self.run_planned(
                user_goal=prompt,
                inference_fn=self.inference,
                on_token=on_token,
                on_step=on_step,
                on_plan=on_plan,
                on_progress=on_progress,
                on_event=on_event,
                abort_event=abort_event,
                human_hook=human_hook,
                run_dir=run_dir,
                workspace_root=workspace_root,
                llm_planning=llm_planning,
                task_id=task_id,
                prefill_thought=use_prefill_opt,
                safety_policy=safety_policy,
                metrics_collector=metrics_collector,
                save_traces_mode=save_traces_mode,
            )

        active_policy = safety_policy if safety_policy is not None else self.safety_policy
        active_hook = human_hook if human_hook is not None else self.human_hook
        active_run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else self.run_dir
        active_ws_root = Path(workspace_root).expanduser().resolve() if workspace_root is not None else self.workspace_root
        active_task_id = task_id or f"task_{uuid.uuid4().hex[:8]}"
        emitter = AgentEventEmitter(on_event) if on_event is not None else None

        ledger = RunLedger(run_dir=active_run_dir) if active_run_dir is not None else None
        ws_exclude = [active_run_dir] if active_run_dir is not None else None
        workspace_before = WorkspaceSnapshot.capture(active_ws_root, exclude_paths=ws_exclude) if active_ws_root is not None else None

        clean_goal = prompt.strip()
        if emitter is not None:
            emitter.emit_event(
                AgentEventType.TASK_STARTED,
                active_task_id,
                phase=AgentPhase.PLANNING,
                payload={"objective": clean_goal},
            )
        contract = TaskContract(objective=clean_goal)
        if ledger:
            ledger.append_event("run_started", {"objective": clean_goal, "milestones": contract.milestones})
        if emitter is not None:
            emitter.emit_event(
                AgentEventType.PLAN_CREATED,
                active_task_id,
                phase=AgentPhase.PLANNING,
                payload={
                    "task_id": active_task_id,
                    "user_query": clean_goal,
                    "domains": list(contract.domains),
                    "subtasks": [
                        {"id": f"step_{i + 1}", "index": i, "title": m, "status": "pending"}
                        for i, m in enumerate(contract.milestones)
                    ],
                },
            )
        if on_plan:
            try:
                on_plan(contract)
            except Exception as e:
                logger.debug("on_plan callback error: %s", e)
        dialogue_history: List[Dict[str, str]] = []
        all_actions: List[str] = []
        steps_executed = 0
        final_text = ""
        last_audit: Optional[AuditReport] = None
        last_thought: Optional[str] = None
        last_executed_sig: Optional[str] = None
        repeat_sig_count = 0
        consecutive_failures = 0
        no_action_retries = 0
        recent_step_sigs: List[Tuple[str, str, int]] = []
        status = "incomplete"
        needs_human_confirmation = False
        pending_action: Optional[Dict[str, Any]] = None
        stuck_escalated = False
        escalation_reason: Optional[str] = None

        # Build live environment snapshot
        env = EnvironmentSnapshot(
            screen_width=1024,
            screen_height=576
        )

        def _refresh_active_window() -> None:
            try:
                win_info = self.computer.os.get_active_window()
                if win_info and win_info.get("title") != "Unknown":
                    env.active_window = win_info["title"]
            except Exception:
                pass

        _refresh_active_window()

        observation_feedback: Optional[str] = None
        pending_screen_b64: Optional[str] = None
        pending_screen_meta: Optional[Dict[str, int]] = None
        ledger_written = False
        telemetry_flushed = False
        run_error: Optional[str] = None
        t_run_start = time.monotonic()
        own_metrics = metrics_collector is None
        metrics = self._build_metrics_collector(
            run_id=ledger.run_id if ledger is not None else active_task_id,
            task_text=clean_goal,
            loop_depth=0,
            metrics_collector=metrics_collector,
        )
        trajectory = TrajectoryRecorder(mode=save_traces_mode)
        traj_messages: List[Dict[str, Any]] = [{"role": "user", "content": clean_goal}]
        used_tool_names: List[str] = []

        try:
            for step in range(1, self.max_steps + 1):
                if abort_event and abort_event.is_set():
                    logger.info("MEA agent loop aborted by user interrupt.")
                    break

                steps_executed = step
                if step > 1:
                    _refresh_active_window()

                # 1. Perception: inject pending screenshot from take_screenshot tool or capture if requested
                image_b64: Optional[str] = None
                screen_meta: Optional[Dict[str, int]] = None
                if pending_screen_b64:
                    image_b64 = pending_screen_b64
                    screen_meta = pending_screen_meta
                    pending_screen_b64 = None
                    pending_screen_meta = None
                elif auto_capture_screen or (step > 1 and any("click" in a for a in all_actions)):
                    try:
                        b64, meta = self.computer.screenshot(return_format="base64")
                        image_b64 = b64
                        screen_meta = meta
                    except Exception as e:
                        logger.debug(f"MEA loop screen capture note: {e}")

                # 2. Build Hermes-tiered ChatML prompt
                thinking_on = is_thinking_enabled()
                use_prefill = self.use_thought_prefill if prefill_thought is None else bool(prefill_thought)
                prompt_opened_think = thinking_on or use_prefill
                full_prompt = self.prompt_builder.build_chatml_messages(
                    contract=contract,
                    env=env,
                    dialogue_history=dialogue_history,
                    observation=observation_feedback,
                    prefill_thought=use_prefill,
                    thinking_mode=thinking_on,
                )

                # 3. Model inference step (Executor)
                eff_max_new_tokens = (
                    max(64, int(max_new_tokens))
                    if max_new_tokens is not None
                    else self.max_new_tokens
                )
                if thinking_on:
                    eff_max_new_tokens = max(eff_max_new_tokens, 512)
                res = self.inference.generate(
                    prompt=full_prompt,
                    max_new_tokens=eff_max_new_tokens,
                    temperature=0.1,
                    on_token=on_token,
                    image_base64=image_b64,
                    screen_metadata=screen_meta,
                    abort_event=abort_event
                )

                step_raw_text = res.get("text", "").strip()
                final_text = step_raw_text
                metrics.record_round(1)
                metrics.record_usage(
                    extract_response_usage(res),
                    assistant_text=step_raw_text,
                    prefill_think=prompt_opened_think,
                )
                traj_assistant_text = normalize_prefilled_assistant_text(
                    step_raw_text,
                    prefill_tag="think" if prompt_opened_think else None,
                )
                traj_messages.append({"role": "assistant", "content": traj_assistant_text})

                if abort_event and abort_event.is_set():
                    break

                # If all milestones were already verified in prior steps, this turn is strictly for summary
                if contract.milestones and contract.current_milestone_idx >= len(contract.milestones):
                    thought = self.parser.extract_thought(step_raw_text)
                    if thought:
                        last_thought = thought
                    if on_step:
                        on_step(step, step_raw_text, ActionResult(success=True, actions_executed=[], thought=thought), last_audit)
                    logger.info(f"MEA step {step}: All milestones completed. Task complete.")
                    break

                step_ctx = {"active_window": env.active_window, "window_title": env.active_window}

                step_trace_id = f"step_{step}"
                preview_calls: List[Dict[str, Any]] = []
                if emitter is not None:
                    preview_calls = self.parser.extract_xml_tool_calls(step_raw_text)
                    if not preview_calls:
                        preview_calls = self.parser.extract_json_tool_calls(step_raw_text)
                    if not preview_calls and self.parser.extract_code_blocks(step_raw_text):
                        preview_calls = self._extract_python_calls_for_audit(
                            step_raw_text, ActionResult(success=True, actions_executed=[])
                        )
                    if preview_calls:
                        preview_args = redact_secrets(preview_calls[0].get("args") or {})
                        tool_started_payload: Dict[str, Any] = {
                            "tool": preview_calls[0]["name"],
                            "args": preview_args,
                        }
                        attach_overlay_metadata(
                            tool_started_payload,
                            build_overlay_metadata(
                                preview_calls[0]["name"],
                                preview_args,
                                canvas_size=getattr(
                                    getattr(self.computer, "display", None),
                                    "model_resolution",
                                    None,
                                ),
                                active_elements=getattr(self.computer, "_active_elements", None),
                            ),
                        )
                        emitter.emit_event(
                            AgentEventType.TOOL_STARTED,
                            active_task_id,
                            phase=AgentPhase.TOOL_RUNNING,
                            step_id=step_trace_id,
                            trace_id=step_trace_id,
                            payload=tool_started_payload,
                        )

                # 4. Action extraction & execution via ActionParser (with SafetyPolicy + HITL hook)
                t_tool_start = time.monotonic()
                action_res = self.parser.execute_text(
                    step_raw_text,
                    query_hint=clean_goal,
                    safety_policy=active_policy,
                    human_hook=active_hook,
                    context=step_ctx,
                )
                tool_duration_s = time.monotonic() - t_tool_start
                if action_res.thought:
                    last_thought = action_res.thought

                # 5. Auditor: independently verify ground truth (XML, JSON, AND Python blocks)
                step_audits: List[AuditReport] = []
                if action_res.actions_executed:
                    all_actions.extend(action_res.actions_executed)
                    parsed_calls = self.parser.extract_xml_tool_calls(step_raw_text)
                    if not parsed_calls:
                        parsed_calls = self.parser.extract_json_tool_calls(step_raw_text)
                    if not parsed_calls:
                        parsed_calls = self._extract_python_calls_for_audit(step_raw_text, action_res)

                    audit_ctx = {**step_ctx, "objective": contract.objective}
                    for idx_c, call in enumerate(parsed_calls):
                        call_args = dict(call["args"])
                        if call["name"] in ("type_text", "type", "write") and SafetyPolicy.is_sensitive_context(
                            step_ctx, call["name"], call_args
                        ):
                            call_args["sensitive"] = True
                        call_out = (
                            action_res.all_outputs[idx_c]
                            if (action_res.all_outputs and idx_c < len(action_res.all_outputs))
                            else action_res.output
                        )
                        audit_rep = self.auditor.audit_action(
                            tool_name=call["name"],
                            params=call_args,
                            tool_output=call_out,
                            context=audit_ctx,
                        )
                        step_audits.append(audit_rep)
                        self._commit_audit_report(contract, audit_rep)
                        if emitter is not None:
                            emitter.emit_event(
                                AgentEventType.AUDIT_RESULT,
                                active_task_id,
                                phase=AgentPhase.AUDITING,
                                step_id=step_trace_id,
                                trace_id=step_trace_id,
                                payload={
                                    "tool": call["name"],
                                    "passed": audit_rep.passed,
                                    "reason": audit_rep.reason,
                                    "verified_facts": redact_secrets(audit_rep.verified_facts),
                                },
                            )

                    last_audit = step_audits[0] if step_audits else None

                if emitter is not None and (preview_calls or action_res.actions_executed):
                    finished_tool = (
                        preview_calls[0]["name"]
                        if preview_calls
                        else (action_res.actions_executed[0].split("(")[0] if action_res.actions_executed else "")
                    )
                    finished_args = redact_secrets(preview_calls[0].get("args") or {}) if preview_calls else {}
                    tool_finished_payload: Dict[str, Any] = {
                        "tool": finished_tool,
                        "actions": list(action_res.actions_executed),
                        "success": bool(action_res.success),
                        "audit_passed": all(a.passed for a in step_audits) if step_audits else None,
                        "audit_reason": "; ".join(a.reason for a in step_audits if a.reason),
                        "duration_s": round(tool_duration_s, 4),
                        "output": self._format_tool_output(action_res.output, max_chars=400),
                    }
                    attach_overlay_metadata(
                        tool_finished_payload,
                        build_overlay_metadata(
                            finished_tool,
                            finished_args,
                            canvas_size=getattr(
                                getattr(self.computer, "display", None),
                                "model_resolution",
                                None,
                            ),
                            result=action_res.output,
                            active_elements=getattr(self.computer, "_active_elements", None),
                        ),
                    )
                    emitter.emit_event(
                        AgentEventType.TOOL_FINISHED,
                        active_task_id,
                        phase=AgentPhase.TOOL_RUNNING,
                        step_id=step_trace_id,
                        trace_id=step_trace_id,
                        payload=tool_finished_payload,
                    )

                denial = self._check_policy_denial(action_res)
                if action_res.actions_executed:
                    cur_sig_for_retry = "|".join(a.strip() for a in action_res.actions_executed)
                    is_retry_call = bool(last_executed_sig is not None and cur_sig_for_retry == last_executed_sig)
                    for idx_c, call in enumerate(parsed_calls):
                        call_name = call["name"]
                        used_tool_names.append(call_name)
                        audit_ok = step_audits[idx_c].passed if idx_c < len(step_audits) else True
                        call_ok = bool(action_res.success and denial is None and audit_ok)
                        metrics.record_tool_call(call_name, success=call_ok, retried=is_retry_call)
                if denial:
                    status = "blocked"
                    needs_human_confirmation = bool(denial.get("requires_confirmation"))
                    if denial.get("blocked_by_policy"):
                        contract.verified_facts["policy_blocked"] = True
                    if needs_human_confirmation:
                        contract.verified_facts["needs_human_confirmation"] = True
                    pending_action = redact_secrets({
                        "action": denial.get("action"),
                        "reason": denial.get("error"),
                        "risk_tier": denial.get("risk_tier"),
                        "actions_executed": action_res.actions_executed,
                    })
                    contract.last_audit_note = str(denial.get("error") or "Blocked by safety policy.")
                    if ledger:
                        ledger.append_event("policy_blocked", {"step": step, **pending_action})
                        ledger.append_round({
                            "round": step,
                            "subtask": contract.current_subtask,
                            "actions": action_res.actions_executed,
                            "status": "blocked",
                            "reason": denial.get("error"),
                        })
                    if on_step:
                        on_step(step, step_raw_text, action_res, last_audit)
                    break

                # Advance milestone progress if audited facts confirm completion
                self._advance_contract_milestones(contract, step, on_progress=on_progress)

                # If any tool in the chain generated a screenshot, queue it for the next turn's vision projector
                if action_res.screenshot_data:
                    pending_screen_b64 = action_res.screenshot_data.get("base64_image")
                    pending_screen_meta = action_res.screenshot_data.get("metadata")
                elif isinstance(action_res.output, dict) and action_res.output.get("base64_image"):
                    pending_screen_b64 = action_res.output.get("base64_image")
                    pending_screen_meta = action_res.output.get("metadata")
                elif action_res.all_outputs:
                    for item_out in reversed(action_res.all_outputs):
                        if isinstance(item_out, dict) and item_out.get("base64_image"):
                            pending_screen_b64 = item_out.get("base64_image")
                            pending_screen_meta = item_out.get("metadata")
                            break

                # Callback for UI / Orchestrator progress monitoring
                if on_step:
                    on_step(step, step_raw_text, action_res, last_audit)

                if ledger:
                    ledger.append_event("step_executed", {
                        "step": step,
                        "actions": action_res.actions_executed,
                        "success": action_res.success,
                        "audit_passed": all(a.passed for a in step_audits) if step_audits else None,
                    })
                    ledger.append_round({
                        "round": step,
                        "subtask": contract.current_subtask,
                        "actions": action_res.actions_executed,
                        "audits": [{"passed": a.passed, "reason": a.reason} for a in step_audits],
                        "completed_milestones": list(contract.completed_milestones),
                    })

                # If no tools were called, check if milestones are completed
                if not action_res.actions_executed:
                    if contract.milestones and contract.current_milestone_idx < len(contract.milestones):
                        metrics.record_schema_parse_error(1)
                        consecutive_failures += 1
                        if consecutive_failures >= 3:
                            stuck_escalated = True
                            escalation_reason = "Consecutive turns without executable tool calls."
                            status = "incomplete"
                            contract.last_audit_note = escalation_reason
                            if ledger:
                                ledger.append_event("stuck_escalated", {"step": step, "reason": escalation_reason})
                            break
                        if no_action_retries < 2:
                            no_action_retries += 1
                            logger.info(f"MEA step {step}: No tool calls, but milestones remain ({contract.current_milestone_idx}/{len(contract.milestones)}). Re-prompting.")
                            contract.last_audit_note = (
                                "Task is not finished yet. Emit ONE <tool_call> block "
                                f"with the tool name and parameters for: '{contract.current_subtask}'"
                            )
                            continue
                    logger.info(f"MEA step {step}: Completing loop (milestones={contract.current_milestone_idx}/{len(contract.milestones)}).")
                    break

                no_action_retries = 0
                step_failed = (not action_res.success) or (bool(step_audits) and not all(a.passed for a in step_audits))
                if step_failed:
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                    contract.last_audit_note = None

                cur_sig = "|".join(a.strip() for a in action_res.actions_executed)
                out_sig = self._format_tool_output(action_res.output, max_chars=200)
                recent_step_sigs.append((cur_sig, out_sig, len(contract.completed_milestones)))
                is_alternating_noop = (
                    len(recent_step_sigs) >= 4
                    and recent_step_sigs[-1] == recent_step_sigs[-3]
                    and recent_step_sigs[-2] == recent_step_sigs[-4]
                    and recent_step_sigs[-1] != recent_step_sigs[-2]
                )
                if cur_sig == last_executed_sig:
                    repeat_sig_count += 1
                else:
                    last_executed_sig = cur_sig
                    repeat_sig_count = 1

                if consecutive_failures >= 3 or repeat_sig_count >= 3 or is_alternating_noop:
                    stuck_escalated = True
                    if consecutive_failures >= 3:
                        escalation_reason = f"Escalated after {consecutive_failures} consecutive failures"
                    elif is_alternating_noop:
                        escalation_reason = (
                            f"Escalated after 2-step alternating no-op cycle "
                            f"({recent_step_sigs[-2][0]} <-> {recent_step_sigs[-1][0]})"
                        )
                    else:
                        escalation_reason = f"Escalated after repeating identical action '{cur_sig}' {repeat_sig_count} times"
                    status = "incomplete"
                    contract.last_audit_note = escalation_reason
                    if ledger:
                        ledger.append_event("stuck_escalated", {"step": step, "reason": escalation_reason})
                    break

                logger.info(
                    f"MEA step {step}: Executed {action_res.actions_executed} "
                    f"(Success={action_res.success}, AuditPassed={all(a.passed for a in step_audits) if step_audits else True})"
                )

                # 6. Format Observation Feedback (<tool_response>)
                out_str = self._format_tool_output(action_res.output)
                tool_name = action_res.actions_executed[0].split("(")[0]

                audit_status_str = ""
                if last_audit:
                    if last_audit.passed:
                        audit_status_str = f"\n<audit_status>VERIFIED: {last_audit.reason}</audit_status>"
                    else:
                        audit_status_str = f"\n<audit_status>AUDIT FAILED: {last_audit.reason}. {last_audit.suggested_recovery or ''}</audit_status>"
                is_param_error = bool(
                    last_audit
                    and not last_audit.passed
                    and any(
                        kw in (last_audit.reason or "").lower()
                        for kw in ("required", "missing", "parameter", "invalid", "empty", "not found", "malformed", "json", "syntax", "parse")
                    )
                )
                if (
                    last_audit
                    and not last_audit.passed
                    and tool_name in ("update_spreadsheet", "documents.update_spreadsheet")
                    and ("malformed" in (last_audit.reason or "").lower() or is_param_error)
                ):
                    rec = last_audit.suggested_recovery or last_audit.reason
                    audit_status_str += (
                        f"\n<reflection>Retry {tool_name} with valid row syntax: {rec}</reflection>"
                    )
                    contract.last_audit_note = f"Retry {tool_name}: {rec}"
                elif repeat_sig_count >= 2:
                    if is_param_error and last_audit is not None:
                        rec = last_audit.suggested_recovery or last_audit.reason
                        audit_status_str += (
                            f"\n<reflection>Retry {tool_name} with the required parameters: {rec}</reflection>"
                        )
                        contract.last_audit_note = f"Retry {tool_name} with the required parameters: {rec}"
                    else:
                        audit_status_str += (
                            f"\n<reflection>You repeated '{cur_sig}' {repeat_sig_count} times without advancing. "
                            "Do NOT repeat it; try a different action.</reflection>"
                        )
                        contract.last_audit_note = f"Repeated action '{cur_sig}' detected; change strategy."

                norm_tool = tool_name.split(".")[-1].strip().lower()
                is_screenshot_tool = (
                    norm_tool in self._SCREENSHOT_TOOL_ALIASES
                    or bool(pending_screen_b64)
                )
                vision_marker = "\n<|vision_start|><|image|><|vision_end|>" if is_screenshot_tool else ""
                observation_feedback = (
                    f"<tool_response>\n"
                    f"<function={tool_name}>\n"
                    f"<output>\n{out_str}{vision_marker}\n</output>{audit_status_str}\n"
                    f"</tool_response>"
                )

                # The prompt builder normalizes legacy history when rendering it.
                dialogue_history.append({"role": "assistant", "content": traj_assistant_text})
                if contract.milestones and contract.current_milestone_idx < len(contract.milestones):
                    user_feedback = f"Result:\n{observation_feedback}\nProceed to execute the next milestone subtask: '{contract.current_subtask}'."
                else:
                    user_feedback = f"Result:\n{observation_feedback}\nAll milestones are completed. Summarize the outcome for the user."
                dialogue_history.append({"role": "user", "content": user_feedback})
                traj_messages.append({"role": "tool", "content": observation_feedback})

                # Keep only last 2 turns in history to prevent attention dilution
                if len(dialogue_history) > 4:
                    dialogue_history = dialogue_history[-4:]

            # Post-action verification for audio playback goals (Section 4.2 of AGENT_S_LFM_LEARNINGS)
            needs_audio_audit = bool(contract.requires_audio_verification) or any(
                w in clean_goal.lower() for w in self._AUDIO_KEYWORDS
            )
            is_audio_verified = False
            audio_corked_detected = False
            if needs_audio_audit and status != "blocked" and not stuck_escalated:
                audio_rep = self.auditor.verify_audio_playback(expected_query="")
                if audio_rep.passed:
                    is_audio_verified = True
                    contract.verified_facts.update(audio_rep.verified_facts)
                    last_audit = audio_rep
                else:
                    logger.info("Audio verification: corked or idle. Attempting playback dispatch...")
                    self.computer.play_media()
                    time.sleep(1.5)
                    audio_retry = self.auditor.verify_audio_playback(expected_query="")
                    if audio_retry.passed:
                        is_audio_verified = True
                        contract.verified_facts.update(audio_retry.verified_facts)
                        last_audit = audio_retry
                    else:
                        audio_corked_detected = bool((audio_retry.verified_facts or {}).get("corked_only"))
                        if audio_corked_detected:
                            contract.verified_facts["audio_corked"] = True
                        logger.warning(f"Audio playback verification failed: {audio_retry.reason}")

                if is_audio_verified:
                    if contract.verified_facts.get("podcast_opened"):
                        contract.verified_facts["podcast_playing"] = True
                    if contract.verified_facts.get("ambient_opened"):
                        contract.verified_facts["ambient_playing"] = True
                    if contract.verified_facts.get("local_media_launched"):
                        contract.verified_facts["local_media_playing"] = True
                    self._advance_contract_milestones(contract, steps_executed, on_progress=on_progress)

            final_audit = self.auditor.verify_final_state(
                contract,
                contract.verified_facts,
                needs_audio_audit=bool(needs_audio_audit and strict_audio_audit),
                audio_verified=is_audio_verified,
                workspace_before=workspace_before,
                workspace_root=active_ws_root,
                exclude_paths=ws_exclude,
            )

            if status != "blocked" and not stuck_escalated:
                status = final_audit["status"]
            overall_ok = (
                status == "complete"
                and final_audit["status"] == "complete"
                and not stuck_escalated
                and not needs_human_confirmation
            )

            conversational_summary = ActionParser.strip_code_blocks(final_text)

            if on_progress:
                try:
                    on_progress(contract)
                except Exception as e:
                    logger.debug("on_progress final callback error: %s", e)

            result: Dict[str, Any] = {
                "success": overall_ok,
                "status": status,
                "needs_human_confirmation": needs_human_confirmation,
                "pending_action": pending_action,
                "audio_verified": is_audio_verified if needs_audio_audit else None,
                "steps": steps_executed,
                "actions_executed": all_actions,
                "verified_facts": contract.verified_facts,
                "milestones": contract.milestones,
                "completed_milestones": contract.completed_milestones,
                "final_audit": final_audit,
                "integrity": final_audit.get("integrity"),
                "contract_audit": final_audit.get("contract_audit"),
                "missing_constraints": final_audit.get("missing_constraints", []),
                "escalation_reason": escalation_reason,
                "final_response": conversational_summary or final_text,
                "thought": last_thought,
                "raw_text": final_text,
                "last_audit": last_audit,
                "report_path": str(ledger.report_path) if ledger else None,
            }
            if ledger:
                ledger.append_event("run_finished", {
                    "status": status,
                    "success": overall_ok,
                    "final_audit": final_audit,
                    "escalation_reason": escalation_reason,
                })
                ledger.write_report(result)
                ledger_written = True
                resolved_category = classify_task_category(task_text=clean_goal, tools_used=used_tool_names)
                failure_reason = self._resolve_failure_reason(
                    overall_ok=overall_ok,
                    status=status,
                    schema_parse_errors=metrics.tools["schema_parse_errors"],
                    tool_errors=metrics.tools["tool_errors"],
                    stuck_escalated=stuck_escalated,
                    escalation_reason=escalation_reason,
                    final_audit=final_audit,
                    max_steps_reached=(steps_executed >= self.max_steps and not overall_ok and not stuck_escalated and status != "blocked"),
                )
                metrics.finalize(
                    completed=overall_ok,
                    verified_pass=overall_ok,
                    failure_reason=failure_reason,
                    wall_clock_sec=time.monotonic() - t_run_start,
                    category=resolved_category,
                )
                self._flush_telemetry(
                    ledger,
                    metrics if own_metrics else None,
                    trajectory,
                    traj_messages,
                    {
                        "verified_pass": overall_ok,
                        "status": status,
                        "category": resolved_category,
                        "failure_reason": failure_reason,
                        "loop_depth": 0,
                    },
                )
                telemetry_flushed = True
            if emitter is not None:
                terminal_phase = (
                    AgentPhase.COMPLETED if overall_ok
                    else AgentPhase.BLOCKED if status == "blocked"
                    else AgentPhase.CANCELLED if (abort_event and abort_event.is_set())
                    else AgentPhase.FAILED
                )
                emitter.emit_event(
                    AgentEventType.TASK_FINISHED,
                    active_task_id,
                    phase=terminal_phase,
                    payload={
                        "status": status,
                        "success": overall_ok,
                        "steps": steps_executed,
                        "final_response": result["final_response"],
                    },
                )
            return result
        except BaseException as exc:
            run_error = str(exc)
            raise
        finally:
            if ledger is not None and not ledger_written:
                fallback = {
                    "success": False,
                    "status": "blocked" if needs_human_confirmation else "incomplete",
                    "error": run_error or "Run terminated unexpectedly",
                    "needs_human_confirmation": needs_human_confirmation,
                    "pending_action": pending_action,
                    "steps": steps_executed,
                    "actions_executed": all_actions,
                    "verified_facts": contract.verified_facts,
                    "milestones": contract.milestones,
                    "completed_milestones": contract.completed_milestones,
                    "escalation_reason": escalation_reason,
                    "report_path": str(ledger.report_path),
                }
                try:
                    ledger.append_event("run_aborted_or_failed", {"error": fallback["error"]})
                    ledger.write_report(fallback)
                except Exception:
                    pass
            if ledger is not None and not telemetry_flushed:
                resolved_category = classify_task_category(task_text=clean_goal, tools_used=used_tool_names)
                failure_reason = self._resolve_failure_reason(
                    overall_ok=False,
                    status="blocked" if needs_human_confirmation else "incomplete",
                    schema_parse_errors=metrics.tools["schema_parse_errors"],
                    tool_errors=metrics.tools["tool_errors"],
                    stuck_escalated=stuck_escalated,
                    escalation_reason=escalation_reason,
                    run_error=run_error,
                )
                metrics.finalize(
                    completed=False,
                    verified_pass=False,
                    failure_reason=failure_reason,
                    wall_clock_sec=time.monotonic() - t_run_start,
                    category=resolved_category,
                )
                self._flush_telemetry(
                    ledger,
                    metrics if own_metrics else None,
                    trajectory,
                    traj_messages,
                    {
                        "verified_pass": False,
                        "status": fallback["status"],
                        "category": resolved_category,
                        "failure_reason": failure_reason,
                        "loop_depth": 0,
                    },
                )

    @staticmethod
    def _sync_contract_with_plan(contract: TaskContract, plan: TaskPlan) -> None:
        """Mirrors TaskPlan steps and completion status onto a legacy TaskContract."""
        active_steps = [s for s in plan.steps if s.status != PlanStepStatus.SKIPPED]
        contract.milestones = [s.description for s in active_steps]
        contract.completed_milestones = [
            s.description for s in active_steps if s.status == PlanStepStatus.DONE
        ]
        next_idx = len(contract.milestones)
        for idx, st in enumerate(active_steps):
            if st.status != PlanStepStatus.DONE:
                next_idx = idx
                break
        contract.current_milestone_idx = next_idx
        contract.update_subtask()

    @staticmethod
    def _synthesize_planned_summary(
        status: str,
        plan: TaskPlan,
        blackboard: SharedBlackboard,
        subagent_results: List[SubAgentStepResult],
        *,
        pending_action: Optional[Dict[str, Any]] = None,
        escalation_reason: Optional[str] = None,
        final_audit: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Produces a concise, natural, zero-emoji summary of planned execution."""
        done_steps = [s for s in plan.steps if s.status == PlanStepStatus.DONE]
        facts: Dict[str, Any] = {}
        bb_facts = getattr(blackboard, "facts", None)
        if isinstance(bb_facts, dict):
            facts.update(bb_facts)
        for sr in subagent_results or []:
            sr_facts = getattr(sr, "verified_facts", None)
            if isinstance(sr_facts, dict):
                facts.update(sr_facts)

        if status == "cancelled":
            if done_steps:
                noun = "step" if len(done_steps) == 1 else "steps"
                msg = f"Stopped after completing {len(done_steps)} {noun}."
            else:
                msg = "Task stopped."
        elif status == "blocked":
            act = str((pending_action or {}).get("action") or "continue").replace("_", " ").strip()
            reason = (pending_action or {}).get("reason") or "Requires your confirmation."
            msg = f"Waiting for your approval to {act}: {reason}"
        elif status == "complete":
            if (
                facts.get("url_opened_only")
                and facts.get("needs_visual_handoff")
                and not (facts.get("audio_playing") or facts.get("playback_verified"))
            ):
                opened_url = str(facts.get("opened_url") or "").strip()
                url_note = f" ({opened_url})" if opened_url else ""
                msg = (
                    f"Opened the media page{url_note}, but playback has not started automatically "
                    "because no active desktop media player was detected and Screen context is off. "
                    "Click Play in the opened window, or enable Screen context so Friday can click Play for you."
                )
            elif facts.get("audio_playing") or facts.get("playback_verified"):
                sp_q = str(facts.get("spotify_query") or "").strip()
                yt_q = str(facts.get("youtube_query") or "").strip()
                all_text = " ".join(s.title.lower() for s in done_steps)
                if facts.get("spotify_opened") or sp_q or "spotify" in all_text:
                    msg = f"Playing '{sp_q}' on Spotify." if sp_q else "Playing on Spotify."
                elif facts.get("youtube_opened") or yt_q or "youtube" in all_text:
                    msg = f"Playing '{yt_q}' on YouTube." if yt_q else "Playing on YouTube."
                else:
                    msg = "Playback started."
            else:
                titles: List[str] = []
                for s in done_steps[:5]:
                    t = str(s.title or "").strip().rstrip(".")
                    if t and t.lower() not in {x.lower() for x in titles}:
                        titles.append(t)
                if len(titles) == 1:
                    msg = f"Done — {titles[0]}."
                elif titles:
                    msg = "Done — " + "; ".join(titles) + "."
                else:
                    msg = "Done."
                if blackboard.artifacts:
                    msg += " Files: " + ", ".join(blackboard.artifacts[:4]) + "."
        else:
            failed_steps = [s for s in plan.steps if s.status == PlanStepStatus.FAILED]
            fail_note = escalation_reason or (
                f"{failed_steps[0].title}: {failed_steps[0].error or failed_steps[0].audit_reason}"
                if failed_steps
                else ""
            )
            if not fail_note and final_audit and final_audit.get("missing_constraints"):
                fail_note = "; ".join(str(c) for c in final_audit["missing_constraints"][:3])
            if fail_note:
                msg = f"Couldn't finish the task: {fail_note}"
            else:
                noun = "step" if len(done_steps) == 1 else "steps"
                msg = f"Couldn't finish the task after {len(done_steps)} {noun}."
        return ActionParser.strip_emojis(str(redact_secrets(msg))).strip()

    @staticmethod
    def _save_screenshot_b64(b64_data: str, out_path: Path) -> Optional[str]:
        """Decodes a base64 image string safely and persists it to `out_path`."""
        if not b64_data or not isinstance(b64_data, str):
            return None
        try:
            clean = b64_data.strip()
            if "," in clean and clean.lower().startswith("data:"):
                clean = clean.split(",", 1)[1].strip()
            if not clean:
                return None
            padded = clean + ("=" * (-len(clean) % 4))
            raw_bytes = base64.b64decode(padded, validate=False)
            if not raw_bytes:
                return None
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(raw_bytes)
            return str(out_path)
        except Exception as exc:
            logger.debug("Failed to save visual screenshot to %s: %s", out_path, exc)
            return None

    @staticmethod
    def _ledger_safe_visual_report(data: Dict[str, Any]) -> Dict[str, Any]:
        """Omits bulky base64 screenshot payloads from RunLedger JSON reports while keeping screenshot_paths."""
        return {k: v for k, v in data.items() if k not in ("last_screenshot_b64", "trajectory_messages")}

    def _execute_visual_plan_step(
        self,
        step: PlanStep,
        *,
        task_id: str,
        blackboard: SharedBlackboard,
        emitter: AgentEventEmitter,
        ledger: Optional[RunLedger],
        active_run_dir: Optional[Path],
        active_ws_root: Optional[Path],
        active_policy: SafetyPolicy,
        active_hook: Optional[HumanConfirmHook],
        visual_capture_fn: Optional[Callable[[], Tuple[str, str, int, int]]],
        visual_execute_fn: Optional[Callable[[str], Tuple[bool, str]]],
        active_vlm: Optional[Callable[[List[Dict[str, Any]]], str]],
        visual_grounding_mode: str,
        visual_max_steps: int,
        visual_verify_fn: Optional[Callable[[], Any]],
        visual_session_guard: Optional[Callable[[], Any]] = None,
        on_step: Optional[Callable[[int, str, Optional[ActionResult], Optional[AuditReport]], None]] = None,
        metrics_collector: Optional[RunMetricsCollector] = None,
    ) -> Tuple[SubAgentStepResult, Dict[str, Any]]:
        """Executes a visual GUI PlanStep via run_visual_gui_task with full event/blackboard/ledger wiring."""
        t_start = time.monotonic()
        step.status = PlanStepStatus.ACTIVE
        step.started_at = time.time()
        step.attempts += 1

        emitter.emit_event(
            AgentEventType.SUBAGENT_STARTED,
            task_id,
            phase=AgentPhase.EXECUTING,
            step_id=step.id,
            subagent_role=step.subagent_role,
            subagent_name=step.subagent_name,
            payload={
                "title": step.title,
                "description": step.description,
                "execution_mode": "visual",
                "allowed_tools": list(step.allowed_tools),
                "attempt": step.attempts,
            },
        )
        emitter.emit_event(
            AgentEventType.PHASE_CHANGED,
            task_id,
            phase=AgentPhase.EXECUTING,
            step_id=step.id,
            subagent_role=step.subagent_role,
            subagent_name=step.subagent_name,
            payload={"phase": AgentPhase.EXECUTING.value},
        )
        if ledger is not None:
            ledger.append_event("subagent_started", {
                "task_id": task_id,
                "step_id": step.id,
                "subagent_role": step.subagent_role,
                "subagent_name": step.subagent_name,
                "execution_mode": "visual",
                "title": step.title,
                "attempt": step.attempts,
            })

        tool_history: List[Dict[str, Any]] = []
        vis_step_counter = [0]
        pending_started: List[Optional[Tuple[str, Optional[Dict[str, Any]]]]] = [None]

        def _vis_on_action_start(
            v_step: int,
            parsed_tool: str,
            action_str: str,
            safe_args: Dict[str, Any],
        ) -> None:
            vis_step_counter[0] += 1
            trace_id = f"{step.id}_v{vis_step_counter[0]}"
            emitter.emit_event(
                AgentEventType.PHASE_CHANGED,
                task_id,
                phase=AgentPhase.TOOL_RUNNING,
                step_id=step.id,
                subagent_role=step.subagent_role,
                subagent_name=step.subagent_name,
                trace_id=trace_id,
                payload={"phase": AgentPhase.TOOL_RUNNING.value, "tool": parsed_tool},
            )
            vis_overlay = build_overlay_metadata(
                parsed_tool,
                safe_args,
                subagent_name=step.subagent_name,
                subagent_role=step.subagent_role,
                canvas_size=getattr(
                    getattr(self.computer, "display", None),
                    "model_resolution",
                    None,
                ),
                active_elements=getattr(self.computer, "_active_elements", None),
            )
            vis_started_payload: Dict[str, Any] = {
                "tool": parsed_tool,
                "args": safe_args,
                "action": action_str,
            }
            attach_overlay_metadata(vis_started_payload, vis_overlay)
            emitter.emit_event(
                AgentEventType.TOOL_STARTED,
                task_id,
                phase=AgentPhase.TOOL_RUNNING,
                step_id=step.id,
                subagent_role=step.subagent_role,
                subagent_name=step.subagent_name,
                trace_id=trace_id,
                payload=vis_started_payload,
            )
            pending_started[0] = (trace_id, vis_overlay)

        def _vis_on_step(v_step: int, raw_reply: str, action_str: str, out_text: str) -> None:
            parsed_tool, parsed_args = self._parse_visual_action_call(action_str)
            safe_args = redact_secrets(parsed_args)
            safe_out = ActionParser.strip_emojis(str(redact_secrets(out_text)))
            low_out = safe_out.lower()
            action_ok = not (
                low_out.startswith(("error:", "rejected:", "blocked:", "fail"))
                or low_out == "fail"
            )

            pre = pending_started[0]
            pending_started[0] = None
            if pre is not None:
                trace_id, vis_overlay = pre
            else:
                vis_step_counter[0] += 1
                trace_id = f"{step.id}_v{vis_step_counter[0]}"
                emitter.emit_event(
                    AgentEventType.PHASE_CHANGED,
                    task_id,
                    phase=AgentPhase.TOOL_RUNNING,
                    step_id=step.id,
                    subagent_role=step.subagent_role,
                    subagent_name=step.subagent_name,
                    trace_id=trace_id,
                    payload={"phase": AgentPhase.TOOL_RUNNING.value, "tool": parsed_tool},
                )
                vis_overlay = build_overlay_metadata(
                    parsed_tool,
                    safe_args,
                    subagent_name=step.subagent_name,
                    subagent_role=step.subagent_role,
                    canvas_size=getattr(
                        getattr(self.computer, "display", None),
                        "model_resolution",
                        None,
                    ),
                    active_elements=getattr(self.computer, "_active_elements", None),
                )
                vis_started_payload: Dict[str, Any] = {
                    "tool": parsed_tool,
                    "args": safe_args,
                    "action": action_str,
                }
                attach_overlay_metadata(vis_started_payload, vis_overlay)
                emitter.emit_event(
                    AgentEventType.TOOL_STARTED,
                    task_id,
                    phase=AgentPhase.TOOL_RUNNING,
                    step_id=step.id,
                    subagent_role=step.subagent_role,
                    subagent_name=step.subagent_name,
                    trace_id=trace_id,
                    payload=vis_started_payload,
                )
            emitter.emit_event(
                AgentEventType.PHASE_CHANGED,
                task_id,
                phase=AgentPhase.AUDITING,
                step_id=step.id,
                subagent_role=step.subagent_role,
                subagent_name=step.subagent_name,
                trace_id=trace_id,
                payload={"phase": AgentPhase.AUDITING.value, "tool": parsed_tool},
            )
            emitter.emit_event(
                AgentEventType.AUDIT_RESULT,
                task_id,
                phase=AgentPhase.AUDITING,
                step_id=step.id,
                subagent_role=step.subagent_role,
                subagent_name=step.subagent_name,
                trace_id=trace_id,
                payload={
                    "tool": parsed_tool,
                    "passed": action_ok,
                    "reason": safe_out,
                    "verified_facts": {},
                },
            )
            vis_finished_payload: Dict[str, Any] = {
                "tool": parsed_tool,
                "actions": [action_str],
                "success": action_ok,
                "audit_passed": action_ok,
                "audit_reason": safe_out,
                "output": safe_out[:300],
            }
            attach_overlay_metadata(vis_finished_payload, vis_overlay)
            emitter.emit_event(
                AgentEventType.TOOL_FINISHED,
                task_id,
                phase=AgentPhase.TOOL_RUNNING,
                step_id=step.id,
                subagent_role=step.subagent_role,
                subagent_name=step.subagent_name,
                trace_id=trace_id,
                payload=vis_finished_payload,
            )

            entry = redact_secrets({
                "step_id": step.id,
                "turn": v_step,
                "trace_id": trace_id,
                "subagent_role": step.subagent_role,
                "subagent_name": step.subagent_name,
                "tool": parsed_tool,
                "args": safe_args,
                "actions_executed": [action_str],
                "success": action_ok,
                "audit_passed": action_ok,
                "audit_reason": safe_out,
                "output_summary": safe_out[:300],
            })
            tool_history.append(entry)
            if ledger is not None:
                ledger.append_event("subagent_tool_executed", entry)
                ledger.append_round({
                    "step_id": step.id,
                    "round": v_step,
                    "subagent_role": step.subagent_role,
                    "actions": [action_str],
                    "success": action_ok,
                    "audit_passed": action_ok,
                    "audit_reason": safe_out,
                })
            if on_step is not None:
                try:
                    on_step(
                        v_step,
                        raw_reply,
                        ActionResult(success=action_ok, actions_executed=[action_str], output=safe_out),
                        AuditReport(passed=action_ok, reason=safe_out),
                    )
                except Exception as exc:
                    logger.debug("Visual step on_step callback error: %s", exc)

        allow_step_run_dir = ledger is None or getattr(ledger, "save_logs", True)
        step_run_dir = (active_run_dir / step.id) if (active_run_dir is not None and allow_step_run_dir) else None
        vis_res = self.run_visual_gui_task(
            instruction=step.description,
            max_steps=visual_max_steps,
            capture_fn=visual_capture_fn,
            execute_fn=visual_execute_fn,
            vlm_callable=active_vlm,
            grounding_mode=visual_grounding_mode,
            on_step=_vis_on_step,
            on_action_start=_vis_on_action_start,
            human_hook=active_hook,
            safety_policy=active_policy,
            run_dir=step_run_dir,
            verify_fn=visual_verify_fn,
            workspace_root=active_ws_root,
            session_guard=visual_session_guard,
            metrics_collector=metrics_collector,
            save_traces_mode="off" if metrics_collector is not None else None,
        )

        duration_s = time.monotonic() - t_start
        vis_status = str(vis_res.get("status") or "incomplete")
        if vis_status == "blocked":
            final_status = "blocked"
            audit_passed = False
        elif vis_res.get("success") and vis_status == "complete":
            final_status = "done"
            audit_passed = True
        else:
            final_status = "failed"
            audit_passed = False

        step_verified_facts = dict(vis_res.get("verified_facts") or {})
        screenshot_paths = list(vis_res.get("screenshot_paths") or [])
        if screenshot_paths:
            step_verified_facts["screenshot_paths"] = screenshot_paths

        vis_outcomes = [str(o) for o in (vis_res.get("outcomes") or []) if str(o).strip()]
        summary_raw = (
            vis_res.get("reason")
            or vis_res.get("escalation_reason")
            or vis_res.get("error")
            or (vis_outcomes[-1] if vis_outcomes else "")
            or (f"Completed visual step '{step.title}'." if final_status == "done" else f"Visual step '{step.title}' {final_status}.")
        )
        clean_summary = ActionParser.strip_emojis(str(redact_secrets(str(summary_raw)))).strip()
        audit_reason = clean_summary

        status_map = {
            "done": PlanStepStatus.DONE,
            "failed": PlanStepStatus.FAILED,
            "blocked": PlanStepStatus.BLOCKED,
            "cancelled": PlanStepStatus.FAILED,
        }
        step.status = status_map.get(final_status, PlanStepStatus.FAILED)
        step.finished_at = time.time()
        step.audit_passed = audit_passed
        step.audit_reason = audit_reason
        step.result_summary = clean_summary
        step.verified_facts = dict(step_verified_facts)
        if final_status in ("failed", "blocked", "cancelled"):
            step.error = ActionParser.strip_emojis(
                str(redact_secrets(str(vis_res.get("escalation_reason") or vis_res.get("reason") or vis_res.get("error") or clean_summary)))
            )

        steps_taken = max(int(vis_res.get("steps") or 0), len(tool_history))
        step_result = SubAgentStepResult(
            step_id=step.id,
            subagent_role=step.subagent_role,
            subagent_name=step.subagent_name,
            status=final_status,
            summary=clean_summary,
            tool_history=tool_history,
            verified_facts=dict(step_verified_facts),
            artifacts=list(screenshot_paths),
            audit_passed=audit_passed,
            audit_reason=audit_reason,
            needs_human_confirmation=bool(vis_res.get("needs_human_confirmation")),
            pending_action=vis_res.get("pending_action"),
            escalation_reason=vis_res.get("escalation_reason") or vis_res.get("reason"),
            duration_s=duration_s,
            steps_taken=steps_taken,
            messages=list(vis_res.get("trajectory_messages") or []),
        )

        if final_status == "done":
            blackboard.record_step(step_result)

        if ledger is not None:
            ledger.append_event("subagent_finished", {
                "task_id": task_id,
                "step_id": step.id,
                "subagent_role": step.subagent_role,
                "subagent_name": step.subagent_name,
                "execution_mode": "visual",
                "status": final_status,
                "audit_passed": audit_passed,
                "screenshot_paths": screenshot_paths,
                "duration_s": round(duration_s, 4),
                "steps_taken": steps_taken,
            })

        emitter.emit_event(
            AgentEventType.SUBAGENT_FINISHED,
            task_id,
            phase=(
                AgentPhase.BLOCKED if final_status == "blocked"
                else AgentPhase.FAILED if final_status == "failed"
                else AgentPhase.EXECUTING
            ),
            step_id=step.id,
            subagent_role=step.subagent_role,
            subagent_name=step.subagent_name,
            payload={
                "status": final_status,
                "execution_mode": "visual",
                "summary": clean_summary,
                "audit_passed": audit_passed,
                "audit_reason": audit_reason,
                "artifacts": list(screenshot_paths),
                "screenshot_paths": list(screenshot_paths),
                "duration_s": round(duration_s, 4),
                "steps_taken": steps_taken,
                "needs_human_confirmation": bool(vis_res.get("needs_human_confirmation")),
            },
        )
        return step_result, vis_res

    @staticmethod
    def _maybe_splice_visual_handoff(
        plan: TaskPlan,
        completed_step: PlanStep,
        step_result: SubAgentStepResult,
        registry: SubAgentRegistry,
        spliced_root_ids: Set[str],
    ) -> Optional[PlanStep]:
        """
        Dynamically splices at most ONE DesktopGUI (execution_mode='visual') follow-up step
        after a completed non-GUI tool step that invoked `handoff_to_gui(...)` or reported
        `needs_visual_handoff=True`. Strictly prevents GUI->GUI handoffs and repeated
        handoffs for the same root step.
        """
        # Never allow a GUI/visual step to hand off to GUI again
        if completed_step.subagent_role == "gui" or getattr(completed_step, "execution_mode", "tool") == "visual":
            return None
        root_step_id = completed_step.id.split("_vis")[0].split("_r")[0]
        if (
            completed_step.id in spliced_root_ids
            or root_step_id in spliced_root_ids
            or "_vis" in completed_step.id
        ):
            return None

        facts = step_result.verified_facts or {}
        gui_handoff = facts.get("gui_handoff") if isinstance(facts.get("gui_handoff"), dict) else None
        needs_handoff = bool(gui_handoff) or bool(facts.get("needs_visual_handoff")) or any(
            isinstance(e, dict) and bool(e.get("needs_visual_handoff"))
            for e in (step_result.tool_history or [])
        )
        if not needs_handoff:
            return None

        if gui_handoff and (gui_handoff.get("goal") or gui_handoff.get("target_window")):
            tw = ActionParser.strip_emojis(str(redact_secrets(str(gui_handoff.get("target_window") or "").strip())))
            vg = ActionParser.strip_emojis(
                str(redact_secrets(str(gui_handoff.get("goal") or completed_step.description).strip()))
            )
            vr = ActionParser.strip_emojis(str(redact_secrets(str(gui_handoff.get("reason") or "").strip())))
            vis_title = _clean_title(f"{tw}: {vg}" if tw else vg, max_len=72)
            parts: List[str] = []
            if tw:
                parts.append(f"Target window: '{tw}'.")
            parts.append(vg)
            if vr:
                parts.append(f"Context: {vr}.")
            if "agent.done" not in vg.lower():
                parts.append("Verify the visual state and call agent.done().")
            vis_desc = " ".join(p.strip() for p in parts if p.strip())
        else:
            tools_used = [str(e.get("tool") or "").lower() for e in (step_result.tool_history or []) if isinstance(e, dict)]
            is_spotify = bool(facts.get("spotify_opened")) or ("open_spotify" in tools_used)
            is_youtube = bool(facts.get("youtube_opened")) or ("open_youtube" in tools_used)

            query = str(
                facts.get("spotify_query")
                or facts.get("youtube_query")
                or next(
                    (
                        str(e.get("query")).strip()
                        for e in reversed(step_result.tool_history or [])
                        if isinstance(e, dict) and str(e.get("query") or "").strip()
                    ),
                    "",
                )
                or next(
                    (
                        str(e.get("args", {}).get("query")).strip()
                        for e in reversed(step_result.tool_history or [])
                        if isinstance(e, dict) and isinstance(e.get("args"), dict) and str(e["args"].get("query") or "").strip()
                    ),
                    "",
                )
            ).strip()

            if is_spotify:
                vis_title = _clean_title(f"Play '{query}' on Spotify" if query else "Start Spotify playback", max_len=72)
                vis_desc = (
                    f"Spotify is open showing search results for '{query}'. Look at the screen, click the green Play button "
                    f"next to the top '{query}' result (or click the result then Play) to start playing '{query}', "
                    "then verify it is playing and call agent.done()."
                )
            elif is_youtube:
                vis_title = _clean_title(f"Play '{query}' on YouTube" if query else "Start YouTube playback", max_len=72)
                vis_desc = (
                    f"YouTube is open showing search results for '{query}'. Click the first matching video for '{query}' "
                    "to start playback, then call agent.done()."
                )
            else:
                vis_title = _clean_title(f"Complete visual interaction: {completed_step.title}", max_len=72)
                vis_desc = (
                    f"Complete the on-screen visual interaction for '{query or completed_step.description}', "
                    "then call agent.done()."
                )

        gui_spec = registry.get("gui")
        handoff_step = PlanStep(
            id=f"{completed_step.id}_vis",
            index=0,
            title=vis_title,
            description=vis_desc,
            subagent_role=gui_spec.role,
            subagent_name=gui_spec.name,
            domain=gui_spec.primary_domain,
            allowed_tools=list(gui_spec.allowed_tools),
            verification_hint="Verify playback or visual action succeeded and call agent.done().",
            depends_on=[completed_step.id],
            execution_mode="visual",
        )

        try:
            cur_idx = next(i for i, s in enumerate(plan.steps) if s.id == completed_step.id)
        except StopIteration:
            return None

        for remaining in plan.steps[cur_idx + 1 :]:
            if completed_step.id in remaining.depends_on:
                remaining.depends_on = [
                    handoff_step.id if d == completed_step.id else d
                    for d in remaining.depends_on
                ]

        plan.steps.insert(cur_idx + 1, handoff_step)
        for idx, st in enumerate(plan.steps):
            st.index = idx
        plan.version += 1
        if gui_spec.primary_domain not in plan.domains:
            plan.domains.append(gui_spec.primary_domain)
        spliced_root_ids.add(completed_step.id)
        spliced_root_ids.add(root_step_id)
        return handoff_step

    def run_planned(
        self,
        user_goal: str,
        inference_fn: Optional[Callable[..., Any]] = None,
        *,
        on_token: Optional[Callable[[str], None]] = None,
        on_step: Optional[Callable[[int, str, Optional[ActionResult], Optional[AuditReport]], None]] = None,
        on_plan: Optional[Callable[[TaskContract], None]] = None,
        on_progress: Optional[Callable[[TaskContract], None]] = None,
        on_event: Optional[Callable[[AgentEvent], None]] = None,
        abort_event: Optional[Any] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        run_dir: Optional[Union[str, Path]] = None,
        workspace_root: Optional[Union[str, Path]] = None,
        llm_planning: bool = True,
        allow_replan: bool = True,
        task_id: Optional[str] = None,
        prefill_thought: bool = False,
        safety_policy: Optional[SafetyPolicy] = None,
        registry: Optional[SubAgentRegistry] = None,
        planner: Optional[TaskPlanner] = None,
        visual_capture_fn: Optional[Callable[[], Tuple[str, str, int, int]]] = None,
        visual_execute_fn: Optional[Callable[[str], Tuple[bool, str]]] = None,
        vlm_callable: Optional[Callable[[List[Dict[str, Any]]], str]] = None,
        visual_grounding_mode: str = "coordinates",
        visual_max_steps: int = 8,
        visual_verify_fn: Optional[Callable[[], Any]] = None,
        visual_session_guard: Optional[Callable[[], Any]] = None,
        enable_visual_handoff: bool = True,
        verify_with_subagent: bool = False,
        verifier_extra_fn: Optional[Callable[[], Any]] = None,
        verifier_secret_canaries: Optional[List[str]] = None,
        single_pass_fast_path: Optional[bool] = None,
        max_verification_repairs: int = 1,
        episodic_memory: Optional[Any] = None,
        metrics_collector: Optional[RunMetricsCollector] = None,
        save_traces_mode: Optional[str] = None,
        save_logs: bool = True,
        save_metrics: bool = True,
    ) -> Dict[str, Any]:
        """
        Plan-and-Execute 1-by-1 Specialist Subagent Loop tailored for LFM3-Omni-2B:
        1. Builds a typed TaskPlan (LLM JSON + hybrid/deterministic multi-clause decomposition).
        2. Executes each PlanStep sequentially via its domain-scoped specialist subagent
           (or closed-loop visual GUI agent when execution_mode='visual' / DesktopGUI handoff).
        3. Shares concise, secret-redacted state across steps via SharedBlackboard.
        4. Enforces runtime tool isolation, SafetyPolicy fail-closed gating, and DeterministicAuditor checks.
        5. Supports bounded failure recovery replanning, automatic Media->Visual handoff,
           RunLedger crash-safe recording, and AgentEvent telemetry.
        """
        active_inference = inference_fn if inference_fn is not None else self.inference
        active_vlm = vlm_callable
        if (
            active_vlm is None
            and active_inference is not None
            and hasattr(active_inference, "chat_vision")
            and callable(getattr(active_inference, "chat_vision"))
        ):
            active_vlm = active_inference.chat_vision
        active_policy = safety_policy if safety_policy is not None else self.safety_policy
        active_hook = human_hook if human_hook is not None else self.human_hook
        active_memory = episodic_memory if episodic_memory is not None else self.episodic_memory
        active_run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else self.run_dir
        active_ws_root = Path(workspace_root).expanduser().resolve() if workspace_root is not None else self.workspace_root
        active_task_id = task_id or f"task_{uuid.uuid4().hex[:8]}"

        emitter = AgentEventEmitter(on_event)
        ledger = (
            RunLedger(
                run_id=active_task_id,
                run_dir=active_run_dir,
                save_logs=save_logs,
                save_metrics=save_metrics,
            )
            if (active_run_dir is not None and (save_logs or save_metrics))
            else None
        )
        ws_exclude = [active_run_dir] if active_run_dir is not None else None
        workspace_before = WorkspaceSnapshot.capture(active_ws_root, exclude_paths=ws_exclude) if active_ws_root is not None else None

        clean_goal = ActionParser.strip_emojis(" ".join(str(user_goal or "").split())).strip()
        env = EnvironmentSnapshot(screen_width=1024, screen_height=576)

        def _refresh_active_window() -> None:
            try:
                win_info = self.computer.os.get_active_window()
                if win_info and win_info.get("title") != "Unknown":
                    env.active_window = win_info["title"]
            except Exception:
                pass

        _refresh_active_window()

        active_registry = registry or SubAgentRegistry()
        active_planner = planner or TaskPlanner(registry=active_registry)
        visual_handoff_available = enable_visual_handoff and (
            visual_capture_fn is not None or visual_execute_fn is not None
            or (not bool(self.computer.headless) and active_vlm is not None)
        )
        runner = SubAgentRunner(
            visual_handoff_available=visual_handoff_available,
            computer=self.computer,
            parser=self.parser,
            auditor=self.auditor,
            prompt_builder=self.prompt_builder,
            policy=active_policy,
            registry=active_registry,
            workspace_root=active_ws_root,
            episodic_memory=active_memory,
        )
        blackboard = SharedBlackboard(
            objective=clean_goal,
            active_window=env.active_window,
            workspace_root=str(active_ws_root) if active_ws_root is not None else None,
        )

        contract = TaskContract(objective=clean_goal)
        plan: Optional[TaskPlan] = None
        subagent_results: List[SubAgentStepResult] = []
        combined_tool_history: List[Dict[str, Any]] = []
        combined_screenshot_paths: List[str] = []
        visual_handoff_spliced_ids: Set[str] = set()
        total_steps_taken = 0
        status = "incomplete"
        needs_human_confirmation = False
        pending_action: Optional[Dict[str, Any]] = None
        escalation_reason: Optional[str] = None
        final_audit: Dict[str, Any] = {}
        ledger_written = False
        telemetry_flushed = False
        run_error: Optional[str] = None
        t_run_start = time.monotonic()
        own_metrics = metrics_collector is None
        metrics = self._build_metrics_collector(
            run_id=ledger.run_id if ledger is not None else active_task_id,
            task_text=clean_goal,
            loop_depth=1,
            metrics_collector=metrics_collector,
        )
        trajectory = TrajectoryRecorder(mode=save_traces_mode)
        traj_messages: List[Dict[str, Any]] = [{"role": "user", "content": clean_goal}]

        def _drain_planner_usage() -> None:
            recs = getattr(active_planner, "_usage_records", None)
            if isinstance(recs, list) and recs:
                for entry in recs:
                    if isinstance(entry, tuple) and len(entry) >= 3:
                        u_dict, raw_out, prefill_think = entry[0], entry[1], bool(entry[2])
                    else:
                        u_dict, raw_out = entry
                        prefill_think = False
                    metrics.record_usage(
                        u_dict,
                        assistant_text=raw_out,
                        prefill_think=prefill_think,
                    )
                recs.clear()

        try:
            emitter.emit_event(
                AgentEventType.TASK_STARTED,
                active_task_id,
                phase=AgentPhase.PLANNING,
                payload={"objective": clean_goal},
            )
            emitter.emit_event(
                AgentEventType.PHASE_CHANGED,
                active_task_id,
                phase=AgentPhase.PLANNING,
                payload={"phase": AgentPhase.PLANNING.value},
            )
            if ledger is not None:
                ledger.append_event("task_started", {"task_id": active_task_id, "objective": clean_goal})

            if abort_event is not None and abort_event.is_set():
                plan = TaskPlan(task_id=active_task_id, objective=clean_goal, steps=[], domains=list(contract.domains))
                status = "cancelled"
            else:
                is_media_handoff_launch = (
                    enable_visual_handoff
                    and not (visual_execute_fn is not None and visual_grounding_mode == "element")
                    and not TaskPlanner._is_cohesive_visual_gui_goal(clean_goal, prefer_visual_gui=False)
                    and bool(TaskContract._extract_media_platform_query(clean_goal)[0])
                    and len(TaskPlanner._split_compound_clauses(clean_goal)) <= 1
                )
                plan = active_planner.create_plan(
                    clean_goal,
                    task_id=active_task_id,
                    env_snapshot=env,
                    inference_fn=active_inference,
                    use_llm=llm_planning,
                    abort_event=abort_event,
                    prefer_visual_gui=(visual_execute_fn is not None and not is_media_handoff_launch),
                    single_pass_fast_path=single_pass_fast_path,
                )
                _drain_planner_usage()
                contract.domains = list(plan.domains)
                self._sync_contract_with_plan(contract, plan)

                if on_plan is not None:
                    try:
                        on_plan(contract)
                    except Exception as exc:
                        logger.debug("on_plan callback error: %s", exc)

                emitter.emit_event(
                    AgentEventType.PLAN_CREATED,
                    active_task_id,
                    phase=AgentPhase.PLANNING,
                    payload=plan.to_ui_payload(),
                )
                if ledger is not None:
                    ledger.append_event("plan_created", plan.to_dict())

                # Execute plan steps strictly 1-by-1
                while True:
                    if abort_event is not None and abort_event.is_set():
                        status = "cancelled"
                        break

                    step = plan.next_pending_step()
                    if step is None:
                        break

                    _refresh_active_window()
                    blackboard.active_window = env.active_window

                    is_visual_step = (
                        getattr(step, "execution_mode", "tool") == "visual"
                        or (
                            step.subagent_role == "gui"
                            and (visual_capture_fn is not None or active_vlm is not None)
                        )
                    )

                    if is_visual_step:
                        step_result, vis_res = self._execute_visual_plan_step(
                            step,
                            task_id=active_task_id,
                            blackboard=blackboard,
                            emitter=emitter,
                            ledger=ledger,
                            active_run_dir=active_run_dir,
                            active_ws_root=active_ws_root,
                            active_policy=active_policy,
                            active_hook=active_hook,
                            visual_capture_fn=visual_capture_fn,
                            visual_execute_fn=visual_execute_fn,
                            active_vlm=active_vlm,
                            visual_grounding_mode=visual_grounding_mode,
                            visual_max_steps=visual_max_steps,
                            visual_verify_fn=visual_verify_fn,
                            visual_session_guard=visual_session_guard,
                            on_step=on_step,
                            metrics_collector=metrics,
                        )
                        for sp in (vis_res.get("screenshot_paths") or []):
                            if sp and sp not in combined_screenshot_paths:
                                combined_screenshot_paths.append(sp)
                    else:
                        step_result = runner.execute_step(
                            step,
                            task_id=active_task_id,
                            blackboard=blackboard,
                            inference_fn=active_inference,
                            env_snapshot=env,
                            emitter=emitter,
                            human_hook=active_hook,
                            on_token=on_token,
                            on_step=on_step,
                            abort_event=abort_event,
                            ledger=ledger,
                            prefill_thought=prefill_thought,
                            metrics_collector=metrics,
                        )

                    subagent_results.append(step_result)
                    combined_tool_history.extend(step_result.tool_history)
                    if step_result.messages:
                        traj_messages.extend(step_result.messages)
                    total_steps_taken += step_result.steps_taken

                    if step_result.verified_facts:
                        contract.verified_facts.update(step_result.verified_facts)
                        if (
                            step_result.verified_facts.get("audio_playing")
                            or step_result.verified_facts.get("audio_verified")
                            or step_result.verified_facts.get("playback_verified")
                        ):
                            contract.verified_facts["url_opened_only"] = False
                            contract.verified_facts["needs_visual_handoff"] = False

                    self._sync_contract_with_plan(contract, plan)
                    emitter.emit_event(
                        AgentEventType.PLAN_UPDATED,
                        active_task_id,
                        phase=(
                            AgentPhase.BLOCKED if step_result.status == "blocked"
                            else AgentPhase.CANCELLED if step_result.status == "cancelled"
                            else AgentPhase.EXECUTING
                        ),
                        step_id=step.id,
                        subagent_role=step.subagent_role,
                        subagent_name=step.subagent_name,
                        payload=plan.to_ui_payload(),
                    )
                    if on_progress is not None:
                        try:
                            on_progress(contract)
                        except Exception as exc:
                            logger.debug("on_progress callback error: %s", exc)

                    if step_result.status == "blocked":
                        status = "blocked"
                        needs_human_confirmation = step_result.needs_human_confirmation
                        pending_action = step_result.pending_action
                        escalation_reason = step_result.escalation_reason
                        break

                    if step_result.status == "cancelled":
                        status = "cancelled"
                        break

                    # Automatic Tool -> Visual GUI handoff (e.g. handoff_to_gui or MediaOps open_spotify/open_youtube)
                    if (
                        step_result.status == "done"
                        and not is_visual_step
                        and visual_handoff_available
                    ):
                        handoff_step = self._maybe_splice_visual_handoff(
                            plan,
                            step,
                            step_result,
                            active_registry,
                            visual_handoff_spliced_ids,
                        )
                        if handoff_step is not None:
                            self._sync_contract_with_plan(contract, plan)
                            emitter.emit_event(
                                AgentEventType.PLAN_UPDATED,
                                active_task_id,
                                phase=AgentPhase.PLANNING,
                                step_id=handoff_step.id,
                                subagent_role=handoff_step.subagent_role,
                                subagent_name=handoff_step.subagent_name,
                                payload=plan.to_ui_payload(),
                            )
                            if ledger is not None:
                                ledger.append_event("visual_handoff_spliced", {
                                    "version": plan.version,
                                    "source_step": step.id,
                                    "handoff_step": handoff_step.id,
                                    "instruction": handoff_step.description,
                                })
                            continue

                    if step_result.status == "failed":
                        err_reason = step_result.audit_reason or step.error or step_result.summary
                        replanned = None
                        if allow_replan:
                            replanned = active_planner.replan_on_failure(
                                plan,
                                step,
                                err_reason,
                                blackboard,
                                inference_fn=active_inference,
                                use_llm=llm_planning,
                            )
                            _drain_planner_usage()
                        if replanned is not None:
                            self._sync_contract_with_plan(contract, plan)
                            emitter.emit_event(
                                AgentEventType.PLAN_UPDATED,
                                active_task_id,
                                phase=AgentPhase.PLANNING,
                                step_id=step.id,
                                payload=plan.to_ui_payload(),
                            )
                            if ledger is not None:
                                ledger.append_event("plan_replanned", {
                                    "version": plan.version,
                                    "failed_step": step.id,
                                    "steps": [s.id for s in plan.steps],
                                })
                            continue

                        status = "failed"
                        escalation_reason = step_result.escalation_reason or err_reason
                        break

            # Final state audit: verify artifacts on disk, policy/HITL invariants, and workspace diff
            uncompleted_titles = [
                s.title for s in (plan.steps if plan else [])
                if s.status not in (PlanStepStatus.DONE, PlanStepStatus.SKIPPED)
            ]
            unverified_steps = [
                s.title for s in (plan.steps if plan else [])
                if s.status == PlanStepStatus.DONE and s.audit_passed is False
            ]
            audit_contract = TaskContract(
                objective=clean_goal,
                domains=list(contract.domains),
                verified_facts=dict(contract.verified_facts),
                required_constraints=dict(contract.required_constraints),
            )
            audit_contract.milestones = uncompleted_titles + unverified_steps
            audit_contract.completed_milestones = []
            final_audit = self.auditor.verify_final_state(
                audit_contract,
                contract.verified_facts,
                needs_audio_audit=False,
                audio_verified=bool(
                    contract.verified_facts.get("audio_verified")
                    or contract.verified_facts.get("playback_verified")
                ),
                workspace_before=workspace_before,
                workspace_root=active_ws_root,
                external_verified=(
                    plan.is_complete() and not unverified_steps
                    if plan is not None
                    else False
                ),
                exclude_paths=ws_exclude,
            )

            if status not in ("blocked", "cancelled", "failed"):
                if plan is not None and plan.is_complete() and final_audit.get("status") == "complete":
                    status = "complete"
                else:
                    status = final_audit.get("status", "incomplete")
                    if status == "complete" and (plan is None or not plan.is_complete()):
                        status = "incomplete"

            overall_ok = (
                status == "complete"
                and final_audit.get("status") == "complete"
                and not needs_human_confirmation
            )

            final_text = self._synthesize_planned_summary(
                status=status,
                plan=plan,
                blackboard=blackboard,
                subagent_results=subagent_results,
                pending_action=pending_action,
                escalation_reason=escalation_reason,
                final_audit=final_audit,
            )

            verification_dict: Optional[Dict[str, Any]] = None
            verif_report: Any = None
            verification_repair_attempts = 0
            eff_max_repairs = max(0, int(max_verification_repairs))
            if verify_with_subagent and status not in ("blocked", "cancelled", "failed"):
                verifier = VerificationSubAgent(computer=self.computer, auditor=self.auditor)

                def _run_verifier() -> Any:
                    rep = verifier.verify(
                        task_id=active_task_id,
                        objective=clean_goal,
                        domains=list(contract.domains),
                        verified_facts=dict(contract.verified_facts),
                        tool_history=list(combined_tool_history),
                        blackboard=blackboard,
                        workspace_root=active_ws_root,
                        run_dir=active_run_dir,
                        visual_capture_fn=visual_capture_fn,
                        vlm_callable=active_vlm,
                        existing_screenshots=list(combined_screenshot_paths),
                        emitter=emitter,
                        ledger=ledger,
                        extra_verify_fn=verifier_extra_fn,
                        secret_canaries=verifier_secret_canaries,
                        final_text=final_text,
                    )
                    for sp in rep.screenshot_paths:
                        if sp and sp not in combined_screenshot_paths:
                            combined_screenshot_paths.append(sp)
                    return rep

                verif_report = _run_verifier()

                while not verif_report.passed:
                    if verification_repair_attempts >= eff_max_repairs:
                        break
                    if abort_event is not None and abort_event.is_set():
                        status = "cancelled"
                        overall_ok = False
                        break

                    failed_checks = [c for c in (verif_report.checks or []) if not c.passed]
                    # NEVER repair secret redaction audit violations
                    if any(
                        str(c.name or "").strip() == "secret_redaction_audit"
                        or str(c.name or "").strip().startswith("secret_redaction")
                        for c in failed_checks
                    ):
                        break

                    visual_repair_available = bool(
                        enable_visual_handoff
                        or visual_execute_fn is not None
                    )
                    actionable_failed = []
                    for chk in failed_checks:
                        chk_prefix = str(chk.name or "").split(":", 1)[0].strip()
                        if chk_prefix == "visual_screenshot_verification" and not visual_repair_available:
                            continue
                        if chk_prefix in self._ACTIONABLE_VERIFIER_CHECK_PREFIXES:
                            actionable_failed.append(chk)

                    if not actionable_failed:
                        break

                    verification_repair_attempts += 1
                    first_failed = actionable_failed[0]
                    needs_visual_repair = any(
                        str(c.name or "").split(":", 1)[0].strip() == "visual_screenshot_verification"
                        for c in actionable_failed
                    )
                    if needs_visual_repair:
                        repair_spec = active_registry.get("gui")
                        repair_exec_mode = "visual"
                    else:
                        inherited_role = "files"
                        if subagent_results and subagent_results[-1].subagent_role:
                            inherited_role = subagent_results[-1].subagent_role
                        elif plan is not None and plan.steps and plan.steps[-1].subagent_role:
                            inherited_role = plan.steps[-1].subagent_role
                        repair_spec = active_registry.get(inherited_role)
                        repair_exec_mode = "tool"

                    raw_failed_details = "; ".join(
                        f"{c.name}: {c.detail}" if c.detail else str(c.name)
                        for c in actionable_failed
                    )
                    safe_details = ActionParser.strip_emojis(
                        str(redact_secrets(raw_failed_details))
                    ).strip()[:600]
                    safe_goal = ActionParser.strip_emojis(
                        str(redact_secrets(clean_goal))
                    ).strip()[:300]
                    repair_title = _clean_title(f"Repair: {first_failed.name}", max_len=96)
                    repair_desc = (
                        f"Verification failed with the following discrepancy: {safe_details}. "
                        "Fix this exact issue on the existing artifact/window without redoing "
                        f"already-completed work. Original goal: {safe_goal}"
                    )
                    repair_step = PlanStep(
                        id=f"repair_{verification_repair_attempts}",
                        index=len(plan.steps) if plan is not None else 0,
                        title=repair_title,
                        description=repair_desc,
                        subagent_role=repair_spec.role,
                        subagent_name=repair_spec.name,
                        domain=repair_spec.primary_domain,
                        allowed_tools=list(repair_spec.allowed_tools),
                        verification_hint=f"Resolve verification check: {first_failed.name}",
                        depends_on=[plan.steps[-1].id] if (plan is not None and plan.steps) else [],
                        execution_mode=repair_exec_mode,
                    )

                    if plan is not None:
                        plan.steps.append(repair_step)
                        for idx_st, st_item in enumerate(plan.steps):
                            st_item.index = idx_st
                        plan.version += 1
                        self._sync_contract_with_plan(contract, plan)
                        emitter.emit_event(
                            AgentEventType.PLAN_UPDATED,
                            active_task_id,
                            phase=AgentPhase.PLANNING,
                            step_id=repair_step.id,
                            subagent_role=repair_step.subagent_role,
                            subagent_name=repair_step.subagent_name,
                            payload=plan.to_ui_payload(),
                        )
                    if ledger is not None:
                        ledger.append_event("verification_repair_started", {
                            "attempt": verification_repair_attempts,
                            "step_id": repair_step.id,
                            "subagent_role": repair_step.subagent_role,
                            "execution_mode": repair_step.execution_mode,
                            "failed_checks": [c.name for c in actionable_failed],
                        })

                    _refresh_active_window()
                    blackboard.active_window = env.active_window

                    if repair_step.execution_mode == "visual":
                        repair_result, repair_vis_res = self._execute_visual_plan_step(
                            repair_step,
                            task_id=active_task_id,
                            blackboard=blackboard,
                            emitter=emitter,
                            ledger=ledger,
                            active_run_dir=active_run_dir,
                            active_ws_root=active_ws_root,
                            active_policy=active_policy,
                            active_hook=active_hook,
                            visual_capture_fn=visual_capture_fn,
                            visual_execute_fn=visual_execute_fn,
                            active_vlm=active_vlm,
                            visual_grounding_mode=visual_grounding_mode,
                            visual_max_steps=visual_max_steps,
                            visual_verify_fn=visual_verify_fn,
                            visual_session_guard=visual_session_guard,
                            on_step=on_step,
                            metrics_collector=metrics,
                        )
                        for sp in (repair_vis_res.get("screenshot_paths") or []):
                            if sp and sp not in combined_screenshot_paths:
                                combined_screenshot_paths.append(sp)
                    else:
                        repair_result = runner.execute_step(
                            repair_step,
                            task_id=active_task_id,
                            blackboard=blackboard,
                            inference_fn=active_inference,
                            env_snapshot=env,
                            emitter=emitter,
                            human_hook=active_hook,
                            on_token=on_token,
                            on_step=on_step,
                            abort_event=abort_event,
                            ledger=ledger,
                            prefill_thought=prefill_thought,
                            metrics_collector=metrics,
                        )

                    subagent_results.append(repair_result)
                    combined_tool_history.extend(repair_result.tool_history)
                    if repair_result.messages:
                        traj_messages.extend(repair_result.messages)
                    total_steps_taken += repair_result.steps_taken
                    if repair_result.verified_facts:
                        contract.verified_facts.update(repair_result.verified_facts)

                    if plan is not None:
                        self._sync_contract_with_plan(contract, plan)
                        emitter.emit_event(
                            AgentEventType.PLAN_UPDATED,
                            active_task_id,
                            phase=(
                                AgentPhase.BLOCKED if repair_result.status == "blocked"
                                else AgentPhase.CANCELLED if repair_result.status == "cancelled"
                                else AgentPhase.EXECUTING
                            ),
                            step_id=repair_step.id,
                            subagent_role=repair_step.subagent_role,
                            subagent_name=repair_step.subagent_name,
                            payload=plan.to_ui_payload(),
                        )

                    if repair_result.status == "blocked":
                        status = "blocked"
                        overall_ok = False
                        needs_human_confirmation = repair_result.needs_human_confirmation
                        pending_action = repair_result.pending_action
                        escalation_reason = repair_result.escalation_reason
                        break
                    if repair_result.status == "cancelled":
                        status = "cancelled"
                        overall_ok = False
                        break

                    final_text = self._synthesize_planned_summary(
                        status=status,
                        plan=plan,
                        blackboard=blackboard,
                        subagent_results=subagent_results,
                        pending_action=pending_action,
                        escalation_reason=escalation_reason,
                        final_audit=final_audit,
                    )
                    verif_report = _run_verifier()

                verification_dict = verif_report.to_dict()
                if status in ("blocked", "cancelled"):
                    overall_ok = False
                elif not verif_report.passed:
                    status = "verification_failed"
                    overall_ok = False
                    fail_detail = verif_report.summary
                    escalation_reason = (
                        f"{escalation_reason}; {fail_detail}"
                        if escalation_reason
                        else fail_detail
                    )
                    final_text = (
                        f"{final_text}\nVerification failed: {fail_detail}".strip()
                        if final_text
                        else f"Verification failed: {fail_detail}"
                    )
                else:
                    status = "complete"
                    overall_ok = not needs_human_confirmation

            if (
                active_memory is not None
                and verif_report is not None
                and verif_report.passed is True
                and status == "complete"
                and isinstance(final_audit, dict)
                and final_audit.get("integrity") == "clean"
            ):
                primary_capability = "workspace"
                for sr in subagent_results:
                    if sr.subagent_role:
                        primary_capability = str(sr.subagent_role)
                        break
                else:
                    if plan is not None and plan.steps and plan.steps[0].subagent_role:
                        primary_capability = str(plan.steps[0].subagent_role)
                    elif contract.domains:
                        primary_capability = str(contract.domains[0])
                try:
                    active_memory.record_success(
                        objective=clean_goal,
                        capability=primary_capability,
                        tool_history=list(combined_tool_history),
                    )
                except Exception as exc:
                    logger.debug("Episodic memory record_success skipped due to error: %s", exc)

            terminal_phase = (
                AgentPhase.COMPLETED if status == "complete"
                else AgentPhase.BLOCKED if status == "blocked"
                else AgentPhase.CANCELLED if status == "cancelled"
                else AgentPhase.FAILED
            )
            emitter.emit_event(
                AgentEventType.PHASE_CHANGED,
                active_task_id,
                phase=terminal_phase,
                payload={"phase": terminal_phase.value, "status": status},
            )
            emitter.emit_event(
                AgentEventType.TASK_FINISHED,
                active_task_id,
                phase=terminal_phase,
                payload={
                    "status": status,
                    "success": overall_ok,
                    "steps_taken": total_steps_taken,
                    "plan_version": plan.version if plan else 1,
                    "final_text": final_text,
                },
            )

            all_actions = [
                act
                for entry in combined_tool_history
                for act in (entry.get("actions_executed") or [])
            ]
            result: Dict[str, Any] = {
                "success": overall_ok,
                "status": status,
                "final_text": final_text,
                "final_response": final_text,
                "steps_taken": total_steps_taken,
                "steps": total_steps_taken,
                "tool_history": combined_tool_history,
                "actions_executed": all_actions,
                "screenshot_paths": list(combined_screenshot_paths),
                "verified_facts": dict(contract.verified_facts),
                "contract": contract,
                "plan": plan.to_dict() if plan is not None else None,
                "subagent_results": [r.to_dict() for r in subagent_results],
                "blackboard": blackboard.to_dict(),
                "final_audit": final_audit,
                "verification": verification_dict,
                "verification_repair_attempts": verification_repair_attempts,
                "needs_human_confirmation": needs_human_confirmation,
                "pending_action": pending_action,
                "escalation_reason": escalation_reason,
                "run_id": ledger.run_id if ledger is not None else active_task_id,
                "ledger_path": str(ledger.report_path) if ledger is not None else None,
                "report_path": str(ledger.report_path) if ledger is not None else None,
            }

            if ledger is not None:
                ledger.append_event("task_finished", {
                    "task_id": active_task_id,
                    "status": status,
                    "success": overall_ok,
                    "steps_taken": total_steps_taken,
                    "final_audit": final_audit,
                    "escalation_reason": escalation_reason,
                })
                ledger.write_report(result)
                ledger_written = True
                planned_roles = " ".join(
                    str(sr.subagent_role) for sr in subagent_results if getattr(sr, "subagent_role", None)
                ) or (
                    " ".join(str(s.subagent_role) for s in plan.steps if getattr(s, "subagent_role", None))
                    if plan is not None
                    else ""
                )
                used_tools = [
                    str(entry.get("tool") or "")
                    for entry in combined_tool_history
                    if entry.get("tool")
                ]
                resolved_category = classify_task_category(
                    role=planned_roles,
                    task_text=clean_goal,
                    tools_used=used_tools,
                )
                verified_pass = (
                    bool(overall_ok and verif_report.passed)
                    if verif_report is not None
                    else bool(overall_ok)
                )
                failure_reason = self._resolve_failure_reason(
                    overall_ok=overall_ok,
                    status=status,
                    schema_parse_errors=metrics.tools["schema_parse_errors"],
                    tool_errors=metrics.tools["tool_errors"],
                    escalation_reason=escalation_reason,
                    verif_report=verif_report,
                    final_audit=final_audit,
                )
                if final_text:
                    traj_messages.append({"role": "assistant", "content": final_text})
                metrics.finalize(
                    completed=overall_ok,
                    verified_pass=verified_pass,
                    failure_reason=failure_reason,
                    wall_clock_sec=time.monotonic() - t_run_start,
                    category=resolved_category,
                )
                self._flush_telemetry(
                    ledger,
                    metrics if own_metrics else None,
                    trajectory,
                    traj_messages,
                    {
                        "verified_pass": verified_pass,
                        "status": status,
                        "category": resolved_category,
                        "failure_reason": failure_reason,
                        "loop_depth": 1,
                    },
                )
                telemetry_flushed = True
            return result
        except BaseException as exc:
            run_error = str(exc)
            raise
        finally:
            if ledger is not None and not ledger_written:
                fallback = {
                    "success": False,
                    "status": "blocked" if needs_human_confirmation else "failed",
                    "error": run_error or "Planned run terminated unexpectedly",
                    "steps_taken": total_steps_taken,
                    "tool_history": combined_tool_history,
                    "plan": plan.to_dict() if plan is not None else None,
                    "subagent_results": [r.to_dict() for r in subagent_results],
                    "blackboard": blackboard.to_dict(),
                    "needs_human_confirmation": needs_human_confirmation,
                    "pending_action": pending_action,
                    "escalation_reason": escalation_reason,
                    "run_id": ledger.run_id,
                    "ledger_path": str(ledger.report_path),
                }
                try:
                    ledger.append_event("task_aborted_or_failed", {"error": fallback["error"]})
                    ledger.write_report(fallback)
                except Exception:
                    pass
            if ledger is not None and not telemetry_flushed:
                used_tools = [
                    str(entry.get("tool") or "")
                    for entry in combined_tool_history
                    if entry.get("tool")
                ]
                resolved_category = classify_task_category(
                    task_text=clean_goal,
                    tools_used=used_tools,
                )
                failure_reason = self._resolve_failure_reason(
                    overall_ok=False,
                    status="blocked" if needs_human_confirmation else "failed",
                    schema_parse_errors=metrics.tools["schema_parse_errors"],
                    tool_errors=metrics.tools["tool_errors"],
                    escalation_reason=escalation_reason,
                    run_error=run_error,
                )
                metrics.finalize(
                    completed=False,
                    verified_pass=False,
                    failure_reason=failure_reason,
                    wall_clock_sec=time.monotonic() - t_run_start,
                    category=resolved_category,
                )
                self._flush_telemetry(
                    ledger,
                    metrics if own_metrics else None,
                    trajectory,
                    traj_messages,
                    {
                        "verified_pass": False,
                        "status": fallback["status"],
                        "category": resolved_category,
                        "failure_reason": failure_reason,
                        "loop_depth": 1,
                    },
                )

    @staticmethod
    def _format_tool_output(output: Any, max_chars: int = 1200) -> str:
        """Formats tool return values into a concise string for observation feedback."""
        if output is None:
            return "Action executed successfully with no output."
        if isinstance(output, dict):
            # Never emit raw image binary strings into text prompt tokens
            clean_dict = {k: v for k, v in output.items() if k not in ("base64_image", "image_base64", "raw_image")}
            if "summary" in clean_dict:
                return str(clean_dict["summary"])[:max_chars]
            if "path" in clean_dict and "metadata" in clean_dict:
                return f"Captured screenshot saved to {clean_dict['path']}"
            if "latest" in clean_dict:
                files = clean_dict.get("files", [])
                files_str = "\n".join(files[:5])
                return f"Found {clean_dict.get('count', len(files))} matching file(s):\n{files_str}"[:max_chars]
            if "results" in clean_dict:
                res_list = clean_dict.get("results", [])
                formatted = []
                for r in res_list[:4]:
                    formatted.append(f"- {r.get('title', '')}: {r.get('snippet', '')}")
                return "\n".join(formatted)[:max_chars]
            if "stdout" in clean_dict and clean_dict["stdout"]:
                return str(clean_dict["stdout"])[:max_chars]
            if "message" in clean_dict:
                return str(clean_dict["message"])[:max_chars]
            import json as _json
            return _json.dumps(clean_dict)[:max_chars]
        return str(output)[:max_chars]

    _XML_VISUAL_TOOL_MAP: Dict[str, str] = {
        "click_element": "click_element",
        "double_click_element": "double_click_element",
        "type_into_element": "type_into_element",
        "click": "click",
        "double_click": "double_click",
        "right_click": "right_click",
        "move": "move",
        "scroll": "scroll",
        "drag": "drag",
        "type_text": "type",
        "type": "type",
        "press_key": "press",
        "press": "press",
        "hotkey": "hotkey",
        "open_app": "open",
        "open": "open",
        "wait": "wait",
        "done": "done",
        "fail": "fail",
    }

    _XML_STRING_KEYS = frozenset({
        "text", "app_name", "app", "name", "key", "target",
        "element_label", "label", "reason", "message", "button",
    })
    _XML_BOOL_KEYS = frozenset({"enter", "shift", "ctrl", "alt"})
    _XML_INT_KEYS = frozenset({
        "id", "element_id", "x", "y", "to_x", "to_y", "from_x", "from_y", "clicks", "amount",
    })
    _XML_NUM_KEYS = frozenset({"seconds", "duration"})
    _XML_PLACEHOLDER_NAMES = frozenset({"...", "tool_name", "function_name", "name"})

    @classmethod
    def _coerce_xml_visual_param(cls, key: str, raw_val: str) -> Any:
        """Coerces an XML <parameter=KEY>VAL</parameter> string into a typed Python literal."""
        k = key.strip().lower()
        val = raw_val.strip()
        if k in cls._XML_STRING_KEYS:
            return val
        if k in cls._XML_BOOL_KEYS:
            low = val.lower()
            if low in ("true", "1", "yes"):
                return True
            if low in ("false", "0", "no"):
                return False
            return val
        if k in cls._XML_INT_KEYS:
            if re.fullmatch(r"-?\d+", val):
                return int(val)
            if re.fullmatch(r"-?\d+\.\d+", val):
                return int(float(val))
            return val
        if k in cls._XML_NUM_KEYS:
            if re.fullmatch(r"-?\d+", val):
                return int(val)
            if re.fullmatch(r"-?\d+\.\d+", val):
                return float(val)
            return val
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if re.fullmatch(r"-?\d+", val):
            return int(val)
        if re.fullmatch(r"-?\d+\.\d+", val):
            return float(val)
        return val

    @classmethod
    def _format_xml_visual_call(cls, fn_name: str, params: Dict[str, Any]) -> Optional[str]:
        """Converts a parsed XML visual tool call into a canonical `agent.<fn>(...)` Python call string."""
        raw_fn = fn_name.strip()
        for prefix in ("agent.", "computer."):
            if raw_fn.startswith(prefix):
                raw_fn = raw_fn[len(prefix):]
        norm_fn = raw_fn.lower().replace("-", "_")
        if not norm_fn or norm_fn in cls._XML_PLACEHOLDER_NAMES:
            return None
        mapped = cls._XML_VISUAL_TOOL_MAP.get(norm_fn, norm_fn)
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", mapped):
            return None

        if mapped == "done":
            return "agent.done()"
        if mapped == "fail":
            reason = params.get("reason", params.get("message"))
            return f"agent.fail({repr(str(reason))})" if reason is not None else "agent.fail()"
        if mapped in ("click_element", "double_click_element"):
            elem_id = params.get("id", params.get("element_id"))
            if elem_id is None:
                return f"agent.{mapped}()"
            return f"agent.{mapped}({repr(elem_id)})"
        if mapped == "type_into_element":
            elem_id = params.get("id", params.get("element_id"))
            text = str(params.get("text", ""))
            args_parts: List[str] = []
            if elem_id is not None:
                args_parts.append(repr(elem_id))
            args_parts.append(repr(text))
            if "enter" in params:
                args_parts.append(f"enter={repr(bool(params['enter']))}")
            return f"agent.type_into_element({', '.join(args_parts)})"
        if mapped in ("click", "double_click", "right_click", "move"):
            target = params.get("target", params.get("element_label", params.get("label")))
            if target is not None and ("x" not in params or "y" not in params):
                return f"agent.{mapped}({repr(str(target))})"
            if "x" in params and "y" in params:
                parts = [repr(params["x"]), repr(params["y"])]
                if "button" in params and mapped == "click":
                    parts.append(f"button={repr(str(params['button']))}")
                return f"agent.{mapped}({', '.join(parts)})"
            if target is not None:
                return f"agent.{mapped}({repr(str(target))})"
            return f"agent.{mapped}()"
        if mapped == "type":
            text = str(params.get("text", ""))
            if "enter" in params:
                return f"agent.type({repr(text)}, enter={repr(bool(params['enter']))})"
            return f"agent.type({repr(text)})"
        if mapped == "press":
            key = str(params.get("key", ""))
            return f"agent.press({repr(key)})"
        if mapped == "open":
            app = str(params.get("app_name", params.get("app", params.get("name", ""))))
            return f"agent.open({repr(app)})"
        if mapped == "hotkey":
            raw_keys = params.get("keys", "")
            keys_list: List[str] = []
            if isinstance(raw_keys, list):
                keys_list = [str(k).strip() for k in raw_keys if str(k).strip()]
            else:
                rk_str = str(raw_keys).strip()
                if rk_str.startswith("[") and rk_str.endswith("]"):
                    try:
                        parsed_k = ast.literal_eval(rk_str)
                        if isinstance(parsed_k, (list, tuple)):
                            keys_list = [str(k).strip() for k in parsed_k if str(k).strip()]
                    except Exception:
                        pass
                if not keys_list and rk_str:
                    sep = "+" if "+" in rk_str else ","
                    keys_list = [k.strip() for k in rk_str.split(sep) if k.strip()]
            if keys_list:
                return f"agent.hotkey({', '.join(repr(k) for k in keys_list)})"
            return "agent.hotkey()"
        if mapped == "scroll":
            clicks = params.get("clicks", params.get("amount"))
            parts = [repr(clicks)] if clicks is not None else []
            if "x" in params:
                parts.append(f"x={repr(params['x'])}")
            if "y" in params:
                parts.append(f"y={repr(params['y'])}")
            return f"agent.scroll({', '.join(parts)})"
        if mapped == "drag":
            if all(k in params for k in ("from_x", "from_y", "to_x", "to_y")):
                return (
                    f"agent.drag({repr(params['from_x'])}, {repr(params['from_y'])}, "
                    f"{repr(params['to_x'])}, {repr(params['to_y'])})"
                )
            tx = params.get("to_x", params.get("x"))
            ty = params.get("to_y", params.get("y"))
            if tx is not None and ty is not None:
                return f"agent.drag({repr(tx)}, {repr(ty)})"
            return "agent.drag()"
        if mapped == "wait":
            secs = params.get("seconds", params.get("duration", 1))
            return f"agent.wait({repr(secs)})"

        # Fallback for any other valid identifier
        kw_parts = [f"{k}={repr(v)}" for k, v in params.items() if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", k)]
        return f"agent.{mapped}({', '.join(kw_parts)})"

    @classmethod
    def _extract_xml_visual_actions(cls, raw_text: str) -> List[str]:
        """Parses native `<tool_call><function=NAME>...</tool_call>` blocks into canonical `agent.*` calls."""
        if not raw_text or "<tool_call>" not in raw_text:
            return []
        search_text = cls.strip_reasoning_tags(raw_text)
        if "<tool_call>" not in search_text:
            search_text = raw_text

        results: List[str] = []
        param_re = re.compile(
            r"<parameter=([a-zA-Z0-9_.\-]+)>([\s\S]*?)(?:</parameter>|</\1>|(?=<parameter=)|</function>|</tool_call>|$)"
        )
        for tc_match in re.finditer(r"<tool_call>([\s\S]*?)(?:</tool_call>|$)", search_text):
            block = tc_match.group(1)
            fn_match = re.search(r"<function=([a-zA-Z0-9_.\-]+)\s*/?>", block)
            if not fn_match:
                continue
            fn_name = fn_match.group(1).strip()
            params: Dict[str, Any] = {}
            for pm in param_re.finditer(block[fn_match.end():]):
                p_key = pm.group(1).strip()
                p_val = pm.group(2)
                params[p_key] = cls._coerce_xml_visual_param(p_key, p_val)
            formatted = cls._format_xml_visual_call(fn_name, params)
            if formatted:
                results.append(formatted)
        return results

    @classmethod
    def _extract_visual_actions(cls, raw_text: str) -> List[str]:
        """
        Extracts ordered atomic GUI action strings from VLM output.
        Parses native `<tool_call>` XML blocks FIRST (converting to canonical `agent.*` calls),
        falling back to fenced python blocks, XML `<action>` blocks, and unfenced `agent.*` lines.
        Prioritizes non-terminal actions over premature `agent.done()` / `agent.fail()`.
        """
        # 0. Native unified <tool_call> XML blocks (highest priority)
        xml_actions = cls._extract_xml_visual_actions(raw_text)
        if xml_actions:
            non_terminal = [c for c in xml_actions if not c.startswith(("agent.done", "agent.fail"))]
            terminal = [c for c in xml_actions if c.startswith(("agent.done", "agent.fail"))]
            return non_terminal + terminal

        candidates: List[str] = []

        # 1. Fenced code blocks
        for block in re.findall(r"```(?:python)?\s*([\s\S]*?)```", raw_text):
            for ln in block.splitlines():
                s = ln.strip()
                if s.startswith(("agent.", "computer.")) and "(" in s:
                    candidates.append(s)

        # 2. XML <action> blocks
        if not candidates:
            for block in re.findall(r"<action>([\s\S]*?)(?:</action>|$)", raw_text):
                for ln in block.splitlines():
                    s = ln.strip()
                    if s:
                        candidates.append(s)

        # 3. Unfenced agent.* / computer.* / shorthand done() lines
        if not candidates:
            for ln in raw_text.splitlines():
                s = re.sub(r"^(?:[-*•]\s+|\d+\.\s+)", "", ln.strip()).strip()
                if re.match(r"^(?:agent|computer)\.[a-zA-Z0-9_]+\([\s\S]*\)\s*$", s):
                    candidates.append(s)
                elif s in ("done()", "DONE"):
                    candidates.append("agent.done()")

        if not candidates:
            return []

        # Strip trailing inline comments outside quotes cleanly
        cleaned: List[str] = []
        for c in candidates:
            c_no_semi = re.sub(r"\s+#[^'\"]*$", "", c).rstrip(";").strip()
            if c_no_semi:
                cleaned.append(c_no_semi)

        if not cleaned:
            return []

        non_terminal = [c for c in cleaned if not c.startswith(("agent.done", "agent.fail"))]
        terminal = [c for c in cleaned if c.startswith(("agent.done", "agent.fail"))]
        return non_terminal + terminal

    @classmethod
    def _extract_visual_action(cls, raw_text: str) -> Optional[str]:
        """Extracts the single highest-priority atomic GUI action string from VLM output."""
        actions = cls._extract_visual_actions(raw_text)
        return actions[0] if actions else None

    @staticmethod
    def _next_unfocused_field_hint(win_low: str, outcomes: List[str]) -> str:
        """Returns the recommended [Input] field label to click next for unfocused multi-field forms."""
        joined = "\n".join(outcomes).lower()
        if win_low == "calendar":
            if "set calendar title:" not in joined:
                return "[Event Title Input]"
            if "set calendar date:" not in joined:
                return "[Date Input]"
            if "set calendar time:" not in joined:
                return "[Time Input]"
            if "set calendar duration:" not in joined:
                return "[Duration Input]"
            return "[Event Title Input]"
        if win_low == "editor":
            if "set editor filename:" not in joined:
                return "[Filename Input]"
            return "[Text Area]"
        if win_low == "presentation":
            if "set presentation title:" not in joined:
                return "[Title Input]"
            return "[Add Slide Button]"
        if win_low == "mail":
            if "set recipient:" not in joined:
                return "[To Input]"
            if "set subject:" not in joined:
                return "[Subject Input]"
            return "[Body Input]"
        return "[Input]"

    @staticmethod
    def _is_multi_field_form_unfocused(win_low: str, prev_actions: List[str], outcomes: List[str]) -> bool:
        """Tracks whether a multi-field form (Calendar, Editor, Mail) currently has [Focused Field]: none."""
        if win_low not in ("calendar", "editor", "mail"):
            return False
        focused = False
        for act, out in zip(prev_actions, outcomes):
            act_low = act.strip().lower()
            out_low = out.strip().lower()
            if act_low.startswith("agent.open(") or out_low.startswith("opened "):
                focused = False
            elif out_low.startswith("focused "):
                focused = True
            elif out_low.startswith(("set calendar ", "set editor filename:")):
                focused = False
            elif "no field focused" in out_low or out_low.startswith("error: click "):
                focused = False
        return not focused

    @staticmethod
    def _visual_focus_contexts(
        prev_actions: List[str],
        outcomes: List[str],
        current_win_low: str = "",
    ) -> Tuple[List[Tuple[str, str]], Tuple[str, str]]:
        """Tracks (window_hint, focused_field) at each prior visual action and at the current turn."""
        cur_win = ""
        cur_field = ""
        per_action: List[Tuple[str, str]] = []
        for idx, act in enumerate(prev_actions):
            out = outcomes[idx] if idx < len(outcomes) else ""
            act_low = act.strip().lower()
            out_low = out.strip().lower()
            m_open = re.match(r"^agent\.open\(\s*[\"']([^\"']+)[\"']\s*\)$", act.strip())
            if m_open:
                cur_win = m_open.group(1).strip().lower()
                cur_field = ""
            per_action.append((cur_win, cur_field))
            if out_low.startswith("opened "):
                cur_win = out_low[len("opened "):].strip()
                cur_field = ""
            elif out_low.startswith("focused "):
                cur_field = out_low
            elif out_low.startswith(("set calendar ", "set editor filename:")):
                cur_field = ""
        eff_win = current_win_low or cur_win
        return per_action, (eff_win, cur_field)

    @staticmethod
    def _validate_visual_action(
        action_str: str,
        instruction: str,
        prev_actions: List[str],
        outcomes: List[str],
        window_title: str = "",
        grounding_mode: str = "coordinates",
        verified_facts: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Guards compact VLMs against known failure modes (OSWorld-V2 / LFM3 learnings):
        - unsupported agent.<unknown>() methods (e.g. agent.search)
        - empty agent.open() or re-opening the already active window
        - typing/pressing shortcuts on Desktop before opening an app
        - numeric coordinate click when grounding_mode='element' requires a visible [Label]
        - hallucinated CSS selectors inside agent.click(...)
        - typing widget names ('Search Bar', 'browser_search') instead of actual content
        - repeat loops (both zero-change repeats and >=4 consecutive identical clicks)
        - premature agent.done() before minimum task requirements
        Returns a corrective reflection hint if invalid, or None if valid.
        """
        low_act = action_str.strip().lower()
        low_goal = instruction.lower()
        win_low = (window_title or "").strip().lower()

        # 0. Method whitelist for agent.*
        m_method = re.match(r"^agent\.([a-zA-Z0-9_]+)\(", action_str.strip())
        allowed_methods = {
            "open", "click", "double_click", "right_click", "move",
            "click_element", "double_click_element", "type_into_element",
            "type", "press", "press_key", "key", "hotkey", "scroll", "drag", "wait", "done", "fail"
        }
        if m_method and m_method.group(1) not in allowed_methods:
            bad = m_method.group(1)
            return (
                f"'agent.{bad}()' does not exist. Use ONLY agent.open, agent.click, agent.type, "
                "agent.press, agent.hotkey, agent.wait, or agent.done. To search or enter text, open the app and call agent.type('query', enter=True)."
            )

        norm_cur = re.sub(r"\s+", "", low_act)
        prev_norm = [re.sub(r"\s+", "", pa.lower()) for pa in prev_actions]

        # 1. Empty agent.open() or re-opening an already-active/already-opened app
        if re.match(r"^agent\.open\(\s*[\"']?\s*[\"']?\s*\)$", low_act):
            return "agent.open() was called with an empty app name. Pass the exact app name (e.g. 'Clock', 'Spotify', 'Browser') or click an existing UI button."
        m_open = re.match(r"^agent\.open\(\s*[\"']([^\"']+)[\"']\s*\)$", action_str.strip())
        if m_open:
            req_app = m_open.group(1).strip().lower()
            if req_app == "desktop":
                return "Desktop is already open — open the target app directly (e.g., agent.open('Game')) or click its icon."
            if req_app.startswith("[") or "button" in req_app:
                return f"'{m_open.group(1)}' is a UI button, not an app. Use agent.click('{m_open.group(1)}') instead of agent.open()."
            if norm_cur in prev_norm:
                return f"You already ran {action_str} earlier! Do NOT re-open it — inspect the screen and perform the NEXT step, or call agent.done() if the task is finished."
            if win_low and win_low != "desktop":
                if req_app == win_low or (req_app in win_low) or (req_app in ("text editor", "editor") and win_low == "editor"):
                    return f"'{window_title}' is ALREADY the Active Window. Do NOT call agent.open('{m_open.group(1)}') again; interact with its controls or call agent.done()."

        # 1a. Guard consecutive Add Slide Button clicks without typing slide content in between
        if low_act.startswith("agent.click(") and ("add slide" in low_act or "new slide" in low_act):
            last_add_idx: Optional[int] = None
            for idx in range(len(prev_norm) - 1, -1, -1):
                if prev_norm[idx].startswith("agent.click(") and ("addslide" in prev_norm[idx] or "newslide" in prev_norm[idx]):
                    last_add_idx = idx
                    break
            if last_add_idx is not None and not any(pa.startswith("agent.type(") for pa in prev_norm[last_add_idx + 1:]):
                return (
                    "You already clicked Add Slide Button and no slide text was typed yet! "
                    "Call agent.type('...') with the slide content before clicking Add Slide Button again."
                )

        # 1b. Do not type before any application is open, or into unfocused multi-field forms
        if (not win_low or win_low == "desktop") and (
            low_act.startswith("agent.type(") or low_act.startswith("agent.press(") or low_act.startswith("agent.hotkey(")
        ):
            return "No app window is open yet (Active Window: Desktop). Call agent.open('AppName') or click a desktop icon FIRST."
        if low_act.startswith("agent.type(") and FridayAgentLoop._is_multi_field_form_unfocused(win_low, prev_actions, outcomes):
            next_fld = FridayAgentLoop._next_unfocused_field_hint(win_low, outcomes)
            return (
                f"No field is focused in {window_title} ([Focused Field]: none). "
                f"Output ONLY agent.click('{next_fld}') first to focus the input field before typing."
            )

        # 2. Hallucinated CSS selectors or coordinate click in element-label mode
        if ("click(" in low_act) and any(tok in low_act for tok in ("[role=", "button[", "div[", "input[", "queryselector")):
            return "Do NOT invent CSS selectors. Pass the exact visible [Button Label] string or integer (x, y) coordinates."
        if grounding_mode == "element" and re.match(r"^agent\.(?:double_)?click\(\s*\d+\s*,\s*\d+", low_act):
            return "Do NOT use numeric coordinates here. Click by passing the EXACT visible label text inside brackets, e.g. agent.click('Save Event Button') or agent.click('Downloads Button')."

        # 3. Widget-name hallucination inside agent.type(...)
        m_type = re.match(r"^agent\.type\(\s*[\"']([^\"']+)[\"']\s*(?:,|\))", action_str.strip())
        if m_type:
            typed_first = m_type.group(1).strip().lower()
            placeholder_widgets = {
                "search bar", "search input", "search box", "browser_search",
                "url bar", "address bar", "input field", "text box", "text area",
            }
            if (
                (typed_first in placeholder_widgets and typed_first not in low_goal)
                or typed_first.endswith(" button")
                or typed_first.startswith("[")
            ):
                return (
                    f"Do NOT type the UI label '{m_type.group(1)}'. "
                    "Use agent.click(...) to click a button, or call agent.type(...) with only the actual content requested by the user."
                )

            vf = verified_facts or {}
            pres_title_val = str(vf.get("pres_title") or "").strip()
            pres_title_is_set = bool(vf.get("pres_title_set"))
            if not pres_title_is_set:
                for o in outcomes:
                    if o.strip().lower().startswith("set presentation title:"):
                        pres_title_is_set = True
                        pres_title_val = o.split(":", 1)[1].strip()
            last_out_low = outcomes[-1].strip().lower() if outcomes else ""
            focused_low = str(vf.get("focused_field", "")).strip().lower()
            slide_input_focused = (
                win_low == "presentation"
                and focused_low != "pres_title"
                and "title" not in focused_low
                and (
                    "slide content input" in last_out_low
                    or "focused new slide" in last_out_low
                    or focused_low in ("pres_slide", "slide", "slide_content", "slide_input")
                )
            )
            if (
                pres_title_is_set
                and pres_title_val
                and slide_input_focused
                and typed_first == pres_title_val.lower()
            ):
                return (
                    f"'{pres_title_val}' is already set as the Presentation Title! "
                    "Do NOT type the title into a slide — type the actual slide content requested in Current Subtask."
                )
            if slide_input_focused:
                existing_slides = {
                    str(s).strip().lower()
                    for s in (vf.get("slide_contents") or [])
                    if str(s).strip()
                }
                for o in outcomes:
                    o_s = o.strip()
                    if o_s.lower().startswith("added slide ") and ":" in o_s:
                        s_body = o_s.split(":", 1)[1].strip().lower()
                        if s_body:
                            existing_slides.add(s_body)
                if typed_first in existing_slides:
                    return "That slide text was already added — check Current Subtask and type the NEXT slide's text."

        # 4. Repeat & duplicate-type loop detection:
        #    (a) never re-type exact same text in the same window/field without focusing a new field
        #    (b) identical action >=2 times with unchanged/already-completed outcome
        #    (c) identical action >=4 consecutive times regardless of counter outcome
        if low_act.startswith("agent.type(") and norm_cur in prev_norm:
            prev_idx = len(prev_norm) - 1 - prev_norm[::-1].index(norm_cur)
            prev_out = outcomes[prev_idx] if prev_idx < len(outcomes) else ""
            per_act_ctx, cur_ctx = FridayAgentLoop._visual_focus_contexts(prev_actions, outcomes, win_low)
            prev_ctx = per_act_ctx[prev_idx] if prev_idx < len(per_act_ctx) else ("", "")
            just_focused = bool(outcomes) and outcomes[-1].strip().lower().startswith("focused ")
            allow_retype = (
                prev_out.lower().startswith("error:")
                or prev_ctx != cur_ctx
                or just_focused
            )
            if not allow_retype:
                save_hint = (
                    "set filename or click Save if unsaved, "
                    if ("save" in low_goal or "draft" in low_goal or "calendar" in low_goal)
                    else ""
                )
                return (
                    f"You already executed '{action_str}' earlier! Do NOT re-type the same text. "
                    f"Inspect the screen: {save_hint}click any remaining action button (e.g. Play / Start) or call agent.done() if complete."
                )
        if (
            low_act.startswith("agent.click(")
            and norm_cur in prev_norm
            and "add slide" not in low_act
            and "new slide" not in low_act
        ):
            prev_idx = len(prev_norm) - 1 - prev_norm[::-1].index(norm_cur)
            prev_out = outcomes[prev_idx] if prev_idx < len(outcomes) else ""
            if prev_out.lower().startswith(("navigated to ", "already on ", "focused ")):
                return (
                    f"You already ran '{action_str}' ({prev_out}). "
                    "Do NOT repeat it — type the next requested text or click the next button (e.g. Save / Play / Done)."
                )
        if prev_actions and prev_norm[-1] == norm_cur and outcomes:
            if len(outcomes) >= 2 and outcomes[-1] == outcomes[-2]:
                return (
                    f"Repeating '{action_str}' produced the same result ('{outcomes[-1]}'). "
                    "That step is already done — take the NEXT required step (e.g. Save/Play/Start/agent.done())."
                )
            if outcomes[-1].lower().startswith(("navigated to ", "focused ", "opened ")):
                return (
                    f"You already ran '{action_str}' ({outcomes[-1]}). "
                    "Move on to the NEXT step (for example type text, create folder, or click Save)."
                )
        consecutive_same = 0
        for pn in reversed(prev_norm):
            if pn == norm_cur:
                consecutive_same += 1
            else:
                break
        if consecutive_same >= 4:
            return (
                f"You repeated '{action_str}' {consecutive_same} times in a row (last result: '{outcomes[-1] if outcomes else ''}'). "
                "That repeated phase is complete — proceed immediately to the next distinct action (such as Save / Submit / Start / Done)."
            )

        # 5. Premature agent.done() guards (before any action, right after Verification failed, or incomplete Presentation/Calendar)
        if low_act.startswith("agent.done"):
            if not prev_actions:
                return "You called agent.done() before taking any action. Start executing the task now."
            last_out_low = outcomes[-1].strip().lower() if outcomes else ""
            if last_out_low.startswith("verification failed:"):
                return "Do NOT call agent.done() yet — type content into the focused field or complete remaining milestones first."
            if win_low in ("presentation", "calendar"):
                joined_out = "\n".join(outcomes).lower()
                if last_out_low.startswith("focused "):
                    return "Do NOT call agent.done() yet — type content into the focused field or complete remaining milestones first."
                if win_low == "presentation":
                    m_req_slides = re.search(r"\b(\d+)\s*-?\s*slides?\b", low_goal)
                    req_slides = int(m_req_slides.group(1)) if m_req_slides else 0
                    added_slides = len(re.findall(r"^added slide \d+:", joined_out, re.MULTILINE))
                    if added_slides > 0 and (not req_slides or added_slides >= req_slides) and "saved " not in joined_out:
                        return "Presentation has slides but is NOT saved yet — click '[Save to Desktop Button]' before calling agent.done()."
                    if "saved " not in joined_out or (req_slides and added_slides < req_slides):
                        return "Do NOT call agent.done() yet — type content into the focused field or complete remaining milestones first."
                elif win_low == "calendar" and "saved calendar event" not in joined_out:
                    return "Do NOT call agent.done() yet — type content into the focused field or complete remaining milestones first."

        return None

    def _call_openai_vision(
        self,
        messages: List[Dict[str, Any]],
        endpoint_url: str = "http://127.0.0.1:18089/v1/chat/completions",
        model: str = "lfm3-omni-2b",
        max_tokens: int = 384,
        temperature: float = 0.0,
        timeout: float = 90.0
    ) -> str:
        """Calls an OpenAI-compatible multimodal chat completions endpoint (e.g. llama-server)."""
        self._last_vision_usage = None
        eff_max_tokens = max(int(max_tokens), 512) if is_thinking_enabled() else int(max_tokens)
        payload = json.dumps({
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": eff_max_tokens
        }).encode("utf-8")
        req = urllib.request.Request(
            endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        self._last_vision_usage = extract_response_usage(data)
        choices = data.get("choices") or [] if isinstance(data, dict) else []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "").strip()
        reasoning_content = str(msg.get("reasoning_content") or "").strip()
        if reasoning_content and "<think>" not in content.lower() and "</think>" not in content.lower():
            return f"<think>\n{reasoning_content}\n</think>\n{content}".strip()
        return content

    def _default_visual_capture(self) -> Tuple[str, str, int, int]:
        """Captures scaled base64 screenshot and active window title from FridayComputer."""
        b64, meta = self.computer.screenshot(return_format="base64")
        win_info = self.computer.os.get_active_window()
        title = win_info.get("title", "Unknown") if isinstance(win_info, dict) else "Unknown"
        w = (meta or {}).get("scaled_width", 1024)
        h = (meta or {}).get("scaled_height", 576)
        return b64, title, int(w), int(h)

    def _default_visual_execute(
        self,
        action_str: str,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Executes a single visual GUI action string via ActionParser/FridayComputer."""
        res = self.parser.execute_text(
            f"```python\n{action_str}\n```",
            safety_policy=safety_policy if safety_policy is not None else self.safety_policy,
            human_hook=human_hook if human_hook is not None else self.human_hook,
            context=context,
        )
        out_txt = self._format_tool_output(res.output, max_chars=400)
        if res.error:
            return False, f"Error: {res.error}"
        if isinstance(res.output, dict) and res.output.get("success") is False:
            return False, res.output.get("error") or out_txt
        return bool(res.success), out_txt

    @staticmethod
    def _normalize_verify_result(raw_verif: Any) -> Tuple[bool, str]:
        """Normalizes verify_fn return values (bool, (bool, str), or dict)."""
        if isinstance(raw_verif, tuple):
            ok = bool(raw_verif[0]) if raw_verif else False
            reason = str(raw_verif[1]) if len(raw_verif) > 1 else ("ok" if ok else "Verification failed")
            return ok, reason
        if isinstance(raw_verif, dict):
            ok = bool(raw_verif.get("passed", raw_verif.get("success", False)))
            reason = str(raw_verif.get("reason") or raw_verif.get("error") or ("ok" if ok else "Verification failed"))
            return ok, reason
        ok = bool(raw_verif)
        return ok, ("ok" if ok else "Verification failed")

    @staticmethod
    def _is_transient_infer_error(exc: Exception) -> bool:
        """Identifies transient network/timeout inference errors safe for bounded retry."""
        import urllib.error
        if isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError)):
            return True
        msg = str(exc).lower()
        return any(tok in msg for tok in ("timeout", "timed out", "temporarily", "connection", "rate limit", "429", "502", "503", "504"))

    @staticmethod
    def _compute_frame_diff(b64_a: str, b64_b: str) -> float:
        """
        Fast (< 3ms) perceptual frame diff between two base64-encoded images.
        Decodes via Pillow, converts to grayscale ('L'), resizes to (64, 36),
        and computes mean absolute pixel difference divided by 255.0 -> [0.0, 1.0].
        Returns 1.0 (assume changed) if either input is empty, invalid base64,
        or not a decodable image so synthetic unit-test mocks never trigger
        false stagnation.
        """
        if not b64_a or not b64_b or not isinstance(b64_a, str) or not isinstance(b64_b, str):
            return 1.0
        try:
            import io
            from PIL import Image, ImageChops

            s_a = b64_a.split(",", 1)[1] if (b64_a.startswith("data:") and "," in b64_a) else b64_a
            s_b = b64_b.split(",", 1)[1] if (b64_b.startswith("data:") and "," in b64_b) else b64_b
            raw_a = base64.b64decode(s_a.strip(), validate=True)
            raw_b = base64.b64decode(s_b.strip(), validate=True)
            with Image.open(io.BytesIO(raw_a)) as img_a, Image.open(io.BytesIO(raw_b)) as img_b:
                gray_a = img_a.convert("L").resize((64, 36))
                gray_b = img_b.convert("L").resize((64, 36))
            diff_img = ImageChops.difference(gray_a, gray_b)
            hist = diff_img.histogram()
            total_diff = sum(val * count for val, count in enumerate(hist))
            return max(0.0, min(1.0, total_diff / (64 * 36 * 255.0)))
        except Exception:
            return 1.0

    def run_visual_gui_task(
        self,
        instruction: str,
        max_steps: int = 12,
        capture_fn: Optional[Callable[[], Tuple[str, str, int, int]]] = None,
        execute_fn: Optional[Callable[[str], Tuple[bool, str]]] = None,
        vlm_callable: Optional[Callable[[List[Dict[str, Any]]], str]] = None,
        endpoint_url: str = "http://127.0.0.1:18089/v1/chat/completions",
        model: str = "lfm3-omni-2b",
        grounding_mode: str = "coordinates",
        max_image_history: int = 0,
        on_step: Optional[Callable[[int, str, str, str], None]] = None,
        on_action_start: Optional[Callable[[int, str, str, Dict[str, Any]], None]] = None,
        pre_action_delay_s: Optional[float] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        run_dir: Optional[Union[str, Path]] = None,
        verify_fn: Optional[Callable[[], Any]] = None,
        workspace_root: Optional[Union[str, Path]] = None,
        tool_format: str = "python",
        session_guard: Optional[Callable[[], Any]] = None,
        metrics_collector: Optional[RunMetricsCollector] = None,
        save_traces_mode: Optional[str] = None,
        save_logs: bool = True,
        save_metrics: bool = True,
    ) -> Dict[str, Any]:
        """
        Closed-loop multimodal GUI agent built from OSWorld-V2, Agent-S, and LFM3 learnings:
        - Enforces SafetyPolicy fail-closed authorization before executing agent.* actions
        - Tracks TaskContract, DeterministicAuditor, stuck-loop escalation, and RunLedger
        - Rejects premature agent.done() using DeterministicAuditor.verify_final_state and verify_fn
        """
        active_policy = safety_policy if safety_policy is not None else self.safety_policy
        active_hook = human_hook if human_hook is not None else self.human_hook
        active_run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else self.run_dir
        active_ws_root = Path(workspace_root).expanduser().resolve() if workspace_root is not None else self.workspace_root

        ledger = RunLedger(run_dir=active_run_dir) if active_run_dir is not None else None
        ws_exclude = [active_run_dir] if active_run_dir is not None else None
        workspace_before = WorkspaceSnapshot.capture(active_ws_root, exclude_paths=ws_exclude) if active_ws_root is not None else None
        contract = TaskContract(objective=instruction.strip(), grounding_mode=grounding_mode)
        if ledger:
            ledger.append_event("visual_run_started", {"objective": contract.objective, "milestones": contract.milestones})

        cap = capture_fn or self._default_visual_capture
        infer = vlm_callable or (
            lambda msgs: self._call_openai_vision(
                msgs, endpoint_url=endpoint_url, model=model
            )
        )
        grounder = None
        if grounding_mode == "som":
            from .grounding import ScreenGrounder
            grounder = ScreenGrounder()

        history: List[Dict[str, Any]] = []
        executed_actions: List[str] = []
        outcomes: List[str] = []
        reflection_hint = ""
        done_called = False
        fail_called = False
        status = "incomplete"
        needs_human_confirmation = False
        pending_action: Optional[Dict[str, Any]] = None
        escalation_reason: Optional[str] = None
        final_audit: Optional[Dict[str, Any]] = None

        consecutive_parse_errors = 0
        consecutive_exec_failures = 0
        done_reject_count = 0
        last_verif_reason = ""
        last_fail_sig: Optional[Tuple[str, str]] = None
        repeat_fail_count = 0
        recent_vis_pairs: List[Tuple[str, str]] = []
        saved_screenshots: List[str] = []
        last_b64: str = ""
        prev_step_b64: str = ""
        prev_action_was_gui: bool = False
        no_change_streak: int = 0
        spotify_play_clicks: int = 0
        ledger_written = False
        telemetry_flushed = False
        verifier_rejected = False
        vis_error: Optional[str] = None
        t_vis_start = time.monotonic()
        own_metrics = metrics_collector is None
        metrics = self._build_metrics_collector(
            run_id=ledger.run_id if ledger is not None else f"vis_{uuid.uuid4().hex[:8]}",
            task_text=instruction,
            loop_depth=0,
            metrics_collector=metrics_collector,
            category="computer_use",
        )
        trajectory = TrajectoryRecorder(mode=save_traces_mode)
        traj_messages: List[Dict[str, Any]] = [{"role": "user", "content": instruction}]
        _POINTER_AIM_TOOLS = frozenset({
            "click",
            "left_click",
            "right_click",
            "double_click",
            "middle_click",
            "click_element",
            "double_click_element",
            "type_into_element",
            "drag",
            "drag_to",
            "drag_and_drop",
        })
        if pre_action_delay_s is not None:
            eff_pre_delay_s = max(0.0, float(pre_action_delay_s))
        elif execute_fn is not None or OsController.is_headless():
            eff_pre_delay_s = 0.0
        else:
            raw_delay_ms = os.environ.get("FRIDAY_PRE_ACTION_CUE_MS", "").strip()
            if raw_delay_ms.isdigit():
                eff_pre_delay_s = max(0.0, min(0.5, int(raw_delay_ms) / 1000.0))
            else:
                eff_pre_delay_s = 0.18

        def _notify_action_start(v_step: int, tool_name: str, act_str: str, args_dict: Dict[str, Any]) -> None:
            if on_action_start is not None:
                try:
                    on_action_start(v_step, tool_name, act_str, dict(args_dict))
                except Exception as exc:
                    logger.debug("Visual step on_action_start callback error: %s", exc)
            if eff_pre_delay_s > 0.0 and tool_name in _POINTER_AIM_TOOLS:
                time.sleep(eff_pre_delay_s)

        _session_stack = None
        if session_guard is not None:
            from contextlib import ExitStack
            _session_stack = ExitStack()
            _session_stack.enter_context(session_guard())

        try:
            for step in range(1, max_steps + 1):
                b64, win_title, sw, sh = cap()
                if prev_action_was_gui and prev_step_b64:
                    frame_diff = self._compute_frame_diff(prev_step_b64, b64)
                    last_out = outcomes[-1].strip() if outcomes else ""
                    prev_out = outcomes[-2].strip() if len(outcomes) >= 2 else ""
                    low_last_out = last_out.lower()
                    # Treat explicit, fresh, non-error state-change outcomes (e.g., typing into a
                    # small input box or focusing a field) as real progress even when the
                    # full-frame grayscale pixel diff is tiny.
                    explicit_state_progress = bool(
                        last_out
                        and last_out != prev_out
                        and not low_last_out.startswith(("error:", "verification failed:", "hotkey ", "waited"))
                        and any(
                            low_last_out.startswith(pref)
                            for pref in (
                                "opened ",
                                "set ",
                                "added ",
                                "focused ",
                                "navigated ",
                                "saved ",
                                "started ",
                                "played ",
                                "created ",
                                "typed ",
                                "made move",
                            )
                        )
                    )
                    if frame_diff < 0.002 and not explicit_state_progress:
                        no_change_streak += 1
                    else:
                        no_change_streak = 0
                    if no_change_streak >= 4:
                        escalation_reason = (
                            f"Escalated after {no_change_streak} consecutive visual actions "
                            f"produced no visible screen change (diff={frame_diff:.4f})."
                        )
                        outcomes.append(escalation_reason)
                        status = "incomplete"
                        if ledger:
                            ledger.append_event(
                                "stuck_escalated",
                                {
                                    "step": step,
                                    "mode": "visual",
                                    "reason": escalation_reason,
                                    "frame_diff": round(frame_diff, 6),
                                    "no_change_streak": no_change_streak,
                                },
                            )
                        break
                    if no_change_streak >= 2:
                        reflection_hint = (
                            f"Your last {no_change_streak} actions produced no visible change on screen "
                            f"(diff={frame_diff * 100:.1f}%). The target may be unfocused, off-screen, or "
                            "unclickable. Try clicking a different visible button/element, scrolling, "
                            "or call agent.fail() if blocked."
                        )
                prev_action_was_gui = False
                display_b64 = b64
                element_index_text = ""
                if grounder is not None:
                    grounded = grounder.ground_frame(
                        b64,
                        computer=self.computer,
                        window_title=win_title,
                        screen_width=sw,
                        screen_height=sh,
                        use_atspi=(capture_fn is None),
                    )
                    self.computer.set_active_elements(grounded.element_map)
                    display_b64 = grounded.annotated_b64 or b64
                    element_index_text = grounded.index_text or ""
                if display_b64:
                    last_b64 = display_b64

                # Fast, deterministic visual grounding for Spotify's iconic green Play button
                low_instr_step = instruction.lower()
                if "spotify" in low_instr_step and "play" in low_instr_step and b64:
                    def _verify_spotify_audio_now() -> bool:
                        audio_rep = self.auditor.verify_audio_playback()
                        if audio_rep.passed:
                            contract.verified_facts.update(audio_rep.verified_facts)
                            return True
                        if hasattr(self.computer, "_check_mpris_playing") and self.computer._check_mpris_playing(""):
                            contract.verified_facts.update({
                                "audio_playing": True,
                                "audio_verified": True,
                                "playback_verified": True,
                                "playback_started": True,
                                "url_opened_only": False,
                            })
                            return True
                        return False

                    # If we already clicked Play on a prior step and audio is now active,
                    # finish immediately instead of clicking again (which would pause it).
                    if execute_fn is None and spotify_play_clicks > 0 and _verify_spotify_audio_now():
                        self._advance_contract_milestones(contract, step)
                        done_called = True
                        status = "complete"
                        if on_step:
                            on_step(step, "Verified Spotify audio playback.", "agent.done()", "done")
                        if ledger:
                            ledger.append_event(
                                "visual_done_verified",
                                {"step": step, "grounded_target": "spotify_play_button"},
                            )
                        break

                    from .grounding import detect_spotify_play_button
                    play_btn = detect_spotify_play_button(b64, target_width=sw, target_height=sh)
                    if play_btn is not None:
                        px, py = int(play_btn["x"]), int(play_btn["y"])
                        if execute_fn is None and spotify_play_clicks < 2:
                            det_action = f"agent.click({px}, {py})"
                            decision = active_policy.authorize(
                                "click",
                                {"x": px, "y": py},
                                human_hook=active_hook,
                                context={"step": step, "mode": "visual", "grounded_target": "spotify_play_button"},
                            )
                            if decision.allowed:
                                spotify_play_clicks += 1
                                try:
                                    if getattr(self.computer, "os", None) is not None:
                                        self.computer.os.focus_window("spotify")
                                        time.sleep(0.15)
                                except Exception:
                                    pass
                                _notify_action_start(
                                    step,
                                    "click",
                                    det_action,
                                    {"x": px, "y": py, "target": "Play"},
                                )
                                ok_det, out_det = self._default_visual_execute(det_action)
                                executed_actions.append(det_action)
                                outcomes.append(out_det)
                                prev_step_b64 = b64
                                prev_action_was_gui = True
                                if on_step:
                                    on_step(step, f"Clicked detected Spotify Play button at ({px}, {py}).", det_action, out_det)
                                if ok_det:
                                    # Poll briefly (up to ~3.0s) so streaming/buffering startup
                                    # is caught on the first click without toggling Pause.
                                    playing_now = False
                                    for _poll in range(4):
                                        time.sleep(0.75)
                                        if _verify_spotify_audio_now():
                                            playing_now = True
                                            break
                                    if playing_now:
                                        self._advance_contract_milestones(contract, step)
                                        done_called = True
                                        status = "complete"
                                        if on_step:
                                            on_step(step, "Verified Spotify audio playback.", "agent.done()", "done")
                                        if ledger:
                                            ledger.append_event(
                                                "visual_done_verified",
                                                {"step": step, "grounded_target": "spotify_play_button", "coords": [px, py]},
                                            )
                                        break
                                continue
                        else:
                            reflection_hint = (
                                f"Detected Spotify green Play button at exact coordinates ({px}, {py}). "
                                f"Call agent.click({px}, {py}) to start playback."
                            )
                    if active_run_dir is not None:
                        saved_p = self._save_screenshot_b64(display_b64, active_run_dir / f"step_{step:02d}.png")
                        if saved_p and saved_p not in saved_screenshots:
                            saved_screenshots.append(saved_p)
                raw_reply = ""
                action_str: Optional[str] = None
                vis_ctx = {"active_window": win_title, "window_title": win_title}

                # Retry within the same step for parse OR validation-guard errors
                valid_step_action: Optional[str] = None
                done_escalated = False
                for attempt in range(4):
                    messages = self.prompt_builder.build_visual_gui_messages(
                        instruction=instruction,
                        screen_width=sw,
                        screen_height=sh,
                        history=history,
                        current_screenshot_b64=display_b64,
                        window_title=win_title,
                        reflection_hint=reflection_hint,
                        max_image_history=max_image_history,
                        grounding_mode=grounding_mode,
                        element_index_text=element_index_text,
                        tool_format=tool_format,
                    )
                    last_infer_exc: Optional[Exception] = None
                    for net_try in range(3):
                        try:
                            self._last_vision_usage = None
                            infer_owner = getattr(infer, "__self__", None)
                            if infer_owner is not None and hasattr(infer_owner, "_last_vision_usage"):
                                infer_owner._last_vision_usage = None
                            raw_reply = infer(messages)
                            last_infer_exc = None
                            break
                        except Exception as e:
                            last_infer_exc = e
                            if net_try < 2 and self._is_transient_infer_error(e):
                                time.sleep(0.05 * (net_try + 1))
                                continue
                            break
                    if last_infer_exc is not None:
                        if active_run_dir is not None and last_b64:
                            fin_p = self._save_screenshot_b64(last_b64, active_run_dir / "final_screenshot.png")
                            if fin_p and fin_p not in saved_screenshots:
                                saved_screenshots.append(fin_p)
                        err_res = {
                            "success": False,
                            "status": "incomplete",
                            "error": str(last_infer_exc),
                            "steps": len(executed_actions),
                            "actions": executed_actions,
                            "outcomes": outcomes,
                            "verified_facts": contract.verified_facts,
                            "screenshot_paths": list(saved_screenshots),
                            "last_screenshot_b64": last_b64,
                            "trajectory_messages": list(traj_messages),
                            "report_path": str(ledger.report_path) if ledger else None,
                        }
                        if ledger:
                            ledger.append_event("visual_run_error", {"step": step, "error": str(last_infer_exc)})
                            ledger.write_report(self._ledger_safe_visual_report(err_res))
                            ledger_written = True
                            if own_metrics:
                                failure_reason = self._resolve_failure_reason(
                                    overall_ok=False,
                                    status="incomplete",
                                    schema_parse_errors=metrics.tools["schema_parse_errors"],
                                    tool_errors=metrics.tools["tool_errors"],
                                    run_error=str(last_infer_exc),
                                )
                                metrics.finalize(
                                    completed=False,
                                    verified_pass=False,
                                    failure_reason=failure_reason,
                                    wall_clock_sec=time.monotonic() - t_vis_start,
                                    category="computer_use",
                                )
                                self._flush_telemetry(
                                    ledger,
                                    metrics,
                                    trajectory,
                                    traj_messages,
                                    {
                                        "verified_pass": False,
                                        "status": "incomplete",
                                        "category": "computer_use",
                                        "failure_reason": failure_reason,
                                        "loop_depth": 0,
                                    },
                                )
                                telemetry_flushed = True
                        return err_res
                    infer_owner = getattr(infer, "__self__", None)
                    vis_usage = (
                        self._last_vision_usage
                        if self._last_vision_usage is not None
                        else getattr(infer_owner, "_last_vision_usage", None)
                    )
                    metrics.record_usage(vis_usage, assistant_text=raw_reply)
                    metrics.record_round(1)
                    traj_messages.append({"role": "assistant", "content": raw_reply})
                    extracted_actions = self._extract_visual_actions(raw_reply)
                    action_str = extracted_actions[0] if extracted_actions else None
                    unexecuted_extra = (
                        extracted_actions[1:]
                        if (action_str and not action_str.startswith(("agent.done", "agent.fail")) and len(extracted_actions) > 1)
                        else []
                    )
                    if not action_str:
                        consecutive_parse_errors += 1
                        metrics.record_schema_parse_error(1)
                        if (tool_format or "python").strip().lower() == "xml":
                            reflection_hint = (
                                "Your last reply did not contain a complete <tool_call> block. "
                                "Skip long thoughts and output ONLY:\n"
                                "<tool_call><function=NAME></function></tool_call>"
                            )
                        else:
                            reflection_hint = (
                                "Your last reply did not contain a complete Python action. "
                                "Skip long thoughts and output ONLY:\n```python\nagent.<action>(...)\n```"
                            )
                        if consecutive_parse_errors >= 3:
                            break
                        continue
                    consecutive_parse_errors = 0
                    guard_msg = self._validate_visual_action(
                        action_str,
                        instruction,
                        executed_actions,
                        outcomes,
                        window_title=win_title,
                        grounding_mode=grounding_mode,
                        verified_facts=contract.verified_facts,
                    )
                    if guard_msg:
                        if (
                            action_str.strip().lower().startswith("agent.done")
                            and outcomes
                            and outcomes[-1].strip().lower().startswith("verification failed:")
                        ):
                            done_reject_count += 1
                            verifier_rejected = True
                            if ledger:
                                ledger.append_event("visual_done_rejected", {"step": step, "count": done_reject_count, "reason": guard_msg})
                            if done_reject_count >= 4:
                                escalation_reason = (
                                    f"Escalated after {done_reject_count} rejected agent.done() attempts: "
                                    f"{last_verif_reason or guard_msg}"
                                )
                                outcomes.append(escalation_reason)
                                status = "incomplete"
                                if ledger:
                                    ledger.append_event("stuck_escalated", {"step": step, "mode": "visual", "reason": escalation_reason})
                                done_escalated = True
                                break
                        reflection_hint = guard_msg
                        continue
                    valid_step_action = action_str
                    break

                if done_escalated:
                    break
                if not valid_step_action:
                    if consecutive_parse_errors >= 3:
                        escalation_reason = "Escalated after >= 3 consecutive visual parse errors."
                    else:
                        escalation_reason = "Retry budget exceeded without a valid unblocked action."
                    outcomes.append(escalation_reason)
                    status = "incomplete"
                    if ledger:
                        ledger.append_event("stuck_escalated", {"step": step, "mode": "visual", "reason": escalation_reason})
                    break
                action_str = valid_step_action

                if action_str.startswith("agent.done"):
                    low_instr = instruction.lower()
                    needs_audio = bool(contract.requires_audio_verification) or (
                        "game" not in low_instr
                        and any(
                            w in low_instr
                            for w in ("play", "music", "song", "track", "podcast", "ambient", "sound", "audio", "playlist")
                        )
                    )
                    audio_ver = bool(
                        contract.verified_facts.get("audio_verified")
                        or contract.verified_facts.get("playback_verified")
                        or contract.verified_facts.get("audio_playing")
                    )
                    if needs_audio and execute_fn is None and not audio_ver:
                        audio_rep = self.auditor.verify_audio_playback()
                        if audio_rep.passed:
                            audio_ver = True
                            contract.verified_facts.update(audio_rep.verified_facts)
                        elif hasattr(self.computer, "_check_mpris_playing") and self.computer._check_mpris_playing(""):
                            audio_ver = True
                            contract.verified_facts.update({
                                "audio_playing": True,
                                "audio_verified": True,
                                "playback_verified": True,
                                "playback_started": True,
                                "url_opened_only": False,
                            })
                    self._advance_contract_milestones(contract, step)

                    ext_verified: Optional[bool] = None
                    verif_reason = ""
                    if verify_fn is not None:
                        try:
                            ext_verified, verif_reason = self._normalize_verify_result(verify_fn())
                        except Exception as exc:
                            ext_verified, verif_reason = False, str(exc)

                    final_audit = self.auditor.verify_final_state(
                        contract,
                        contract.verified_facts,
                        needs_audio_audit=needs_audio,
                        audio_verified=audio_ver,
                        workspace_before=workspace_before,
                        workspace_root=active_ws_root,
                        external_verified=ext_verified,
                        require_milestones_with_external=(grounding_mode == "element" or len(contract.milestones) > 1),
                        exclude_paths=ws_exclude,
                    )

                    if verify_fn is not None:
                        if not ext_verified:
                            verif_ok = False
                            verif_reason = verif_reason or "External verification failed"
                        elif final_audit["status"] != "complete":
                            verif_ok = False
                            verif_reason = "; ".join(final_audit["missing_constraints"]) or "Final state audit violation"
                        else:
                            verif_ok = True
                    else:
                        if final_audit["status"] != "complete":
                            verif_ok = False
                            verif_reason = "; ".join(final_audit["missing_constraints"]) or "Required milestones remain incomplete"
                        else:
                            verif_ok = True

                    if verif_ok:
                        done_called = True
                        status = "complete"
                        if on_step:
                            on_step(step, raw_reply, action_str, "done")
                        if ledger:
                            ledger.append_event("visual_done_verified", {"step": step, "final_audit": final_audit})
                        break

                    done_reject_count += 1
                    last_verif_reason = verif_reason
                    progress_hint = f"Next: complete '{contract.current_subtask or verif_reason}' ({len(executed_actions)} step(s) executed)."
                    reject_msg = f"Verification failed: {verif_reason}. Complete the remaining step before calling agent.done(). {progress_hint}"
                    outcomes.append(reject_msg)
                    if on_step:
                        on_step(step, raw_reply, action_str, f"rejected: {verif_reason}")
                    if ledger:
                        ledger.append_event("visual_done_rejected", {"step": step, "count": done_reject_count, "reason": verif_reason})
                    if done_reject_count >= 4:
                        escalation_reason = f"Escalated after {done_reject_count} rejected agent.done() attempts: {verif_reason}"
                        outcomes.append(escalation_reason)
                        status = "incomplete"
                        if ledger:
                            ledger.append_event("stuck_escalated", {"step": step, "mode": "visual", "reason": escalation_reason})
                        break
                    if step < max_steps:
                        reflection_hint = reject_msg
                        history.append({
                            "step": step,
                            "obs_text": f"Step {step} window={win_title} -> {reject_msg}",
                            "screenshot_b64": b64,
                            "assistant_text": raw_reply,
                            "compact_action": f"```python\n{action_str}\n```",
                            "action_summary": f"{action_str} -> rejected ({verif_reason[:50]})",
                        })
                        continue
                    status = "incomplete"
                    break

                if action_str.startswith("agent.fail"):
                    fail_called = True
                    status = "incomplete"
                    outcomes.append(action_str)
                    if on_step:
                        on_step(step, raw_reply, action_str, "fail")
                    if ledger:
                        ledger.append_event("visual_agent_fail", {"step": step, "action": action_str})
                    break

                parsed_tool, parsed_args = self._parse_visual_action_call(action_str)
                is_sensitive_type = parsed_tool in ("type_text", "type_into_element") and SafetyPolicy.is_sensitive_context(
                    vis_ctx, parsed_tool, parsed_args
                )
                if is_sensitive_type:
                    parsed_args["sensitive"] = True

                decision = active_policy.authorize(
                    parsed_tool,
                    parsed_args,
                    human_hook=active_hook,
                    context=vis_ctx,
                )
                if not decision.allowed:
                    status = "blocked"
                    needs_human_confirmation = bool(decision.requires_confirmation)
                    if decision.blocked_by_policy:
                        contract.verified_facts["policy_blocked"] = True
                    if needs_human_confirmation:
                        contract.verified_facts["needs_human_confirmation"] = True
                    pending_action = redact_secrets({
                        "action": "[REDACTED_ACTION]" if is_sensitive_type else action_str,
                        "tool": parsed_tool,
                        "args": parsed_args,
                        "reason": decision.reason,
                        "risk_tier": decision.tier.value,
                    })
                    outcomes.append(f"Blocked: {decision.reason}")
                    if ledger:
                        ledger.append_event("visual_policy_blocked", {"step": step, **pending_action})
                        ledger.append_round({
                            "round": step,
                            "action": "[REDACTED_ACTION]" if is_sensitive_type else action_str,
                            "status": "blocked",
                            "reason": decision.reason,
                        })
                    if active_run_dir is not None and last_b64:
                        fin_p = self._save_screenshot_b64(last_b64, active_run_dir / "final_screenshot.png")
                        if fin_p and fin_p not in saved_screenshots:
                            saved_screenshots.append(fin_p)
                    blocked_res = {
                        "success": False,
                        "status": "blocked",
                        "needs_human_confirmation": needs_human_confirmation,
                        "blocked_by_policy": bool(decision.blocked_by_policy),
                        "pending_action": pending_action,
                        "reason": decision.reason,
                        "done": False,
                        "failed": False,
                        "steps": len(executed_actions),
                        "actions": executed_actions,
                        "outcomes": outcomes,
                        "verified_facts": contract.verified_facts,
                        "milestones": contract.milestones,
                        "completed_milestones": contract.completed_milestones,
                        "screenshot_paths": list(saved_screenshots),
                        "last_screenshot_b64": last_b64,
                        "trajectory_messages": list(traj_messages),
                        "report_path": str(ledger.report_path) if ledger else None,
                    }
                    if ledger:
                        ledger.write_report(self._ledger_safe_visual_report(blocked_res))
                        ledger_written = True
                        if own_metrics:
                            metrics.finalize(
                                completed=False,
                                verified_pass=False,
                                failure_reason="tool_execution_error",
                                wall_clock_sec=time.monotonic() - t_vis_start,
                                category="computer_use",
                            )
                            self._flush_telemetry(
                                ledger,
                                metrics,
                                trajectory,
                                traj_messages,
                                {
                                    "verified_pass": False,
                                    "status": "blocked",
                                    "category": "computer_use",
                                    "failure_reason": "tool_execution_error",
                                    "loop_depth": 0,
                                },
                            )
                            telemetry_flushed = True
                    return blocked_res

                safe_pre_action = "agent.type('[REDACTED]')" if is_sensitive_type else str(redact_secrets(action_str))
                safe_pre_args = redact_secrets(parsed_args) if isinstance(parsed_args, dict) else {}
                _notify_action_start(step, parsed_tool, safe_pre_action, safe_pre_args)

                if execute_fn is not None:
                    ok, out_text = execute_fn(action_str)
                else:
                    step_hook = active_hook
                    if decision.allowed and decision.requires_confirmation:
                        approved_norm = SafetyPolicy._normalize_tool_name(parsed_tool)

                        def _cached_step_hook(t_name, t_args, t_tier, t_reason):
                            if SafetyPolicy._normalize_tool_name(t_name) == approved_norm:
                                return True
                            return bool(active_hook(t_name, t_args, t_tier, t_reason)) if active_hook is not None else False

                        step_hook = _cached_step_hook

                    ok, out_text = self._default_visual_execute(
                        action_str,
                        safety_policy=active_policy,
                        human_hook=step_hook,
                        context=vis_ctx,
                    )

                safe_action_log = "agent.type('[REDACTED]')" if is_sensitive_type else str(redact_secrets(action_str))
                safe_out_text = "[REDACTED]" if is_sensitive_type else str(redact_secrets(out_text))
                executed_actions.append(action_str if not is_sensitive_type else safe_action_log)
                outcomes.append(safe_out_text)
                vis_bucket_tool = parsed_tool if parsed_tool and parsed_tool not in ("done", "fail") else "click"
                metrics.record_tool_call(
                    vis_bucket_tool,
                    success=bool(ok),
                    retried=bool(last_fail_sig is not None),
                )
                tool_msg: Dict[str, Any] = {"role": "tool", "content": safe_out_text}
                if saved_screenshots:
                    tool_msg["screenshot_paths"] = [saved_screenshots[-1]]
                traj_messages.append(tool_msg)
                if on_step:
                    on_step(step, raw_reply, safe_action_log, safe_out_text)

                # Audit executed action & update contract
                audit_payload = {"success": ok, "output": safe_out_text} if ok else {"success": False, "error": safe_out_text}
                audit_rep = self.auditor.audit_action(parsed_tool, parsed_args, audit_payload, context=vis_ctx)
                self._commit_audit_report(contract, audit_rep)
                if ok:
                    out_low = out_text.lower()
                    if parsed_tool == "open_app" and "browser" in str(parsed_args.get("app_name", "")).lower():
                        contract.verified_facts["browser_opened"] = True
                    if parsed_tool in ("type_text", "type_into_element") and not is_sensitive_type and (parsed_args.get("enter") or out_low.startswith("searched ")):
                        contract.verified_facts["search_query"] = parsed_args.get("text") or out_text
                    safe_pre_action = "agent.type('[REDACTED]')" if is_sensitive_type else str(redact_secrets(action_str))
                safe_pre_args = redact_secrets(parsed_args) if isinstance(parsed_args, dict) else {}
                _notify_action_start(step, parsed_tool, safe_pre_action, safe_pre_args)

                if execute_fn is not None:
                        if out_low.startswith(("playing ", "paused=false")):
                            contract.verified_facts["playback_started"] = True
                            contract.verified_facts["playback_verified"] = True
                            contract.verified_facts["audio_playing"] = True
                        elif out_low.startswith("searched spotify for"):
                            contract.verified_facts["spotify_searched"] = True
                            contract.verified_facts["search_query"] = parsed_args.get("text") or out_text
                        elif out_low.startswith(("navigated to youtube", "already on youtube")):
                            contract.verified_facts["youtube_opened"] = True
                        elif out_low.startswith("searched youtube for"):
                            contract.verified_facts["youtube_searched"] = True
                            contract.verified_facts["youtube_opened"] = True
                            contract.verified_facts["search_query"] = parsed_args.get("text") or out_text
                        elif out_low.startswith("opened article:"):
                            contract.verified_facts["article_opened"] = True
                            contract.verified_facts["docs_checked"] = True
                        elif out_low.startswith("set presentation title:"):
                            contract.verified_facts["pres_title_set"] = True
                            contract.verified_facts["pres_title"] = out_text.split(":", 1)[1].strip()
                        elif out_low.startswith("added slide "):
                            m_sl = re.search(r"added slide\s+(\d+)", out_low)
                            contract.verified_facts["slide_count"] = int(m_sl.group(1)) if m_sl else (int(contract.verified_facts.get("slide_count", 0)) + 1)
                            slide_txt = out_text.split(":", 1)[1].strip() if ":" in out_text else ""
                            slides_list = list(contract.verified_facts.get("slide_contents") or [])
                            if slide_txt:
                                slides_list.append(slide_txt)
                            contract.verified_facts["slide_contents"] = slides_list
                        elif out_low.startswith("set calendar title:"):
                            contract.verified_facts["cal_title_set"] = True
                        elif out_low.startswith("set calendar date:"):
                            contract.verified_facts["cal_date_set"] = True
                        elif out_low.startswith("set calendar time:"):
                            contract.verified_facts["cal_time_set"] = True
                        elif out_low.startswith("set calendar duration:"):
                            contract.verified_facts["cal_duration_set"] = True
                        elif out_low.startswith("saved calendar event"):
                            contract.verified_facts["meeting_added"] = True
                            contract.verified_facts["cal_saved"] = True
                            contract.verified_facts["saved"] = True
                        elif out_low.startswith("set editor filename:"):
                            contract.verified_facts["editor_filename_set"] = True
                        elif out_low.startswith("entered text in editor"):
                            contract.verified_facts["editor_content_set"] = True
                        elif out_low.startswith("saved draft email"):
                            contract.verified_facts["email_drafted"] = True
                            contract.verified_facts["saved"] = True
                        elif out_low.startswith("saved ") and "presentation" in out_low:
                            contract.verified_facts["presentation_created"] = True
                            contract.verified_facts["saved"] = True
                        elif out_low.startswith("saved "):
                            contract.verified_facts["saved"] = True
                            contract.verified_facts["note_saved"] = True
                        elif out_low.startswith("set timer duration"):
                            contract.verified_facts["timer_duration_set"] = True
                        elif out_low.startswith("timer started") or (out_low.startswith("started ") and "timer" in out_low):
                            contract.verified_facts["timer_started"] = True
                        elif out_low.startswith("started round in"):
                            contract.verified_facts["game_round_started"] = True
                            contract.verified_facts["game_launched"] = True
                        elif out_low.startswith("made move"):
                            m_mv = re.search(r"#(\d+)", out_low)
                            m_sc = re.search(r"score:\s*(\d+)", out_low)
                            contract.verified_facts["game_moves"] = int(m_mv.group(1)) if m_mv else (int(contract.verified_facts.get("game_moves", 0)) + 1)
                            if m_sc:
                                contract.verified_facts["game_score"] = int(m_sc.group(1))
                self._advance_contract_milestones(contract, step)

                if ledger:
                    ledger.append_event("visual_step_executed", {
                        "step": step,
                        "action": safe_action_log,
                        "success": ok,
                        "outcome": safe_out_text,
                    })
                    ledger.append_round({
                        "round": step,
                        "action": safe_action_log,
                        "success": ok,
                        "outcome": safe_out_text,
                        "completed_milestones": list(contract.completed_milestones),
                    })

                if not ok:
                    consecutive_exec_failures += 1
                    fail_sig = (action_str, out_text)
                    if fail_sig == last_fail_sig:
                        repeat_fail_count += 1
                    else:
                        last_fail_sig = fail_sig
                        repeat_fail_count = 1
                    if consecutive_exec_failures >= 5 or repeat_fail_count >= 3:
                        escalation_reason = (
                            f"Escalated after {consecutive_exec_failures} consecutive execution failures."
                            if consecutive_exec_failures >= 5
                            else f"Escalated after identical failed repeat '{action_str}'."
                        )
                        status = "incomplete"
                        if ledger:
                            ledger.append_event("stuck_escalated", {"step": step, "mode": "visual", "reason": escalation_reason})
                        break
                else:
                    consecutive_exec_failures = 0
                    last_fail_sig = None
                    repeat_fail_count = 0

                norm_vis_act = re.sub(r"\s+", "", action_str.lower())
                recent_vis_pairs.append((norm_vis_act, out_text.strip()))
                if (
                    len(recent_vis_pairs) >= 4
                    and recent_vis_pairs[-1] == recent_vis_pairs[-3]
                    and recent_vis_pairs[-2] == recent_vis_pairs[-4]
                    and recent_vis_pairs[-1] != recent_vis_pairs[-2]
                ):
                    escalation_reason = (
                        f"Escalated after 2-step alternating no-op cycle "
                        f"({recent_vis_pairs[-2][0]} <-> {recent_vis_pairs[-1][0]})"
                    )
                    outcomes.append(escalation_reason)
                    status = "incomplete"
                    if ledger:
                        ledger.append_event("stuck_escalated", {"step": step, "mode": "visual", "reason": escalation_reason})
                    break

                reflection_hint = "" if ok else f"Previous action '{safe_action_log}' reported issue: {safe_out_text}. Try a corrective action."
                if out_text.lower().startswith("error: click "):
                    reflection_hint = f"{safe_out_text} Output ONLY agent.click('...') on the required [Input] field right now."
                elif "no field focused" in out_text.lower():
                    next_fld = self._next_unfocused_field_hint(win_title.strip().lower(), outcomes)
                    reflection_hint = f"{safe_out_text} Output ONLY agent.click('{next_fld}') first."
                elif not ok and any(tok in out_text.lower() for tok in ("is required", "must be entered", "is empty", "cannot be empty")):
                    next_fld = self._next_unfocused_field_hint(win_title.strip().lower(), outcomes)
                    reflection_hint = f"Missing field ({safe_out_text}). Click {next_fld} first, then type the missing value."
                elif out_text.lower().startswith("focused "):
                    reflection_hint = f"{safe_out_text}. Now call agent.type('...', enter=True) with the exact requested text/filename (do not click buttons again)."
                elif re.match(r"^added slide (\d+):", out_text.strip().lower()):
                    m_sl_num = re.match(r"^added slide (\d+):", out_text.strip().lower())
                    slide_num = int(m_sl_num.group(1)) if m_sl_num else 0
                    m_req_slides = re.search(r"\b(\d+)\s*-?\s*slides?\b", instruction.lower())
                    req_slides = int(m_req_slides.group(1)) if m_req_slides else int(contract.required_constraints.get("slide_count") or 3)
                    has_next_subtask = bool(contract.milestones and contract.current_milestone_idx < len(contract.milestones))
                    if slide_num >= req_slides:
                        next_note = f" Next subtask: {contract.current_subtask}." if has_next_subtask else ""
                        reflection_hint = (
                            f"Slides {slide_num}/{req_slides} added ({safe_out_text}). "
                            f"To finish and save, click '[Save to Desktop Button]'.{next_note}"
                        )
                    elif has_next_subtask:
                        reflection_hint = (
                            f"Added slide {slide_num}. Next subtask: {contract.current_subtask} "
                            "(click '[Add Slide Button]' first, then type that slide's text)."
                        )
                    else:
                        reflection_hint = (
                            f"Slides {slide_num}/{req_slides} added ({safe_out_text}). "
                            f"Next: click '[Add Slide Button]' for slide {slide_num + 1}."
                        )
                elif out_text.lower().startswith(("playing ", "saved ", "started ", "created folder ", "made move")):
                    reflection_hint = f"Progress: {safe_out_text}. If ALL parts of the goal are now complete, call agent.done()."
                elif "no matching ui" in out_text.lower() or "no effect" in out_text.lower():
                    reflection_hint = f"'{safe_action_log}' had no visible effect ({safe_out_text}). Inspect the exact [Label] on screen and choose a valid element."

                out_low_full = out_text.strip().lower()
                wrong_app_opened = False
                if out_low_full.startswith("opened "):
                    opened_app = out_low_full[len("opened "):].strip()
                    expected_app = ""
                    if contract.milestones and contract.milestones[0].lower().startswith("open "):
                        expected_app = contract.milestones[0][5:].strip().lower()
                    if expected_app:
                        if expected_app not in opened_app and opened_app not in expected_app:
                            if not (expected_app == "youtube" and opened_app == "browser"):
                                wrong_app_opened = True
                    elif opened_app not in instruction.lower():
                        if not (opened_app == "editor" and "text editor" in instruction.lower()):
                            wrong_app_opened = True
                has_error_or_warning = (
                    (not ok)
                    or out_low_full.startswith(("error:", "warning:"))
                    or ("no matching ui" in out_low_full)
                    or ("no effect" in out_low_full)
                    or ("no field focused" in out_low_full)
                )
                if wrong_app_opened and not reflection_hint:
                    reflection_hint = f"'{safe_out_text}' is the wrong app for this task. Open the requested app instead."

                obs_line = f"Step {step} window={win_title} -> {safe_out_text}"
                if unexecuted_extra:
                    next_extra = unexecuted_extra[0]
                    suppress_next_suggestion = False
                    if contract.verified_facts.get("pres_title_set"):
                        pres_t = str(contract.verified_facts.get("pres_title") or "").strip().lower()
                        m_ex_type = re.match(r"^agent\.type\(\s*[\"']([^\"']+)[\"']", next_extra.strip(), re.IGNORECASE)
                        if m_ex_type and pres_t and m_ex_type.group(1).strip().lower() == pres_t:
                            suppress_next_suggestion = True
                    if wrong_app_opened or has_error_or_warning or suppress_next_suggestion:
                        multi_note = (
                            f"Only line 1 executed; remaining {len(unexecuted_extra)} line(s) were NOT executed — "
                            "emit ONE action per turn"
                        )
                    else:
                        multi_note = (
                            f"Only line 1 executed; remaining {len(unexecuted_extra)} line(s) were NOT executed — "
                            f"emit ONE action per turn, next: {next_extra}"
                        )
                    obs_line = f"{obs_line} | {multi_note}"
                    reflection_hint = f"{multi_note}. {reflection_hint}".strip()

                history.append({
                    "step": step,
                    "obs_text": obs_line,
                    "screenshot_b64": b64,
                    "assistant_text": "[REDACTED]" if is_sensitive_type else raw_reply,
                    "compact_action": f"```python\n{safe_action_log}\n```",
                    "action_summary": f"{safe_action_log} -> {safe_out_text[:80]}"
                })
                prev_step_b64 = b64
                prev_action_was_gui = parsed_tool not in ("wait", "done", "fail")

            if active_run_dir is not None and last_b64:
                fin_p = self._save_screenshot_b64(last_b64, active_run_dir / "final_screenshot.png")
                if fin_p and fin_p not in saved_screenshots:
                    saved_screenshots.append(fin_p)

            overall_ok = bool(done_called and not fail_called and not escalation_reason and status == "complete")
            result: Dict[str, Any] = {
                "success": overall_ok,
                "status": "complete" if overall_ok else status,
                "done": done_called,
                "failed": fail_called,
                "needs_human_confirmation": needs_human_confirmation,
                "pending_action": pending_action,
                "escalation_reason": escalation_reason,
                "final_audit": final_audit,
                "steps": len(executed_actions),
                "actions": executed_actions,
                "outcomes": outcomes,
                "verified_facts": contract.verified_facts,
                "milestones": contract.milestones,
                "completed_milestones": contract.completed_milestones,
                "screenshot_paths": list(saved_screenshots),
                "last_screenshot_b64": last_b64,
                "trajectory_messages": list(traj_messages),
                "report_path": str(ledger.report_path) if ledger else None,
            }
            if ledger:
                ledger.append_event("visual_run_finished", {"status": result["status"], "success": overall_ok, "screenshot_paths": list(saved_screenshots)})
                ledger.write_report(self._ledger_safe_visual_report(result))
                ledger_written = True
                if own_metrics:
                    vis_failure_reason = self._resolve_failure_reason(
                        overall_ok=overall_ok,
                        status=result["status"],
                        schema_parse_errors=metrics.tools["schema_parse_errors"],
                        tool_errors=metrics.tools["tool_errors"],
                        stuck_escalated=bool(escalation_reason and not verifier_rejected),
                        escalation_reason=escalation_reason,
                        final_audit=final_audit,
                        max_steps_reached=(
                            not overall_ok
                            and not done_called
                            and not fail_called
                            and not escalation_reason
                            and consecutive_parse_errors < 3
                        ),
                    )
                    if not overall_ok and verifier_rejected and vis_failure_reason == "loop_stuck":
                        vis_failure_reason = "verifier_rejected"
                    metrics.finalize(
                        completed=overall_ok,
                        verified_pass=overall_ok,
                        failure_reason=vis_failure_reason,
                        wall_clock_sec=time.monotonic() - t_vis_start,
                        category="computer_use",
                    )
                    self._flush_telemetry(
                        ledger,
                        metrics,
                        trajectory,
                        traj_messages,
                        {
                            "verified_pass": overall_ok,
                            "status": result["status"],
                            "category": "computer_use",
                            "failure_reason": vis_failure_reason,
                            "loop_depth": 0,
                        },
                    )
                    telemetry_flushed = True
            return result
        except BaseException as exc:
            vis_error = str(exc)
            raise
        finally:
            if _session_stack is not None:
                try:
                    _session_stack.close()
                except Exception:
                    pass
            if ledger is not None and not ledger_written:
                fallback = {
                    "success": False,
                    "status": "blocked" if needs_human_confirmation else "incomplete",
                    "error": vis_error or "Visual run terminated unexpectedly",
                    "done": done_called,
                    "failed": fail_called,
                    "needs_human_confirmation": needs_human_confirmation,
                    "pending_action": pending_action,
                    "escalation_reason": escalation_reason,
                    "steps": len(executed_actions),
                    "actions": executed_actions,
                    "outcomes": outcomes,
                    "verified_facts": contract.verified_facts,
                    "milestones": contract.milestones,
                    "completed_milestones": contract.completed_milestones,
                    "screenshot_paths": list(saved_screenshots),
                    "report_path": str(ledger.report_path),
                }
                try:
                    ledger.append_event("visual_run_aborted_or_failed", {"error": fallback["error"]})
                    ledger.write_report(fallback)
                except Exception:
                    pass
            if ledger is not None and own_metrics and not telemetry_flushed:
                vis_failure_reason = self._resolve_failure_reason(
                    overall_ok=False,
                    status="blocked" if needs_human_confirmation else "incomplete",
                    schema_parse_errors=metrics.tools["schema_parse_errors"],
                    tool_errors=metrics.tools["tool_errors"],
                    escalation_reason=escalation_reason,
                    run_error=vis_error,
                )
                metrics.finalize(
                    completed=False,
                    verified_pass=False,
                    failure_reason=vis_failure_reason,
                    wall_clock_sec=time.monotonic() - t_vis_start,
                    category="computer_use",
                )
                self._flush_telemetry(
                    ledger,
                    metrics,
                    trajectory,
                    traj_messages,
                    {
                        "verified_pass": False,
                        "status": fallback["status"],
                        "category": "computer_use",
                        "failure_reason": vis_failure_reason,
                        "loop_depth": 0,
                    },
                )

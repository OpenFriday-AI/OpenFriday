"""
Persistent Async Runtime — Friday Mode LiveActionLoop
=====================================================
Dedicated Skydive-style sensory-motor loop for Friday Mode (`friday_mode`).

Runs in a completely isolated rolling context (`LiveMotorContextBuilder`) with:
- Zero `<think>` tokens and mutually-exclusive GBNF (`root ::= tool-call | plain-text`)
- Mid-stream `<function=NAME>` intent detection (`tool.intent_started`) for
  immediate orb/cursor responsiveness before arguments finish streaming
- Lean 7-tool pure desktop human-I/O & guidance surface (`click`, `drag`,
  `scroll`, `type_text`, `press_key`, `highlight`, `wait`) executed through
  shared System-0 `PolicyBroker` + `GuiLease`
- Direct `plain-text` replies routed by System 0 to native 24 kHz Omni voice
  (`output_mode="voice"`) or stacked dark OLED bubbles (`output_mode="text"`),
  with `output_mode` kept completely outside the model's context window.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import re
import time
from collections import deque
from dataclasses import asdict, is_dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from friday_bridge.omni_adapter import OmniChunk
from friday_harness.safety import redact_secrets

from .context import LiveMotorContextBuilder
from .events import EventPriority
from .policy import COORDINATE_GUI_TOOLS, PolicyDecision, RiskClass, scale_coordinate_args
from .runtime import FridayRuntime
from .tools import (
    ParsedToolCall,
    ToolExecutionResult,
    ToolExecutor,
    parse_tool_calls,
)
from .turns import TurnRunResult, TurnStepRecord

logger = logging.getLogger("FridayLiveActionLoop")

_MIDSTREAM_FUNC_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.:-]+)\s*>", re.IGNORECASE)


def _split_response_bubbles(text: str) -> List[str]:
    """Split a concise Friday Mode reply into stacked OLED bubble segments."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    parts = [seg.strip() for seg in re.split(r"\n\s*\n", cleaned) if seg.strip()]
    return parts or [cleaned]


def _format_action_brief(call: ParsedToolCall, ok: bool, detail: str = "") -> str:
    args_str = ", ".join(f"{k}={v!r}" for k, v in list(call.args.items())[:3])
    status = "ok" if ok else f"err({detail[:40]})"
    return f"{call.tool}({args_str}) -> {status}"


def _encode_frame_image_base64(image: Any, max_dimension: int = 1024) -> Optional[str]:
    """Encode a volatile PIL Image or JPEG/PNG bytes frame to base64 JPEG for vision inference."""
    if image is None:
        return None
    if isinstance(image, (bytes, bytearray)):
        return base64.b64encode(bytes(image)).decode("ascii")
    if hasattr(image, "save"):
        try:
            work = image
            if getattr(work, "mode", None) != "RGB" and hasattr(work, "convert"):
                work = work.convert("RGB")
            size = getattr(work, "size", None)
            if isinstance(size, (tuple, list)) and len(size) == 2:
                w, h = int(size[0]), int(size[1])
                longest = max(w, h)
                if longest > max_dimension and longest > 0:
                    scale = max_dimension / float(longest)
                    nw = max(2, int(round(w * scale)) & ~1)
                    nh = max(2, int(round(h * scale)) & ~1)
                    work = work.resize((nw, nh))
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=82)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            logger.debug("Failed to encode live frame to base64", exc_info=True)
    return None


class LiveActionLoop:
    """
    Isolated sensory-motor action loop for Friday Mode (`friday_mode`).

    Does NOT inherit Docked Mode chat history or backend/MCP tool schemas.
    """

    DEFAULT_MAX_TICKS = 8
    DEFAULT_MAX_RETRIES = 2
    DEFAULT_DEADLINE_SEC = 120.0
    DEFAULT_MAX_NEW_TOKENS = 192

    def __init__(
        self,
        *,
        runtime: FridayRuntime,
        context_builder: LiveMotorContextBuilder,
        tool_executor: ToolExecutor,
        perception: Optional[Any] = None,
        max_ticks: int = DEFAULT_MAX_TICKS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        deadline_sec: float = DEFAULT_DEADLINE_SEC,
        post_action_settle_sec: float = 0.18,
        persist_episodic_outcomes: bool = True,
    ) -> None:
        self.runtime = runtime
        self.context_builder = context_builder
        self.tool_executor = tool_executor
        self.perception = perception
        self.max_ticks = max(1, int(max_ticks))
        self.max_retries = max(0, int(max_retries))
        self.deadline_sec = max(1.0, float(deadline_sec))
        self.post_action_settle_sec = max(0.0, float(post_action_settle_sec))
        self.persist_episodic_outcomes = bool(persist_episodic_outcomes)
        self._recent_actions: Deque[str] = deque(maxlen=max(1, context_builder.max_recent_actions))

    async def _acquire_tick_image(
        self,
        *,
        tick_idx: int,
        explicit_path: Optional[str],
        explicit_b64: Optional[str],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Capture/bind a fresh desktop frame and return `(image_path, image_base64)` for this tick."""
        if tick_idx == 1 and (explicit_path or explicit_b64):
            return explicit_path, explicit_b64
        if self.perception is None:
            return None, None
        try:
            if tick_idx > 1:
                if self.post_action_settle_sec > 0:
                    await asyncio.sleep(self.post_action_settle_sec)
                await self.perception.capture_once(force=True)
            else:
                env = self.runtime.state.environment
                if not env.coordinates_valid or self.perception.buffer.latest() is None:
                    await self.perception.capture_once(force=True)
            buffered = self.perception.buffer.latest()
            if buffered is not None and buffered.image is not None:
                return None, _encode_frame_image_base64(buffered.image)
        except Exception:
            logger.debug("LiveActionLoop tick %d frame acquisition failed", tick_idx, exc_info=True)
        return None, None

    def reset_session(self) -> None:
        """Clear rolling motor state when entering a fresh Friday Mode session."""
        self._recent_actions.clear()

    @property
    def recent_actions(self) -> List[str]:
        return list(self._recent_actions)

    def _bind_frame_args(self, call: ParsedToolCall) -> Dict[str, Any]:
        """Inject active `(frame_id, window_id)` for coordinate tools if omitted."""
        args = dict(call.args)
        if call.tool not in COORDINATE_GUI_TOOLS:
            return args
        env = self.runtime.state.environment
        env_dict = asdict(env) if is_dataclass(env) else (dict(env) if isinstance(env, dict) else {})
        if "frame_id" not in args and env_dict.get("frame_id"):
            args["frame_id"] = str(env_dict["frame_id"])
        if "window_id" not in args and env_dict.get("window_id"):
            args["window_id"] = str(env_dict["window_id"])
        return args

    async def run(
        self,
        *,
        task_id: str,
        text: str = "",
        audio_16k_pcm: Optional[bytes] = None,
        audio_path: Optional[str] = None,
        image_path: Optional[str] = None,
        image_base64: Optional[str] = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        request_speech_out: bool = True,
        output_mode: str = "voice",
        metadata: Optional[Dict[str, Any]] = None,
        on_token: Optional[Callable[[str], Any]] = None,
        on_audio: Optional[Callable[[bytes, Dict[str, Any]], Any]] = None,
        on_tool_intent: Optional[Callable[[str], Any]] = None,
        on_highlight: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_response: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> TurnRunResult:
        started_ns = time.monotonic_ns()
        deadline_ns = started_ns + int(self.deadline_sec * 1_000_000_000)
        resolved_output_mode = "text" if str(output_mode).strip().lower() == "text" else "voice"
        effective_speech_out = bool(request_speech_out) and (resolved_output_mode == "voice")

        all_chunks: List[OmniChunk] = []
        all_audio: List[bytes] = []
        steps: List[TurnStepRecord] = []
        all_tool_results: List[ToolExecutionResult] = []
        last_meta: Dict[str, Any] = dict(metadata or {})

        retries_used = 0
        final_text = ""
        status = "completed"
        error_message = ""
        cancelled = False

        for tick_idx in range(1, self.max_ticks + 1):
            if time.monotonic_ns() > deadline_ns:
                status = "failed"
                error_message = f"Friday Mode tick loop exceeded deadline ({self.deadline_sec:.0f}s)."
                break

            if (
                self.runtime.state.emergency_stopped
                or self.runtime.scheduler.is_stopped
                or self.runtime.state.user.override
            ):
                cancelled = True
                status = "cancelled"
                break

            tick_img_path, tick_img_b64 = await self._acquire_tick_image(
                tick_idx=tick_idx,
                explicit_path=image_path,
                explicit_b64=image_base64,
            )
            frame = self.runtime.state.environment
            user_speaking = bool(self.runtime.state.user.speaking)
            logger.info(
                "FridayMode tick=%d task=%s frame=%s coords_valid=%s has_image=%s",
                tick_idx,
                task_id,
                frame.frame_id or "none",
                frame.coordinates_valid,
                bool(tick_img_b64 or tick_img_path),
            )
            inputs = self.context_builder.build(
                text=text,
                recent_actions=list(self._recent_actions),
                frame=frame,
                user_speaking=user_speaking,
                audio_16k_pcm=audio_16k_pcm if tick_idx == 1 else None,
                audio_path=audio_path if tick_idx == 1 else None,
                image_path=tick_img_path,
                image_base64=tick_img_b64,
                max_new_tokens=min(max(32, int(max_new_tokens)), 256),
                request_speech_out=effective_speech_out,
                metadata={**last_meta, "tick": tick_idx, "ui_mode": "friday_mode"},
            )
            last_meta = dict(inputs.metadata or {})

            step_tokens: List[str] = []
            step_done_text = ""
            step_error = ""
            step_cancelled = False
            intent_emitted = False

            async def _on_chunk(chunk: OmniChunk) -> None:
                nonlocal step_done_text, step_error, step_cancelled, intent_emitted
                if chunk.kind == "text":
                    if chunk.text:
                        step_tokens.append(chunk.text)
                        if not intent_emitted:
                            joined = "".join(step_tokens)
                            m = _MIDSTREAM_FUNC_RE.search(joined)
                            if m:
                                intent_emitted = True
                                tool_name = m.group(1).strip()
                                if on_tool_intent is not None:
                                    with contextlib.suppress(Exception):
                                        on_tool_intent(tool_name)
                                with contextlib.suppress(Exception):
                                    await self.runtime.emit(
                                        "tool.intent_started",
                                        {"task_id": task_id, "tool": tool_name, "tick": tick_idx},
                                        source="live_loop",
                                        priority=EventPriority.LIVE_CONVERSATION,
                                        task_id=task_id,
                                    )
                        if on_token is not None:
                            on_token(chunk.text)
                elif chunk.kind == "done":
                    step_done_text = chunk.text or step_done_text
                elif chunk.kind == "audio_24k":
                    if chunk.audio_24k_pcm:
                        all_audio.append(chunk.audio_24k_pcm)
                        if on_audio is not None:
                            on_audio(chunk.audio_24k_pcm, dict(chunk.metadata or {}))
                elif chunk.kind == "cancelled":
                    step_cancelled = True
                elif chunk.kind == "error":
                    step_error = chunk.text or "Generation failed."

            try:
                step_chunks = await self.runtime.run_turn(inputs, on_chunk=_on_chunk)
                all_chunks.extend(step_chunks)
            except asyncio.CancelledError:
                cancelled = True
                status = "cancelled"
                raise
            except Exception as exc:
                error_message = str(exc)
                status = "failed"
                logger.exception("LiveActionLoop tick %d failed", tick_idx)
                break

            if step_cancelled or self.runtime.state.emergency_stopped or self.runtime.state.user.override:
                cancelled = True
                status = "cancelled"
                break

            if step_error:
                error_message = step_error
                status = "failed"
                break

            raw_output = "".join(step_tokens) if step_tokens else step_done_text
            parsed_calls = parse_tool_calls(raw_output)
            step_rec = TurnStepRecord(
                step_index=tick_idx,
                raw_model_text=raw_output,
                tool_calls=parsed_calls,
            )
            steps.append(step_rec)

            # Direct plain-text reply (non-tool branch of `root ::= tool-call | plain-text`):
            # In Voice Mode this pairs with native 24 kHz LiquidCodec audio;
            # in Text Mode it renders straight into stacked dark OLED bubbles.
            if not parsed_calls:
                final_text = raw_output.strip()
                logger.info(
                    "FridayMode tick=%d task=%s reply=%r",
                    tick_idx,
                    task_id,
                    final_text[:160],
                )
                if final_text:
                    resp_payload = {
                        "task_id": task_id,
                        "text": final_text,
                        "bubbles": _split_response_bubbles(final_text),
                        "output_mode": resolved_output_mode,
                    }
                    if on_response is not None:
                        with contextlib.suppress(Exception):
                            on_response(resp_payload)
                    with contextlib.suppress(Exception):
                        await self.runtime.emit(
                            "friday.response",
                            resp_payload,
                            source="live_loop",
                            priority=EventPriority.LIVE_CONVERSATION,
                            task_id=task_id,
                        )
                break

            # Execute strictly one motor/flow tool per tick
            call = parsed_calls[0]
            if call.tool == "wait":
                seconds = call.args.get("seconds", 0.25)
                try:
                    delay = min(max(0.0, float(seconds)), 1.0)
                except (TypeError, ValueError):
                    delay = 0.25
                logger.info("FridayMode tick=%d task=%s tool=wait seconds=%.2f", tick_idx, task_id, delay)
                self._recent_actions.append(_format_action_brief(call, True))
                if delay > 0:
                    await asyncio.sleep(delay)
                final_text = ""
                break

            if call.tool == "highlight":
                raw_x = call.args.get("x")
                raw_y = call.args.get("y")
                env = self.runtime.state.environment
                if env.coordinates_valid:
                    scaled_hl = scale_coordinate_args(
                        "highlight",
                        {"x": raw_x, "y": raw_y},
                        env.dimensions,
                        env.origin,
                    )
                    hl_x, hl_y = scaled_hl.get("x"), scaled_hl.get("y")
                else:
                    hl_x, hl_y = raw_x, raw_y
                payload = {
                    "task_id": task_id,
                    "x": hl_x,
                    "y": hl_y,
                    "label": str(call.args.get("label") or ""),
                }
                if env.coordinates_valid:
                    payload["x_norm"] = raw_x
                    payload["y_norm"] = raw_y
                if on_highlight is not None:
                    with contextlib.suppress(Exception):
                        on_highlight(payload)
                with contextlib.suppress(Exception):
                    await self.runtime.emit(
                        "hud.highlight",
                        payload,
                        source="live_loop",
                        priority=EventPriority.LIVE_CONVERSATION,
                        task_id=task_id,
                    )
                proposal = self.tool_executor.build_proposal(
                    task_id=task_id,
                    tool="highlight",
                    args=dict(call.args),
                    expected_effect=f"Highlight ({payload['x']}, {payload['y']}) on HUD overlay.",
                )
                decision = PolicyDecision(
                    allowed=True,
                    risk_class=RiskClass.READ_ONLY,
                    reason="Read-only HUD highlight.",
                )
                hl_res = ToolExecutionResult(
                    proposal=proposal,
                    decision=decision,
                    executed=True,
                    success=True,
                    verified=True,
                    output=payload,
                    untrusted_summary=f"Highlighted ({payload['x']}, {payload['y']}).",
                )
                step_rec.tool_results.append(hl_res)
                all_tool_results.append(hl_res)
                self._recent_actions.append(_format_action_brief(call, True))
                final_text = payload["label"] or f"Highlighted ({payload['x']}, {payload['y']})."
                logger.info(
                    "FridayMode tick=%d task=%s tool=highlight x=%s y=%s label=%r",
                    tick_idx,
                    task_id,
                    payload["x"],
                    payload["y"],
                    payload["label"],
                )
                break

            # Execute motor tool through shared PolicyBroker + ToolExecutor
            bound_args = self._bind_frame_args(call)
            proposal = self.tool_executor.build_proposal(
                task_id=task_id,
                tool=call.tool,
                args=bound_args,
            )
            exec_res = await self.tool_executor.execute(proposal)
            logger.info(
                "FridayMode tick=%d tool=%s args=%s ok=%s err=%s",
                tick_idx,
                call.tool,
                call.args,
                exec_res.success,
                exec_res.error or ("" if exec_res.decision.allowed else exec_res.decision.reason),
            )
            step_rec.tool_results.append(exec_res)
            all_tool_results.append(exec_res)
            self._recent_actions.append(
                _format_action_brief(call, exec_res.success, exec_res.error or exec_res.decision.reason)
            )

            if (
                self.runtime.state.emergency_stopped
                or self.runtime.scheduler.is_stopped
                or self.runtime.state.user.override
            ):
                cancelled = True
                status = "cancelled"
                break

            if not exec_res.success:
                retries_used += 1
                error_message = exec_res.error or exec_res.decision.reason
                if retries_used > self.max_retries:
                    status = "failed"
                    break

            if tick_idx >= self.max_ticks:
                final_text = f"Completed {tick_idx} live actions."
                break

        if cancelled or self.runtime.state.emergency_stopped:
            status = "cancelled"
        elif status == "completed" and not final_text and not all_tool_results and not error_message:
            # `wait` tick with no spoken output is still a clean completion
            if not any(s.tool_calls and s.tool_calls[0].tool == "wait" for s in steps):
                status = "failed"
                error_message = "Model returned an empty response."

        duration_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0

        if self.persist_episodic_outcomes and status == "completed" and (final_text or all_tool_results):
            self._persist_episodic_summary(
                task_id=task_id,
                goal=text or "[live_voice]",
                answer=final_text or "live action completed",
                tool_results=all_tool_results,
            )

        return TurnRunResult(
            task_id=task_id,
            text=final_text,
            status=status,
            error=error_message,
            chunks=all_chunks,
            audio_chunks=all_audio,
            steps=steps,
            tool_results=all_tool_results,
            memory_ids=[],
            duration_ms=duration_ms,
            metadata=last_meta,
        )

    def _persist_episodic_summary(
        self,
        *,
        task_id: str,
        goal: str,
        answer: str,
        tool_results: Sequence[ToolExecutionResult],
    ) -> None:
        tools_used = ", ".join(r.proposal.tool for r in tool_results[:8])
        summary_parts = [f"FridayMode: {redact_secrets(goal)[:180]}"]
        if tools_used:
            summary_parts.append(f"Actions: {tools_used}")
        summary_parts.append(f"Outcome: {redact_secrets(answer)[:240]}")
        with contextlib.suppress(Exception):
            self.runtime.memory.put(
                tier="episodic",
                kind="task_outcome",
                content=" | ".join(summary_parts),
                provenance="observed_result",
                status="verified",
                task_id=task_id,
            )

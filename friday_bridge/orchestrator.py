"""
Friday Assistant Orchestrator & System Bridge
============================================
Coordinates the entire interaction loop:
1. Continuous background wake word detection ("Hey Friday", "Friday")
2. Immediate desktop interface popup and compositor elevation
3. State synchronization (Listening -> Thinking -> Speaking -> Idle)
4. Visual screen perception (720P/1024px downsampling & coordinate translation)
5. Prompt dispatching to local foundation model inference engines (LFM3-Omni-2B)
6. Token streaming to update the interface display card in real-time
7. Safe AST & JSON computer action execution via FridayComputer & ActionParser
"""

import os
import re
import sys
import time
import uuid
import logging
import threading
from typing import Optional, Callable, Dict, Any, Tuple

from .wake_word import WakeWordDetector
from .interface_client import InterfaceClient
from .inference_connector import InferenceConnector
from friday_harness import FridayComputer, ActionParser, ActionResult, FridayAgentLoop
from friday_harness.safety import redact_secrets

logger = logging.getLogger("FridayOrchestrator")


class FridayOrchestrator:
    """
    Main controller bridging Interface, Audio Wake Word, Computer Harness, and Model Inference.
    """
    VISUAL_KEYWORDS = (
        "click", "haz clic", "clic", "double click", "right click",
        "screen", "pantalla", "window", "ventana", "button", "botón", "boton",
        "zoom", "where", "see", "look", "mira", "screenshot", "captura",
        "drag", "scroll", "icon", "icono", "menu", "menú", "toolbar"
    )

    def __init__(
        self,
        sensitivity: float = 0.50,
        cooldown_sec: float = 2.0,
        preferred_engine: str = "auto",
        device: str = "auto",
        audio_device: Optional[str] = None,
        auto_listen_after_popup: bool = True,
        detector: str = "auto",
        scaling_preset: str = "720P",
        always_capture_screen: bool = False,
        tool_profile: Optional[str] = None,
    ):
        from friday_harness.subagents import SubAgentRegistry
        from friday_harness.tool_registry import ToolRegistry

        self.tool_profile = str(tool_profile or os.environ.get("FRIDAY_TOOL_PROFILE") or "legacy").strip().lower()
        self.tool_registry = ToolRegistry(profile=self.tool_profile)
        self.subagent_registry = SubAgentRegistry(
            tool_profile=self.tool_profile,
            tool_registry=self.tool_registry,
        )
        self.interface = InterfaceClient()
        self.inference = InferenceConnector(preferred_engine=preferred_engine, device=device)
        self.computer = FridayComputer(
            scaling_preset=scaling_preset,
            enable_scaling=True,
            tool_registry=self.tool_registry,
        )
        if hasattr(self.computer, "set_cursor_callback"):
            self.computer.set_cursor_callback(self._on_cursor_moved)
        self.parser = ActionParser(self.computer)
        self.agent_loop = FridayAgentLoop(
            computer=self.computer,
            inference=self.inference,
            parser=self.parser,
            max_steps=4
        )

        self.auto_listen_after_popup = auto_listen_after_popup
        self.always_capture_screen = always_capture_screen
        self.current_rms = 0.0
        self.best_phrase = "None"
        self.best_score = 0.0
        self.best_thresh = 0.70
        self.last_audio_time = time.time()

        self.last_action_result: Optional[ActionResult] = None
        self.last_response_text: str = ""
        self._is_busy: bool = False
        self._abort_event: threading.Event = threading.Event()

        # Pre-load and warm the Q4_K_M foundation model on startup for instant responses
        self.inference.load_engine()

        self.wake_detector = WakeWordDetector(
            sensitivity=sensitivity,
            cooldown_sec=cooldown_sec,
            on_wake_word=self.on_wake_word_detected,
            on_audio_level=self._on_audio_level,
            on_speech_query=self.on_spoken_query_received,
            on_partial_query=self.on_partial_query_received,
            on_interrupt=self.on_voice_interrupt,
            is_window_active_fn=self.interface.is_window_visible,
            is_busy_fn=lambda: self._is_busy,
            audio_device=audio_device,
            detector_engine=detector
        )

        self.is_running = False
        self._current_query_thread: Optional[threading.Thread] = None

    def _on_cursor_moved(self, phys_x: int, phys_y: int, state: str = "moving") -> None:
        """Forwards live MouseController physical cursor coordinates to the UI over IPC."""
        if not self._is_busy or self._abort_event.is_set():
            return
        try:
            self.interface.send_agent_event({
                "event_type": "cursor_moved",
                "task_id": "",
                "timestamp": time.time(),
                "payload": {
                    "x": int(phys_x),
                    "y": int(phys_y),
                    "coordinate_space": "physical",
                    "state": str(state or "moving"),
                },
            })
        except Exception:
            pass

    def _on_audio_level(self, rms: float, best_phrase: str = "None", best_score: float = 0.0, best_thresh: float = 0.70):
        self.current_rms = rms
        self.best_phrase = best_phrase
        self.best_score = best_score
        self.best_thresh = best_thresh
        if rms > 0.002:
            self.last_audio_time = time.time()

    def _requires_visual_context(self, query: str) -> bool:
        """Determines whether the user query requires a downsampled screenshot for visual grounding."""
        if self.always_capture_screen:
            return True
        q_low = query.lower()
        return any(kw in q_low for kw in self.VISUAL_KEYWORDS)

    def on_wake_word_detected(
        self,
        phrase: str,
        confidence: float,
        follow_up_query: Optional[str] = None
    ):
        """
        Triggered whenever 'Hey Friday' or 'Friday' is heard.
        Pops up the assistant window, elevates focus, and listens for spoken instruction.
        If phrase or follow_up_query already includes an inline command (e.g.,
        'Hey Friday, open Spotify'), dispatches it immediately.
        """
        logger.info(f"Wake word triggered: '{phrase}' (confidence: {confidence:.2f})")

        # 1. Pop up app window and trigger listening state
        success = self.interface.popup_and_listen()
        if not success:
            logger.debug("Attempting direct show fallback...")
            self.interface.show()
            self.interface.set_state("listening")

        self.interface.set_text("Escuchando...")

        # 2. Check if an inline instruction was passed with the wake phrase
        inline_cmd = follow_up_query
        if not inline_cmd:
            stripped = re.sub(
                r"^(?:hey\s+friday|friday|hey\s+jarvis|jarvis)[\s,.:;!\-]*",
                "",
                phrase.strip(),
                flags=re.IGNORECASE
            ).strip()
            if stripped:
                inline_cmd = stripped

        if inline_cmd:
            self.on_spoken_query_received(inline_cmd)
        else:
            self.wake_detector._activate_query_listening()

    def on_voice_interrupt(self, barge_text: str = ""):
        """
        Voice barge-in interruption disabled: Friday must not be interrupted
        by voice or background noise while completing a request.
        """
        logger.debug(f"Voice interrupt ignored (busy lock active): '{barge_text}'")

    def _get_active_window_title(self) -> str:
        """Returns the current active window title or 'Desktop' on fallback."""
        try:
            win_info = self.computer.os.get_active_window()
            if isinstance(win_info, dict):
                title = str(win_info.get("title") or "").strip()
                if title and title != "Unknown":
                    return title
        except Exception:
            pass
        return "Desktop"

    @staticmethod
    def _extract_hud_coords(tool_code: str) -> Tuple[Optional[int], Optional[int]]:
        """Extracts (x, y) coordinates from move/click tool_code strings."""
        low = tool_code.lower()
        if "move" not in low and "click" not in low:
            return None, None
        mx = re.search(r"['\"]?x['\"]?\s*[:=]\s*(\d+)", tool_code)
        my = re.search(r"['\"]?y['\"]?\s*[:=]\s*(\d+)", tool_code)
        if mx and my:
            return int(mx.group(1)), int(my.group(1))
        mp = re.search(r"(?:move|click|double_click|right_click)\w*\(\s*(\d+)\s*,\s*(\d+)", low)
        if mp:
            return int(mp.group(1)), int(mp.group(2))
        return None, None

    @staticmethod
    def _is_gui_or_app_action(tool_code: str) -> bool:
        """Returns True when tool_code represents a GUI or desktop app interaction."""
        low = tool_code.lower()
        gui_tokens = (
            "click", "move", "drag", "type_text", "press_key", "hotkey",
            "scroll", "open_", "open_app", "focus_window", "take_screenshot",
            "agent.", "computer.",
        )
        return any(tok in low for tok in gui_tokens)

    def _try_fast_direct_action(self, query: str) -> Optional[ActionResult]:
        """
        Fast-path router for instant deterministic actions (<5 ms):
        - "Open Spotify", "Launch Firefox", "Abre Discord" -> Opens directly without LLM delay.
        - "Minimize", "Hide", "Go to sleep" -> Minimizes UI so model stops listening until wake word.
        - More complex requests ("Code a snake game in python", "Edit ...", "Organize ...") -> Returns None (routed to LLM).
        """
        clean = query.strip().rstrip(".!?")
        low = clean.lower()

        # 1. Minimize / Hide window command
        if low in ("minimize", "hide", "close", "close window", "hide window", "go to sleep", "sleep", "minimizar", "ocultar"):
            self.interface.hide()
            res = ActionResult(
                success=True,
                actions_executed=["interface.hide()"],
                output={"success": True, "action": "Minimized assistant window (wake word required to resume)"}
            )
            self.last_action_result = res
            self.last_response_text = "Minimizing assistant."
            return res

        # 2. Simple "Open <App/URL>" fast-path (must NOT contain complex multi-step or coding clauses)
        complex_markers = (
            " and ", " then ", " with ", " to ", " in ", " from ", " into ",
            "code ", "write ", "create ", "edit ", "organize ", "read ", "script", "file", "folder", "game"
        )
        if not any(m in f" {low} " for m in complex_markers):
            open_match = re.match(
                r"^(?:please\s+)?(?:open|launch|start|abre|abrir|inicia)"
                r"(?:\s+up)?\s+([a-zA-Z0-9_\-\.\/:]+(?:\s+(?:teams|web|chrome|meet))?)$",
                clean,
                flags=re.IGNORECASE
            )
            if open_match:
                target = open_match.group(1).strip()
                if target.lower() not in ("it", "this", "that", "a", "an", "the", "el", "la"):
                    logger.info(f"[Fast-Path Router] Opening '{target}' directly (bypassing LLM)...")
                    self.interface.set_state("thinking")
                    tool_call = f"computer.open_app('{target.lower()}')"
                    agent_reply = (
                        f"Abriendo {target}..."
                        if ("abre" in low or "inicia" in low)
                        else f"Opening {target} for you..."
                    )
                    self.interface.set_harness_step(
                        user_query=clean,
                        agent_text=agent_reply,
                        tool_code=tool_call,
                        tool_output="Ejecutando proceso..." if ("abre" in low) else "Executing process...",
                        success=True
                    )
                    self.interface.update_hud(visible=True, label=f"Opening {target}")
                    try:
                        ok = self.computer.open_app(target.lower())
                    finally:
                        self.interface.update_hud(visible=False)
                    self.interface.set_state("speaking")
                    status_msg = f"Launched {target.lower()} (PID active)" if ok else f"Failed to open {target.lower()}"
                    done_reply = (
                        f"He abierto {target} para ti."
                        if ("abre" in low or "inicia" in low)
                        else f"I've opened {target} for you."
                    )
                    self.interface.set_harness_step(
                        user_query=clean,
                        agent_text=done_reply,
                        tool_code=tool_call,
                        tool_output=status_msg,
                        success=bool(ok)
                    )
                    res = ActionResult(
                        success=bool(ok),
                        actions_executed=[tool_call],
                        output={"success": bool(ok), "action": f"Opened '{target.lower()}' directly"}
                    )
                    self.last_action_result = res
                    self.last_response_text = f"Opening {target}."
                    return res

        return None

    def on_partial_query_received(self, partial_text: str):
        """Updates the UI card in real-time while the user is speaking their instruction."""
        clean_p = partial_text.strip()
        if clean_p:
            self.interface.set_text(f"{clean_p}...")

    def on_spoken_query_received(self, query: str = "", audio_path: Optional[str] = None):
        """
        Invoked when the microphone speech turn finishes after the wake word.
        Forwards the transcribed query and/or raw speech audio to handle_user_query for LFM Omni.
        """
        import os
        clean_q = query.strip()
        has_audio = bool(audio_path and os.path.isfile(audio_path))
        if not clean_q and not has_audio:
            self.interface.set_state("idle")
            self.interface.set_text("¿En qué te puedo ayudar?")
            return

        # Immediately lock busy state and disarm query listener so noise cannot interrupt
        self._is_busy = True
        self.wake_detector._query_listening_active = False

        if clean_q:
            logger.info(f"[Voice command]: \"{clean_q}\"")
        else:
            logger.info(f"[Voice audio stream]: \"{audio_path}\"")

        self.handle_user_query(clean_q, audio_path=audio_path)

    def cancel_current_task(self) -> None:
        """Cancels any currently running agent task and notifies the UI."""
        self._abort_event.set()
        try:
            self.interface.cancel_active_task()
        except Exception:
            pass

    def _is_llm_planning_enabled(self) -> bool:
        """Returns True when a live local LLM engine (non-simulation) is loaded."""
        if hasattr(self.inference, "is_simulation"):
            return not bool(getattr(self.inference, "is_simulation"))
        engine_type = getattr(self.inference, "_engine_type", None)
        if engine_type is not None:
            return str(engine_type).lower() != "simulation"
        pref = str(getattr(self.inference, "preferred_engine", "auto")).lower()
        return pref != "simulation"

    def handle_user_query(
        self,
        query: str,
        audio_path: Optional[str] = None,
        capture_screen: Optional[bool] = None,
        hold_delay_sec: float = 2.5,
        on_complete: Optional[Callable[[ActionResult, str], None]] = None
    ) -> threading.Thread:
        """
        Processes a user query in a non-blocking background thread:
        1. Transitions UI to Thinking
        2. Optionally captures 720P/1024px downsampled screen context
        3. Streams tokens from local LFM3 engine (text / audio / multimodal) to the UI card
        4. Parses and executes Python/JSON computer actions via ActionParser
        5. Updates UI card with ActionResult status and returns to Idle
        """
        # Lock busy state immediately upon entering handle_user_query
        self._is_busy = True
        self.wake_detector._query_listening_active = False

        # Cancel any previous in-flight generation before starting the new one
        self._abort_event.set()
        local_abort = threading.Event()
        self._abort_event = local_abort

        def worker():
            self._is_busy = True
            try:
                # 0. Fast-path router: execute simple "Open <App>" or "Minimize" directly!
                fast_res = self._try_fast_direct_action(query) if query else None
                if fast_res is not None:
                    if on_complete:
                        on_complete(fast_res, self.last_response_text)
                    if hold_delay_sec > 0 and self.interface.is_window_visible():
                        time.sleep(min(hold_delay_sec, 1.5))
                    if self._abort_event is local_abort:
                        self._is_busy = False
                    if self.interface.is_window_visible():
                        self.interface.set_state("listening")
                        self.interface.set_text("Escuchando...")
                        time.sleep(0.3)
                        self.wake_detector._activate_query_listening(reset_recognizer=True)
                    else:
                        self.interface.set_state("idle")
                        self.interface.set_text("¿En qué te puedo ayudar?")
                    return

                # 1. Switch state to Thinking for LLM inference
                self.interface.set_state("thinking")
                if audio_path and not query:
                    self.interface.set_text("Escuchando con LFM Omni...")
                elif query:
                    self.interface.set_text(f"\"{query}\"\n\nPensando...")
                else:
                    self.interface.set_text("Pensando...")

                # 2. Pre-fetch visual screen context if needed
                needs_vision = capture_screen if capture_screen is not None else self._requires_visual_context(query)
                if needs_vision:
                    try:
                        _, meta = self.computer.screenshot(return_format="base64")
                        logger.info(
                            f"Captured screen context: {meta.get('scaled_width')}x{meta.get('scaled_height')} "
                            f"(from {meta.get('physical_width')}x{meta.get('physical_height')})"
                        )
                    except Exception as vis_err:
                        logger.warning(f"Screen capture note: {vis_err}")

                # 3. Run inference with real-time token streaming & abort support
                use_planned_loop = hasattr(self.agent_loop, "run_planned") and callable(
                    getattr(self.agent_loop, "run_planned")
                )
                accumulated_text = []
                speaking_state_sent = False
                last_ui_update = 0.0

                def on_token(token: str):
                    nonlocal speaking_state_sent, last_ui_update
                    if local_abort.is_set():
                        return
                    if use_planned_loop:
                        # Planned loop delivers token_delta via AGENT_EVENT without clearing harness
                        return
                    accumulated_text.append(token)
                    raw_so_far = "".join(accumulated_text)
                    if "```" in raw_so_far:
                        return
                    now = time.perf_counter()
                    if now - last_ui_update < 0.08:
                        return
                    visible_text = ActionParser.strip_code_blocks(raw_so_far)
                    if visible_text:
                        if not speaking_state_sent:
                            self.interface.set_state("speaking")
                            speaking_state_sent = True
                        self.interface.set_text(visible_text)
                        last_ui_update = now

                # 4. Execute query via Plan-and-Execute 1-by-1 Specialist Subagent Loop (or legacy MEA loop)
                task_id = f"task_{int(time.time() * 1000)}"
                task_title = query.strip() or "Voice Request"
                delta_buf: list[str] = []
                delta_meta: Dict[str, Any] = {}
                last_delta_flush = 0.0
                latest_subagent_info: Dict[str, str] = {"step_id": "", "role": "", "name": ""}

                def _flush_token_deltas() -> None:
                    nonlocal last_delta_flush
                    if not delta_buf:
                        return
                    combined = "".join(delta_buf)
                    delta_buf.clear()
                    last_delta_flush = time.perf_counter()
                    ev_payload = dict(delta_meta)
                    ev_payload["payload"] = {"delta": combined}
                    try:
                        self.interface.send_agent_event(ev_payload)
                    except Exception as exc:
                        logger.debug("IPC token_delta forward error: %s", exc)

                def on_event_callback(event: Any) -> None:
                    if local_abort.is_set():
                        return
                    if hasattr(event, "to_dict"):
                        ev_dict = event.to_dict()
                    elif isinstance(event, dict):
                        ev_dict = dict(event)
                    else:
                        ev_dict = {}
                    ev_type = str(ev_dict.get("event_type") or "")
                    if ev_dict.get("step_id"):
                        latest_subagent_info["step_id"] = str(ev_dict["step_id"])
                    if ev_dict.get("subagent_role"):
                        latest_subagent_info["role"] = str(ev_dict["subagent_role"])
                    if ev_dict.get("subagent_name"):
                        latest_subagent_info["name"] = str(ev_dict["subagent_name"])

                    if ev_type == "token_delta":
                        delta = str((ev_dict.get("payload") or {}).get("delta") or "")
                        if delta:
                            delta_buf.append(delta)
                            delta_meta.clear()
                            delta_meta.update({k: v for k, v in ev_dict.items() if k != "payload"})
                            if time.perf_counter() - last_delta_flush >= 0.08:
                                _flush_token_deltas()
                        return

                    _flush_token_deltas()
                    try:
                        self.interface.send_agent_event(ev_dict)
                    except Exception as exc:
                        logger.debug("IPC agent_event forward error: %s", exc)

                def ipc_human_hook(tool_name: str, args: Dict[str, Any], tier: Any, reason: str) -> bool:
                    if local_abort.is_set():
                        return False
                    _flush_token_deltas()
                    tier_val = tier.value if hasattr(tier, "value") else str(tier)
                    confirm_payload = {
                        "request_id": f"confirm-{uuid.uuid4().hex[:8]}",
                        "task_id": task_id,
                        "step_id": latest_subagent_info.get("step_id", ""),
                        "subagent_role": latest_subagent_info.get("role", ""),
                        "subagent_name": latest_subagent_info.get("name", ""),
                        "action": ActionParser.strip_emojis(str(tool_name)),
                        "args": redact_secrets(args if isinstance(args, dict) else {"value": args}),
                        "risk_tier": str(tier_val),
                        "reason": ActionParser.strip_emojis(str(reason)),
                        "timeout_s": 60.0,
                    }
                    try:
                        return bool(self.interface.request_confirmation(confirm_payload, timeout_s=60.0))
                    except Exception as exc:
                        logger.warning("IPC confirmation request failed closed: %s", exc)
                        return False

                def _build_subtasks(contract_obj: Any, initial: bool = False):
                    milestones = getattr(contract_obj, "milestones", None) or []
                    idx = getattr(contract_obj, "current_milestone_idx", 0)
                    completed = getattr(contract_obj, "completed_milestones", []) or []
                    items = []
                    for i, m in enumerate(milestones):
                        if initial:
                            st = "active" if i == 0 else "pending"
                        elif i < idx or m in completed:
                            st = "done"
                        elif i == idx:
                            st = "active"
                        else:
                            st = "pending"
                        items.append({"title": m, "status": st})
                    return items

                def on_plan_callback(contract_obj: Any):
                    if use_planned_loop:
                        return
                    active_win = self._get_active_window_title()
                    self.interface.update_task({
                        "task_id": task_id,
                        "title": task_title,
                        "user_query": query,
                        "subtasks": _build_subtasks(contract_obj, initial=True),
                        "progress_pct": 5,
                        "active_window": active_win,
                    })

                def on_progress_callback(contract_obj: Any):
                    if use_planned_loop:
                        return
                    active_win = self._get_active_window_title()
                    subtasks = _build_subtasks(contract_obj, initial=False)
                    total = len(subtasks)
                    done_count = sum(1 for s in subtasks if s["status"] == "done")
                    if total > 0:
                        progress_pct = 100 if done_count >= total else max(5, int((done_count / total) * 100))
                    else:
                        progress_pct = 100 if getattr(contract_obj, "completed_milestones", None) else 50
                    self.interface.update_task({
                        "task_id": task_id,
                        "title": task_title,
                        "user_query": query,
                        "subtasks": subtasks,
                        "progress_pct": progress_pct,
                        "active_window": active_win,
                    })

                def on_step_callback(step: int, raw_text: str, act_res: Optional[ActionResult], audit: Optional[Any]):
                    if not act_res:
                        return
                    conversational = ActionParser.strip_code_blocks(raw_text)
                    tool_code = "\n".join(act_res.actions_executed) if act_res.actions_executed else ""
                    tool_out = "Verified" if (audit and getattr(audit, "passed", False)) else "Executed"
                    if audit and getattr(audit, "reason", None):
                        tool_out = audit.reason[:120]
                    elif isinstance(act_res.output, dict):
                        tool_out = act_res.output.get("action", str(act_res.output)[:120])
                    elif act_res.output:
                        tool_out = str(act_res.output)[:120]

                    if not use_planned_loop:
                        fallback_agent = f"Step {step} completed." if tool_code else "Done."
                        self.interface.set_harness_step(
                            user_query=query,
                            agent_text=conversational if conversational else fallback_agent,
                            tool_code=tool_code,
                            tool_output=tool_out,
                            success=act_res.success
                        )
                    if not use_planned_loop and tool_code and self._is_gui_or_app_action(tool_code):
                        if act_res.success:
                            hx, hy = self._extract_hud_coords(tool_code)
                            hud_label = tool_code.splitlines()[-1].strip()[:64]
                            self.interface.update_hud(
                                visible=True,
                                label=hud_label,
                                x=hx,
                                y=hy,
                                is_model_coords=True,
                            )
                        else:
                            self.interface.update_hud(visible=False)

                try:
                    if use_planned_loop:
                        loop_res = self.agent_loop.run_planned(
                            user_goal=query,
                            inference_fn=self.inference,
                            registry=self.subagent_registry,
                            on_token=on_token,
                            on_step=on_step_callback,
                            on_plan=on_plan_callback,
                            on_progress=on_progress_callback,
                            on_event=on_event_callback,
                            abort_event=local_abort,
                            human_hook=ipc_human_hook,
                            llm_planning=self._is_llm_planning_enabled(),
                            task_id=task_id,
                        )
                        _flush_token_deltas()
                    else:
                        loop_res = self.agent_loop.run(
                            prompt=query,
                            on_token=on_token,
                            on_step=on_step_callback,
                            abort_event=local_abort,
                            auto_capture_screen=needs_vision,
                            on_plan=on_plan_callback,
                            on_progress=on_progress_callback,
                        )
                finally:
                    self.interface.update_hud(visible=False)

                # If interrupted by user voice/stop during generation, exit cleanly
                if local_abort.is_set():
                    logger.info("Agent loop aborted by user cancellation.")
                    return

                final_text = loop_res.get("final_response", "") or loop_res.get("final_text", "")
                self.last_response_text = final_text

                action_result = ActionResult(
                    success=loop_res.get("success", True),
                    actions_executed=loop_res.get("actions_executed", []),
                    output=loop_res.get("verified_facts", {}),
                    thought=loop_res.get("thought")
                )
                self.last_action_result = action_result

                # 5. Final UI state transition
                self.interface.set_state("speaking")
                if not use_planned_loop and not action_result.actions_executed:
                    card_summary = ActionParser.summarize_result(action_result, final_text)
                    self.interface.set_text(card_summary)
                else:
                    logger.info(
                        f"Agent loop completed: {len(action_result.actions_executed)} action(s) executed: "
                        f"{action_result.actions_executed}"
                    )

                if on_complete:
                    on_complete(action_result, final_text)

                # 6. Keep assistant busy lock active while presenting/holding response
                # so room noise or speech does not interrupt or trigger a new turn
                if hold_delay_sec > 0:
                    time.sleep(hold_delay_sec)

                # ONLY now that execution and hold delay are completely finished, release busy lock
                if self._abort_event is local_abort:
                    self._is_busy = False

                if self.interface.is_window_visible():
                    self.interface.set_state("listening")
                    self.interface.set_text("Escuchando...")
                    time.sleep(0.3)
                    self.wake_detector._activate_query_listening(reset_recognizer=True)
                else:
                    self.interface.set_state("idle")
                    self.interface.set_text("¿En qué te puedo ayudar?")

            except Exception as e:
                logger.error(f"Error during query execution: {e}", exc_info=True)
                self.last_action_result = ActionResult(success=False, error=str(e))
                self.interface.set_text("Error procesando solicitud")
                self.interface.set_state("idle")
            finally:
                if self._abort_event is local_abort:
                    self._is_busy = False

        self._current_query_thread = threading.Thread(target=worker, daemon=True)
        self._current_query_thread.start()
        return self._current_query_thread

    def start(self):
        """Starts live microphone listening."""
        if self.is_running:
            return
        self.is_running = True
        logger.info("Starting Friday Assistant Orchestrator...")
        self.wake_detector.start_listening_mic()

    def stop(self):
        """Stops live listening."""
        self.is_running = False
        self.wake_detector.stop_listening()
        logger.info("Friday Assistant Orchestrator stopped.")

    def run_forever(self, show_live_meter: bool = True):
        """Runs the orchestrator daemon loop until interrupted."""
        self.start()
        time.sleep(0.3)
        backend = self.wake_detector.streamer.active_backend or "Unknown / Reconnecting..."

        print("\n" + "=" * 68)
        print("  Friday Voice & Interface Bridge Running")
        print(f"  • Microphone Input Backend: {backend}")
        print("  • Wake Phrases: 'Hey Friday' / 'Friday'")
        print("  • Action: Pops up desktop UI in Listening state")
        print("  • Press Ctrl+C to terminate.")
        print("=" * 68 + "\n")

        try:
            while self.is_running:
                if show_live_meter:
                    rms = self.current_rms
                    bars = int(min(1.0, rms * 15.0) * 12)
                    meter = "#" * bars + "-" * (12 - bars)
                    status = "[VOICE ACTIVE]" if rms >= 0.003 else "[WAITING]     "
                    backend_label = self.wake_detector.streamer.active_backend or "Searching..."

                    if self.best_score >= 0.15:
                        match_info = f"Match: '{self.best_phrase[:12]}' {self.best_score:.2f} / {self.best_thresh:.2f}"
                    elif rms >= 0.005:
                        match_info = "Analyzing voice..."
                    else:
                        match_info = "Listening for 'Friday'..."

                    # \x1b[K clears to the end of the line, preventing terminal corruption
                    sys.stdout.write(f"\r{status} [{meter}] RMS: {rms:.4f} | {match_info:<36} | {backend_label}\x1b[K")
                    sys.stdout.flush()
                time.sleep(0.06)
        except KeyboardInterrupt:
            print("\n\nShutting down Friday Bridge...")
            self.stop()

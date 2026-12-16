"""
Background Worker Architecture for Friday
Ensures audio capture, Faster-Whisper speech recognition, and multi-step agent
harness execution never block the main Qt GUI thread or drop animation frames.
"""

import os
import time
import re
import uuid
import collections
import threading
import logging
from contextlib import contextmanager
from functools import partial
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
import numpy as np

from .execution_control import ExecutionControl, guarded_policy
from .native_response import chat_prompt, is_conversational_query, literal_query, visible_reply
from .request_context import (
    ContextualInference,
    RequestContext,
    RequestContextError,
    capture_agent_screen,
)
from .state import AssistantState

# Compatible with PyQt6 / PySide6
try:
    from PyQt6.QtCore import QCoreApplication, QObject, QThread, pyqtSignal, pyqtSlot
except ImportError:
    from PySide6.QtCore import QCoreApplication, QObject, QThread, Signal as pyqtSignal, Slot as pyqtSlot

logger = logging.getLogger("FridayWorkers")


def _downsample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Fast sample-rate conversion to 16kHz float32 mono for Whisper."""
    flat = audio.flatten()
    if orig_sr == 16000:
        return flat.astype(np.float32)
    elif orig_sr == 48000:
        return flat[::3].astype(np.float32)
    else:
        target_len = int(len(flat) * 16000 / orig_sr)
        if target_len <= 0:
            return np.zeros(0, dtype=np.float32)
        indices = np.linspace(0, len(flat) - 1, target_len)
        return np.interp(indices, np.arange(len(flat)), flat).astype(np.float32)


class AudioCaptureWorker(QObject):
    """Captures requested voice input on a dedicated thread and transcribes it locally."""

    amplitude_ready = pyqtSignal(float)
    speech_detected = pyqtSignal()
    speech_ended = pyqtSignal()
    transcription_ready = pyqtSignal(str)
    listening_timeout = pyqtSignal()
    capture_error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, sample_rate: int = 16000, chunk_size: int = 1024):
        super().__init__()
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self._lock = threading.Condition()
        self._transcription_lock = threading.Lock()
        self._stopped = False
        self._generation = 0
        self._is_listening = False
        self._speech_detected = False
        self._listen_start_time = 0.0
        self._last_voice_time = 0.0
        self._consecutive_voice_frames = 0
        self._audio_buffer: List[np.ndarray] = []
        self._pre_buffer = collections.deque(maxlen=15)

    @pyqtSlot(bool)
    def set_listening(self, active: bool) -> None:
        """Thread-safe request to start or cancel recording and pending transcription."""
        with self._lock:
            if self._stopped or (active and self._is_listening):
                return
            self._generation += 1
            self._is_listening = active
            self._speech_detected = False
            self._consecutive_voice_frames = 0
            self._audio_buffer.clear()
            self._pre_buffer.clear()
            self._lock.notify_all()

    @pyqtSlot()
    def start_capture(self) -> None:
        """Wait for an explicit listening request before opening the microphone."""
        try:
            while True:
                with self._lock:
                    self._lock.wait_for(lambda: self._stopped or self._is_listening)
                    if self._stopped:
                        return
                    generation = self._generation
                self._capture_session(generation)
        finally:
            self.finished.emit()

    def _capture_session(self, generation: int) -> None:
        try:
            import sounddevice as sd

            supported_rate = self.sample_rate
            for rate in dict.fromkeys((self.sample_rate, 48000, 44100)):
                try:
                    sd.check_input_settings(samplerate=rate, channels=1)
                except (ValueError, sd.PortAudioError):
                    continue
                supported_rate = rate
                break

            def audio_callback(indata, _frames, _time_info, _status) -> None:
                with self._lock:
                    if self._is_listening and generation == self._generation:
                        self._capture_frame(indata, supported_rate)

            with self._lock:
                if not self._is_listening or generation != self._generation:
                    return
                self._listen_start_time = time.monotonic()
                self._last_voice_time = self._listen_start_time

            timed_out = False
            with sd.InputStream(
                samplerate=supported_rate, channels=1, blocksize=self.chunk_size,
                callback=audio_callback,
            ):
                with self._lock:
                    while self._is_listening and generation == self._generation:
                        limit = 45.0 if self._speech_detected else 5.5
                        remaining = self._listen_start_time + limit - time.monotonic()
                        if remaining <= 0:
                            self._is_listening = False
                            timed_out = not self._speech_detected
                            if not timed_out:
                                self.speech_ended.emit()
                            break
                        self._lock.wait(timeout=remaining)

            with self._lock:
                if generation != self._generation:
                    return
                if timed_out or not self._audio_buffer:
                    self.listening_timeout.emit()
                    return
                audio = np.concatenate(self._audio_buffer)
                self._audio_buffer.clear()
                self._pre_buffer.clear()

            threading.Thread(
                target=self._transcribe_and_dispatch,
                args=(audio, generation),
                name="Friday speech transcription",
                daemon=True,
            ).start()
        except Exception:
            logger.warning("Audio capture unavailable.", exc_info=True)
            self._fail_session(generation, "Microphone unavailable. Check the active input device and permissions.")

    def _capture_frame(self, samples: np.ndarray, sample_rate: int) -> None:
        """Process one PortAudio frame while the capture condition is held."""
        rms = float(np.sqrt(np.mean(samples ** 2)))
        self.amplitude_ready.emit(min(1.0, rms * 15.0))
        chunk = _downsample_to_16k(samples, sample_rate)
        now = time.monotonic()
        if not self._speech_detected:
            if rms < 0.014:
                self._consecutive_voice_frames = max(0, self._consecutive_voice_frames - 1)
                self._pre_buffer.append(chunk)
                return
            self._consecutive_voice_frames += 1
            if self._consecutive_voice_frames < 4:
                self._pre_buffer.append(chunk)
                return
            self._speech_detected = True
            self._last_voice_time = now
            self._audio_buffer.extend(self._pre_buffer)
            self._audio_buffer.append(chunk)
            self.speech_detected.emit()
            self._lock.notify_all()
            return

        self._audio_buffer.append(chunk)
        if rms >= 0.014:
            self._last_voice_time = now
        elif now - self._last_voice_time >= 1.5:
            self._is_listening = False
            self.speech_ended.emit()
            self._lock.notify_all()

    def _fail_session(self, generation: int, message: str) -> None:
        with self._lock:
            if generation == self._generation:
                self._is_listening = False
                self.capture_error.emit(message)

    def _transcribe_and_dispatch(self, pcm_audio: np.ndarray, generation: int) -> None:
        """Verify that the capture still belongs to the current listening session."""
        try:
            from friday_bridge.whisper_transcriber import WhisperTranscriber
            from friday_harness.action_parser import ActionParser

            with self._transcription_lock:
                with self._lock:
                    if generation != self._generation:
                        return
                transcript = WhisperTranscriber.get_instance().transcribe(pcm_audio)
            clean_text = ActionParser.strip_emojis(transcript or "").strip()
            with self._lock:
                if generation != self._generation:
                    return
                if clean_text:
                    self.transcription_ready.emit(clean_text)
                else:
                    self.listening_timeout.emit()
        except Exception:
            logger.warning("Local speech transcription failed.", exc_info=True)
            self._fail_session(generation, "Friday couldn't transcribe the recording.")

    @pyqtSlot()
    def stop_capture(self) -> None:
        """Allow the owning GUI thread to wake and stop the capture loop."""
        with self._lock:
            self._stopped = True
            self._generation += 1
            self._is_listening = False
            self._lock.notify_all()


def _get_active_window_title(computer: Any) -> str:
    """Safely returns the active window title stripped of emojis, defaulting to 'Desktop'."""
    if computer is None:
        return "Desktop"
    try:
        from friday_harness.action_parser import ActionParser
        win_info = computer.os.get_active_window()
        if isinstance(win_info, dict):
            title = ActionParser.strip_emojis(str(win_info.get("title") or "")).strip()
            if title and title != "Unknown":
                return title
    except Exception:
        pass
    return "Desktop"


def _capture_visual_frame(computer: Any) -> tuple[str, str, int, int]:
    frame, dimensions = computer.screenshot(return_format="base64")
    return (
        frame, _get_active_window_title(computer),
        dimensions["scaled_width"], dimensions["scaled_height"],
    )


def _extract_cursor_coords(tool_code: str, action_res: Any = None) -> Tuple[Optional[int], Optional[int]]:
    """Extracts (x, y) cursor coordinates from move/click tool calls or outputs."""
    low = (tool_code or "").lower()
    if "move" in low or "click" in low:
        mx = re.search(r"['\"]?x['\"]?\s*[:=]\s*(\d+)", tool_code)
        my = re.search(r"['\"]?y['\"]?\s*[:=]\s*(\d+)", tool_code)
        if mx and my:
            return int(mx.group(1)), int(my.group(1))
        mp = re.search(r"(?:move|click|double_click|right_click)\w*\(\s*(\d+)\s*,\s*(\d+)", low)
        if mp:
            return int(mp.group(1)), int(mp.group(2))

    if action_res is not None and isinstance(getattr(action_res, "output", None), dict):
        out = action_res.output
        if isinstance(out.get("x"), (int, float)) and isinstance(out.get("y"), (int, float)):
            return int(out["x"]), int(out["y"])
        to_pt = out.get("to")
        if isinstance(to_pt, (list, tuple)) and len(to_pt) >= 2:
            if isinstance(to_pt[0], (int, float)) and isinstance(to_pt[1], (int, float)):
                return int(to_pt[0]), int(to_pt[1])
    return None, None


def _extract_context_targets(tool_code: str, action_res: Any = None, audit_rep: Any = None) -> Tuple[str, str]:
    """Extracts target_app and target_file hints from executed tool calls and audit facts."""
    from friday_harness.action_parser import ActionParser
    target_app = ""
    target_file = ""

    if tool_code:
        m_app = re.search(r"(?:open_app|focus_window|open)\(\s*(?:app_name\s*=\s*)?['\"]([^'\"]+)['\"]", tool_code)
        if m_app:
            target_app = m_app.group(1).strip()
        elif "open_spotify" in tool_code:
            target_app = "spotify"
        elif "open_youtube" in tool_code:
            target_app = "youtube"
        elif "open_discord" in tool_code:
            target_app = "discord"
        elif "open_teams" in tool_code:
            target_app = "teams"
        elif "open_whatsapp" in tool_code:
            target_app = "whatsapp"
        elif "open_slack" in tool_code:
            target_app = "slack"

        m_file = re.search(
            r"(?:file_path|path|filename)\s*=\s*['\"]([^'\"]+)['\"]"
            r"|(?:read_file|write_file|create_file|open_document)\(\s*['\"]([^'\"]+)['\"]",
            tool_code,
        )
        if m_file:
            target_file = (m_file.group(1) or m_file.group(2) or "").strip()

    if audit_rep is not None and isinstance(getattr(audit_rep, "verified_facts", None), dict):
        facts = audit_rep.verified_facts
        if not target_app and facts.get("app_name"):
            target_app = str(facts["app_name"])
        if not target_file:
            for key in ("file_path", "path", "document_path"):
                if facts.get(key):
                    target_file = str(facts[key])
                    break

    if not target_file and action_res is not None and isinstance(getattr(action_res, "output", None), dict):
        out = action_res.output
        for key in ("path", "file_path"):
            if out.get(key):
                target_file = str(out[key])
                break

    return (
        ActionParser.strip_emojis(target_app).strip(),
        ActionParser.strip_emojis(target_file).strip(),
    )


def _extract_screenshot_b64(action_res: Any) -> str:
    """Extracts base64 screenshot payload from an ActionResult if present."""
    if action_res is None:
        return ""
    sdata = getattr(action_res, "screenshot_data", None)
    if isinstance(sdata, dict) and sdata.get("base64_image"):
        return str(sdata["base64_image"])
    out = getattr(action_res, "output", None)
    if isinstance(out, dict) and out.get("base64_image"):
        return str(out["base64_image"])
    return ""


def _build_subtask_dicts(contract: Any, initial: bool = False) -> List[Dict[str, str]]:
    """Converts TaskContract milestones into UI subtask dicts with zero emojis."""
    from friday_harness.action_parser import ActionParser
    milestones = getattr(contract, "milestones", None) or []
    idx = getattr(contract, "current_milestone_idx", 0)
    completed = getattr(contract, "completed_milestones", None) or []
    items: List[Dict[str, str]] = []
    for i, m in enumerate(milestones):
        if initial:
            status = "active" if i == 0 else "pending"
        elif i < idx or m in completed:
            status = "done"
        elif i == idx:
            status = "active"
        else:
            status = "pending"
        items.append({
            "title": ActionParser.strip_emojis(str(m)).strip(),
            "status": status,
        })
    return items


_SHARED_CONNECTOR_LOCK = threading.Lock()
_SHARED_INFERENCE_CONNECTOR: Any = None


class HarnessExecutionWorker(QObject):
    """
    Executes multi-step agent harness requests asynchronously in a dedicated QThread:
    - Runs Fast-Path deterministic actions (open app, hide, sleep) in <5ms
    - Runs full FridayAgentLoop MEA cycle with ground-truth auditing and computer-use tools
    - Emits live harness step updates (user query, agent thought, tool code, tool output, success)
    - Emits structured task, subtask, context, and HUD overlay hints
    - Emits real-time tokens to the UI
    - Strips all emojis strictly across all fields
    """
    harness_step_ready = pyqtSignal(str, str, str, str, bool)
    token_emitted = pyqtSignal(str)
    state_changed = pyqtSignal(str)
    execution_complete = pyqtSignal(str)
    finished = pyqtSignal()
    task_initialized = pyqtSignal(dict)
    subtask_updated = pyqtSignal(dict)
    context_updated = pyqtSignal(dict)
    hud_hint = pyqtSignal(dict)
    agent_event_emitted = pyqtSignal(dict)
    approval_requested = pyqtSignal(dict)
    ui_visibility_requested = pyqtSignal(bool, object)
    capture_mute_requested = pyqtSignal(bool, object)
    display_controller_ready = pyqtSignal(object)

    def __init__(
        self,
        query: str = "",
        parent=None,
        *,
        task_id: Optional[str] = None,
        workspace_root: Optional[Path] = None,
        llm_planning: Optional[bool] = None,
        approval_timeout_s: float = 60.0,
        attachments: tuple[str, ...] = (),
        conversation_history: tuple[tuple[str, str], ...] = (),
        include_screen: bool = False,
        read_only: bool = False,
        native_chat: bool = False,
        tool_profile: Optional[str] = None,
        run_dir: Optional[Path] = None,
        save_metrics: bool = False,
        save_logs: bool = False,
    ):
        super().__init__(parent)
        self.query = query
        self._task_id = task_id
        self._workspace_root = workspace_root
        self._llm_planning = llm_planning
        self._approval_timeout_s = max(1.0, float(approval_timeout_s))
        self._attachments = tuple(attachments)
        self._conversation_history = tuple(conversation_history)
        self._include_screen = include_screen
        self._read_only = read_only
        self._native_chat = native_chat
        self._tool_profile = str(tool_profile or os.environ.get("FRIDAY_TOOL_PROFILE") or "legacy").strip().lower()
        self._run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else None
        self._save_metrics = bool(save_metrics)
        self._save_logs = bool(save_logs)
        self._tool_registry = None
        self._connector = None
        self._computer = None
        self._parser = None
        self._control = ExecutionControl()
        self._approval_lock = threading.Lock()
        self._pending_approvals: Dict[str, Tuple[threading.Event, List[bool]]] = {}
        self._stealth_lock = threading.Lock()
        self._stealth_depth: int = 0
        self._active_step_meta: Dict[str, str] = {"step_id": "", "subagent_role": "", "subagent_name": ""}

    def cancel(self) -> None:
        """Signals cancellation to the active agent loop and fails-closed any pending approval."""
        self._control.cancel()
        with self._approval_lock:
            for ev, box in list(self._pending_approvals.values()):
                box[0] = False
                ev.set()

    @property
    def is_paused(self) -> bool:
        return self._control.paused

    def pause(self) -> bool:
        """Pause as soon as the worker reaches an inference or tool checkpoint."""
        return self._control.pause()

    def resume(self) -> bool:
        return self._control.resume()

    def resolve_approval(self, request_id: str, approved: bool) -> None:
        """Resolves a pending interactive HITL confirmation request from the UI thread."""
        with self._approval_lock:
            entry = self._pending_approvals.get(request_id)
            if entry is None and not request_id and self._pending_approvals:
                entry = next(iter(self._pending_approvals.values()))
            if entry is not None:
                ev, box = entry
                if ev.is_set():
                    return
                box[0] = bool(approved) and not self._control.cancelled
                ev.set()

    def _has_approval_listener(self) -> bool:
        """Returns True if at least one slot is connected to approval_requested."""
        try:
            return int(self.receivers(self.approval_requested)) > 0
        except Exception:
            return True

    def _has_ui_visibility_listener(self) -> bool:
        """Returns True if a GUI window is listening to ui_visibility_requested."""
        try:
            return int(self.receivers(self.ui_visibility_requested)) > 0
        except Exception:
            return False

    def _request_ui_hidden(self, hidden: bool, timeout_s: float = 1.0) -> None:
        """Marshal a stealth hide/restore request to the Qt main thread and wait for compositor settle."""
        if not self._has_ui_visibility_listener():
            return
        ack = threading.Event()
        self.ui_visibility_requested.emit(bool(hidden), ack)
        app = QCoreApplication.instance()
        # Avoid deadlocking if called synchronously on the Qt main thread (e.g., unit tests).
        if app is not None and QThread.currentThread() == app.thread():
            return
        effective_timeout = max(0.1, float(timeout_s))
        if not hidden and self._control.cancelled:
            effective_timeout = min(effective_timeout, 0.15)
        deadline = time.monotonic() + effective_timeout
        while not ack.is_set():
            if hidden and self._control.cancelled:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            ack.wait(timeout=min(0.02, remaining))

    def _has_capture_mute_listener(self) -> bool:
        """Returns True if a GUI window is listening to capture_mute_requested."""
        try:
            return int(self.receivers(self.capture_mute_requested)) > 0
        except Exception:
            return False

    def _request_capture_muted(self, muted: bool, timeout_s: float = 0.6) -> None:
        """Temporarily mute/unmute the overlay canvas during a screenshot frame without wiping cues."""
        if not self._has_capture_mute_listener():
            return
        ack = threading.Event()
        self.capture_mute_requested.emit(bool(muted), ack)
        app = QCoreApplication.instance()
        if app is not None and QThread.currentThread() == app.thread():
            return
        deadline = time.monotonic() + max(0.08, float(timeout_s))
        while not ack.is_set():
            if muted and self._control.cancelled:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            ack.wait(timeout=min(0.02, remaining))

    @contextmanager
    def _capture_ui_guard(self):
        """
        Ensures clean, unobstructed screenshots without destroying live visual cues:
        - Hides the Friday sidebar if not already stealth-hidden
        - Briefly mutes the click-through overlay canvas during capture only, then restores it
        """
        with self._stealth_lock:
            already_stealth = self._stealth_depth > 0
        if already_stealth:
            self._request_capture_muted(True)
            try:
                yield
            finally:
                self._request_capture_muted(False)
            return

        with self._stealth_ui_context():
            self._request_capture_muted(True)
            try:
                yield
            finally:
                self._request_capture_muted(False)

    def _on_cursor_moved(self, phys_x: int, phys_y: int, state: str = "moving") -> None:
        """Forwards live MouseController physical coordinates to the UI overlay."""
        if self._control.cancelled:
            return
        self.agent_event_emitted.emit({
            "event_type": "cursor_moved",
            "task_id": self._task_id or "",
            "timestamp": time.time(),
            "payload": {
                "x": int(phys_x),
                "y": int(phys_y),
                "coordinate_space": "physical",
                "state": str(state or "moving"),
            },
        })

    @contextmanager
    def _stealth_ui_context(self):
        """Reentrant context that keeps Friday's sidebar hidden during visual GUI tasks."""
        with self._stealth_lock:
            self._stealth_depth += 1
            first_entry = self._stealth_depth == 1
        if first_entry:
            self._request_ui_hidden(True)
        try:
            yield
        finally:
            should_restore = False
            with self._stealth_lock:
                if self._stealth_depth > 0:
                    self._stealth_depth -= 1
                    should_restore = self._stealth_depth == 0
            if should_restore or (first_entry and self._stealth_depth == 0):
                self._request_ui_hidden(False)

    @contextmanager
    def _suspend_stealth_ui(self):
        """Temporarily bring Friday back on screen (e.g., for human approval prompts)."""
        with self._stealth_lock:
            was_hidden = self._stealth_depth > 0
        if was_hidden:
            self._request_ui_hidden(False)
        try:
            yield
        finally:
            if was_hidden and not self._control.cancelled:
                self._request_ui_hidden(True)

    def _should_use_llm_planning(self, connector: Any) -> bool:
        if self._llm_planning is not None:
            return bool(self._llm_planning)
        if hasattr(connector, "is_simulation"):
            return not bool(getattr(connector, "is_simulation"))
        engine_type = getattr(connector, "_engine_type", None)
        if engine_type is None and hasattr(connector, "load_engine"):
            try:
                connector.load_engine()
                engine_type = getattr(connector, "_engine_type", None)
            except Exception:
                engine_type = "simulation"
        return str(engine_type or "simulation").lower() != "simulation"

    def _get_connector(self):
        from friday_bridge.inference_connector import InferenceConnector

        global _SHARED_INFERENCE_CONNECTOR
        if self._connector is None:
            with _SHARED_CONNECTOR_LOCK:
                if _SHARED_INFERENCE_CONNECTOR is None:
                    project_root = Path(__file__).resolve().parents[3]
                    _SHARED_INFERENCE_CONNECTOR = InferenceConnector(project_root=project_root)
                self._connector = _SHARED_INFERENCE_CONNECTOR
        return self._connector

    def _get_components(self):
        from friday_harness import FridayComputer, ActionParser, ToolRegistry

        connector = self._get_connector()
        if self._tool_registry is None:
            self._tool_registry = ToolRegistry(profile=self._tool_profile)
        if self._computer is None:
            self._computer = FridayComputer(
                scaling_preset="720P",
                enable_scaling=True,
                tool_registry=self._tool_registry,
            )
            if hasattr(self._computer, "set_cursor_callback"):
                self._computer.set_cursor_callback(self._on_cursor_moved)
            if getattr(self._computer, "display", None) is not None:
                self.display_controller_ready.emit(self._computer.display)
            if self._native_chat:
                self._computer.screenshot = partial(
                    capture_agent_screen,
                    self._computer.display,
                    allowed=self._include_screen,
                    cancelled=self._control.is_set,
                    capture_guard=self._capture_ui_guard,
                )
        if self._parser is None:
            self._parser = ActionParser(self._computer)

        return connector, self._computer, self._parser

    @pyqtSlot()
    def run(self) -> None:
        try:
            if self._control.is_set():
                self.execution_complete.emit("Task cancelled.")
                return
            self._run_request()
        except RequestContextError as error:
            self.execution_complete.emit(f"Error: {error}")
        except Exception as error:
            logger.exception("Harness execution failed.")
            self.execution_complete.emit(f"Error: {error}")
        finally:
            need_restore = False
            with self._stealth_lock:
                if self._stealth_depth > 0:
                    self._stealth_depth = 0
                    need_restore = True
            if need_restore:
                self._request_ui_hidden(False)
            self._control.finish()
            self.finished.emit()

    def _run_request(self) -> None:
        import sys
        from pathlib import Path
        proj_root = Path(__file__).resolve().parent.parent.parent.parent
        if str(proj_root) not in sys.path:
            sys.path.insert(0, str(proj_root))

        from friday_harness.action_parser import ActionParser

        clean_query = ActionParser.strip_emojis(self.query).strip()
        if not clean_query and self._attachments:
            clean_query = "Summarize the attached files."
        if not clean_query:
            return

        self.state_changed.emit(AssistantState.THINKING.value)
        task_id = self._task_id or f"task_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        if self._native_chat and not self._read_only and is_conversational_query(
            clean_query, has_reference=bool(self._attachments or self._include_screen),
            has_history=bool(self._conversation_history),
        ):
            self._run_chat(clean_query, self._prepare_context())
            return

        # 1. Check Fast-Path direct actions (<5ms)
        low = clean_query.lower().rstrip(".!?")
        is_spanish = any(w in low for w in ("abre", "abrir", "inicia", "iniciar", "hola", "por favor"))
        direct_actions_allowed = not (self._attachments or self._include_screen or self._read_only)

        if direct_actions_allowed and low in ("minimize", "hide", "close", "close window", "hide window", "go to sleep", "sleep", "minimizar", "ocultar"):
            active_win = _get_active_window_title(self._computer)
            subtask_title = ActionParser.strip_emojis(
                "Minimizar asistente" if is_spanish else "Minimize assistant window"
            )
            transcript = "Minimizando ventana del asistente."
            self.task_initialized.emit({
                "task_id": task_id,
                "title": clean_query,
                "user_query": clean_query,
                "subtasks": [{"title": subtask_title, "status": "active"}],
                "progress_pct": 5,
                "active_window": active_win,
            })
            self.hud_hint.emit({
                "visible": True,
                "label": "Minimizing assistant...",
                "x": None,
                "y": None,
                "is_model_coords": False,
            })
            self.harness_step_ready.emit(
                clean_query,
                "Minimizando asistente...",
                "computer.os.minimize_window()",
                "Window hidden",
                True
            )
            self.state_changed.emit(AssistantState.SPEAKING.value)
            self.subtask_updated.emit({
                "task_id": task_id,
                "subtasks": [{"title": subtask_title, "status": "done"}],
                "progress_pct": 100,
                "active_window": active_win,
                "transcript": transcript,
            })
            self.hud_hint.emit({
                "visible": False,
                "label": "",
                "x": None,
                "y": None,
                "is_model_coords": False,
            })
            self.execution_complete.emit(transcript)
            return

        complex_markers = (
            " and ", " then ", " with ", " to ", " in ", " from ", " into ",
            "code ", "write ", "create ", "edit ", "organize ", "read ", "script", "file", "folder", "game"
        )
        if direct_actions_allowed and not any(m in f" {low} " for m in complex_markers):
            open_match = re.match(
                r"^(?:please\s+)?(?:open|launch|start|abre|abrir|inicia)"
                r"(?:\s+up)?\s+([a-zA-Z0-9_\-\.\/:]+(?:\s+(?:teams|web|chrome|meet))?)$",
                clean_query,
                flags=re.IGNORECASE
            )
            if open_match:
                target = ActionParser.strip_emojis(open_match.group(1)).strip()
                if target.lower() not in ("it", "this", "that", "a", "an", "the", "el", "la"):
                    _, computer, _ = self._get_components()
                    active_win = _get_active_window_title(computer)
                    subtask_title = ActionParser.strip_emojis(f"Open {target}")
                    agent_reply = ActionParser.strip_emojis(
                        f"He abierto {target} para ti." if is_spanish else f"I've opened {target} for you."
                    )
                    tool_call = f"computer.open_app('{target.lower()}')"

                    self.task_initialized.emit({
                        "task_id": task_id,
                        "title": clean_query,
                        "user_query": clean_query,
                        "subtasks": [{"title": subtask_title, "status": "active"}],
                        "progress_pct": 5,
                        "active_window": active_win,
                    })
                    self.hud_hint.emit({
                        "visible": True,
                        "label": ActionParser.strip_emojis(f"Opening {target}..."),
                        "x": None,
                        "y": None,
                        "is_model_coords": False,
                    })
                    self.harness_step_ready.emit(
                        clean_query,
                        "<thought>for 1s</thought>",
                        tool_call,
                        "Ejecutando proceso...",
                        True
                    )

                    if self._control.is_set():
                        self.execution_complete.emit("Task cancelled.")
                        return
                    ok = computer.open_app(target.lower())
                    if not ok:
                        agent_reply = (
                            f"No pude abrir {target}." if is_spanish else f"I couldn't open {target}."
                        )
                    active_win_after = _get_active_window_title(computer)
                    self.context_updated.emit({
                        "active_window": active_win_after,
                        "target_app": ActionParser.strip_emojis(target.lower()),
                        "target_file": "",
                        "cursor_x": None,
                        "cursor_y": None,
                        "screenshot_b64": "",
                    })
                    self.state_changed.emit(AssistantState.SPEAKING.value)
                    status_msg = ActionParser.strip_emojis(
                        f"Launched {target.lower()} (PID active)" if ok else f"Failed to open {target.lower()}"
                    )
                    self.harness_step_ready.emit(clean_query, agent_reply, tool_call, status_msg, bool(ok))
                    self.subtask_updated.emit({
                        "task_id": task_id,
                        "subtasks": [{"title": subtask_title, "status": "done" if ok else "failed"}],
                        "progress_pct": 100,
                        "active_window": active_win_after,
                        "transcript": agent_reply,
                    })
                    self.hud_hint.emit({
                        "visible": False,
                        "label": "",
                        "x": None,
                        "y": None,
                        "is_model_coords": False,
                    })
                    self.execution_complete.emit(agent_reply)
                    return

        # 2. General / Multi-Step Agent Loop Execution (Plan-and-Execute 1-by-1 Subagents)
        context = self._prepare_context()
        if self._control.is_set():
            self.execution_complete.emit("Task cancelled.")
            return
        try:
            connector, computer, parser = self._get_components()
            from friday_harness.agent_loop import FridayAgentLoop
            from friday_harness.safety import redact_secrets
            from friday_harness.subagents import SubAgentRegistry
            from friday_harness.tool_registry import ToolRegistry

            tool_registry = getattr(computer, "tool_registry", None) or self._tool_registry
            if tool_registry is None:
                tool_registry = ToolRegistry(profile=self._tool_profile)
                self._tool_registry = tool_registry
            if getattr(computer, "tool_registry", None) is None and hasattr(computer, "attach_tool_registry"):
                computer.attach_tool_registry(tool_registry)
            subagent_registry = SubAgentRegistry(
                tool_profile=self._tool_profile,
                tool_registry=tool_registry,
            )

            use_llm_plan = self._should_use_llm_planning(connector)
            if context:
                if getattr(connector, "_engine_type", None) is None and hasattr(connector, "load_engine"):
                    connector.load_engine()
                self._validate_context_support(connector, context)
            inference = ContextualInference(connector, context) if context else connector
            policy = guarded_policy(
                self._control, self._read_only, allow_screen=self._include_screen if self._native_chat else None,
            )

            self.harness_step_ready.emit(
                clean_query,
                "<thought>for 1s</thought>",
                "",
                "",
                True
            )

            loop = FridayAgentLoop(
                computer=computer,
                inference=inference,
                parser=parser,
                max_steps=5,
                run_dir=self._run_dir if (self._save_metrics or self._save_logs) else None,
                workspace_root=self._workspace_root,
                safety_policy=policy,
            )

            step_start_time = time.perf_counter()
            latest_transcript = ""
            emitted_structured_hud = [False]

            def on_event(ev: Any) -> None:
                ev_dict = ev.to_dict() if hasattr(ev, "to_dict") else (dict(ev) if isinstance(ev, dict) else {})
                if not ev_dict:
                    return
                if ev_dict.get("step_id"):
                    self._active_step_meta["step_id"] = str(ev_dict["step_id"])
                if ev_dict.get("subagent_role"):
                    self._active_step_meta["subagent_role"] = str(ev_dict["subagent_role"])
                if ev_dict.get("subagent_name"):
                    self._active_step_meta["subagent_name"] = str(ev_dict["subagent_name"])
                if str(ev_dict.get("event_type") or "").lower() == "tool_started":
                    payload = ev_dict.get("payload")
                    if isinstance(payload, dict) and isinstance(payload.get("overlay"), dict):
                        emitted_structured_hud[0] = True
                self.agent_event_emitted.emit(ev_dict)

            def interactive_human_hook(action_name: str, args: Dict[str, Any], tier: Any, reason: str) -> bool:
                if not self._has_approval_listener() or not self._control.begin_approval():
                    return False
                req_id = f"req-{uuid.uuid4().hex[:8]}"
                ev_wait = threading.Event()
                result_box: List[bool] = [False]
                with self._approval_lock:
                    if self._control.cancelled:
                        self._control.end_approval()
                        return False
                    self._pending_approvals[req_id] = (ev_wait, result_box)

                tier_val = tier.value if hasattr(tier, "value") else str(tier)
                redacted_args = redact_secrets(args if isinstance(args, dict) else {"value": args})
                payload = {
                    "request_id": req_id,
                    "task_id": task_id,
                    "step_id": self._active_step_meta.get("step_id", ""),
                    "subagent_role": self._active_step_meta.get("subagent_role", ""),
                    "subagent_name": self._active_step_meta.get("subagent_name", ""),
                    "action": ActionParser.strip_emojis(str(action_name)).strip(),
                    "args": redacted_args,
                    "risk_tier": str(tier_val),
                    "reason": ActionParser.strip_emojis(str(reason)).strip(),
                    "timeout_s": self._approval_timeout_s,
                }
                try:
                    with self._suspend_stealth_ui():
                        self.approval_requested.emit(payload)
                        deadline = time.monotonic() + self._approval_timeout_s
                        while not ev_wait.is_set() and not self._control.cancelled:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0.0:
                                break
                            ev_wait.wait(timeout=min(0.05, remaining))
                    if self._control.cancelled or not ev_wait.is_set():
                        return False
                    return bool(result_box[0])
                finally:
                    with self._approval_lock:
                        self._pending_approvals.pop(req_id, None)
                    self._control.end_approval()

            def on_plan(contract):
                active_win = _get_active_window_title(computer)
                subtasks = _build_subtask_dicts(contract, initial=True)
                if not subtasks:
                    subtasks = [{"title": clean_query, "status": "active"}]
                self.task_initialized.emit({
                    "task_id": task_id,
                    "title": clean_query,
                    "user_query": clean_query,
                    "subtasks": subtasks,
                    "progress_pct": 5,
                    "active_window": active_win,
                })

            def on_progress(contract):
                active_win = _get_active_window_title(computer)
                subtasks = _build_subtask_dicts(contract, initial=False)
                total = len(subtasks)
                if total > 0:
                    done_count = sum(1 for s in subtasks if s["status"] == "done")
                    progress_pct = 100 if done_count >= total else max(5, int((done_count / total) * 100))
                else:
                    progress_pct = 100 if getattr(contract, "completed_milestones", None) else 50
                self.subtask_updated.emit({
                    "task_id": task_id,
                    "subtasks": subtasks,
                    "progress_pct": progress_pct,
                    "active_window": active_win,
                    "transcript": ActionParser.strip_emojis(latest_transcript).strip(),
                })

            def on_step(step_idx, step_raw_text, action_res, audit_rep):
                nonlocal step_start_time, latest_transcript
                self.state_changed.emit(AssistantState.SPEAKING.value)
                duration = max(1, int(round(time.perf_counter() - step_start_time)))
                step_start_time = time.perf_counter()

                # Extract thought without dumping to conversational text
                thought = parser.extract_thought(step_raw_text)
                if not thought and action_res and action_res.thought:
                    thought = action_res.thought
                thought = ActionParser.strip_emojis(thought).strip() if thought else ""

                clean_text = parser.strip_code_blocks(step_raw_text)
                clean_text = ActionParser.strip_emojis(clean_text).strip()
                if clean_text == thought:
                    clean_text = ""
                if clean_text:
                    latest_transcript = clean_text

                tool_code = ""
                if action_res and action_res.actions_executed:
                    tool_code = ActionParser.strip_emojis("\n".join(action_res.actions_executed)).strip()

                tool_output = ""
                if action_res:
                    if action_res.all_outputs:
                        tool_output = "\n".join(str(o) for o in action_res.all_outputs)
                    elif action_res.output:
                        tool_output = str(action_res.output)
                tool_output = ActionParser.strip_emojis(tool_output).strip()
                success = action_res.success if action_res else True

                thought_tag = f"<thought>{thought}</thought>" if thought else f"<thought>for {duration}s</thought>"

                self.harness_step_ready.emit(
                    clean_query,
                    thought_tag + ("\n" + clean_text if clean_text else ""),
                    tool_code,
                    tool_output,
                    success
                )

                active_win = _get_active_window_title(computer)
                cursor_x, cursor_y = _extract_cursor_coords(tool_code, action_res)
                target_app, target_file = _extract_context_targets(tool_code, action_res, audit_rep)
                screenshot_b64 = _extract_screenshot_b64(action_res)

                self.context_updated.emit({
                    "active_window": active_win,
                    "target_app": target_app,
                    "target_file": target_file,
                    "cursor_x": cursor_x,
                    "cursor_y": cursor_y,
                    "screenshot_b64": screenshot_b64,
                })

                if tool_code and not emitted_structured_hud[0]:
                    if success:
                        hud_label = ActionParser.strip_emojis(tool_code.splitlines()[-1].strip())[:64]
                        display = getattr(computer, "display", None)
                        canvas_w, canvas_h = getattr(display, "model_resolution", None) or (1024, 576)
                        self.hud_hint.emit({
                            "visible": True,
                            "label": hud_label,
                            "x": cursor_x,
                            "y": cursor_y,
                            "is_model_coords": True,
                            "canvas_w": canvas_w,
                            "canvas_h": canvas_h,
                        })
                    else:
                        self.hud_hint.emit({
                            "visible": False,
                            "label": "",
                            "x": None,
                            "y": None,
                            "is_model_coords": True,
                        })

            def on_tok(tok: str):
                tok_clean = ActionParser.strip_emojis(tok)
                if tok_clean:
                    self.token_emitted.emit(tok_clean)

            try:
                visual_capture = None
                if self._native_chat and self._include_screen and not self._read_only:
                    visual_capture = partial(_capture_visual_frame, computer)
                result = loop.run_planned(
                    user_goal=clean_query,
                    inference_fn=inference,
                    registry=subagent_registry,
                    on_token=on_tok,
                    on_step=on_step,
                    on_plan=on_plan,
                    on_progress=on_progress,
                    on_event=on_event,
                    abort_event=self._control,
                    human_hook=interactive_human_hook,
                    run_dir=self._run_dir if (self._save_metrics or self._save_logs) else None,
                    workspace_root=self._workspace_root,
                    llm_planning=use_llm_plan,
                    task_id=task_id,
                    visual_capture_fn=visual_capture,
                    visual_session_guard=self._stealth_ui_context if self._native_chat else None,
                    enable_visual_handoff=not self._read_only and (not self._native_chat or self._include_screen),
                    save_traces_mode="all" if self._save_logs else "off",
                    save_logs=self._save_logs,
                    save_metrics=self._save_metrics,
                )
            finally:
                self.hud_hint.emit({
                    "visible": False,
                    "label": "",
                    "x": None,
                    "y": None,
                    "is_model_coords": True,
                })

            final_text = ActionParser.strip_emojis(
                result.get("final_response", "") or result.get("final_text", "")
            ).strip()
            if self._control.cancelled:
                self.execution_complete.emit("Task cancelled.")
            elif final_text:
                self.execution_complete.emit(final_text)
            elif result.get("status") == "complete":
                self.execution_complete.emit("Task completed.")
            else:
                self.execution_complete.emit("Error: Friday did not return a response.")

        except RequestContextError:
            raise
        except Exception as e:
            logger.error(f"Error in harness execution worker: {e}", exc_info=True)
            clean_err = ActionParser.strip_emojis(str(e))
            self.hud_hint.emit({
                "visible": False,
                "label": "",
                "x": None,
                "y": None,
                "is_model_coords": True,
            })
            self.harness_step_ready.emit(
                clean_query,
                f"Error al procesar solicitud: {clean_err}",
                "",
                "",
                False
            )
            self.execution_complete.emit(f"Error: {clean_err}")

    def _prepare_context(self) -> RequestContext | None:
        if self._attachments or self._conversation_history or self._include_screen:
            if self._include_screen:
                with self._stealth_ui_context():
                    return RequestContext.prepare(self._attachments, self._conversation_history, self._include_screen)
            return RequestContext.prepare(self._attachments, self._conversation_history, self._include_screen)
        return None

    def _run_chat(self, query: str, context: RequestContext | None) -> None:
        from friday_harness.subagents import invoke_inference

        if self._control.is_set():
            self.execution_complete.emit("Task cancelled.")
            return
        connector = self._get_connector()
        if hasattr(connector, "load_engine"):
            connector.load_engine()
        if context:
            self._validate_context_support(connector, context)
        if self._uses_simulation(connector):
            raise RequestContextError("Conversational replies require a working local AI model.")

        raw_stream = ""
        published = ""
        is_multimodal = bool(context and context.image_base64)

        def on_token(token: str) -> None:
            nonlocal raw_stream, published
            raw_stream += token
            if is_multimodal and not re.search(r"</(?:thought|think)>", raw_stream, flags=re.IGNORECASE):
                return
            visible = visible_reply(raw_stream).lstrip()
            if visible.startswith(published) and len(visible) > len(published):
                self.token_emitted.emit(visible[len(published):])
                published = visible

        inference = ContextualInference(connector, context) if context else connector
        if self._control.is_set():
            self.execution_complete.emit("Task cancelled.")
            return
        # Let the connector place its vision marker inside the model's native user turn.
        prompt = literal_query(query) if is_multimodal else chat_prompt(query)
        t_start = time.perf_counter()
        response, _ = invoke_inference(
            inference, prompt, on_token=on_token, max_new_tokens=320,
            temperature=0.0 if is_multimodal else 0.2, abort_event=self._control,
        )
        elapsed_sec = round(max(0.0, time.perf_counter() - t_start), 4)
        if self._control.is_set():
            self.execution_complete.emit("Task cancelled.")
            return
        reply = visible_reply(response).strip()
        if self._run_dir is not None and (self._save_metrics or self._save_logs):
            try:
                from friday_harness.ledger import RunLedger
                from friday_harness.metrics import TrajectoryRecorder

                ledger = RunLedger(
                    run_id=self._task_id,
                    run_dir=self._run_dir,
                    save_logs=self._save_logs,
                    save_metrics=self._save_metrics,
                )
                if self._save_metrics:
                    ledger.write_metrics({
                        "mode": "chat",
                        "run_id": ledger.run_id,
                        "success": bool(reply),
                        "elapsed_sec": elapsed_sec,
                        "multimodal": is_multimodal,
                    })
                if self._save_logs:
                    messages = [
                        {"role": "user", "content": query},
                        {"role": "assistant", "content": reply},
                    ]
                    TrajectoryRecorder(mode="all").record_and_flush(
                        ledger,
                        messages,
                        {"mode": "chat", "success": bool(reply), "elapsed_sec": elapsed_sec},
                    )
            except Exception as exc:
                logger.debug("Chat local logging skipped: %s", exc)
        self.execution_complete.emit(reply or "Error: Friday did not return a response.")

    @staticmethod
    def _uses_simulation(connector) -> bool:
        return getattr(connector, "_engine_type", None) == "simulation" or bool(
            getattr(connector, "is_simulation", False)
        )

    def _validate_context_support(self, connector, context: RequestContext) -> None:
        if not (self._attachments or self._include_screen):
            return
        engine_type = getattr(connector, "_engine_type", None)
        if self._uses_simulation(connector):
            raise RequestContextError("Attachments and screen context require a working local AI model.")
        if context.image_base64 and engine_type == "llamacpp":
            engine = connector._engine
            if not connector._mmproj_path or getattr(engine, "active_backend", None) != "cli":
                raise RequestContextError("Your local model does not support image context. Load a vision-capable model.")


class InferenceWorker(HarnessExecutionWorker):
    """Backwards-compatible alias for HarnessExecutionWorker."""
    pass

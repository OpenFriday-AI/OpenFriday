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
import queue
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

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_size: int = 1024,
        *,
        endpoint_silence_sec: float = 0.7,
        base_rms_threshold: float = 0.014,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.endpoint_silence_sec = max(0.35, float(endpoint_silence_sec))
        self._base_rms_threshold = max(0.004, float(base_rms_threshold))
        self._lock = threading.Condition()
        self._transcription_lock = threading.Lock()
        self._stopped = False
        self._generation = 0
        self._is_listening = False
        self._continuous_mode = False
        self._muted = False
        self._speech_detected = False
        self._listen_start_time = 0.0
        self._last_voice_time = 0.0
        self._noise_floor_rms = 0.005
        self._consecutive_voice_frames = 0
        self._audio_buffer: List[np.ndarray] = []
        self._pre_buffer = collections.deque(maxlen=15)
        self._tx_queue: "queue.Queue[Optional[tuple[np.ndarray, int]]]" = queue.Queue(maxsize=4)
        self._tx_thread: Optional[threading.Thread] = None
        self._preload_started = False

    def set_continuous_mode(self, enabled: bool) -> None:
        """Keep the microphone stream open across utterances when enabled (Friday Mode)."""
        with self._lock:
            self._continuous_mode = bool(enabled)
            if not self._continuous_mode:
                self._muted = False
            self._lock.notify_all()

    def set_muted(self, muted: bool) -> None:
        """Software-mute mic blocks without closing PortAudio (e.g. non-AEC speaker playback)."""
        with self._lock:
            new_muted = bool(muted)
            if new_muted and not self._muted:
                self._speech_detected = False
                self._consecutive_voice_frames = 0
                self._audio_buffer.clear()
                self._pre_buffer.clear()
            self._muted = new_muted

    def preload_async(self) -> None:
        """Warm Whisper model weights off-thread before the user finishes speaking."""
        with self._lock:
            if self._preload_started or self._stopped:
                return
            self._preload_started = True

        def _warm() -> None:
            try:
                from friday_bridge.whisper_transcriber import WhisperTranscriber

                WhisperTranscriber.get_instance().load_model()
            except Exception:
                logger.debug("Whisper preload failed", exc_info=True)

        threading.Thread(target=_warm, name="FridayWhisperPreload", daemon=True).start()

    def _ensure_tx_worker(self) -> None:
        if self._tx_thread is not None and self._tx_thread.is_alive():
            return
        self._tx_thread = threading.Thread(
            target=self._tx_loop,
            name="Friday speech transcription",
            daemon=True,
        )
        self._tx_thread.start()

    def _tx_loop(self) -> None:
        while True:
            item = self._tx_queue.get()
            if item is None:
                break
            audio, generation = item
            self._transcribe_and_dispatch(audio, generation)

    def _enqueue_transcription(self, audio: np.ndarray, generation: int) -> None:
        self._ensure_tx_worker()
        try:
            self._tx_queue.put_nowait((audio, generation))
        except queue.Full:
            # Prefer newest utterance if transcription falls behind.
            try:
                self._tx_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._tx_queue.put_nowait((audio, generation))
            except queue.Full:
                pass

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
                        if self._continuous_mode:
                            # Keep PortAudio continuously open across utterances and silence;
                            # software-gate frames and queue completed utterances to `_tx_loop`.
                            self._lock.wait(timeout=0.5)
                            continue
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
                    if not self._continuous_mode:
                        self.listening_timeout.emit()
                    return
                audio = np.concatenate(self._audio_buffer)
                self._audio_buffer.clear()
                self._pre_buffer.clear()

            self._enqueue_transcription(audio, generation)
        except Exception:
            logger.warning("Audio capture unavailable.", exc_info=True)
            self._fail_session(generation, "Microphone unavailable. Check the active input device and permissions.")

    def _capture_frame(self, samples: np.ndarray, sample_rate: int) -> None:
        """Process one PortAudio frame while the capture condition is held."""
        if self._muted:
            return
        rms = float(np.sqrt(np.mean(samples ** 2)))
        self.amplitude_ready.emit(min(1.0, rms * 15.0))
        chunk = _downsample_to_16k(samples, sample_rate)
        now = time.monotonic()
        dyn_thresh = max(self._base_rms_threshold, self._noise_floor_rms * 2.4)
        if not self._speech_detected:
            if rms < dyn_thresh:
                self._noise_floor_rms = max(0.002, min(0.05, 0.97 * self._noise_floor_rms + 0.03 * rms))
                self._consecutive_voice_frames = max(0, self._consecutive_voice_frames - 1)
                self._pre_buffer.append(chunk)
                return
            self._consecutive_voice_frames += 1
            if self._consecutive_voice_frames < 3:
                self._pre_buffer.append(chunk)
                return
            self._speech_detected = True
            self._listen_start_time = now
            self._last_voice_time = now
            self._audio_buffer.extend(self._pre_buffer)
            self._audio_buffer.append(chunk)
            self.speech_detected.emit()
            self._lock.notify_all()
            return

        self._audio_buffer.append(chunk)
        if rms >= dyn_thresh:
            self._last_voice_time = now
        end_reached = (now - self._last_voice_time >= self.endpoint_silence_sec) or (
            self._continuous_mode and now - self._listen_start_time >= 45.0
        )
        if end_reached:
            if self._continuous_mode:
                # Immediately queue utterance and reset detector WITHOUT closing PortAudio!
                audio = np.concatenate(self._audio_buffer)
                self._audio_buffer.clear()
                self._pre_buffer.clear()
                self._speech_detected = False
                self._consecutive_voice_frames = 0
                gen = self._generation
                self.speech_ended.emit()
                self._enqueue_transcription(audio, gen)
            else:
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
        try:
            self._tx_queue.put_nowait(None)
        except queue.Full:
            pass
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




class HarnessExecutionWorker(QObject):
    """Minimal Qt signal interface retained for headless UI window/docking tests.

    Production execution runs through `RuntimeBridge` -> `FridayRuntimeService`.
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

    def __init__(self, query: str = "", parent=None, **kwargs: Any):
        super().__init__(parent)
        self.query = str(query or "")
        self.task_id = str(kwargs.get("task_id") or "")
        self.is_cancelled = False
        self.is_paused = False

    def cancel(self) -> None:
        self.is_cancelled = True

    def pause(self) -> bool:
        self.is_paused = True
        return True

    def resume(self) -> bool:
        self.is_paused = False
        return True

    @pyqtSlot()
    def run(self) -> None:
        self.execution_complete.emit(
            "Legacy HarnessExecutionWorker has been retired; use FridayRuntimeService via RuntimeBridge."
        )
        self.finished.emit()


class InferenceWorker(HarnessExecutionWorker):
    """Backwards-compatible alias for HarnessExecutionWorker."""
    pass

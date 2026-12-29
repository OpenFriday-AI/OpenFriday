"""
Qt boundary for the shared persistent `FridayRuntimeService`.

The runtime service owns its own asyncio loop thread. `RuntimeBridge` turns
service callbacks into Qt signals (safe to cross threads; Qt queues them to
the GUI thread) and exposes thread-safe slots for query submission, mode
switching, approvals, and stop/emergency-stop revocation.

No Qt widgets are ever touched from the runtime/service loop thread.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, Optional

try:
    from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
except ImportError:
    from PySide6.QtCore import QObject, Signal as pyqtSignal, Slot as pyqtSlot

from friday_harness.runtime.service import FridayRuntimeService

logger = logging.getLogger("FridayRuntimeBridge")


class RuntimeBridge(QObject):
    """Signal/slot facade over `FridayRuntimeService`."""

    state_changed = pyqtSignal(dict)
    token_delta = pyqtSignal(str)
    answer_complete = pyqtSignal(dict)
    agent_event = pyqtSignal(dict)
    approval_requested = pyqtSignal(dict)
    degraded = pyqtSignal(dict)
    runtime_error = pyqtSignal(str)
    recovered_tasks = pyqtSignal(list)
    audio_chunk = pyqtSignal(bytes, dict)
    started = pyqtSignal()
    stopped = pyqtSignal()

    def __init__(
        self,
        service: Optional[FridayRuntimeService] = None,
        parent: Optional[QObject] = None,
        **service_kwargs: Any,
    ) -> None:
        super().__init__(parent)
        self._owns_service = service is None
        self._service: FridayRuntimeService = service or FridayRuntimeService(**service_kwargs)
        self._last_state: Optional[Dict[str, Any]] = None
        self._approval_events: Dict[str, Dict[str, Any]] = {}
        self._connected = False
        self._wire_service_callbacks()

    # ------------------------------------------------------------------
    # Properties / callbacks
    # ------------------------------------------------------------------

    @property
    def service(self) -> FridayRuntimeService:
        return self._service

    @property
    def last_state(self) -> Optional[Dict[str, Any]]:
        return self._last_state

    @property
    def is_started(self) -> bool:
        return bool(getattr(self._service, "started", False))

    def _wire_service_callbacks(self) -> None:
        if self._connected:
            return
        self._service.set_callback("state", self._on_service_state)
        self._service.set_callback("token", self._on_service_token)
        self._service.set_callback("answer", self._on_service_answer)
        self._service.set_callback("agent_event", self._on_service_agent_event)
        self._service.set_callback("approval", self._on_service_approval)
        self._service.set_callback("degraded", self._on_service_degraded)
        self._service.set_callback("error", self._on_service_error)
        self._service.set_callback("recovered", self._on_service_recovered)
        self._service.set_callback("audio", self._on_service_audio)
        self._connected = True

    def _on_service_state(self, state: Dict[str, Any]) -> None:
        if isinstance(state, dict):
            self._last_state = dict(state)
            self.state_changed.emit(dict(state))

    def _on_service_token(self, token: str) -> None:
        if token:
            self.token_delta.emit(str(token))

    def _on_service_answer(self, result: Dict[str, Any]) -> None:
        if isinstance(result, dict):
            self.answer_complete.emit(dict(result))

    def _on_service_agent_event(self, event_dict: Dict[str, Any]) -> None:
        if isinstance(event_dict, dict):
            self.agent_event.emit(dict(event_dict))

    def _on_service_approval(self, payload: Dict[str, Any]) -> None:
        if isinstance(payload, dict):
            approval_id = str(payload.get("approval_id") or payload.get("request_id") or "")
            if approval_id:
                self._approval_events[approval_id] = dict(payload)
            self.approval_requested.emit(dict(payload))

    def _on_service_degraded(self, payload: Dict[str, Any]) -> None:
        if isinstance(payload, dict):
            self.degraded.emit(dict(payload))

    def _on_service_error(self, message: str) -> None:
        if message:
            self.runtime_error.emit(str(message))

    def _on_service_recovered(self, tasks: list) -> None:
        self.recovered_tasks.emit(list(tasks or []))

    def _on_service_audio(self, payload: Dict[str, Any]) -> None:
        if isinstance(payload, dict) and isinstance(payload.get("data"), (bytes, bytearray)):
            meta = dict(payload.get("metadata") or {})
            meta.setdefault("task_id", payload.get("task_id", ""))
            meta.setdefault("sample_rate", payload.get("sample_rate", 24_000))
            self.audio_chunk.emit(bytes(payload["data"]), meta)

    # ------------------------------------------------------------------
    # Lifecycle slots
    # ------------------------------------------------------------------

    @pyqtSlot()
    def start(self) -> None:
        try:
            self._service.start()
            if self._last_state is None:
                state = getattr(getattr(self._service, "runtime", None), "state", None)
                if state is not None and hasattr(state, "to_dict"):
                    self._last_state = state.to_dict()
                    self.state_changed.emit(dict(self._last_state))
            self.started.emit()
        except Exception as exc:  # pragma: no cover - defensive boundary
            logger.exception("Failed to start Friday runtime service")
            self.runtime_error.emit(str(exc))

    @pyqtSlot()
    def shutdown(self, reason: str = "shutdown") -> None:
        try:
            self._service.shutdown(reason=reason)
        except Exception:
            logger.exception("Failed to shut down Friday runtime service")
        finally:
            self.stopped.emit()

    # ------------------------------------------------------------------
    # Submission / control slots
    # ------------------------------------------------------------------

    @pyqtSlot(str)
    def submit_text(
        self,
        text: str,
        task_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        request_speech_out: Optional[bool] = None,
    ) -> str:
        return self.submit_text_request(
            text,
            task_id=task_id,
            metadata=metadata,
            request_speech_out=request_speech_out,
        )

    def submit_text_request(
        self,
        text: str,
        *,
        task_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        request_speech_out: Optional[bool] = None,
    ) -> str:
        resolved = str(task_id or (metadata or {}).get("task_id") or f"task-{uuid.uuid4().hex[:10]}")
        meta = dict(metadata or {})
        meta["task_id"] = resolved
        try:
            self._service.call_soon(
                self._service.submit_text,
                str(text or ""),
                task_id=resolved,
                metadata=meta,
                request_speech_out=request_speech_out,
            )
        except Exception as exc:
            self.runtime_error.emit(str(exc))
        return resolved

    def submit_audio_request(
        self,
        pcm_16k: Optional[bytes] = None,
        *,
        audio_path: Optional[str] = None,
        text: str = "",
        task_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        request_speech_out: Optional[bool] = None,
    ) -> str:
        resolved = str(task_id or (metadata or {}).get("task_id") or f"task-{uuid.uuid4().hex[:10]}")
        meta = dict(metadata or {})
        meta["task_id"] = resolved
        try:
            self._service.call_soon(
                self._service.submit_audio_utterance,
                pcm_16k,
                audio_path=audio_path,
                text=str(text or ""),
                task_id=resolved,
                metadata=meta,
                request_speech_out=request_speech_out,
            )
        except Exception as exc:
            self.runtime_error.emit(str(exc))
        return resolved

    @pyqtSlot(str)
    def set_ui_mode(self, ui_mode: str) -> None:
        try:
            self._service.call_soon(self._service.set_ui_mode, str(ui_mode or ""))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    @pyqtSlot(str)
    def set_friday_output_mode(self, output_mode: str) -> None:
        try:
            self._service.set_friday_output_mode(str(output_mode or "voice"))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    def set_capture_mute_callback(self, cb: Optional[Any]) -> None:
        try:
            if hasattr(self._service, "set_capture_mute_callback"):
                self._service.set_capture_mute_callback(cb)
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    def steer_friday_mode(self, text: str, *, interrupt: bool = True) -> bool:
        try:
            if hasattr(self._service, "steer_friday_mode"):
                return bool(self._service.steer_friday_mode(str(text or ""), interrupt=bool(interrupt)))
        except Exception as exc:
            self.runtime_error.emit(str(exc))
        return False

    @pyqtSlot(bool)
    def set_screen_capture(self, enabled: bool) -> None:
        try:
            self._service.call_soon(self._service.set_screen_capture, bool(enabled))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    @pyqtSlot(str)
    def set_mode(self, mode: str) -> None:
        try:
            self._service.call_soon(self._service.set_mode, str(mode or ""))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    @pyqtSlot(str, bool)
    def resolve_approval(self, approval_id: str, approved: bool) -> None:
        self._approval_events.pop(str(approval_id or ""), None)
        try:
            self._service.call_soon(self._service.resolve_approval, str(approval_id or ""), bool(approved))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    @pyqtSlot(str)
    def stop(self, reason: str = "user.stop") -> None:
        try:
            self._service.call_soon(self._service.stop, str(reason or "user.stop"))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

    @pyqtSlot(str)
    def emergency_stop(self, reason: str = "user_hotkey") -> None:
        try:
            self._service.call_soon(self._service.emergency_stop, str(reason or "user_hotkey"))
        except Exception as exc:
            self.runtime_error.emit(str(exc))

"""
Strictly opt-in telemetry client for OpenFriday (Python stdlib only).

Privacy guarantees:
- ALL sharing flags default to False (`share_crashes`, `share_usage`,
  `share_conversations`).
- Zero network I/O and zero background threads are created unless BOTH an
  `endpoint` is configured AND the corresponding `share_*` flag is True.
- Anonymous UUID4 `install_id` is lazily generated only upon first opted-in send.
- All payloads are scrubbed client-side for user home paths, email addresses,
  API/Bearer tokens, and large base64 blobs before leaving the machine.
- All network sends run asynchronously on a daemon worker thread with a 5s
  timeout and fail silently so the desktop app never blocks or crashes.
"""

from __future__ import annotations

import json
import platform
import queue
import re
import sys
import threading
import traceback
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

DEFAULT_APP_VERSION = "0.2.0"
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_QUEUE_SIZE = 128

# ---------------------------------------------------------------------------
# Client-side PII / secret / base64 scrubbing
# ---------------------------------------------------------------------------

_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/home/[^/\s\"'<>:,;)]+"), "/home/<REDACTED>"),
    (re.compile(r"/Users/[^/\s\"'<>:,;)]+"), "/Users/<REDACTED>"),
    (re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"'<>:,;)]+"), r"C:\\Users\\<REDACTED>"),
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer <REDACTED>"),
    (re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{16,}\b"), "<REDACTED_API_KEY>"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "<REDACTED_TOKEN>"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"), "<REDACTED_API_KEY>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<REDACTED_AWS_KEY>"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "<REDACTED_TOKEN>"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|password)\s*([:=])\s*['\"]?([A-Za-z0-9._~+/=-]{12,})['\"]?"
        ),
        r"\1\2<REDACTED>",
    ),
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "<REDACTED_EMAIL>",
    ),
)

_DATA_URI_BASE64_RE = re.compile(
    r"data:[A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{128,}"
)
_RAW_BASE64_RE = re.compile(
    r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{256,}={0,2}(?![A-Za-z0-9+/])"
)


def scrub_text(text: str) -> str:
    """Redact local user paths, emails, Bearer/API tokens, and large base64 strings."""
    if not text:
        return text
    cleaned = text
    for pattern, repl in _PATH_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    cleaned = _DATA_URI_BASE64_RE.sub("<REDACTED_BASE64_BLOB>", cleaned)
    cleaned = _RAW_BASE64_RE.sub("<REDACTED_BASE64_BLOB>", cleaned)
    return cleaned


def scrub_payload(obj: Any) -> Any:
    """Recursively scrub all strings in nested dicts, lists, and tuples."""
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, dict):
        return {str(k): scrub_payload(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_payload(item) for item in obj]
    if isinstance(obj, tuple):
        return [scrub_payload(item) for item in obj]
    return obj


# ---------------------------------------------------------------------------
# Configuration & Client
# ---------------------------------------------------------------------------


@dataclass
class TelemetryConfig:
    """Strictly opt-in telemetry settings. Every sharing flag defaults to False."""

    share_crashes: bool = False
    share_usage: bool = False
    share_conversations: bool = False
    endpoint: str = ""
    install_id: str = ""
    app_version: str = DEFAULT_APP_VERSION
    ingest_api_key: str = ""
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


class TelemetryClient:
    """Non-blocking, stdlib-only, strictly opt-in telemetry client."""

    def __init__(
        self,
        config: Optional[TelemetryConfig] = None,
        *,
        on_install_id_generated: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config if config is not None else TelemetryConfig()
        self._on_install_id_generated = on_install_id_generated
        self._lock = threading.Lock()
        self._queue: Optional[queue.Queue[Optional[tuple[str, dict[str, Any]]]]] = None
        self._worker: Optional[threading.Thread] = None
        self._closed = False

    def _endpoint_base(self) -> str:
        return (self.config.endpoint or "").strip().rstrip("/")

    def _is_enabled(self, flag: bool) -> bool:
        return bool(flag and self._endpoint_base() and not self._closed)

    def _ensure_install_id(self) -> str:
        """Lazily generate an anonymous UUID4 install_id only when opted in."""
        with self._lock:
            if not self.config.install_id:
                self.config.install_id = str(uuid.uuid4())
                if self._on_install_id_generated is not None:
                    try:
                        self._on_install_id_generated(self.config.install_id)
                    except Exception:
                        pass
            return self.config.install_id

    def _ensure_worker(self) -> queue.Queue[Optional[tuple[str, dict[str, Any]]]]:
        with self._lock:
            if self._queue is None:
                self._queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="friday-telemetry-worker",
                    daemon=True,
                )
                self._worker.start()
            return self._queue

    def _enqueue(self, path: str, payload: dict[str, Any]) -> bool:
        try:
            q = self._ensure_worker()
            q.put_nowait((path, payload))
            return True
        except Exception:
            return False

    def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            try:
                item = self._queue.get()
            except Exception:
                return
            try:
                if item is None:
                    return
                path, payload = item
                self._post_json(path, payload)
            except Exception:
                pass
            finally:
                try:
                    self._queue.task_done()
                except Exception:
                    pass

    def _post_json(self, path: str, payload: dict[str, Any]) -> None:
        base = self._endpoint_base()
        if not base:
            return
        url = f"{base}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": f"OpenFriday/{self.config.app_version}",
        }
        api_key = (self.config.ingest_api_key or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        timeout = max(0.5, float(self.config.timeout_seconds or DEFAULT_TIMEOUT_SECONDS))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read(256)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            # Fail silently: never block or crash the desktop app when offline.
            return

    def send_crash(
        self,
        exception: Optional[BaseException] = None,
        *,
        exception_type: Optional[str] = None,
        exception_message: Optional[str] = None,
        tb_text: Optional[str] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Queue an opt-in scrubbed crash report. Returns False immediately if disabled."""
        if not self._is_enabled(self.config.share_crashes):
            return False

        if exception is not None:
            exc_type = exception_type or type(exception).__name__
            exc_msg = exception_message if exception_message is not None else str(exception)
            if tb_text is None:
                tb_text = "".join(
                    traceback.format_exception(
                        type(exception), exception, exception.__traceback__
                    )
                )
        else:
            exc_type = exception_type or "UnknownError"
            exc_msg = exception_message or ""
            tb_text = tb_text or ""

        payload = scrub_payload(
            {
                "install_id": self._ensure_install_id(),
                "app_version": self.config.app_version,
                "os_name": platform.system() or "unknown",
                "os_version": platform.release() or "",
                "python_version": platform.python_version(),
                "exception_type": exc_type,
                "exception_message": exc_msg,
                "traceback": tb_text,
                "context": context or {},
            }
        )
        return self._enqueue("/v1/ingest/crash", payload)

    def send_usage(
        self,
        *,
        task_category: str = "general",
        success: bool = True,
        duration_ms: Optional[float] = None,
        failure_reason: str = "",
        total_tokens: Optional[int] = None,
        decode_tps: Optional[float] = None,
        model_name: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Queue an opt-in anonymous usage event. Returns False immediately if disabled."""
        if not self._is_enabled(self.config.share_usage):
            return False

        payload = scrub_payload(
            {
                "install_id": self._ensure_install_id(),
                "app_version": self.config.app_version,
                "os_name": platform.system() or "unknown",
                "os_version": platform.release() or "",
                "task_category": task_category,
                "success": bool(success),
                "duration_ms": duration_ms,
                "failure_reason": failure_reason,
                "total_tokens": total_tokens,
                "decode_tps": decode_tps,
                "model_name": model_name,
                "metadata": metadata or {},
            }
        )
        return self._enqueue("/v1/ingest/usage", payload)

    def send_conversation(
        self,
        *,
        session_id: str,
        messages: Optional[list[dict[str, Any]]] = None,
        trajectory: Optional[list[dict[str, Any]]] = None,
        rating: Optional[int] = None,
        feedback: str = "",
    ) -> bool:
        """Queue an opt-in sanitized conversation/trajectory. Returns False if disabled."""
        if not self._is_enabled(self.config.share_conversations):
            return False

        payload = scrub_payload(
            {
                "install_id": self._ensure_install_id(),
                "app_version": self.config.app_version,
                "os_name": platform.system() or "unknown",
                "os_version": platform.release() or "",
                "session_id": session_id,
                "messages": messages or [],
                "trajectory": trajectory or [],
                "rating": rating,
                "feedback": feedback,
            }
        )
        return self._enqueue("/v1/ingest/conversation", payload)

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait up to `timeout` seconds for queued events to be processed."""
        q = self._queue
        if q is None:
            return True
        done = threading.Event()

        def _wait() -> None:
            try:
                q.join()
            finally:
                done.set()

        waiter = threading.Thread(target=_wait, daemon=True)
        waiter.start()
        return done.wait(timeout=max(0.0, float(timeout)))

    def close(self, timeout: float = 2.0) -> None:
        """Flush pending events and shut down the background worker if started."""
        with self._lock:
            self._closed = True
            q = self._queue
            worker = self._worker
        if q is not None:
            self.flush(timeout=timeout)
            try:
                q.put_nowait(None)
            except Exception:
                pass
        if worker is not None and worker.is_alive():
            worker.join(timeout=max(0.1, float(timeout)))


def install_crash_hook(client: TelemetryClient) -> bool:
    """
    Attach a safe `sys.excepthook` wrapper when crash sharing is explicitly enabled.

    Returns True if the hook was installed, False if crash telemetry is disabled.
    """
    if not (client.config.share_crashes and (client.config.endpoint or "").strip()):
        return False

    previous_hook = sys.excepthook

    def _friday_excepthook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: Any,
    ) -> None:
        try:
            tb_str = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            client.send_crash(
                exception_type=exc_type.__name__,
                exception_message=str(exc_value),
                tb_text=tb_str,
            )
            client.flush(timeout=2.0)
        except Exception:
            pass
        previous_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _friday_excepthook
    return True

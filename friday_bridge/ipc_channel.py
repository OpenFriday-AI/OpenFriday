"""
Unified Cross-Platform IPC Channel for Friday Assistant
======================================================
Provides seamless, zero-dependency inter-process communication across:
- Linux: Freedesktop D-Bus (org.friday.Assistant) & AF_UNIX Domain Sockets
- macOS: Unix Domain Sockets ($TMPDIR and /tmp)
- Windows: Windows Named Pipes (\\\\.\\pipe\\friday_assistant_ipc) via ctypes

Wire Protocol:
Supports line-delimited plain-text protocol:
- SHOW, HIDE, TOGGLE, LISTEN
- PROMPT <text>
- TEXT <text>
- STATE <state>
- HARNESS <query> ||| <agent> ||| <code> ||| <output> ||| <success>
- TASK_UPDATE <json>
- HUD <json>
- AGENT_EVENT <json>
- CONFIRM_REQUEST <json>
- CANCEL
- PING
- GET_VISIBLE
- GET_STATE
"""

import os
import sys
import json
import time
import uuid
import socket
import tempfile
import logging
import subprocess
from abc import ABC, abstractmethod
from typing import Optional, List, Any, Dict
from dataclasses import dataclass

logger = logging.getLogger("FridayIPCChannel")

SOCKET_NAMES = [
    "friday_assistant_ipc",
    "jarvis_assistant_ipc",
]

WINDOWS_PIPE_NAMES = [
    r"\\.\pipe\friday_assistant_ipc",
    r"\\.\pipe\jarvis_assistant_ipc",
]

DBUS_SERVICES = [
    "org.friday.Assistant",
    "org.jarvis.Assistant",
]


@dataclass
class IPCResponse:
    success: bool
    data: str = ""
    error: Optional[str] = None


class BaseBackend(ABC):
    @abstractmethod
    def send_command(self, command: str, timeout: float = 2.0) -> IPCResponse:
        """Sends command over the IPC transport and returns IPCResponse."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the transport is potentially reachable."""
        pass


class WindowsNamedPipeBackend(BaseBackend):
    """
    Windows Named Pipe client utilizing standard library ctypes kernel32 API (no pywin32 required).
    Connects to \\\\.\\pipe\\friday_assistant_ipc created by QLocalServer on Windows.
    """

    def __init__(self, pipe_names: Optional[List[str]] = None):
        self.pipe_names = pipe_names or list(WINDOWS_PIPE_NAMES)

    def is_available(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            import ctypes
            for pipe_name in self.pipe_names:
                if ctypes.windll.kernel32.WaitNamedPipeW(pipe_name, 50) != 0:
                    return True
        except Exception as e:
            logger.debug("WindowsNamedPipeBackend.is_available check failed: %s", e)
        return False

    def send_command(self, command: str, timeout: float = 2.0) -> IPCResponse:
        if sys.platform != "win32":
            return IPCResponse(False, error="Windows Named Pipe backend is only supported on win32")

        import ctypes
        from ctypes import wintypes

        GENERIC_READ = 0x80000000
        GENERIC_WRITE = 0x40000000
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x80

        payload = (command.strip() + "\n").encode("utf-8")

        for pipe_name in self.pipe_names:
            wait_ms = max(50, int(timeout * 250))
            ctypes.windll.kernel32.WaitNamedPipeW(pipe_name, wait_ms)

            handle = ctypes.windll.kernel32.CreateFileW(
                pipe_name,
                GENERIC_READ | GENERIC_WRITE,
                0,
                None,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                None,
            )
            if handle in (-1, 0, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF):
                continue

            try:
                bytes_written = wintypes.DWORD(0)
                write_ok = ctypes.windll.kernel32.WriteFile(
                    handle,
                    payload,
                    len(payload),
                    ctypes.byref(bytes_written),
                    None,
                )
                if not write_ok:
                    continue

                # Poll for incoming response data
                start_t = time.time()
                bytes_avail = wintypes.DWORD(0)
                has_data = False
                while time.time() - start_t < timeout:
                    peek_ok = ctypes.windll.kernel32.PeekNamedPipe(
                        handle, None, 0, None, ctypes.byref(bytes_avail), None
                    )
                    if peek_ok and bytes_avail.value > 0:
                        has_data = True
                        break
                    time.sleep(0.02)

                if has_data and bytes_avail.value > 0:
                    buf_size = max(4096, bytes_avail.value + 1)
                    buf = ctypes.create_string_buffer(buf_size)
                    bytes_read = wintypes.DWORD(0)
                    if ctypes.windll.kernel32.ReadFile(
                        handle, buf, buf_size, ctypes.byref(bytes_read), None
                    ):
                        resp_str = buf.raw[:bytes_read.value].decode("utf-8", errors="replace").strip()
                        return IPCResponse(True, data=resp_str or "OK")

                if command.strip().upper().startswith("CONFIRM_REQUEST"):
                    return IPCResponse(False, data="DENY", error="Confirmation timed out")
                return IPCResponse(True, data="OK")
            except Exception as e:
                logger.debug("Named pipe communication failed on %s: %s", pipe_name, e)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)

        return IPCResponse(False, error="No reachable Windows Named Pipe")


class UnixSocketBackend(BaseBackend):
    """POSIX Unix Domain Socket client for Linux and macOS."""

    def __init__(self, socket_names: Optional[List[str]] = None):
        self.socket_names = socket_names or list(SOCKET_NAMES)

    def _resolve_candidates(self) -> List[str]:
        candidates: List[str] = []
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "")
        tmpdir = tempfile.gettempdir()
        env_tmpdir = os.environ.get("TMPDIR", "")

        for sname in self.socket_names:
            # 1. XDG runtime directory (Linux standard)
            if runtime_dir:
                candidates.append(os.path.join(runtime_dir, sname))
                candidates.append(os.path.join(runtime_dir, "friday", sname))

            # 2. System temp directory (macOS $TMPDIR and Linux /tmp)
            if tmpdir:
                candidates.append(os.path.join(tmpdir, sname))
                candidates.append(os.path.join(tmpdir, "friday", sname))

            # 3. Explicit TMPDIR environment variable
            if env_tmpdir and env_tmpdir != tmpdir:
                candidates.append(os.path.join(env_tmpdir, sname))
                candidates.append(os.path.join(env_tmpdir, "friday", sname))

            # 4. Standard POSIX /tmp
            candidates.append(f"/tmp/{sname}")
            candidates.append(f"/tmp/friday/{sname}")

            # 5. UID-based runtime directory
            uid_fn = getattr(os, "getuid", None)
            if uid_fn is not None:
                try:
                    uid = uid_fn()
                    candidates.append(f"/tmp/friday-run-{uid}/friday/{sname}")
                    candidates.append(f"/tmp/friday-run-{uid}/{sname}")
                except Exception:
                    pass

        # Deduplicate while preserving priority order
        seen = set()
        deduped = []
        for c in candidates:
            if c not in seen:
                seen.add(c)
                deduped.append(c)
        return deduped

    def is_available(self) -> bool:
        if not hasattr(socket, "AF_UNIX"):
            return False
        for path in self._resolve_candidates():
            if os.path.exists(path):
                return True
        return False

    def send_command(self, command: str, timeout: float = 2.0) -> IPCResponse:
        if not hasattr(socket, "AF_UNIX"):
            return IPCResponse(False, error="AF_UNIX socket not supported on this platform")

        payload = (command.strip() + "\n").encode("utf-8")
        candidates = self._resolve_candidates()

        for sock_path in candidates:
            if not os.path.exists(sock_path):
                continue
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(timeout)
                    client.connect(sock_path)
                    client.sendall(payload)
                    chunks = []
                    try:
                        while True:
                            chunk = client.recv(4096)
                            if not chunk:
                                break
                            chunks.append(chunk)
                            if b"\n" in chunk:
                                break
                    except socket.timeout:
                        if not chunks:
                            if command.strip().upper().startswith("CONFIRM_REQUEST"):
                                return IPCResponse(False, data="DENY", error="Confirmation timed out")
                            return IPCResponse(True, data="OK")
                    resp = b"".join(chunks).decode("utf-8", errors="replace").strip()
                    if command.strip().upper().startswith("CONFIRM_REQUEST") and not resp:
                        return IPCResponse(False, data="DENY", error="Empty confirmation response")
                    return IPCResponse(True, data=resp or "OK")
            except Exception as e:
                logger.debug("Socket connection to %s failed: %s", sock_path, e)
                continue

        return IPCResponse(False, error="No reachable Unix domain socket")


class DBusBackend(BaseBackend):
    """Freedesktop D-Bus client for Linux session bus."""

    def __init__(self, services: Optional[List[str]] = None):
        self.services = services or list(DBUS_SERVICES)
        self._qtdbus = None
        self._init_qtdbus()

    def _init_qtdbus(self) -> None:
        try:
            from PyQt6 import QtDBus  # type: ignore
            self._qtdbus = QtDBus
        except ImportError:
            try:
                from PySide6 import QtDBus  # type: ignore
                self._qtdbus = QtDBus
            except ImportError:
                self._qtdbus = None

    def is_available(self) -> bool:
        if sys.platform != "linux":
            return False
        if self._qtdbus is not None:
            try:
                bus = self._qtdbus.QDBusConnection.sessionBus()
                if bus.isConnected():
                    iface = bus.interface()
                    if iface:
                        return any(iface.isServiceRegistered(s).value() for s in self.services)
            except Exception:
                pass
            return False
        import shutil
        if shutil.which("busctl"):
            try:
                for s in self.services:
                    r = subprocess.run(["busctl", "--user", "--timeout=0.2s", "status", s],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if r.returncode == 0:
                        return True
            except Exception:
                pass
        return False

    def _call_qtdbus(self, service: str, method: str, args: List[Any], timeout_ms: int = 500) -> Optional[str]:
        if not self._qtdbus:
            return None
        try:
            bus = self._qtdbus.QDBusConnection.sessionBus()
            if not bus.isConnected():
                return None
            iface = bus.interface()
            if iface and not iface.isServiceRegistered(service).value():
                return None
            path = f"/{service.replace('.', '/')}"
            msg = self._qtdbus.QDBusMessage.createMethodCall(service, path, service, method)
            if args:
                msg.setArguments(args)
            reply = bus.call(msg, self._qtdbus.QDBus.CallMode.Block, timeout_ms)
            if reply.type() == self._qtdbus.QDBusMessage.MessageType.ReplyMessage:
                arg_list = reply.arguments()
                return str(arg_list[0]) if arg_list else "OK"
        except Exception as e:
            logger.debug("QtDBus call to %s.%s failed: %s", service, method, e)
        return None

    def send_command(self, command: str, timeout: float = 2.0) -> IPCResponse:
        if sys.platform != "linux":
            return IPCResponse(False, error="D-Bus is only supported on Linux")

        parts = command.strip().split(" ", 1)
        verb = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else None

        # Parse command into method name and arguments
        method_name = ""
        method_args: List[Any] = []
        is_ping = False

        if verb == "SHOW":
            method_name = "Show"
        elif verb == "HIDE":
            method_name = "Hide"
        elif verb == "TOGGLE":
            method_name = "Toggle"
        elif verb == "LISTEN":
            method_name = "TriggerListening"
        elif verb == "PROMPT":
            method_name = "SubmitPrompt"
            method_args = [arg or ""]
        elif verb == "GET_STATE":
            method_name = "GetState"
        elif verb == "PING":
            method_name = "GetState"
            is_ping = True
        elif verb == "STATE":
            if (arg or "").lower() == "listening":
                method_name = "TriggerListening"
            else:
                return IPCResponse(True, data="OK")
        elif verb == "HARNESS":
            method_name = "UpdateHarness"
            h_parts = (arg or "").split("|||")
            user_q = h_parts[0].strip() if len(h_parts) > 0 else ""
            agent_t = h_parts[1].strip() if len(h_parts) > 1 else ""
            tool_c = h_parts[2].strip() if len(h_parts) > 2 else ""
            tool_o = h_parts[3].strip() if len(h_parts) > 3 else ""
            succ = h_parts[4].strip() != "0" if len(h_parts) > 4 else True
            method_args = [user_q, agent_t, tool_c, tool_o, succ]
        elif verb == "TASK_UPDATE":
            method_name = "UpdateTaskJson"
            method_args = [arg or "{}"]
        elif verb == "HUD":
            method_name = "UpdateHudJson"
            method_args = [arg or "{}"]
        elif verb == "AGENT_EVENT":
            method_name = "ApplyAgentEventJson"
            method_args = [arg or "{}"]
        elif verb == "CANCEL":
            method_name = "CancelActiveTask"
        elif verb == "CONFIRM_REQUEST":
            return IPCResponse(
                False,
                data="DENY",
                error="CONFIRM_REQUEST requires bidirectional socket or named-pipe transport",
            )
        elif verb == "TEXT":
            # Text update has no direct D-Bus method in standard adaptor
            return IPCResponse(True, data="OK")
        else:
            return IPCResponse(False, error=f"Command {verb} not supported on D-Bus backend")

        for service in self.services:
            path = f"/{service.replace('.', '/')}"

            # 1. Try QtDBus if available
            if self._qtdbus is not None:
                qt_res = self._call_qtdbus(service, method_name, method_args)
                if qt_res is not None:
                    return IPCResponse(True, data="PONG" if is_ping else qt_res)

            # 2. Try busctl CLI
            try:
                cmd = ["busctl", "--user", "call", service, path, service, method_name]
                if method_name in ("SubmitPrompt", "UpdateTaskJson", "UpdateHudJson", "ApplyAgentEventJson") and method_args:
                    cmd.extend(["s", str(method_args[0])])
                elif method_name == "UpdateHarness" and len(method_args) >= 5:
                    cmd.extend([
                        "ssssb",
                        str(method_args[0]),
                        str(method_args[1]),
                        str(method_args[2]),
                        str(method_args[3]),
                        "true" if method_args[4] else "false",
                    ])
                res = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
                )
                if res.returncode == 0:
                    out = res.stdout.strip()
                    if out.startswith('s "') and out.endswith('"'):
                        out = out[3:-1]
                    return IPCResponse(True, data="PONG" if is_ping else (out or "OK"))
            except Exception:
                pass

            # 3. Try gdbus CLI
            try:
                cmd = [
                    "gdbus", "call", "--session", "--dest", service,
                    "--object-path", path, "--method", f"{service}.{method_name}"
                ]
                if method_name == "SubmitPrompt" and method_args:
                    cmd.append(f"'{method_args[0]}'")
                elif method_name in ("UpdateTaskJson", "UpdateHudJson", "ApplyAgentEventJson") and method_args:
                    cmd.append(json.dumps(str(method_args[0]), ensure_ascii=False))
                res = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
                )
                if res.returncode == 0:
                    out = res.stdout.strip()
                    if out.startswith("('") and out.endswith("',)"):
                        out = out[2:-3]
                    return IPCResponse(True, data="PONG" if is_ping else (out or "OK"))
            except Exception:
                pass

            # 4. Try dbus-send CLI
            try:
                cmd = [
                    "dbus-send", "--session", "--print-reply", f"--dest={service}",
                    path, f"{service}.{method_name}"
                ]
                if method_name in ("SubmitPrompt", "UpdateTaskJson", "UpdateHudJson", "ApplyAgentEventJson") and method_args:
                    cmd.append(f"string:{method_args[0]}")
                res = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
                )
                if res.returncode == 0:
                    return IPCResponse(True, data="PONG" if is_ping else "OK")
            except Exception:
                pass

        if verb in ("TASK_UPDATE", "HUD", "AGENT_EVENT"):
            return IPCResponse(True, data="OK")

        return IPCResponse(False, error="D-Bus method call failed across all services")


class IPCChannel:
    """
    Unified Cross-Platform IPC Channel facade.
    Consumable by FridayOrchestrator, InterfaceClient, CLI, and external scripts.
    Auto-detects platform and handles transparent failover between:
    - Windows: Windows Named Pipes (\\\\.\\pipe\\friday_assistant_ipc)
    - Linux: Freedesktop D-Bus & AF_UNIX Domain Sockets
    - macOS: Unix Domain Sockets in $TMPDIR and /tmp
    """

    def __init__(self) -> None:
        self.pipe_backend: Optional[WindowsNamedPipeBackend] = (
            WindowsNamedPipeBackend() if sys.platform == "win32" else None
        )
        self.unix_backend: Optional[UnixSocketBackend] = (
            UnixSocketBackend() if hasattr(socket, "AF_UNIX") else None
        )
        self.dbus_backend: Optional[DBusBackend] = (
            DBusBackend() if sys.platform == "linux" else None
        )
        self._last_active_backend: str = "none"

    def dispatch(self, command: str, timeout: float = 2.0) -> IPCResponse:
        """Dispatches raw command string to the active or highest priority available backend."""
        is_confirm = command.strip().upper().startswith("CONFIRM_REQUEST")
        unix_attempted = False

        # 1. On Windows, use Windows Named Pipes
        if sys.platform == "win32" and self.pipe_backend:
            resp = self.pipe_backend.send_command(command, timeout=timeout)
            if resp.success:
                self._last_active_backend = "named_pipe"
                return resp
            if is_confirm:
                return IPCResponse(False, data="DENY", error=resp.error or "Confirmation denied")

        # 2. On Linux/macOS, prefer Unix Domain Socket (lowest latency, full protocol support)
        if self.unix_backend and self.unix_backend.is_available():
            unix_attempted = True
            resp = self.unix_backend.send_command(command, timeout=timeout)
            if resp.success:
                self._last_active_backend = "unix_socket"
                return resp
            if is_confirm:
                return IPCResponse(False, data="DENY", error=resp.error or "Confirmation denied")

        # 3. On Linux, fall back to D-Bus session bus (skip for bidirectional CONFIRM_REQUEST)
        if not is_confirm and self.dbus_backend and self.dbus_backend.is_available():
            resp = self.dbus_backend.send_command(command, timeout=timeout)
            if resp.success:
                self._last_active_backend = "dbus"
                return resp

        # 4. Proactive probe on Unix socket even if file wasn't initially detected
        if self.unix_backend and not unix_attempted:
            resp = self.unix_backend.send_command(command, timeout=timeout)
            if resp.success:
                self._last_active_backend = "unix_socket"
                return resp
            if is_confirm:
                return IPCResponse(False, data="DENY", error=resp.error or "Confirmation denied")

        # 5. Last-ditch D-Bus call on Linux
        if not is_confirm and self.dbus_backend:
            resp = self.dbus_backend.send_command(command, timeout=timeout)
            if resp.success:
                self._last_active_backend = "dbus"
                return resp

        if is_confirm:
            return IPCResponse(False, data="DENY", error="No bidirectional IPC transport available")
        return IPCResponse(False, error="All IPC backends failed")

    # --- Standard Abstract IPCChannel Protocol Methods ---

    def send_command(self, cmd: str, arg: str = "", timeout: float = 2.0) -> bool:
        """
        Sends an IPC command with optional argument.
        Returns True if acknowledged/successful.
        """
        full_cmd = f"{cmd.strip()} {arg.strip()}".strip() if arg else cmd.strip()
        resp = self.dispatch(full_cmd, timeout=timeout)
        return resp.success

    def query_state(self, timeout: float = 2.0) -> str:
        """Queries the current assistant state (e.g. idle, listening, thinking, speaking, minimized)."""
        resp = self.dispatch("GET_STATE", timeout=timeout)
        if resp.success and resp.data:
            return resp.data.strip()
        return "unknown"

    def is_connected(self, timeout: float = 1.0) -> bool:
        """Checks if the assistant interface is currently responsive."""
        resp = self.dispatch("PING", timeout=timeout)
        if resp.success and resp.data.strip() == "PONG":
            return True
        st = self.query_state(timeout=timeout)
        return st not in ("unknown", "")

    def active_backend(self) -> str:
        """Returns the active backend name: 'named_pipe', 'unix_socket', 'dbus', or 'none'."""
        if self._last_active_backend != "none":
            return self._last_active_backend
        if sys.platform == "win32":
            if self.pipe_backend and self.pipe_backend.is_available():
                return "named_pipe"
        else:
            if self.unix_backend and self.unix_backend.is_available():
                return "unix_socket"
            if self.dbus_backend and self.dbus_backend.is_available():
                return "dbus"
        return "none"

    def send_raw(self, cmd: str, timeout: float = 2.0) -> IPCResponse:
        """Direct dispatch returning structured IPCResponse."""
        return self.dispatch(cmd, timeout=timeout)

    # --- High-Level Convenience Methods ---

    def show(self) -> bool:
        return self.send_command("SHOW")

    def hide(self) -> bool:
        return self.send_command("HIDE")

    def toggle(self) -> bool:
        return self.send_command("TOGGLE")

    def trigger_listening(self) -> bool:
        return self.send_command("LISTEN")

    def submit_prompt(self, text: str) -> bool:
        return self.send_command("PROMPT", text)

    def set_text(self, text: str) -> bool:
        return self.send_command("TEXT", text)

    def set_state(self, state: str) -> bool:
        return self.send_command("STATE", state.lower())

    def set_harness_step(
        self,
        user_query: str,
        agent_text: str,
        tool_code: str = "",
        tool_output: str = "",
        success: bool = True,
    ) -> bool:
        payload = f"{user_query} ||| {agent_text} ||| {tool_code} ||| {tool_output} ||| {'1' if success else '0'}"
        return self.send_command("HARNESS", payload)

    def update_task(self, payload: Dict[str, Any]) -> bool:
        """Sends structured task plan and progress JSON via TASK_UPDATE."""
        serialized = json.dumps(payload, ensure_ascii=False)
        return self.send_command("TASK_UPDATE", serialized)

    def send_agent_event(self, event: Any, timeout: float = 2.0) -> bool:
        """Sends a typed, secret-redacted AgentEvent or dict via AGENT_EVENT."""
        if hasattr(event, "to_json") and callable(event.to_json):
            serialized = str(event.to_json())
        elif hasattr(event, "to_dict") and callable(event.to_dict):
            serialized = json.dumps(event.to_dict(), ensure_ascii=False, default=str)
        elif isinstance(event, str):
            serialized = event.strip() or "{}"
        else:
            serialized = json.dumps(event, ensure_ascii=False, default=str)
        serialized = serialized.replace("\r", " ").replace("\n", " ")
        return self.send_command("AGENT_EVENT", serialized, timeout=timeout)

    def request_confirmation(self, payload: Dict[str, Any], timeout_s: float = 60.0) -> bool:
        """
        Requests interactive human-in-the-loop confirmation over IPC.
        Strictly fail-closed: returns True only on explicit 'ALLOW' response.
        """
        eff_timeout = max(1.0, float(timeout_s))
        data = dict(payload or {})
        data.setdefault("request_id", f"confirm-{uuid.uuid4().hex[:8]}")
        data["timeout_s"] = eff_timeout
        serialized = json.dumps(data, ensure_ascii=False, default=str).replace("\r", " ").replace("\n", " ")
        resp = self.dispatch(f"CONFIRM_REQUEST {serialized}", timeout=eff_timeout + 2.0)
        return bool(resp.success and (resp.data or "").strip().upper() == "ALLOW")

    def cancel_active_task(self, timeout: float = 2.0) -> bool:
        """Requests cancellation of the currently active agent task via CANCEL."""
        return self.send_command("CANCEL", timeout=timeout)

    def update_hud(
        self,
        visible: bool,
        label: str = "",
        x: Optional[int] = None,
        y: Optional[int] = None,
        is_model_coords: bool = True,
    ) -> bool:
        """Sends action HUD overlay state JSON via HUD."""
        payload: Dict[str, Any] = {
            "visible": bool(visible),
            "label": label,
            "x": int(x) if x is not None else None,
            "y": int(y) if y is not None else None,
            "is_model_coords": bool(is_model_coords),
        }
        serialized = json.dumps(payload, ensure_ascii=False)
        return self.send_command("HUD", serialized)

    def ping(self) -> bool:
        resp = self.dispatch("PING")
        return resp.success and resp.data.strip() == "PONG"

    def is_visible(self) -> bool:
        resp = self.dispatch("GET_VISIBLE")
        if resp.success and resp.data.strip() in ("1", "0"):
            return resp.data.strip() == "1"
        st = self.query_state().lower()
        if st == "minimized":
            return False
        if st in ("idle", "listening", "thinking", "speaking"):
            return True
        return False

    def get_state(self) -> str:
        return self.query_state()

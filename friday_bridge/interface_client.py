"""
Interface Client for Friday AI Desktop Assistant
================================================
Provides bi-directional IPC control over the Friday Assistant desktop UI:
- Pops up the assistant window on wake word trigger
- Switches visualizer states (Idle, Listening, Thinking, Speaking)
- Submits prompts and updates display text
- Supports unified cross-platform multi-transport IPC via IPCChannel:
  1. High-speed UNIX Domain Socket (Linux / macOS)
  2. Windows Named Pipes (\\\\.\\pipe\\friday_assistant_ipc)
  3. Freedesktop D-Bus session bus (Linux fallback)
- Automatically launches the interface if not already running
"""

import os
import sys
import time
import logging
import subprocess
import importlib.util
from typing import Optional, List, Dict, Any
from pathlib import Path

from .ipc_channel import IPCChannel, IPCResponse

logger = logging.getLogger("FridayInterfaceClient")


class InterfaceClient:
    """
    Communicates with the running Friday Assistant UI window using IPCChannel.
    """

    SOCKET_NAMES = [
        "friday_assistant_ipc",
        "jarvis_assistant_ipc",
    ]

    DBUS_SERVICES = [
        "org.friday.Assistant",
        "org.jarvis.Assistant",
    ]

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self.interface_dir = self.project_root / "Interface"
        self._visible_state: bool = False
        self._last_vis_check: float = 0.0
        self._last_launch_time: float = 0.0
        self.ipc = IPCChannel()

    def get_socket_candidates(self) -> List[str]:
        """Resolves candidate UNIX domain socket paths in XDG_RUNTIME_DIR, TMPDIR, and /tmp."""
        if self.ipc.unix_backend:
            return self.ipc.unix_backend._resolve_candidates()
        candidates = []
        runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "")
        for sname in self.SOCKET_NAMES:
            if runtime_dir:
                candidates.append(os.path.join(runtime_dir, sname))
            candidates.append(f"/tmp/{sname}")
        return candidates

    def send_socket_command(self, cmd: str, timeout: float = 0.5) -> Optional[str]:
        """
        Sends an IPC command to the running interface.
        Returns server response if received, or None if transport unavailable.
        """
        resp: IPCResponse = self.ipc.dispatch(cmd, timeout=timeout)
        if resp.success:
            return resp.data or "OK"
        return None

    def send_dbus_method(self, method: str, arg: Optional[str] = None) -> bool:
        """
        Dispatches method call to Friday D-Bus session bus service.
        """
        if self.ipc.dbus_backend:
            # Map standard method names to IPCChannel commands
            method_to_cmd = {
                "Show": "SHOW",
                "Hide": "HIDE",
                "Toggle": "TOGGLE",
                "TriggerListening": "LISTEN",
                "GetState": "GET_STATE",
            }
            mapped_cmd = method_to_cmd.get(method)
            if mapped_cmd:
                resp = self.ipc.dbus_backend.send_command(mapped_cmd, timeout=1.0)
                return resp.success
            if method == "SubmitPrompt" and arg:
                resp = self.ipc.dbus_backend.send_command(f"PROMPT {arg}", timeout=1.0)
                return resp.success

        # Fallback to direct subprocess invocation for D-Bus
        for service in self.DBUS_SERVICES:
            path = f"/{service.replace('.', '/')}"
            interface = service

            # 1. Try busctl
            try:
                cmd_list = ["busctl", "--user", "call", service, path, interface, method]
                if arg is not None:
                    cmd_list.extend(["s", arg])
                res = subprocess.run(
                    cmd_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1.0
                )
                if res.returncode == 0:
                    return True
            except Exception:
                pass

            # 2. Try gdbus
            try:
                cmd_list = [
                    "gdbus", "call", "--session", "--dest", service,
                    "--object-path", path, "--method", f"{interface}.{method}"
                ]
                if arg is not None:
                    cmd_list.append(f"'{arg}'")
                res = subprocess.run(
                    cmd_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1.0
                )
                if res.returncode == 0:
                    return True
            except Exception:
                pass

            # 3. Try dbus-send
            try:
                dest = f"--dest={service}"
                cmd_list = [
                    "dbus-send", "--session", "--type=method_call", dest,
                    path, f"{interface}.{method}"
                ]
                if arg is not None:
                    cmd_list.append(f"string:{arg}")
                res = subprocess.run(
                    cmd_list, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1.0
                )
                if res.returncode == 0:
                    return True
            except Exception:
                pass

        return False

    def is_running(self) -> bool:
        """Checks if interface is responding via active IPC channel (Named Pipe, Socket, or D-Bus)."""
        return self.ipc.is_connected(timeout=0.5)

    @staticmethod
    def _has_python_qt() -> bool:
        """Returns True if PyQt6 or PySide6 is importable in the current interpreter."""
        try:
            return (
                importlib.util.find_spec("PyQt6") is not None
                or importlib.util.find_spec("PySide6") is not None
            )
        except Exception:
            return False

    def ensure_running(self) -> bool:
        """Launches the Python Qt interface first, falling back to Interface/run.sh."""
        if self.is_running():
            return True

        now = time.time()
        if now - self._last_launch_time < 4.0:
            return False
        self._last_launch_time = now

        logger.info("Interface not running. Launching desktop interface...")
        python_script = self.interface_dir / "interface.py"
        run_sh = self.interface_dir / "run.sh"

        launched = False
        if python_script.is_file() and self._has_python_qt():
            subprocess.Popen(
                [sys.executable, str(python_script)],
                cwd=str(self.interface_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            launched = True
        elif sys.platform != "win32" and run_sh.is_file() and os.access(run_sh, os.X_OK):
            subprocess.Popen(
                [str(run_sh)],
                cwd=str(self.interface_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            launched = True
        elif python_script.is_file():
            subprocess.Popen(
                [sys.executable, str(python_script)],
                cwd=str(self.interface_dir),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            launched = True

        if launched:
            # Wait up to 3.0s for initialization
            for _ in range(30):
                time.sleep(0.1)
                if self.is_running():
                    logger.debug("Desktop interface launched and ready.")
                    return True

        return False

    # --- Assistant Window Control Commands ---

    def popup_and_listen(self) -> bool:
        """
        Core Action on Wake Word:
        Pops up the assistant window and immediately switches to Listening state.
        """
        self.ensure_running()

        if self.ipc.trigger_listening():
            self._visible_state = True
            self._last_vis_check = time.time()
            logger.debug("UI popped up in Listening mode via %s.", self.ipc.active_backend())
            return True

        # Fallback Show
        return self.show()

    def show(self) -> bool:
        """Reveals and raises the assistant window."""
        self.ensure_running()
        ok = self.ipc.show()
        if ok:
            self._visible_state = True
            self._last_vis_check = time.time()
        return ok

    def hide(self) -> bool:
        """Dismisses the assistant window to tray (minimized state)."""
        self._visible_state = False
        self._last_vis_check = time.time()
        return self.ipc.hide()

    def is_window_visible(self) -> bool:
        """
        Returns True if the assistant window is currently open (not minimized/hidden).
        Uses a 250ms TTL cache so audio loops can query visibility without IPC overhead.
        """
        now = time.time()
        if now - self._last_vis_check < 0.25:
            return self._visible_state
        self._last_vis_check = now

        # Quick check: if interface socket / dbus service isn't active, it cannot be visible
        if hasattr(self.ipc, "unix_backend") and self.ipc.unix_backend and not self.ipc.unix_backend.is_available():
            if hasattr(self.ipc, "dbus_backend") and self.ipc.dbus_backend and not self.ipc.dbus_backend.is_available():
                self._visible_state = False
                return False

        self._visible_state = self.ipc.is_visible()
        return self._visible_state

    def toggle(self) -> bool:
        """Toggles assistant window visibility."""
        return self.ipc.toggle()

    def set_state(self, state: str) -> bool:
        """
        Sets assistant state: 'idle', 'listening', 'thinking', 'speaking'.
        """
        return self.ipc.set_state(state)

    def set_text(self, text: str) -> bool:
        """Updates the text displayed in the assistant card."""
        return self.ipc.set_text(text)

    def set_harness_step(
        self,
        user_query: str,
        agent_text: str,
        tool_code: str = "",
        tool_output: str = "",
        success: bool = True,
    ) -> bool:
        """
        Updates the UI with a 3-tier Open Interpreter agent harness turn:
        1. User speech line
        2. AI agent thought/response text
        3. Tool code and execution response
        """
        return self.ipc.set_harness_step(
            user_query=user_query,
            agent_text=agent_text,
            tool_code=tool_code,
            tool_output=tool_output,
            success=success,
        )

    def update_task(self, payload: Dict[str, Any]) -> bool:
        """Updates the UI with structured task plan and milestone progress."""
        return self.ipc.update_task(payload)

    def send_agent_event(self, event: Any) -> bool:
        """Forwards a structured AgentEvent or dict to the UI via AGENT_EVENT."""
        return self.ipc.send_agent_event(event)

    def request_confirmation(self, payload: Dict[str, Any], timeout_s: float = 60.0) -> bool:
        """Requests fail-closed interactive human approval from the UI via CONFIRM_REQUEST."""
        return self.ipc.request_confirmation(payload, timeout_s=timeout_s)

    def cancel_active_task(self) -> bool:
        """Requests cancellation of the active UI task via CANCEL."""
        return self.ipc.cancel_active_task()

    def update_hud(
        self,
        visible: bool,
        label: str = "",
        x: Optional[int] = None,
        y: Optional[int] = None,
        is_model_coords: bool = True,
    ) -> bool:
        """Updates the desktop visual action HUD overlay."""
        return self.ipc.update_hud(
            visible=visible,
            label=label,
            x=x,
            y=y,
            is_model_coords=is_model_coords,
        )

    def submit_prompt(self, prompt: str) -> bool:
        """Submits prompt text to the assistant UI."""
        self.ensure_running()
        return self.ipc.submit_prompt(prompt)

    def get_state(self) -> str:
        """Queries current state of the assistant."""
        if hasattr(self.ipc, "unix_backend") and self.ipc.unix_backend and not self.ipc.unix_backend.is_available():
            if hasattr(self.ipc, "dbus_backend") and self.ipc.dbus_backend and not self.ipc.dbus_backend.is_available():
                return "offline"
        return self.ipc.get_state()

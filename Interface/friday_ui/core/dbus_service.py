"""
D-Bus IPC Service for Friday AI Assistant
Allows global shortcut activation (Meta+Space) and single-instance communication.
"""

import json
import logging
import uuid
from typing import Dict

try:
    from PyQt6.QtDBus import QDBusConnection, QDBusAbstractAdaptor, QDBusMessage
    from PyQt6.QtCore import pyqtSlot
    from PyQt6.QtNetwork import QLocalServer, QLocalSocket
    DBUS_AVAILABLE = True
    NETWORK_AVAILABLE = True
except ImportError:
    try:
        from PySide6.QtDBus import QDBusConnection, QDBusAbstractAdaptor, QDBusMessage
        from PySide6.QtCore import Slot as pyqtSlot
        from PySide6.QtNetwork import QLocalServer, QLocalSocket
        DBUS_AVAILABLE = True
        NETWORK_AVAILABLE = True
    except ImportError:
        DBUS_AVAILABLE = False
        NETWORK_AVAILABLE = False

logger = logging.getLogger("FridayDBusService")


def _dispatch_json_update(window, method_name: str, payload_json: str) -> None:
    """Safely parse JSON and invoke the corresponding window handler if available."""
    raw = (payload_json or "").strip() or "{}"
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError) as exc:
        logger.warning("Ignoring malformed JSON for %s: %s", method_name, exc)
        return
    if not isinstance(parsed, dict):
        logger.warning("Ignoring non-object JSON payload for %s", method_name)
        return
    handler = getattr(window, method_name, None)
    if callable(handler):
        try:
            handler(payload_json if (payload_json or "").strip() else "{}")
        except Exception as exc:
            logger.warning("Window handler %s raised an error: %s", method_name, exc)


if DBUS_AVAILABLE:
    class AssistantDBusAdaptor(QDBusAbstractAdaptor):
        """
        Exposes D-Bus methods on the session bus.
        Interface: org.friday.Assistant
        Path: /org/friday/Assistant
        """
        _q_classinfo = {
            "D-Bus Interface": "org.friday.Assistant",
            "D-Bus Introspection": (
                '  <interface name="org.friday.Assistant">\n'
                '    <method name="Toggle"/>\n'
                '    <method name="Show"/>\n'
                '    <method name="Hide"/>\n'
                '    <method name="TriggerListening"/>\n'
                '    <method name="SubmitPrompt">\n'
                '      <arg direction="in" type="s" name="text"/>\n'
                '    </method>\n'
                '    <method name="GetState">\n'
                '      <arg direction="out" type="s" name="state"/>\n'
                '    </method>\n'
                '    <method name="SetWaveStyle">\n'
                '      <arg direction="in" type="i" name="style"/>\n'
                '    </method>\n'
                '    <method name="GetWaveStyle">\n'
                '      <arg direction="out" type="i" name="style"/>\n'
                '    </method>\n'
                '    <method name="UpdateHarness">\n'
                '      <arg direction="in" type="s" name="user_query"/>\n'
                '      <arg direction="in" type="s" name="agent_text"/>\n'
                '      <arg direction="in" type="s" name="tool_code"/>\n'
                '      <arg direction="in" type="s" name="tool_output"/>\n'
                '      <arg direction="in" type="b" name="success"/>\n'
                '    </method>\n'
                '    <method name="UpdateTaskJson">\n'
                '      <arg direction="in" type="s" name="payload_json"/>\n'
                '    </method>\n'
                '    <method name="UpdateHudJson">\n'
                '      <arg direction="in" type="s" name="payload_json"/>\n'
                '    </method>\n'
                '    <method name="ApplyAgentEventJson">\n'
                '      <arg direction="in" type="s" name="payload_json"/>\n'
                '    </method>\n'
                '    <method name="CancelActiveTask"/>\n'
                '  </interface>\n'
            )
        }

        def __init__(self, window):
            super().__init__(window)
            self.window = window

        @pyqtSlot()
        def Toggle(self):
            if self.window.isVisible():
                self.window.hide()
            else:
                self.window.show()
                self.window.raise_()
                self.window.activateWindow()

        @pyqtSlot()
        def Show(self):
            self.window.show()
            self.window.raise_()
            self.window.activateWindow()

        @pyqtSlot()
        def Hide(self):
            self.window.hide()

        @pyqtSlot()
        def TriggerListening(self):
            self.Show()
            from .state import AssistantState
            self.window.set_state(AssistantState.LISTENING)

        @pyqtSlot(str)
        def SubmitPrompt(self, text: str):
            self.Show()
            self.window.handle_external_query(text)

        @pyqtSlot(result=str)
        def GetState(self) -> str:
            return self.window.wave.state.value

        @pyqtSlot(int)
        def SetWaveStyle(self, style: int):
            self.window.set_wave_style(style)

        @pyqtSlot(result=int)
        def GetWaveStyle(self) -> int:
            return self.window.get_wave_style()

        @pyqtSlot(str, str, str, str, bool)
        def UpdateHarness(self, user_query: str, agent_text: str, tool_code: str, tool_output: str, success: bool):
            self.Show()
            self.window.set_harness_state(user_query, agent_text, tool_code, tool_output, success)

        @pyqtSlot(str)
        def UpdateTaskJson(self, payload_json: str):
            _dispatch_json_update(self.window, "apply_task_update_json", payload_json)

        @pyqtSlot(str)
        def UpdateHudJson(self, payload_json: str):
            _dispatch_json_update(self.window, "apply_hud_update_json", payload_json)

        @pyqtSlot(str)
        def ApplyAgentEventJson(self, payload_json: str):
            _dispatch_json_update(self.window, "apply_agent_event_json", payload_json)

        @pyqtSlot()
        def CancelActiveTask(self):
            handler = getattr(self.window, "cancel_active_task", None)
            if callable(handler):
                handler()


def setup_local_socket_server(window, socket_name: str = "friday_assistant_ipc"):
    """
    Sets up QLocalServer on 'friday_assistant_ipc' (or custom socket_name)
    for fast bridge, wake-word, typed AGENT_EVENT, CANCEL, and async HITL
    CONFIRM_REQUEST control.
    """
    if not NETWORK_AVAILABLE:
        return None

    QLocalServer.removeServer(socket_name)
    server = QLocalServer(window)
    pending_confirmations: Dict[str, QLocalSocket] = {}
    server._pending_confirmations = pending_confirmations  # type: ignore[attr-defined]

    def on_new_connection():
        client = server.nextPendingConnection()
        if not client:
            return

        recv_buf = bytearray()
        handled_flag = [False]

        def _process_command(data: str) -> None:
            if handled_flag[0]:
                return
            handled_flag[0] = True

            if data == "SHOW":
                window.show()
                window.raise_()
                window.activateWindow()
                client.write(b"OK\n")
            elif data == "QUERY_INPUT":
                window.show()
                window.raise_()
                window.activateWindow()
                window.focus_input()
                client.write(b"OK\n")
            elif data == "LISTEN":
                window.show()
                window.raise_()
                window.activateWindow()
                from .state import AssistantState
                window.set_state(AssistantState.LISTENING)
                client.write(b"OK\n")
            elif data == "HIDE":
                window.hide()
                client.write(b"OK\n")
            elif data == "TOGGLE":
                if window.isVisible():
                    window.hide()
                else:
                    window.show()
                    window.raise_()
                    window.activateWindow()
                client.write(b"OK\n")
            elif data.startswith("PROMPT "):
                prompt = data[7:].strip()
                window.show()
                window.raise_()
                window.activateWindow()
                window.handle_external_query(prompt)
                client.write(b"OK\n")
            elif data.startswith("TEXT "):
                window.set_assistant_text(data[5:].strip())
                client.write(b"OK\n")
            elif data.startswith("HARNESS "):
                payload = data[8:].strip()
                parts = payload.split("|||")
                user_q = parts[0].strip() if len(parts) > 0 else ""
                agent_t = parts[1].strip() if len(parts) > 1 else ""
                tool_c = parts[2].strip() if len(parts) > 2 else ""
                tool_o = parts[3].strip() if len(parts) > 3 else ""
                succ = parts[4].strip() != "0" if len(parts) > 4 else True
                window.show()
                window.set_harness_state(user_q, agent_t, tool_c, tool_o, succ)
                client.write(b"OK\n")
            elif data == "TASK_UPDATE" or data.startswith("TASK_UPDATE "):
                payload = data[12:].strip() if data.startswith("TASK_UPDATE ") else "{}"
                _dispatch_json_update(window, "apply_task_update_json", payload)
                client.write(b"OK\n")
            elif data == "HUD" or data.startswith("HUD "):
                payload = data[4:].strip() if data.startswith("HUD ") else "{}"
                _dispatch_json_update(window, "apply_hud_update_json", payload)
                client.write(b"OK\n")
            elif data == "AGENT_EVENT" or data.startswith("AGENT_EVENT "):
                payload = data[12:].strip() if data.startswith("AGENT_EVENT ") else "{}"
                _dispatch_json_update(window, "apply_agent_event_json", payload)
                client.write(b"OK\n")
            elif data == "CANCEL":
                cancel_fn = getattr(window, "cancel_active_task", None)
                if callable(cancel_fn):
                    try:
                        cancel_fn()
                    except Exception as exc:
                        logger.warning("cancel_active_task failed: %s", exc)
                client.write(b"OK\n")
            elif data == "CONFIRM_REQUEST" or data.startswith("CONFIRM_REQUEST "):
                payload_raw = data[16:].strip() if data.startswith("CONFIRM_REQUEST ") else "{}"
                try:
                    parsed = json.loads(payload_raw)
                except (ValueError, TypeError):
                    parsed = None

                approval_fn = getattr(window, "request_human_approval", None)
                if not isinstance(parsed, dict) or not callable(approval_fn):
                    client.write(b"DENY\n")
                    client.flush()
                    client.disconnectFromServer()
                    return

                request_id = str(parsed.get("request_id") or f"confirm-{uuid.uuid4().hex[:8]}")
                parsed["request_id"] = request_id
                pending_confirmations[request_id] = client
                resolved = [False]

                def _respond(approved: bool) -> None:
                    if resolved[0]:
                        return
                    resolved[0] = True
                    sock = pending_confirmations.pop(request_id, None)
                    if sock is None:
                        return
                    try:
                        sock.write(b"ALLOW\n" if approved else b"DENY\n")
                        sock.flush()
                        sock.disconnectFromServer()
                    except Exception as exc:
                        logger.debug("Confirm response write failed for %s: %s", request_id, exc)

                def _on_client_disconnected() -> None:
                    if resolved[0]:
                        return
                    resolved[0] = True
                    pending_confirmations.pop(request_id, None)
                    cancel_approval = getattr(window, "cancel_pending_approval", None)
                    if callable(cancel_approval):
                        try:
                            cancel_approval(request_id)
                        except Exception as exc:
                            logger.debug("cancel_pending_approval failed for %s: %s", request_id, exc)

                client.disconnected.connect(_on_client_disconnected)
                try:
                    approval_fn(parsed, _respond)
                except Exception as exc:
                    logger.warning("request_human_approval raised error: %s", exc)
                    _respond(False)
                # Hold socket open asynchronously until user approves/denies or times out
                return
            elif data.startswith("STATE "):
                st_name = data[6:].strip().lower()
                from .state import AssistantState
                if st_name == "listening":
                    window.set_state(AssistantState.LISTENING)
                elif st_name == "thinking":
                    window.set_state(AssistantState.THINKING)
                elif st_name == "speaking":
                    window.set_state(AssistantState.SPEAKING)
                else:
                    window.set_state(AssistantState.IDLE)
                client.write(b"OK\n")
            elif data == "PING":
                client.write(b"PONG\n")
            elif data == "GET_VISIBLE":
                vis = window.isVisible() and not window.isMinimized()
                client.write(b"1\n" if vis else b"0\n")
            elif data == "GET_STATE":
                if not window.isVisible() or window.isMinimized():
                    client.write(b"minimized\n")
                else:
                    st = getattr(window.wave.state, "value", "idle")
                    client.write(f"{st}\n".encode("utf-8"))

            client.flush()
            client.disconnectFromServer()

        def handle_read():
            chunk = bytes(client.readAll())
            if chunk:
                recv_buf.extend(chunk)
            if b"\n" in recv_buf:
                line = recv_buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                _process_command(line)

        def handle_eof():
            if not handled_flag[0] and recv_buf:
                line = recv_buf.decode("utf-8", errors="replace").strip()
                if line:
                    _process_command(line)

        client.readyRead.connect(handle_read)
        if hasattr(client, "readChannelFinished"):
            client.readChannelFinished.connect(handle_eof)

    server.newConnection.connect(on_new_connection)
    server.listen(socket_name)
    return server


def setup_dbus_service(window) -> bool:
    """
    Registers the D-Bus service 'org.friday.Assistant' and local socket server.
    Returns True if this is the primary instance.
    If another instance is already running, sends a Toggle() message to it and returns False.
    """
    setup_local_socket_server(window)

    if not DBUS_AVAILABLE:
        return True

    bus = QDBusConnection.sessionBus()
    if not bus.isConnected():
        return True

    if not bus.registerService("org.friday.Assistant"):
        msg = QDBusMessage.createMethodCall(
            "org.friday.Assistant",
            "/org/friday/Assistant",
            "org.friday.Assistant",
            "Toggle"
        )
        bus.call(msg)
        return False

    window._dbus_adaptor = AssistantDBusAdaptor(window)
    bus.registerObject("/org/friday/Assistant", window)
    return True

#!/usr/bin/env python3
"""
Unit and Integration Tests for Universal IPC Channel and InterfaceClient
========================================================================
Tests:
1. UnixSocketBackend:
   - Candidate socket path resolution across XDG, TMPDIR, and POSIX /tmp.
   - Socket availability probing.
   - Real socket server roundtrip communication for all wire protocol commands.
   - Timeout and unreachable socket handling.
2. WindowsNamedPipeBackend:
   - Platform boundary checks (win32 only).
   - Mocked ctypes kernel32 WaitNamedPipe, CreateFile, WriteFile, PeekNamedPipe, ReadFile.
   - Graceful error handling when pipe is not found.
3. DBusBackend:
   - Command-to-method mapping (SHOW, HIDE, TOGGLE, LISTEN, PROMPT, GET_STATE, PING, STATE, HARNESS, TEXT).
   - Subprocess CLI invocation and output parsing (busctl, gdbus, dbus-send).
   - QtDBus integration and fallback behavior.
4. IPCChannel Facade:
   - Platform detection and backend negotiation.
   - Failover mechanism (Unix socket -> D-Bus on Linux).
   - Protocol methods (show, hide, toggle, trigger_listening, submit_prompt, set_text, set_state, set_harness_step, ping, is_visible, get_state).
   - Connection status and active backend reporting.
5. InterfaceClient Integration:
   - Delegation to IPCChannel.
   - Command dispatching and response handling.
"""

import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from friday_bridge.ipc_channel import (
    DBusBackend,
    IPCChannel,
    IPCResponse,
    SOCKET_NAMES,
    UnixSocketBackend,
    WINDOWS_PIPE_NAMES,
    WindowsNamedPipeBackend,
)
from friday_bridge.interface_client import InterfaceClient


@unittest.skipIf(sys.platform == "win32", "POSIX AF_UNIX socket backend")
class TestUnixSocketBackend(unittest.TestCase):
    """Test UnixSocketBackend candidate resolution, availability, and socket communication."""

    def setUp(self):
        self.backend = UnixSocketBackend()

    def test_resolve_candidates_contains_standard_paths(self):
        candidates = self.backend._resolve_candidates()
        self.assertIsInstance(candidates, list)
        self.assertGreater(len(candidates), 0)

        # Standard /tmp candidates must always be present
        for sname in SOCKET_NAMES:
            self.assertIn(f"/tmp/{sname}", candidates)
            self.assertIn(f"/tmp/friday/{sname}", candidates)

    def test_resolve_candidates_with_xdg_runtime_dir(self):
        with patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/run/user/1000"}):
            backend = UnixSocketBackend()
            candidates = backend._resolve_candidates()
            self.assertIn(os.path.join("/run/user/1000", SOCKET_NAMES[0]), candidates)
            self.assertIn(os.path.join("/run/user/1000", "friday", SOCKET_NAMES[0]), candidates)

    def test_is_available_when_socket_file_exists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sock_file = os.path.join(temp_dir, "test_sock")
            Path(sock_file).touch()
            backend = UnixSocketBackend(socket_names=["test_sock"])
            backend._candidate_paths = [sock_file]
            with patch.object(backend, "_resolve_candidates", return_value=[sock_file]):
                self.assertTrue(backend.is_available())

    def test_is_available_when_no_socket_exists(self):
        backend = UnixSocketBackend(socket_names=["non_existent_sock_12345"])
        with patch.object(backend, "_resolve_candidates", return_value=["/tmp/non_existent_sock_12345"]):
            self.assertFalse(backend.is_available())

    def test_send_command_unreachable_socket(self):
        backend = UnixSocketBackend()
        with patch.object(backend, "_resolve_candidates", return_value=["/tmp/unreachable_socket_99999"]):
            resp = backend.send_command("PING", timeout=0.1)
            self.assertFalse(resp.success)
            self.assertEqual(resp.error, "No reachable Unix domain socket")

    def test_send_command_missing_af_unix(self):
        backend = UnixSocketBackend()
        with patch("friday_bridge.ipc_channel.socket.AF_UNIX", create=False):
            # Simulate socket module without AF_UNIX
            original_hasattr = hasattr

            def custom_hasattr(obj, name):
                if obj is socket and name == "AF_UNIX":
                    return False
                return original_hasattr(obj, name)

            with patch("builtins.hasattr", side_effect=custom_hasattr):
                resp = backend.send_command("PING")
                self.assertFalse(resp.success)
                self.assertIn("not supported", resp.error)

    def test_real_unix_socket_server_roundtrip(self):
        """Spins up a lightweight mock AF_UNIX server to test actual socket framing and responses."""
        if not hasattr(socket, "AF_UNIX"):
            self.skipTest("AF_UNIX is not supported on this platform")

        with tempfile.TemporaryDirectory() as temp_dir:
            sock_path = os.path.join(temp_dir, "test_friday.sock")
            server_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server_sock.bind(sock_path)
            server_sock.listen(5)

            stop_server = threading.Event()
            received_commands = []

            def server_worker():
                server_sock.settimeout(0.5)
                while not stop_server.is_set():
                    try:
                        conn, _ = server_sock.accept()
                        with conn:
                            data = conn.recv(4096)
                            if data:
                                cmd = data.decode("utf-8").strip()
                                received_commands.append(cmd)
                                if cmd == "PING":
                                    conn.sendall(b"PONG\n")
                                elif cmd == "GET_STATE":
                                    conn.sendall(b"listening\n")
                                elif cmd == "GET_VISIBLE":
                                    conn.sendall(b"1\n")
                                else:
                                    conn.sendall(b"OK\n")
                    except socket.timeout:
                        continue
                    except Exception:
                        break

            th = threading.Thread(target=server_worker, daemon=True)
            th.start()

            try:
                backend = UnixSocketBackend()
                with patch.object(backend, "_resolve_candidates", return_value=[sock_path]):
                    self.assertTrue(backend.is_available())

                    # 1. PING -> PONG
                    res = backend.send_command("PING")
                    self.assertTrue(res.success)
                    self.assertEqual(res.data, "PONG")

                    # 2. GET_STATE -> listening
                    res = backend.send_command("GET_STATE")
                    self.assertTrue(res.success)
                    self.assertEqual(res.data, "listening")

                    # 3. GET_VISIBLE -> 1
                    res = backend.send_command("GET_VISIBLE")
                    self.assertTrue(res.success)
                    self.assertEqual(res.data, "1")

                    # 4. SHOW -> OK
                    res = backend.send_command("SHOW")
                    self.assertTrue(res.success)
                    self.assertEqual(res.data, "OK")

                    # 5. PROMPT with args
                    res = backend.send_command("PROMPT What is the weather?")
                    self.assertTrue(res.success)
                    self.assertEqual(res.data, "OK")

                    # 6. HARNESS message
                    res = backend.send_command("HARNESS query ||| agent ||| code ||| out ||| 1")
                    self.assertTrue(res.success)
                    self.assertEqual(res.data, "OK")

                self.assertIn("PING", received_commands)
                self.assertIn("GET_STATE", received_commands)
                self.assertIn("PROMPT What is the weather?", received_commands)
            finally:
                stop_server.set()
                th.join(timeout=2.0)
                server_sock.close()


class TestWindowsNamedPipeBackend(unittest.TestCase):
    """Test WindowsNamedPipeBackend on win32 and non-win32 platforms."""

    def test_non_windows_platform_availability(self):
        with patch("sys.platform", "linux"):
            backend = WindowsNamedPipeBackend()
            self.assertFalse(backend.is_available())
            resp = backend.send_command("PING")
            self.assertFalse(resp.success)
            self.assertIn("only supported on win32", resp.error)

    def test_windows_availability_mocked(self):
        with patch("sys.platform", "win32"):
            backend = WindowsNamedPipeBackend()
            mock_kernel32 = MagicMock()
            mock_kernel32.WaitNamedPipeW.return_value = 1  # Available

            with patch.dict("sys.modules", {"ctypes": MagicMock(windll=MagicMock(kernel32=mock_kernel32))}):
                self.assertTrue(backend.is_available())
                mock_kernel32.WaitNamedPipeW.assert_called()

    def test_windows_send_command_success_mocked(self):
        with patch("sys.platform", "win32"):
            backend = WindowsNamedPipeBackend()

            class FakeDWORD:
                def __init__(self, val=0):
                    self.value = val

            mock_kernel32 = MagicMock()
            mock_kernel32.CreateFileW.return_value = 100
            mock_kernel32.WriteFile.return_value = True

            def fake_peek(handle, buf, size, bread, bavail, bleft):
                bavail.value = 4  # bytes available
                return True

            mock_kernel32.PeekNamedPipe.side_effect = fake_peek

            def fake_read(handle, buf, size, bread, overlapped):
                buf.raw = b"PONG\n"
                bread.value = 4
                return True

            mock_kernel32.ReadFile.side_effect = fake_read

            mock_ctypes = MagicMock()
            mock_ctypes.windll.kernel32 = mock_kernel32
            mock_ctypes.byref = lambda x: x
            mock_ctypes.create_string_buffer = lambda size: MagicMock(raw=b"PONG\n")

            mock_wintypes = MagicMock()
            mock_wintypes.DWORD = FakeDWORD

            with patch.dict("sys.modules", {"ctypes": mock_ctypes, "ctypes.wintypes": mock_wintypes}):
                resp = backend.send_command("PING", timeout=0.5)
                self.assertTrue(resp.success)
                self.assertEqual(resp.data, "PONG")
                mock_kernel32.CloseHandle.assert_called_with(100)

    def test_windows_send_command_cannot_open_pipe(self):
        with patch("sys.platform", "win32"):
            backend = WindowsNamedPipeBackend()
            mock_kernel32 = MagicMock()
            mock_kernel32.CreateFileW.return_value = -1  # INVALID_HANDLE_VALUE

            mock_ctypes = MagicMock()
            mock_ctypes.windll.kernel32 = mock_kernel32

            with patch.dict("sys.modules", {"ctypes": mock_ctypes, "ctypes.wintypes": MagicMock()}):
                resp = backend.send_command("SHOW")
                self.assertFalse(resp.success)
                self.assertIn("No reachable Windows Named Pipe", resp.error)


class TestDBusBackend(unittest.TestCase):
    """Test DBusBackend command mapping and CLI parsing."""

    def test_non_linux_platform(self):
        with patch("sys.platform", "darwin"):
            backend = DBusBackend()
            self.assertFalse(backend.is_available())
            resp = backend.send_command("SHOW")
            self.assertFalse(resp.success)
            self.assertIn("only supported on Linux", resp.error)

    def test_command_mapping_unsupported_command(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            resp = backend.send_command("INVALID_VERB")
            self.assertFalse(resp.success)
            self.assertIn("not supported on D-Bus", resp.error)

    def test_state_idle_direct_ok(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            resp = backend.send_command("STATE idle")
            self.assertTrue(resp.success)
            self.assertEqual(resp.data, "OK")

    def test_text_command_direct_ok(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            resp = backend.send_command("TEXT Sample Header")
            self.assertTrue(resp.success)
            self.assertEqual(resp.data, "OK")

    def test_busctl_cli_success_show(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            backend._qtdbus = None  # Ensure CLI fallback is tested

            mock_proc = MagicMock(returncode=0, stdout="", stderr="")
            with patch("subprocess.run", return_value=mock_proc) as mock_sub:
                resp = backend.send_command("SHOW")
                self.assertTrue(resp.success)
                self.assertEqual(resp.data, "OK")

                cmd_called = mock_sub.call_args[0][0]
                self.assertIn("busctl", cmd_called)
                self.assertIn("Show", cmd_called)

    def test_busctl_cli_get_state_parsing(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            backend._qtdbus = None

            # busctl format: s "listening"
            mock_proc = MagicMock(returncode=0, stdout='s "listening"\n', stderr="")
            with patch("subprocess.run", return_value=mock_proc):
                resp = backend.send_command("GET_STATE")
                self.assertTrue(resp.success)
                self.assertEqual(resp.data, "listening")

    def test_busctl_cli_ping_returns_pong(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            backend._qtdbus = None

            mock_proc = MagicMock(returncode=0, stdout='s "idle"\n', stderr="")
            with patch("subprocess.run", return_value=mock_proc):
                resp = backend.send_command("PING")
                self.assertTrue(resp.success)
                self.assertEqual(resp.data, "PONG")

    def test_gdbus_cli_fallback_parsing(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            backend._qtdbus = None

            # First busctl fails, then gdbus succeeds with ('idle',)
            proc_busctl_fail = MagicMock(returncode=1)
            proc_gdbus_success = MagicMock(returncode=0, stdout="('idle',)\n")

            with patch("subprocess.run", side_effect=[proc_busctl_fail, proc_gdbus_success]):
                resp = backend.send_command("GET_STATE")
                self.assertTrue(resp.success)
                self.assertEqual(resp.data, "idle")

    def test_all_cli_calls_fail_returns_error(self):
        with patch("sys.platform", "linux"):
            backend = DBusBackend()
            backend._qtdbus = None

            with patch("subprocess.run", side_effect=Exception("DBus not responding")):
                resp = backend.send_command("SHOW")
                self.assertFalse(resp.success)
                self.assertIn("failed across all services", resp.error)


class TestIPCChannelFacade(unittest.TestCase):
    """Test IPCChannel unified facade, failover negotiation, and protocol methods."""

    def test_dispatch_fallback_from_unix_to_dbus(self):
        channel = IPCChannel()
        channel.pipe_backend = None

        mock_unix = MagicMock()
        mock_unix.is_available.return_value = False
        mock_unix.send_command.return_value = IPCResponse(False, error="Socket closed")

        mock_dbus = MagicMock()
        mock_dbus.is_available.return_value = True
        mock_dbus.send_command.return_value = IPCResponse(True, data="PONG")

        channel.unix_backend = mock_unix
        channel.dbus_backend = mock_dbus

        resp = channel.dispatch("PING")
        self.assertTrue(resp.success)
        self.assertEqual(resp.data, "PONG")
        self.assertEqual(channel.active_backend(), "dbus")

    def test_dispatch_all_backends_fail(self):
        channel = IPCChannel()
        channel.pipe_backend = None

        mock_unix = MagicMock()
        mock_unix.is_available.return_value = False
        mock_unix.send_command.return_value = IPCResponse(False, error="Unix err")

        mock_dbus = MagicMock()
        mock_dbus.is_available.return_value = False
        mock_dbus.send_command.return_value = IPCResponse(False, error="DBus err")

        channel.unix_backend = mock_unix
        channel.dbus_backend = mock_dbus

        resp = channel.dispatch("SHOW")
        self.assertFalse(resp.success)
        self.assertIn("All IPC backends failed", resp.error)

    def test_protocol_convenience_methods(self):
        channel = IPCChannel()
        with patch.object(channel, "dispatch") as mock_dispatch:
            mock_dispatch.return_value = IPCResponse(True, data="OK")

            self.assertTrue(channel.show())
            mock_dispatch.assert_called_with("SHOW", timeout=2.0)

            self.assertTrue(channel.hide())
            mock_dispatch.assert_called_with("HIDE", timeout=2.0)

            self.assertTrue(channel.toggle())
            mock_dispatch.assert_called_with("TOGGLE", timeout=2.0)

            self.assertTrue(channel.trigger_listening())
            mock_dispatch.assert_called_with("LISTEN", timeout=2.0)

            self.assertTrue(channel.submit_prompt("Turn on lights"))
            mock_dispatch.assert_called_with("PROMPT Turn on lights", timeout=2.0)

            self.assertTrue(channel.set_text("Thinking..."))
            mock_dispatch.assert_called_with("TEXT Thinking...", timeout=2.0)

            self.assertTrue(channel.set_state("Listening"))
            mock_dispatch.assert_called_with("STATE listening", timeout=2.0)

            self.assertTrue(channel.set_harness_step("query", "agent", "code", "out", True))
            mock_dispatch.assert_called_with("HARNESS query ||| agent ||| code ||| out ||| 1", timeout=2.0)

    def test_ping_and_is_connected(self):
        channel = IPCChannel()
        with patch.object(channel, "dispatch") as mock_dispatch:
            mock_dispatch.return_value = IPCResponse(True, data="PONG")
            self.assertTrue(channel.ping())
            self.assertTrue(channel.is_connected())

    def test_is_visible_semantics(self):
        channel = IPCChannel()

        # 1. GET_VISIBLE returns "1" -> True
        with patch.object(channel, "dispatch", return_value=IPCResponse(True, data="1")):
            self.assertTrue(channel.is_visible())

        # 2. GET_VISIBLE returns "0" -> False
        with patch.object(channel, "dispatch", return_value=IPCResponse(True, data="0")):
            self.assertFalse(channel.is_visible())

        # 3. GET_VISIBLE fails, fallback to GET_STATE "listening" -> True
        def fake_dispatch(cmd, **kwargs):
            if cmd == "GET_VISIBLE":
                return IPCResponse(False, error="not supported")
            if cmd == "GET_STATE":
                return IPCResponse(True, data="listening")
            return IPCResponse(True, data="OK")

        with patch.object(channel, "dispatch", side_effect=fake_dispatch):
            self.assertTrue(channel.is_visible())

        # 4. Fallback to GET_STATE "minimized" -> False
        def fake_minimized(cmd, **kwargs):
            if cmd == "GET_VISIBLE":
                return IPCResponse(False, error="not supported")
            if cmd == "GET_STATE":
                return IPCResponse(True, data="minimized")
            return IPCResponse(True, data="OK")

        with patch.object(channel, "dispatch", side_effect=fake_minimized):
            self.assertFalse(channel.is_visible())


class TestInterfaceClientIntegration(unittest.TestCase):
    """Test InterfaceClient utilizing IPCChannel."""

    def setUp(self):
        self.client = InterfaceClient()

    def test_client_has_ipc_channel_instance(self):
        self.assertIsInstance(self.client.ipc, IPCChannel)

    def test_get_socket_candidates_delegation(self):
        candidates = self.client.get_socket_candidates()
        self.assertIsInstance(candidates, list)
        self.assertGreater(len(candidates), 0)

    def test_send_socket_command_success(self):
        with patch.object(self.client.ipc, "dispatch", return_value=IPCResponse(True, data="PONG")):
            resp = self.client.send_socket_command("PING")
            self.assertEqual(resp, "PONG")

    def test_send_socket_command_failure_returns_none(self):
        with patch.object(self.client.ipc, "dispatch", return_value=IPCResponse(False, error="fail")):
            resp = self.client.send_socket_command("SHOW")
            self.assertIsNone(resp)

    def test_send_dbus_method_success(self):
        mock_dbus = MagicMock()
        mock_dbus.send_command.return_value = IPCResponse(True, data="OK")
        self.client.ipc.dbus_backend = mock_dbus

        success = self.client.send_dbus_method("Show")
        self.assertTrue(success)
        mock_dbus.send_command.assert_called_with("SHOW", timeout=1.0)

    def test_is_running_delegation(self):
        with patch.object(self.client.ipc, "is_connected", return_value=True):
            self.assertTrue(self.client.is_running())

        with patch.object(self.client.ipc, "is_connected", return_value=False):
            self.assertFalse(self.client.is_running())


if __name__ == "__main__":
    unittest.main()

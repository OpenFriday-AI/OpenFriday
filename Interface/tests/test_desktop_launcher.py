"""Regression coverage for desktop menu repair and resident activation."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Interface.friday_ui.core import dbus_service


@pytest.mark.skipif(sys.platform != "linux", reason="Linux XDG .desktop launcher installer")
def test_installed_launcher_replaces_legacy_bridge_entries(tmp_path, monkeypatch):
    interface = Path(__file__).resolve().parents[1]
    destination = tmp_path / "applications" / "io.friday.assistant.desktop"
    legacy = tmp_path / "applications" / "io.jarvis.assistant.desktop"
    destination.parent.mkdir()
    destination.write_text("[Desktop Entry]\nExec=old-bridge\nDBusActivatable=true\n", encoding="utf-8")
    legacy.write_text("[Desktop Entry]\nName=Friday\nExec=/missing/Jarvis/run_linux.sh %u\n", encoding="utf-8")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))

    subprocess.run(["bash", str(interface / "run.sh"), "--install-launcher"], check=True)

    desktop_entry = destination.read_text(encoding="utf-8")
    executable = f'Exec="{interface / "run.sh"}"'
    assert f"{executable} %u" in desktop_entry
    assert f"{executable} --listen" in desktop_entry
    assert f"{executable} --query-input" in desktop_entry
    assert "DBusActivatable=false" in desktop_entry
    assert not legacy.exists()


@pytest.mark.skipif(not dbus_service.DBUS_AVAILABLE, reason="QtDBus is required for D-Bus activation tests")
def test_second_launch_uses_show_and_leaves_resident_socket_intact(monkeypatch):
    calls = []
    bus = SimpleNamespace(isConnected=lambda: True, registerService=lambda _name: False, call=calls.append)
    monkeypatch.setattr(dbus_service, "DBUS_AVAILABLE", True)
    monkeypatch.setattr(dbus_service, "QDBusConnection", SimpleNamespace(sessionBus=lambda: bus))
    monkeypatch.setattr(dbus_service, "setup_local_socket_server", lambda _window: calls.append("socket"))

    assert not dbus_service.setup_dbus_service(object())
    assert [message.member() for message in calls] == ["Show"]

"""
Unit & contract tests for OpenFriday root-cause cross-platform permissions:
- friday_harness/paths.py (stdlib-only, frozen vs dev, writable user data dir)
- friday_harness/os_permissions.py (stdlib-only, uaccess ACL fix, Windows/macOS checks)
- packaging/linux, packaging/macos, packaging/windows permission artifacts
- runtime error surfacing in mouse.py, keyboard.py, and display.py temp dirs
"""

from __future__ import annotations

import ast
from pathlib import Path
import plistlib
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _assert_stdlib_only(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in stdlib, f"{path}: non-stdlib import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in stdlib, f"{path}: non-stdlib import {node.module}"


def test_paths_and_os_permissions_are_stdlib_only():
    _assert_stdlib_only(REPO_ROOT / "friday_harness" / "paths.py")
    _assert_stdlib_only(REPO_ROOT / "friday_harness" / "os_permissions.py")
    _assert_stdlib_only(REPO_ROOT / "scripts" / "check_permissions.py")


def test_paths_resolution_frozen_vs_dev_and_env_overrides(monkeypatch, tmp_path: Path):
    from friday_harness import paths

    monkeypatch.delenv("OPENFRIDAY_MODELS_DIR", raising=False)
    monkeypatch.delenv("OPENFRIDAY_LLAMA_DIR", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))

    # Env overrides win
    custom_models = tmp_path / "custom_models"
    custom_bin = tmp_path / "custom_bin"
    monkeypatch.setenv("OPENFRIDAY_MODELS_DIR", str(custom_models))
    monkeypatch.setenv("OPENFRIDAY_LLAMA_DIR", str(custom_bin))
    assert paths.resolve_models_dir(tmp_path / "ro_root") == custom_models
    assert paths.resolve_llama_bin_dir(tmp_path / "ro_root") == custom_bin

    # Frozen build always resolves writable per-user dir
    monkeypatch.delenv("OPENFRIDAY_MODELS_DIR", raising=False)
    monkeypatch.delenv("OPENFRIDAY_LLAMA_DIR", raising=False)
    monkeypatch.setattr(paths, "is_frozen", lambda: True)
    assert paths.resolve_models_dir(tmp_path / "install") == (
        tmp_path / "xdg_data" / "friday" / "models" / paths.MODELS_SUBDIR
    )
    assert paths.resolve_llama_bin_dir(tmp_path / "install") == (
        tmp_path / "xdg_data" / "friday" / "bin"
    )

    # Non-frozen writable checkout preserves repo-local paths
    monkeypatch.setattr(paths, "is_frozen", lambda: False)
    dev_root = tmp_path / "dev_repo"
    dev_root.mkdir()
    assert paths.resolve_models_dir(dev_root) == dev_root / "models" / paths.MODELS_SUBDIR
    assert paths.resolve_llama_bin_dir(dev_root) == dev_root / "lfm3_inference_engines" / "bin"


def test_linux_uinput_uaccess_acl_is_ok_without_input_group(monkeypatch, tmp_path: Path):
    from friday_harness import os_permissions

    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(os_permissions, "_linux_user_groups", lambda: set())  # NOT in 'input' group
    monkeypatch.setattr(os_permissions, "_find_installed_udev_rule", lambda: None)

    orig_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: True if self.as_posix() == "/dev/uinput" else orig_exists(self),
    )
    orig_access = os_permissions.os.access
    monkeypatch.setattr(
        os_permissions.os,
        "access",
        lambda path, mode: True if str(path).replace("\\", "/") == "/dev/uinput" else orig_access(path, mode),
    )

    checks = {c.name: c for c in os_permissions.check_linux_permissions()}
    assert checks["wayland_input"].status == "ok"


def test_linux_uinput_legacy_input_group_emits_info_note(monkeypatch, tmp_path: Path):
    from friday_harness import os_permissions

    rule = tmp_path / "80-openfriday-uinput.rules"
    rule.write_text('KERNEL=="uinput", MODE="0660", GROUP="input"\n', encoding="utf-8")

    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(os_permissions, "_linux_user_groups", lambda: {"input"})
    monkeypatch.setattr(os_permissions, "_find_installed_udev_rule", lambda: rule)

    orig_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: True if self.as_posix() == "/dev/uinput" else orig_exists(self),
    )
    orig_access = os_permissions.os.access
    monkeypatch.setattr(
        os_permissions.os,
        "access",
        lambda path, mode: True if str(path).replace("\\", "/") == "/dev/uinput" else orig_access(path, mode),
    )

    checks = {c.name: c for c in os_permissions.check_linux_permissions()}
    assert checks["wayland_input"].status == "info"
    assert "uaccess" in checks["wayland_input"].detail


def test_linux_uinput_missing_is_auto_fixable_warn(monkeypatch, tmp_path: Path):
    from friday_harness import os_permissions

    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(os_permissions, "_linux_user_groups", lambda: set())
    monkeypatch.setattr(os_permissions, "_find_installed_udev_rule", lambda: None)

    orig_exists = Path.exists
    monkeypatch.setattr(
        Path,
        "exists",
        lambda self: False if self.as_posix() == "/dev/uinput" else orig_exists(self),
    )

    checks = {c.name: c for c in os_permissions.check_linux_permissions()}
    assert checks["wayland_input"].status == "warn"
    assert checks["wayland_input"].auto_fixable is True
    assert checks["wayland_input"].fix_command


def test_packaging_permission_artifacts_valid():
    # Linux udev rule uses uaccess (never broad GROUP="input")
    rule = (REPO_ROOT / "packaging" / "linux" / "80-openfriday-uinput.rules").read_text(encoding="utf-8")
    assert 'TAG+="uaccess"' in rule
    assert 'GROUP="input"' not in rule

    mod_conf = (REPO_ROOT / "packaging" / "linux" / "openfriday-uinput.conf").read_text(encoding="utf-8")
    assert mod_conf.strip().splitlines()[-1] == "uinput"

    setup_sh = REPO_ROOT / "packaging" / "linux" / "setup_uinput.sh"
    assert setup_sh.is_file()
    if sys.platform != "win32":
        res = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr

    # Native Linux packagers include udev + modules-load.d
    for rel in (
        "packaging/debian/build_deb.sh",
        "packaging/rpm/openfriday.spec",
        "packaging/arch/PKGBUILD",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "80-openfriday-uinput.rules" in text, rel
        assert "openfriday-uinput.conf" in text, rel

    # macOS entitlements & Info.plist
    ent = plistlib.loads((REPO_ROOT / "packaging" / "macos" / "entitlements.plist").read_bytes())
    for key in (
        "com.apple.security.device.audio-input",
        "com.apple.security.automation.apple-events",
        "com.apple.security.cs.allow-jit",
        "com.apple.security.cs.allow-unsigned-executable-memory",
        "com.apple.security.cs.disable-library-validation",
    ):
        assert ent.get(key) is True, f"Missing macOS entitlement: {key}"

    info = plistlib.loads((REPO_ROOT / "packaging" / "macos" / "Info.plist").read_bytes())
    for key in (
        "NSMicrophoneUsageDescription",
        "NSScreenCaptureUsageDescription",
        "NSAppleEventsUsageDescription",
        "NSInputMonitoringUsageDescription",
    ):
        assert info.get(key), f"Missing macOS plist key: {key}"

    # Windows manifest defaults to asInvoker + uiAccess="false"
    manifest_text = (REPO_ROOT / "packaging" / "windows" / "openfriday.manifest").read_text(encoding="utf-8")
    ET.fromstring(manifest_text)
    assert 'level="asInvoker"' in manifest_text
    assert 'uiAccess="false"' in manifest_text

    iss_text = (REPO_ROOT / "packaging" / "windows" / "openfriday.iss").read_text(encoding="utf-8")
    assert "PrivilegesRequired=lowest" in iss_text
    assert "check_permissions.py" in iss_text
    assert "os_permissions.py" in iss_text


def test_mouse_and_keyboard_record_permission_error_instead_of_silence(monkeypatch):
    from friday_harness import keyboard as kbd_mod
    from friday_harness import mouse as mouse_mod

    monkeypatch.setattr(kbd_mod.os.path, "exists", lambda p: False if p == "/dev/uinput" else True)
    monkeypatch.setattr(mouse_mod.os.path, "exists", lambda p: False if p == "/dev/uinput" else True)

    k = kbd_mod.KeyboardController()
    assert k._init_uinput_kbd() is None
    assert k.last_permission_error and "/dev/uinput" in k.last_permission_error

    m = mouse_mod.MouseController()
    assert m._init_uinput() is None
    assert m.last_permission_error and "/dev/uinput" in m.last_permission_error


def test_display_controller_uses_no_hardcoded_tmp_capture_paths():
    src = (REPO_ROOT / "friday_harness" / "display.py").read_text(encoding="utf-8")
    assert "/tmp/friday_spectacle_capture.png" not in src
    assert "/tmp/friday_grim_capture.png" not in src
    assert "TemporaryDirectory" in src


def test_interface_check_permissions_cli_flag():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "Interface" / "interface.py"), "--check-permissions", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"checks"' in proc.stdout

#!/usr/bin/env python3
"""
OpenFriday v0.2 — Cross-Platform Permission Doctor
==================================================
Inspects OS-level permissions required for OpenFriday (global hotkeys, screen
capture, microphone, GPU acceleration, and desktop automation) across Linux,
Windows, and macOS without requiring elevated privileges or external packages.

Standard Library only: requires zero third-party dependencies.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import List, Optional

try:
    import grp
except ImportError:  # Windows
    grp = None  # type: ignore[assignment]


@dataclass
class PermissionCheck:
    name: str
    status: str  # "ok", "warn", "missing", "info"
    detail: str
    remediation: str = ""
    settings_uri: str = ""


def _linux_user_groups() -> set[str]:
    groups: set[str] = set()
    if grp is None or not hasattr(os, "getgroups"):
        return groups
    try:
        for gid in os.getgroups():
            try:
                groups.add(grp.getgrgid(gid).gr_name)
            except KeyError:
                pass
    except Exception:
        pass
    return groups


def check_linux_permissions() -> List[PermissionCheck]:
    checks: List[PermissionCheck] = []
    session = (os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    if not session:
        if os.environ.get("WAYLAND_DISPLAY"):
            session = "wayland"
        elif os.environ.get("DISPLAY"):
            session = "x11"
        else:
            session = "headless"

    checks.append(
        PermissionCheck(
            name="display_session",
            status="ok" if session in ("wayland", "x11") else "info",
            detail=f"Detected Linux display session: {session}",
        )
    )

    user_groups = _linux_user_groups()

    # 1. Input / uinput for Wayland global hotkeys & input injection
    uinput_path = Path("/dev/uinput")
    udev_rule = Path("/etc/udev/rules.d/80-openfriday-uinput.rules")
    in_input_group = "input" in user_groups
    uinput_rw = uinput_path.exists() and os.access(uinput_path, os.R_OK | os.W_OK)

    if session == "wayland":
        if in_input_group and (uinput_rw or udev_rule.exists()):
            checks.append(
                PermissionCheck(
                    name="wayland_input",
                    status="ok",
                    detail="User is in 'input' group and /dev/uinput access is configured.",
                )
            )
        else:
            missing_bits = []
            if not in_input_group:
                missing_bits.append("user not in 'input' group")
            if not uinput_rw and not udev_rule.exists():
                missing_bits.append("/dev/uinput udev rule not installed")
            checks.append(
                PermissionCheck(
                    name="wayland_input",
                    status="warn",
                    detail="Wayland global hotkeys/input injection need opt-in setup (" + ", ".join(missing_bits) + ").",
                    remediation="Run: bash scripts/install_linux.sh --setup-permissions --skip-system-deps --skip-models --skip-llama (then log out & back in).",
                )
            )
    else:
        checks.append(
            PermissionCheck(
                name="input_access",
                status="ok",
                detail="X11 session allows standard-user hotkeys and input automation without extra groups.",
            )
        )

    # 2. Wayland ScreenCast / RemoteDesktop portal
    if session == "wayland":
        portal_bins = [
            "/usr/libexec/xdg-desktop-portal",
            "/usr/lib/xdg-desktop-portal",
            "/usr/lib/xdg-desktop-portal-kde",
            "/usr/lib/xdg-desktop-portal-gnome",
            "/usr/lib/xdg-desktop-portal-wlr",
        ]
        has_portal = any(Path(p).exists() for p in portal_bins) or shutil.which("xdg-desktop-portal") is not None
        checks.append(
            PermissionCheck(
                name="wayland_screen_portal",
                status="ok" if has_portal else "warn",
                detail=(
                    "xdg-desktop-portal detected (screen capture uses compositor consent dialog)."
                    if has_portal
                    else "xdg-desktop-portal not detected; Wayland screen capture may be unavailable."
                ),
                remediation="" if has_portal else "Install xdg-desktop-portal and your desktop backend (e.g. xdg-desktop-portal-kde or xdg-desktop-portal-gtk).",
            )
        )

    # 3. GPU / Vulkan render access
    dri_dir = Path("/dev/dri")
    render_nodes = sorted(dri_dir.glob("renderD*")) if dri_dir.exists() else []
    if render_nodes:
        accessible = any(os.access(n, os.R_OK | os.W_OK) for n in render_nodes)
        checks.append(
            PermissionCheck(
                name="gpu_render",
                status="ok" if accessible else "warn",
                detail=(
                    f"GPU render node accessible ({render_nodes[0]})."
                    if accessible
                    else f"GPU render node present ({render_nodes[0]}) but not R/W accessible."
                ),
                remediation="" if accessible else "Add your user to the 'render' and 'video' groups: sudo usermod -aG render,video $USER",
            )
        )
    else:
        checks.append(
            PermissionCheck(
                name="gpu_render",
                status="info",
                detail="No /dev/dri/renderD* node found (CPU inference fallback will be used).",
            )
        )

    # 4. Audio & Polkit
    has_audio = bool(shutil.which("pactl") or shutil.which("pw-cli") or Path("/dev/snd").exists())
    checks.append(
        PermissionCheck(
            name="audio_access",
            status="ok" if has_audio else "warn",
            detail="Audio subsystem detected." if has_audio else "No PipeWire/PulseAudio/ALSA device detected.",
            remediation="" if has_audio else "Ensure PipeWire or PulseAudio is running for voice input.",
        )
    )

    has_pkexec = shutil.which("pkexec") is not None
    checks.append(
        PermissionCheck(
            name="polkit_escalation",
            status="ok" if has_pkexec else "info",
            detail=(
                "Polkit (pkexec) available for on-demand privileged actions."
                if has_pkexec
                else "pkexec not found (privileged system actions will prompt in terminal or be skipped)."
            ),
        )
    )

    return checks


def check_windows_permissions() -> List[PermissionCheck]:
    checks: List[PermissionCheck] = []

    is_admin = False
    try:
        import ctypes  # local import for non-Windows portability

        is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())  # type: ignore[attr-defined]
    except Exception:
        is_admin = False

    if is_admin:
        checks.append(
            PermissionCheck(
                name="least_privilege",
                status="warn",
                detail="Running as Administrator. OpenFriday is designed to run as a standard user.",
                remediation="Launch OpenFriday normally as a standard user for least-privilege safety.",
            )
        )
    else:
        checks.append(
            PermissionCheck(
                name="least_privilege",
                status="ok",
                detail="Running as standard user (recommended). Normal desktop windows are accessible.",
            )
        )

    checks.append(
        PermissionCheck(
            name="windows_uipi",
            status="info",
            detail="UIPI prevents standard apps from sending input to elevated (Admin) windows unless signed with uiAccess='true' in Program Files.",
            remediation="Standard desktop apps work automatically; install signed releases into C:\\Program Files\\OpenFriday\\ for elevated-window UIAccess.",
        )
    )

    checks.append(
        PermissionCheck(
            name="microphone_privacy",
            status="info",
            detail="Verify Windows allows desktop apps to access your microphone.",
            remediation="Open Settings -> Privacy & security -> Microphone and enable 'Let desktop apps access your microphone'.",
            settings_uri="ms-settings:privacy-microphone",
        )
    )

    checks.append(
        PermissionCheck(
            name="local_inference_firewall",
            status="ok",
            detail="llama-server binds to 127.0.0.1 loopback only (no inbound firewall exception required).",
        )
    )

    return checks


def check_macos_permissions() -> List[PermissionCheck]:
    checks: List[PermissionCheck] = []

    ax_trusted: Optional[bool] = None
    screen_ok: Optional[bool] = None
    if sys.platform == "darwin":
        try:
            import ctypes

            app_services = ctypes.CDLL(
                "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
            )
            app_services.AXIsProcessTrusted.restype = ctypes.c_bool
            ax_trusted = bool(app_services.AXIsProcessTrusted())
        except Exception:
            ax_trusted = None

        try:
            import ctypes

            core_graphics = ctypes.CDLL(
                "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
            )
            core_graphics.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
            screen_ok = bool(core_graphics.CGPreflightScreenCaptureAccess())
        except Exception:
            screen_ok = None

    checks.append(
        PermissionCheck(
            name="macos_accessibility",
            status="ok" if ax_trusted is True else ("warn" if ax_trusted is False else "info"),
            detail=(
                "Accessibility permission granted."
                if ax_trusted is True
                else "Accessibility permission required for global hotkeys and GUI automation."
            ),
            remediation="Enable OpenFriday (or Terminal/iTerm) in System Settings -> Privacy & Security -> Accessibility.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
        )
    )

    checks.append(
        PermissionCheck(
            name="macos_screen_recording",
            status="ok" if screen_ok is True else ("warn" if screen_ok is False else "info"),
            detail=(
                "Screen Recording permission granted."
                if screen_ok is True
                else "Screen Recording permission required for visual screen grounding."
            ),
            remediation="Enable OpenFriday (or Terminal/iTerm) in System Settings -> Privacy & Security -> Screen Recording.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        )
    )

    checks.append(
        PermissionCheck(
            name="macos_microphone",
            status="info",
            detail="Microphone permission is prompted by macOS on first voice capture.",
            remediation="Verify OpenFriday is enabled in System Settings -> Privacy & Security -> Microphone.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
        )
    )

    return checks


def run_permission_checks(target_os: Optional[str] = None) -> List[PermissionCheck]:
    os_name = (target_os or platform.system()).strip().lower()
    if os_name.startswith("linux"):
        return check_linux_permissions()
    if os_name.startswith("win") or os_name == "windows":
        return check_windows_permissions()
    if os_name in ("darwin", "macos", "osx"):
        return check_macos_permissions()
    return [
        PermissionCheck(
            name="platform",
            status="info",
            detail=f"Unrecognized platform '{os_name}'; no automated permission checks available.",
        )
    ]


def open_settings_uris(checks: List[PermissionCheck]) -> int:
    opened = 0
    seen: set[str] = set()
    for check in checks:
        uri = check.settings_uri
        if not uri or uri in seen or check.status == "ok":
            continue
        seen.add(uri)
        try:
            if sys.platform == "win32":
                os.startfile(uri)  # type: ignore[attr-defined]
                opened += 1
            elif sys.platform == "darwin":
                subprocess.Popen(["open", uri])
                opened += 1
        except Exception:
            pass
    return opened


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="OpenFriday v0.2 Cross-Platform Permission Doctor"
    )
    parser.add_argument(
        "--os",
        dest="target_os",
        default=None,
        help="Override detected OS for inspection (linux, windows, macos).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report.",
    )
    parser.add_argument(
        "--open-settings",
        action="store_true",
        help="Open OS Privacy/Security settings panes for any actionable items (Windows/macOS).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any check has status 'warn' or 'missing'.",
    )
    args = parser.parse_args(argv)

    os_label = args.target_os or platform.system()
    checks = run_permission_checks(args.target_os)

    if args.open_settings:
        open_settings_uris(checks)

    has_warnings = any(c.status in ("warn", "missing") for c in checks)

    if args.json:
        payload = {
            "platform": os_label,
            "ok": not has_warnings,
            "checks": [asdict(c) for c in checks],
        }
        print(json.dumps(payload, indent=2))
    else:
        print("=" * 72)
        print(f" OpenFriday v0.2 Permission Doctor ({os_label})")
        print("=" * 72)
        tags = {"ok": "[OK]  ", "warn": "[WARN]", "missing": "[MISS]", "info": "[INFO]"}
        for c in checks:
            print(f"  {tags.get(c.status, '[INFO]')} {c.name}: {c.detail}")
            if c.remediation:
                print(f"         -> {c.remediation}")
            if c.settings_uri:
                print(f"         -> Settings URI: {c.settings_uri}")
        print("=" * 72)

    if args.strict and has_warnings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

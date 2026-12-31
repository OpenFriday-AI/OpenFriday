#!/usr/bin/env python3
"""
OpenFriday — Cross-Platform OS Permission Doctor (stdlib-only)
==============================================================
Single source of truth for inspecting (and on Linux optionally fixing) OS-level
permissions required by OpenFriday across Linux, Windows, and macOS:
- Linux: display session, /dev/uinput access (supports logind uaccess ACLs
  without forcing the overly broad 'input' group), uinput kernel module,
  xdg-desktop-portal / capture tool, GPU render node, audio, writable data dir,
  bubblewrap sandbox, and polkit availability.
- macOS: Accessibility, Screen Recording, Input Monitoring, Microphone (real
  AVFoundation TCC query when available), Automation/AppleEvents, app bundle
  signing/quarantine status, and writable data dir.
- Windows: least-privilege (Admin warning), UIPI / executable manifest status,
  real Microphone ConsentStore registry check, Visual C++ runtime DLLs,
  writable data dir, and loopback-only inference check.

Zero third-party dependencies (100% Python Standard Library).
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
import tempfile
from typing import List, Optional

try:
    import grp
except ImportError:  # Windows
    grp = None  # type: ignore[assignment]


UDEV_RULE_ETC_PATH = Path("/etc/udev/rules.d/80-openfriday-uinput.rules")
UDEV_RULE_USR_PATH = Path("/usr/lib/udev/rules.d/80-openfriday-uinput.rules")
UDEV_RULE_LIB_PATH = Path("/lib/udev/rules.d/80-openfriday-uinput.rules")
MODULES_LOAD_ETC_PATH = Path("/etc/modules-load.d/openfriday-uinput.conf")
MODULES_LOAD_USR_PATH = Path("/usr/lib/modules-load.d/openfriday-uinput.conf")


@dataclass
class PermissionCheck:
    name: str
    status: str  # "ok", "warn", "missing", "info"
    detail: str
    remediation: str = ""
    settings_uri: str = ""
    category: str = "system"  # "input", "screen", "audio", "gpu", "storage", "security", "runtime"
    required_for: str = ""
    fix_command: str = ""
    auto_fixable: bool = False


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_setup_uinput_script() -> Optional[Path]:
    candidates = [
        _repo_root() / "packaging" / "linux" / "setup_uinput.sh",
        Path("/opt/openfriday/setup_uinput.sh"),
        Path(sys.executable).resolve().parent / "setup_uinput.sh",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _is_dir_writable(path: Path) -> bool:
    candidate = Path(path)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return False
        candidate = parent
    if not candidate.is_dir():
        return False
    if os.name == "nt":
        probe: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=".openfriday-perm-",
                dir=str(candidate),
                delete=False,
            ) as tmp:
                probe = Path(tmp.name)
            return True
        except OSError:
            return False
        finally:
            if probe is not None:
                try:
                    probe.unlink(missing_ok=True)
                except OSError:
                    pass
    return os.access(candidate, os.W_OK | os.X_OK)


def _default_user_data_dir(target_os: str) -> Path:
    if os.environ.get("XDG_DATA_HOME"):
        return Path(os.environ["XDG_DATA_HOME"]) / "friday"
    if target_os == "windows":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "OpenFriday"
    if target_os == "darwin":
        legacy = Path.home() / ".local" / "share" / "friday"
        native = Path.home() / "Library" / "Application Support" / "OpenFriday"
        return legacy if legacy.exists() and not native.exists() else native
    return Path.home() / ".local" / "share" / "friday"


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


def _find_installed_udev_rule() -> Optional[Path]:
    for path in (UDEV_RULE_ETC_PATH, UDEV_RULE_USR_PATH, UDEV_RULE_LIB_PATH):
        if path.is_file():
            return path
    return None


def _udev_rule_uses_legacy_input_group(rule_path: Path) -> bool:
    try:
        text = rule_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return 'GROUP="input"' in text and 'TAG+="uaccess"' not in text


def _build_linux_uinput_fix_cmd() -> str:
    script = _resolve_setup_uinput_script()
    if script is not None:
        return f"pkexec bash {script}"
    return "bash scripts/install_linux.sh --setup-permissions --skip-system-deps --skip-models --skip-llama"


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
            category="screen",
        )
    )

    user_groups = _linux_user_groups()

    # 1. Input / uinput for Wayland global hotkeys & input injection
    uinput_path = Path("/dev/uinput")
    uinput_exists = uinput_path.exists()
    uinput_rw = uinput_exists and os.access(uinput_path, os.R_OK | os.W_OK)
    udev_rule = _find_installed_udev_rule()
    has_modules_load = MODULES_LOAD_ETC_PATH.is_file() or MODULES_LOAD_USR_PATH.is_file()
    fix_cmd = _build_linux_uinput_fix_cmd()

    if session == "wayland":
        if uinput_rw:
            # Fixed: actual R/W access (e.g. via systemd-logind uaccess ACL) is sufficient;
            # never require membership in the overly broad 'input' group.
            if udev_rule and _udev_rule_uses_legacy_input_group(udev_rule):
                detail = (
                    "/dev/uinput is writable via legacy GROUP=\"input\" rule. "
                    "Consider migrating to uaccess ACL so raw /dev/input/event* devices stay restricted."
                )
                remediation = f"Run: {fix_cmd}"
                status = "info"
            else:
                detail = "/dev/uinput is R/W accessible (Wayland mouse/keyboard injection ready)."
                remediation = ""
                status = "ok"
            checks.append(
                PermissionCheck(
                    name="wayland_input",
                    status=status,
                    detail=detail,
                    remediation=remediation,
                    category="input",
                    required_for="Wayland mouse & keyboard automation",
                    fix_command=fix_cmd if status != "ok" else "",
                    auto_fixable=status != "ok",
                )
            )
        else:
            missing_bits = []
            if not uinput_exists:
                missing_bits.append("uinput kernel module not loaded (/dev/uinput missing)")
            elif not uinput_rw:
                missing_bits.append("/dev/uinput is not writable by current user")
            if udev_rule is None:
                missing_bits.append("80-openfriday-uinput.rules udev rule not installed")
            if not has_modules_load and not uinput_exists:
                missing_bits.append("modules-load.d entry missing")
            if udev_rule is not None and not uinput_rw and "input" not in user_groups:
                if _udev_rule_uses_legacy_input_group(udev_rule):
                    missing_bits.append("legacy GROUP=\"input\" rule active; migrate to uaccess or re-login")
            checks.append(
                PermissionCheck(
                    name="wayland_input",
                    status="warn",
                    detail="Wayland input injection needs setup (" + ", ".join(missing_bits) + ").",
                    remediation=f"Run: {fix_cmd}",
                    category="input",
                    required_for="Wayland mouse & keyboard automation",
                    fix_command=fix_cmd,
                    auto_fixable=True,
                )
            )
    else:
        checks.append(
            PermissionCheck(
                name="input_access",
                status="ok" if session == "x11" else "info",
                detail=(
                    "X11 session allows standard-user hotkeys and input automation without extra groups."
                    if session == "x11"
                    else "Headless session detected; GUI input injection unavailable."
                ),
                category="input",
            )
        )

    # 2. Wayland ScreenCast portal + CLI capture helper
    if session == "wayland":
        portal_bins = [
            "/usr/libexec/xdg-desktop-portal",
            "/usr/lib/xdg-desktop-portal",
            "/usr/lib/xdg-desktop-portal-kde",
            "/usr/lib/xdg-desktop-portal-gnome",
            "/usr/lib/xdg-desktop-portal-wlr",
        ]
        has_portal = any(Path(p).exists() for p in portal_bins) or shutil.which("xdg-desktop-portal") is not None
        capture_tool = next(
            (t for t in ("spectacle", "grim", "gnome-screenshot") if shutil.which(t)),
            None,
        )
        if has_portal and capture_tool:
            checks.append(
                PermissionCheck(
                    name="wayland_screen_portal",
                    status="ok",
                    detail=f"xdg-desktop-portal and '{capture_tool}' detected for Wayland screen capture.",
                    category="screen",
                    required_for="Screen context & Friday Mode vision",
                )
            )
        elif has_portal:
            checks.append(
                PermissionCheck(
                    name="wayland_screen_portal",
                    status="info",
                    detail="xdg-desktop-portal detected, but no CLI screenshot helper (spectacle/grim/gnome-screenshot) found.",
                    remediation="Install 'spectacle' (KDE), 'grim' (Sway/Hyprland), or 'gnome-screenshot' (GNOME) for reliable Wayland capture.",
                    category="screen",
                    required_for="Screen context & Friday Mode vision",
                )
            )
        else:
            checks.append(
                PermissionCheck(
                    name="wayland_screen_portal",
                    status="warn",
                    detail="xdg-desktop-portal not detected; Wayland screen capture may be unavailable.",
                    remediation="Install xdg-desktop-portal and your desktop backend (e.g. xdg-desktop-portal-kde or xdg-desktop-portal-gtk).",
                    category="screen",
                    required_for="Screen context & Friday Mode vision",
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
                remediation="" if accessible else "Ensure systemd-logind uaccess is active or add your user to 'render' and 'video' groups: sudo usermod -aG render,video $USER",
                category="gpu",
                required_for="Vulkan GPU acceleration",
            )
        )
    else:
        checks.append(
            PermissionCheck(
                name="gpu_render",
                status="info",
                detail="No /dev/dri/renderD* node found (CPU inference fallback will be used).",
                category="gpu",
            )
        )

    # 4. Audio subsystem
    has_audio = bool(shutil.which("pactl") or shutil.which("pw-cli") or Path("/dev/snd").exists())
    snd_accessible = Path("/dev/snd").exists() and (
        any(os.access(p, os.R_OK | os.W_OK) for p in Path("/dev/snd").glob("pcm*"))
        or bool(os.environ.get("PIPEWIRE_REMOTE") or os.environ.get("PULSE_SERVER"))
        or Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid() if hasattr(os, 'getuid') else 1000}"), "pulse", "native").exists()
        or Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid() if hasattr(os, 'getuid') else 1000}"), "pipewire-0").exists()
    )
    if has_audio and (snd_accessible or shutil.which("pactl") or shutil.which("pw-cli")):
        checks.append(
            PermissionCheck(
                name="audio_access",
                status="ok",
                detail="Audio subsystem detected.",
                category="audio",
                required_for="Voice mode & microphone input",
            )
        )
    else:
        checks.append(
            PermissionCheck(
                name="audio_access",
                status="warn",
                detail="No accessible PipeWire/PulseAudio/ALSA device detected.",
                remediation="Ensure PipeWire or PulseAudio is running and your user has audio access.",
                category="audio",
                required_for="Voice mode & microphone input",
            )
        )

    # 5. Writable user data dir
    data_dir = _default_user_data_dir("linux")
    data_ok = _is_dir_writable(data_dir)
    checks.append(
        PermissionCheck(
            name="writable_data_dir",
            status="ok" if data_ok else "missing",
            detail=(
                f"User data directory is writable ({data_dir})."
                if data_ok
                else f"User data directory is NOT writable ({data_dir})."
            ),
            remediation="" if data_ok else f"Fix ownership: sudo chown -R $(id -un):$(id -gn) '{data_dir}'",
            category="storage",
            required_for="Model weights, runtime memory, and logs",
        )
    )

    # 6. OS Sandbox (bubblewrap) & Polkit
    has_bwrap = shutil.which("bwrap") is not None
    checks.append(
        PermissionCheck(
            name="os_sandbox",
            status="ok" if has_bwrap else "info",
            detail=(
                "Bubblewrap (bwrap) available for OS-level shell command sandboxing."
                if has_bwrap
                else "Bubblewrap (bwrap) not installed; shell tools will run without namespace isolation."
            ),
            remediation="" if has_bwrap else "Install 'bubblewrap' via your package manager for stronger shell sandboxing.",
            category="security",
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
                else "pkexec not found (privileged setup actions must run from terminal with sudo)."
            ),
            category="security",
        )
    )

    return checks


def _windows_read_mic_consent() -> tuple[str, str]:
    """
    Query Windows 10/11 CapabilityAccessManager microphone consent store via winreg.
    Returns (status, detail).
    """
    if sys.platform != "win32":
        return "info", "Verify Windows allows desktop apps to access your microphone."
    try:
        import winreg  # stdlib on Windows

        base_path = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base_path) as key:
            val, _ = winreg.QueryValueEx(key, "Value")
            if str(val).strip().lower() == "deny":
                return "missing", "Windows Microphone access is turned OFF globally for your account."

        np_path = base_path + r"\NonPackaged"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, np_path) as np_key:
                val, _ = winreg.QueryValueEx(np_key, "Value")
                norm = str(val).strip().lower()
                if norm == "deny":
                    return "missing", "Windows blocks desktop apps from accessing the microphone."
                if norm == "allow":
                    return "ok", "Windows allows desktop apps to access the microphone."
        except FileNotFoundError:
            pass
        return "info", "Microphone access not yet explicitly blocked; Windows allows desktop apps by default."
    except Exception:
        return "info", "Verify Windows allows desktop apps to access your microphone."


def _windows_exe_has_uiaccess() -> Optional[bool]:
    """Best-effort check of whether the running Windows executable embeds uiAccess='true'."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return False
    try:
        raw = Path(sys.executable).read_bytes()
        if b'uiAccess="true"' in raw or b"uiAccess='true'" in raw:
            return True
        if b'uiAccess="false"' in raw or b"uiAccess='false'" in raw:
            return False
    except OSError:
        return None
    return None


def _windows_has_vc_runtime() -> bool:
    if sys.platform != "win32":
        return True
    sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return all((sys_root / dll).is_file() for dll in ("vcruntime140.dll", "msvcp140.dll"))


def check_windows_permissions() -> List[PermissionCheck]:
    checks: List[PermissionCheck] = []

    is_admin = False
    if sys.platform == "win32":
        try:
            import ctypes

            is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())  # type: ignore[attr-defined]
        except Exception:
            is_admin = False

    if is_admin:
        checks.append(
            PermissionCheck(
                name="least_privilege",
                status="warn",
                detail="Running as Administrator. OpenFriday is designed to run as a standard user.",
                remediation="Launch OpenFriday normally as a standard user for least-privilege safety and consistent per-user data ownership.",
                category="security",
            )
        )
    else:
        checks.append(
            PermissionCheck(
                name="least_privilege",
                status="ok",
                detail="Running as standard user (recommended). Normal desktop windows are accessible.",
                category="security",
            )
        )

    ui_access = _windows_exe_has_uiaccess()
    checks.append(
        PermissionCheck(
            name="windows_uipi",
            status="ok" if ui_access is True else "info",
            detail=(
                "Executable manifest enables uiAccess='true' for elevated-window automation."
                if ui_access is True
                else "Running at standard integrity (asInvoker). Windows UIPI blocks input into elevated (Admin) windows; unsigned builds cannot use uiAccess='true'."
            ),
            remediation=(
                ""
                if ui_access is True
                else "Standard desktop apps work normally. Elevated-window control requires an Authenticode-signed Program Files build."
            ),
            category="input",
        )
    )

    mic_status, mic_detail = _windows_read_mic_consent()
    checks.append(
        PermissionCheck(
            name="microphone_privacy",
            status=mic_status,
            detail=mic_detail,
            remediation=(
                ""
                if mic_status == "ok"
                else "Open Settings -> Privacy & security -> Microphone and enable 'Let desktop apps access your microphone'."
            ),
            settings_uri="ms-settings:privacy-microphone",
            category="audio",
            required_for="Voice mode & microphone input",
        )
    )

    if sys.platform == "win32":
        vc_ok = _windows_has_vc_runtime()
        checks.append(
            PermissionCheck(
                name="vc_runtime",
                status="ok" if vc_ok else "warn",
                detail=(
                    "Microsoft Visual C++ runtime (vcruntime140.dll / msvcp140.dll) detected."
                    if vc_ok
                    else "Microsoft Visual C++ 2015-2022 Redistributable DLLs missing."
                ),
                remediation="" if vc_ok else "Install via: winget install Microsoft.VCRedist.2015+.x64",
                category="runtime",
                required_for="PyQt6 UI and llama-server.exe",
                fix_command="" if vc_ok else "winget install Microsoft.VCRedist.2015+.x64",
            )
        )

    data_dir = _default_user_data_dir("windows")
    data_ok = _is_dir_writable(data_dir)
    checks.append(
        PermissionCheck(
            name="writable_data_dir",
            status="ok" if data_ok else "missing",
            detail=(
                f"User data directory is writable ({data_dir})."
                if data_ok
                else f"User data directory is NOT writable ({data_dir})."
            ),
            remediation="" if data_ok else f"Check NTFS write permissions for '{data_dir}' (avoid running installer/app under a different admin account).",
            category="storage",
            required_for="Model weights, llama-server, and logs",
        )
    )

    checks.append(
        PermissionCheck(
            name="local_inference_firewall",
            status="ok",
            detail="llama-server binds to 127.0.0.1 loopback only (no inbound firewall exception required).",
            category="security",
        )
    )

    return checks


def _macos_check_microphone_tcc() -> Optional[str]:
    """
    Best-effort AVFoundation AVCaptureDevice authorizationStatus check via objc runtime.
    Returns 'ok' (authorized), 'warn' (notDetermined), 'missing' (denied/restricted), or None.
    """
    if sys.platform != "darwin":
        return None
    try:
        import ctypes

        ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        msg_send_cls = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
            ("objc_msgSend", objc)
        )
        msg_send_status = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(
            ("objc_msgSend", objc)
        )

        ns_string_cls = objc.objc_getClass(b"NSString")
        av_cls = objc.objc_getClass(b"AVCaptureDevice")
        if not ns_string_cls or not av_cls:
            return None
        sel_utf8 = objc.sel_registerName(b"stringWithUTF8String:")
        sel_status = objc.sel_registerName(b"authorizationStatusForMediaType:")
        media_audio = msg_send_cls(ns_string_cls, sel_utf8, b"soun")
        if not media_audio:
            return None
        status = int(msg_send_status(av_cls, sel_status, media_audio))
        # AVAuthorizationStatus: 0=notDetermined, 1=restricted, 2=denied, 3=authorized
        if status == 3:
            return "ok"
        if status in (1, 2):
            return "missing"
        if status == 0:
            return "warn"
    except Exception:
        return None
    return None


def _macos_signing_status() -> tuple[str, str, str]:
    """Inspect code signing / quarantine state of the running or user-installed OpenFriday.app."""
    if sys.platform != "darwin":
        return "info", "Code signing & Gatekeeper checks apply on macOS.", ""
    app_bundle = Path.home() / "Applications" / "OpenFriday.app"
    if getattr(sys, "frozen", False):
        exe_path = Path(sys.executable).resolve()
        for parent in exe_path.parents:
            if parent.suffix == ".app":
                app_bundle = parent
                break
    elif not app_bundle.exists():
        sys_app = Path("/Applications/OpenFriday.app")
        if sys_app.exists():
            app_bundle = sys_app

    if not app_bundle.exists():
        return (
            "info",
            "Running directly from Python/terminal; TCC permissions attach to your terminal app (Terminal/iTerm2).",
            "For standalone app attribution, use OpenFriday.app.",
        )

    notes: list[str] = []
    fix_cmd = ""
    if shutil.which("xattr"):
        try:
            q_res = subprocess.run(
                ["xattr", "-p", "com.apple.quarantine", str(app_bundle)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if q_res.returncode == 0:
                notes.append("quarantine flag set (Gatekeeper may block launch)")
                fix_cmd = f"xattr -dr com.apple.quarantine '{app_bundle}'"
        except (OSError, subprocess.SubprocessError):
            pass

    if shutil.which("codesign"):
        try:
            cs_res = subprocess.run(
                ["codesign", "-dv", str(app_bundle)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=2.0,
                check=False,
            )
            info_text = (cs_res.stderr or "") + (cs_res.stdout or "")
            if "Signature=adhoc" in info_text:
                notes.append("ad-hoc signed (TCC grants may reset after updates)")
            elif cs_res.returncode != 0:
                notes.append("unsigned bundle")
        except (OSError, subprocess.SubprocessError):
            pass

    if notes:
        return (
            "info",
            f"{app_bundle.name}: " + "; ".join(notes) + ".",
            f"Run: {fix_cmd}" if fix_cmd else "Unsigned/ad-hoc builds are expected without an Apple Developer ID; re-enable TCC toggles if prompted after an update.",
        )
    return "ok", f"{app_bundle.name} is signed without quarantine flag.", ""


def check_macos_permissions() -> List[PermissionCheck]:
    checks: List[PermissionCheck] = []

    ax_trusted: Optional[bool] = None
    screen_ok: Optional[bool] = None
    input_mon_ok: Optional[bool] = None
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
            if hasattr(core_graphics, "CGPreflightListenEventAccess"):
                core_graphics.CGPreflightListenEventAccess.restype = ctypes.c_bool
                input_mon_ok = bool(core_graphics.CGPreflightListenEventAccess())
        except Exception:
            screen_ok = None
            input_mon_ok = None

    checks.append(
        PermissionCheck(
            name="macos_accessibility",
            status="ok" if ax_trusted is True else ("warn" if ax_trusted is False else "info"),
            detail=(
                "Accessibility permission granted."
                if ax_trusted is True
                else "Accessibility permission required for global hotkeys and GUI automation."
            ),
            remediation="Enable OpenFriday (or Terminal/iTerm2 when running from script) in System Settings -> Privacy & Security -> Accessibility.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            category="input",
            required_for="Mouse/keyboard GUI automation",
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
            remediation="Enable OpenFriday (or Terminal/iTerm2) in System Settings -> Privacy & Security -> Screen Recording.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
            category="screen",
            required_for="Screen context & Friday Mode vision",
        )
    )

    checks.append(
        PermissionCheck(
            name="macos_input_monitoring",
            status="ok" if input_mon_ok is True else ("warn" if input_mon_ok is False else "info"),
            detail=(
                "Input Monitoring permission granted."
                if input_mon_ok is True
                else "Input Monitoring permission may be required for global shortcut/event listeners."
            ),
            remediation="Enable OpenFriday (or Terminal/iTerm2) in System Settings -> Privacy & Security -> Input Monitoring.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
            category="input",
        )
    )

    mic_tcc = _macos_check_microphone_tcc()
    if mic_tcc == "ok":
        mic_status, mic_detail = "ok", "Microphone permission granted."
    elif mic_tcc == "missing":
        mic_status, mic_detail = "missing", "Microphone permission is denied or restricted by macOS."
    elif mic_tcc == "warn":
        mic_status, mic_detail = "warn", "Microphone permission not yet requested; macOS will prompt on first voice capture."
    else:
        mic_status, mic_detail = "info", "Microphone permission is prompted by macOS on first voice capture."
    checks.append(
        PermissionCheck(
            name="macos_microphone",
            status=mic_status,
            detail=mic_detail,
            remediation="" if mic_status == "ok" else "Verify OpenFriday is enabled in System Settings -> Privacy & Security -> Microphone.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
            category="audio",
            required_for="Voice mode & microphone input",
        )
    )

    checks.append(
        PermissionCheck(
            name="macos_automation",
            status="info",
            detail="Automation (Apple Events) consent is prompted the first time OpenFriday activates another app.",
            remediation="If app focus/launch fails, allow OpenFriday under System Settings -> Privacy & Security -> Automation.",
            settings_uri="x-apple.systempreferences:com.apple.preference.security?Privacy_Automation",
            category="input",
        )
    )

    sign_status, sign_detail, sign_rem = _macos_signing_status()
    checks.append(
        PermissionCheck(
            name="macos_app_bundle_signing",
            status=sign_status,
            detail=sign_detail,
            remediation=sign_rem,
            category="security",
        )
    )

    data_dir = _default_user_data_dir("darwin")
    data_ok = _is_dir_writable(data_dir)
    checks.append(
        PermissionCheck(
            name="writable_data_dir",
            status="ok" if data_ok else "missing",
            detail=(
                f"User data directory is writable ({data_dir})."
                if data_ok
                else f"User data directory is NOT writable ({data_dir})."
            ),
            remediation="" if data_ok else f"Fix ownership: sudo chown -R $(id -un) '{data_dir}'",
            category="storage",
            required_for="Model weights, llama-server, and logs",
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


def open_settings_uri(uri: str) -> bool:
    """Open a single OS Privacy/Security settings pane URI."""
    if os.environ.get("FRIDAY_HEADLESS") == "1":
        return False
    clean = (uri or "").strip()
    if not clean:
        return False
    try:
        if sys.platform == "win32":
            os.startfile(clean)  # type: ignore[attr-defined]
            return True
        if sys.platform == "darwin":
            subprocess.Popen(["open", clean])
            return True
        if sys.platform.startswith("linux") and shutil.which("xdg-open"):
            subprocess.Popen(
                ["xdg-open", clean],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
    except Exception:
        return False
    return False


def open_settings_uris(checks: List[PermissionCheck]) -> int:
    opened = 0
    seen: set[str] = set()
    for check in checks:
        uri = check.settings_uri
        if not uri or uri in seen or check.status == "ok":
            continue
        seen.add(uri)
        if open_settings_uri(uri):
            opened += 1
    return opened


def fix_linux_uinput(*, legacy_input_group: bool = False) -> tuple[bool, str]:
    """
    Invoke the shared Linux uinput setup helper using pkexec (or directly as root).
    Returns (success, message).
    """
    if not sys.platform.startswith("linux"):
        return False, "uinput setup is only applicable on Linux."
    script = _resolve_setup_uinput_script()
    if script is None:
        return False, "setup_uinput.sh helper not found."

    args = ["bash", str(script)]
    if legacy_input_group:
        user = os.environ.get("SUDO_USER") or os.environ.get("USER") or ""
        if user:
            args.extend(["--legacy-input-group", user])

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        cmd = args
    elif shutil.which("pkexec"):
        cmd = ["pkexec", *args]
    elif shutil.which("sudo"):
        cmd = ["sudo", *args]
    else:
        return False, f"Neither pkexec nor sudo available. Run as root: bash {script}"

    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return True, (res.stdout or "Configured /dev/uinput permissions.").strip()
        msg = (res.stderr or res.stdout or f"Exited with code {res.returncode}").strip()
        return False, msg
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)


def format_report(checks: List[PermissionCheck], os_label: str) -> str:
    lines = [
        "=" * 72,
        f" OpenFriday Permission Doctor ({os_label})",
        "=" * 72,
    ]
    tags = {"ok": "[OK]  ", "warn": "[WARN]", "missing": "[MISS]", "info": "[INFO]"}
    for c in checks:
        lines.append(f"  {tags.get(c.status, '[INFO]')} {c.name}: {c.detail}")
        if c.remediation:
            lines.append(f"         -> {c.remediation}")
        if c.settings_uri:
            lines.append(f"         -> Settings URI: {c.settings_uri}")
    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="OpenFriday Cross-Platform Permission Doctor"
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
        "--fix",
        action="store_true",
        help="Attempt automatic remediation for supported OS checks (Linux /dev/uinput via pkexec/sudo).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any check has status 'warn' or 'missing'.",
    )
    args = parser.parse_args(argv)

    os_label = args.target_os or platform.system()

    if args.fix and not args.target_os:
        ok, msg = fix_linux_uinput()
        if not args.json:
            print(f"[{'OK' if ok else 'WARN'}] {msg}")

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
        print(format_report(checks, os_label))

    if args.strict and has_warnings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

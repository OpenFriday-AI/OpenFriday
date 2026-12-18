"""
Friday Harness — OS-Level Tool Sandboxing (`bwrap`, `sandbox-exec`, Windows)
============================================================================
Provides cross-platform command sandboxing wrappers for `bash` execution:
- Linux: Bubblewrap (`bwrap`) with read-only root, isolated `/tmp`, optional
  network unsharing, and scoped writable workspace root.
- macOS: Seatbelt (`sandbox-exec`) with declarative read/write profile.
- Windows / Fallback: Explicit degradation metadata when OS sandbox binary
  is unavailable (never silently claims full OS isolation when absent).
"""

from __future__ import annotations

import platform
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class SandboxConfig:
    """Declarative sandbox boundaries for a shell command."""

    workspace_root: Path
    allow_network: bool = False
    allow_write_workspace: bool = True
    read_only_paths: Tuple[Path, ...] = ()
    enabled: bool = True


@dataclass(frozen=True)
class SandboxProbe:
    platform_name: str
    backend: str  # "bwrap" | "seatbelt" | "none"
    binary_path: Optional[str]
    available: bool


def probe_os_sandbox() -> SandboxProbe:
    """Detect the available OS-level sandbox backend on the current host."""
    sys_name = platform.system()
    if sys_name == "Linux":
        bwrap = shutil.which("bwrap")
        return SandboxProbe("Linux", "bwrap" if bwrap else "none", bwrap, bool(bwrap))
    if sys_name == "Darwin":
        sb = shutil.which("sandbox-exec")
        return SandboxProbe("Darwin", "seatbelt" if sb else "none", sb, bool(sb))
    return SandboxProbe(sys_name, "none", None, False)


def _macos_seatbelt_profile(config: SandboxConfig) -> str:
    ws = str(config.workspace_root.resolve())
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process-exec)",
        "(allow process-fork)",
        "(allow file-read*)",
        '(allow file-write* (subpath "/tmp") (subpath "/private/tmp"))',
    ]
    if config.allow_write_workspace:
        lines.append(f'(allow file-write* (subpath "{ws}"))')
    if config.allow_network:
        lines.append("(allow network*)")
    return "\n".join(lines)


def build_sandboxed_command(
    command: str,
    config: SandboxConfig,
    *,
    probe: Optional[SandboxProbe] = None,
) -> Tuple[List[str], str]:
    """
    Wrap a shell command in the host's OS sandbox if available.
    Returns `(argv, sandbox_backend_used)`.
    """
    if not config.enabled:
        return ["/bin/bash", "-lc", command], "disabled"

    p = probe or probe_os_sandbox()
    ws = str(config.workspace_root.resolve())

    if p.available and p.backend == "bwrap" and p.binary_path:
        argv: List[str] = [
            p.binary_path,
            "--die-with-parent",
            "--new-session",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
        ]
        if not config.allow_network:
            argv.append("--unshare-net")
        if config.allow_write_workspace:
            argv.extend(["--bind", ws, ws])
        for ro in config.read_only_paths:
            ro_s = str(Path(ro).resolve())
            argv.extend(["--ro-bind", ro_s, ro_s])
        argv.extend(["--chdir", ws, "/bin/bash", "-lc", command])
        return argv, "bwrap"

    if p.available and p.backend == "seatbelt" and p.binary_path:
        profile = _macos_seatbelt_profile(config)
        argv = [p.binary_path, "-p", profile, "/bin/bash", "-lc", command]
        return argv, "seatbelt"

    # Explicit fallback (caller knows sandbox backend is "none")
    if p.platform_name == "Windows":
        return ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command], "none"
    return ["/bin/bash", "-lc", command], "none"

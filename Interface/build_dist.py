#!/usr/bin/env python3
"""
OpenFriday AI Assistant — Freezing & Distribution Tool
======================================================
Packages the OpenFriday desktop application (UI + harness + bridge +
inference engine wrappers + assets) into a standalone distribution binary:
- Windows: Interface/dist/Friday.exe
- macOS:   Interface/dist/Friday.app
- Linux:   Interface/dist/Friday
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def check_prerequisites(require_pyinstaller: bool = True) -> bool:
    """Verify Qt binding, PyInstaller, and required repository directories."""
    ok = True
    has_qt = False
    for mod in ("PyQt6", "PySide6"):
        try:
            __import__(mod)
            print(f"  [OK] Found Qt binding: {mod}")
            has_qt = True
            break
        except ImportError:
            pass

    if not has_qt:
        print("  [ERROR] Missing PyQt6 or PySide6!")
        print("    Run: pip install PyQt6")
        ok = False

    if require_pyinstaller:
        try:
            import PyInstaller
            print(f"  [OK] Found PyInstaller: {PyInstaller.__version__}")
        except ImportError:
            print("  [ERROR] Missing PyInstaller!")
            print("    Run: pip install pyinstaller")
            ok = False

    required_paths = [
        REPO_ROOT / "friday_harness" / "runtime",
        REPO_ROOT / "friday_bridge",
        REPO_ROOT / "lfm3_inference_engines",
        SCRIPT_DIR / "data" / "icons" / "io.friday.assistant.svg",
        SCRIPT_DIR / "friday.spec",
    ]
    for req_path in required_paths:
        if req_path.exists():
            print(f"  [OK] Found asset/module: {req_path.relative_to(REPO_ROOT)}")
        else:
            print(f"  [ERROR] Missing required path: {req_path}")
            ok = False

    return ok


def build(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build standalone OpenFriday binary via PyInstaller.")
    parser.add_argument(
        "--version",
        default=os.environ.get("OPENFRIDAY_VERSION", "0.4.0"),
        help="Version string embedded in bundle metadata (default: 0.4.0).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only verify prerequisites and bundled source paths without running PyInstaller.",
    )
    args = parser.parse_args(argv)

    os.chdir(SCRIPT_DIR)
    current_os = platform.system()
    print("\n" + "=" * 64)
    print(f"   Building OpenFriday v{args.version.lstrip('v')} Binary for {current_os}")
    print("=" * 64 + "\n")

    if not check_prerequisites(require_pyinstaller=not args.check_only):
        return 1

    if args.check_only:
        print("\n[OK] Prerequisite check passed (--check-only).")
        return 0

    spec_file = SCRIPT_DIR / "friday.spec"
    env = os.environ.copy()
    env["OPENFRIDAY_VERSION"] = args.version.lstrip("v")
    existing_pypath = env.get("PYTHONPATH", "")
    pypath_entries = [str(REPO_ROOT), str(SCRIPT_DIR)]
    if existing_pypath:
        pypath_entries.append(existing_pypath)
    env["PYTHONPATH"] = os.pathsep.join(pypath_entries)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        str(spec_file),
    ]

    print(f"[RUN] Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=env)

    if result.returncode == 0:
        print("\n" + "=" * 64)
        print("[DONE] Build Complete!")
        if current_os == "Darwin":
            target = SCRIPT_DIR / "dist" / "Friday.app"
            print(f"  Target: {target}")
            print("  To run: open dist/Friday.app")
        elif current_os == "Windows":
            target = SCRIPT_DIR / "dist" / "Friday.exe"
            print(f"  Target: {target}")
            print(r"  To run: .\dist\Friday.exe")
        else:
            target = SCRIPT_DIR / "dist" / "Friday"
            print(f"  Target: {target}")
            print("  To run: ./dist/Friday")
        print("=" * 64 + "\n")
        return 0

    print("\n[ERROR] Build failed with return code:", result.returncode)
    return result.returncode


if __name__ == "__main__":
    sys.exit(build())

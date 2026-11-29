#!/usr/bin/env python3
"""
Friday AI Assistant Freezing & Distribution Tool
===============================================
Packages the AI assistant window into a standalone distribution binary:
- Windows: dist/Friday.exe
- macOS:   dist/Friday.app
- Linux:   dist/Friday
"""

import os
import sys
import platform
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)


def check_prerequisites():
    has_qt = False
    for mod in ["PyQt6", "PySide6"]:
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
        return False

    try:
        import PyInstaller
        print(f"  [OK] Found PyInstaller: {PyInstaller.__version__}")
    except ImportError:
        print("  [ERROR] Missing PyInstaller!")
        print("    Run: pip install pyinstaller")
        return False

    return True


def build():
    current_os = platform.system()
    print("\n" + "="*60)
    print(f"   Building Friday AI Assistant Binary for {current_os}")
    print("="*60 + "\n")

    if not check_prerequisites():
        sys.exit(1)

    spec_file = os.path.join(SCRIPT_DIR, "friday.spec")
    if not os.path.isfile(spec_file):
        print(f"Error: {spec_file} not found.")
        sys.exit(1)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--clean",
        "--noconfirm",
        spec_file
    ]

    print(f"[RUN] Executing: {' '.join(cmd)}")
    result = subprocess.run(cmd)

    if result.returncode == 0:
        print("\n" + "="*60)
        print("[DONE] Build Complete!")
        if current_os == "Darwin":
            target = os.path.join(SCRIPT_DIR, "dist", "Friday.app")
            print(f"  Target: {target}")
            print("  To run: open dist/Friday.app")
        elif current_os == "Windows":
            target = os.path.join(SCRIPT_DIR, "dist", "Friday.exe")
            print(f"  Target: {target}")
            print("  To run: .\\dist\\Friday.exe")
        else:
            target = os.path.join(SCRIPT_DIR, "dist", "Friday")
            print(f"  Target: {target}")
            print("  To run: ./dist/Friday")
        print("="*60 + "\n")
    else:
        print("\n[ERROR] Build failed with return code:", result.returncode)
        sys.exit(result.returncode)


if __name__ == "__main__":
    build()

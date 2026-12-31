"""
Friday Harness - Clipboard Module
=================================
Cross-platform system clipboard access (macOS, Windows, Linux).
"""

import os
import subprocess
import platform

try:
    import pyperclip
except ImportError:
    pyperclip = None


class ClipboardController:
    """Provides fast read/write access to system clipboard."""

    def copy(self, text: str) -> bool:
        """Copies text to the system clipboard."""
        if pyperclip:
            try:
                pyperclip.copy(text)
                return True
            except Exception:
                pass

        if os.environ.get("FRIDAY_HEADLESS") == "1":
            return False
        system = platform.system()
        if system == "Darwin":
            try:
                p = subprocess.Popen(["pbcopy"], stdin=subprocess.PIPE)
                p.communicate(text.encode("utf-8"))
                return True
            except Exception:
                pass
        elif system == "Linux":
            for cmd in [["xclip", "-selection", "clipboard"], ["wl-copy"], ["xsel", "--clipboard", "--input"]]:
                try:
                    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                    p.communicate(text.encode("utf-8"))
                    return True
                except Exception:
                    continue
        elif system == "Windows":
            try:
                p = subprocess.Popen(["clip"], stdin=subprocess.PIPE, shell=True)
                p.communicate(text.encode("utf-16"))
                return True
            except Exception:
                pass
        return False

    def view(self) -> str:
        """Retrieves text from the system clipboard."""
        if pyperclip:
            try:
                return pyperclip.paste()
            except Exception:
                pass

        if os.environ.get("FRIDAY_HEADLESS") == "1":
            return False
        system = platform.system()
        if system == "Darwin":
            try:
                return subprocess.check_output(["pbpaste"]).decode("utf-8")
            except Exception:
                pass
        elif system == "Linux":
            for cmd in [["xclip", "-selection", "clipboard", "-o"], ["wl-paste"], ["xsel", "--clipboard", "--output"]]:
                try:
                    return subprocess.check_output(cmd).decode("utf-8")
                except Exception:
                    continue
        elif system == "Windows":
            try:
                out = subprocess.check_output(["powershell", "-command", "Get-Clipboard"]).decode("utf-8")
                return out.strip()
            except Exception:
                pass
        return ""

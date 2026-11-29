"""
Friday Harness - Keyboard Control Module
========================================
Cross-platform keyboard input simulation with fast clipboard-assisted typing,
native Wayland Linux uinput keystroke injection, and cross-OS modifier normalization.
"""

import os
import time
import platform
import subprocess
from typing import Optional, Dict, Tuple, List, Any

try:
    import pyautogui
except Exception:
    pyautogui = None

try:
    import evdev
    from evdev import UInput, ecodes
    HAS_EVDEV = True
except Exception:
    HAS_EVDEV = False

from .clipboard import ClipboardController
from .safety import SafetyPolicy


class KeyboardController:
    """Manages keyboard keystrokes, shortcuts, and fast text typing."""

    def __init__(self, clipboard_controller: ClipboardController = None):
        self.clipboard = clipboard_controller or ClipboardController()
        self.is_macos = platform.system() == "Darwin"
        self.is_windows = platform.system() == "Windows"
        self.is_linux = platform.system() == "Linux"
        self._is_wayland = (
            self.is_linux
            and (
                os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
                or bool(os.environ.get("WAYLAND_DISPLAY"))
            )
        )
        self._uinput_kbd: Optional[Any] = None

    def _init_uinput_kbd(self) -> Optional[Any]:
        """Lazy-initializes a virtual Wayland keyboard via /dev/uinput."""
        if not HAS_EVDEV or not os.path.exists("/dev/uinput") or not os.access("/dev/uinput", os.W_OK):
            return None
        if self._uinput_kbd is None:
            try:
                keys = [c for c in range(1, 250) if hasattr(ecodes, "KEY") and c in ecodes.KEY]
                self._uinput_kbd = UInput({ecodes.EV_KEY: keys}, name="Friday-Keyboard", version=0x3)
                time.sleep(0.15)
            except Exception:
                self._uinput_kbd = None
        return self._uinput_kbd

    def _evdev_key_code(self, key: str) -> Optional[int]:
        """Resolves normalized key name to Linux evdev KEY_* integer code."""
        if not HAS_EVDEV:
            return None
        k = key.strip().lower().replace("-", "").replace("_", "")
        alias = {
            "ctrl": "LEFTCTRL",
            "control": "LEFTCTRL",
            "shift": "LEFTSHIFT",
            "alt": "LEFTALT",
            "option": "LEFTALT",
            "super": "LEFTMETA",
            "meta": "LEFTMETA",
            "win": "LEFTMETA",
            "enter": "ENTER",
            "return": "ENTER",
            "escape": "ESC",
            "esc": "ESC",
            "backspace": "BACKSPACE",
            "tab": "TAB",
            "space": "SPACE",
            "up": "UP",
            "down": "DOWN",
            "left": "LEFT",
            "right": "RIGHT",
            "pageup": "PAGEUP",
            "pagedown": "PAGEDOWN",
            "home": "HOME",
            "end": "END",
            "delete": "DELETE",
            "del": "DELETE",
        }
        if len(k) == 1 and k.isalnum():
            code_name = f"KEY_{k.upper()}"
        else:
            code_name = f"KEY_{alias.get(k, k.upper())}"
        return getattr(ecodes, code_name, None)

    def _evdev_char(self, ch: str) -> Optional[Tuple[int, bool]]:
        """Maps an ASCII character to (evdev keycode, needs_shift)."""
        if not HAS_EVDEV:
            return None
        if "a" <= ch <= "z":
            return getattr(ecodes, f"KEY_{ch.upper()}", None), False
        if "A" <= ch <= "Z":
            return getattr(ecodes, f"KEY_{ch}", None), True
        if "0" <= ch <= "9":
            return getattr(ecodes, f"KEY_{ch}", None), False
        sym_map: Dict[str, Tuple[str, bool]] = {
            " ": ("KEY_SPACE", False), "\n": ("KEY_ENTER", False), "\t": ("KEY_TAB", False),
            ".": ("KEY_DOT", False), ",": ("KEY_COMMA", False), "-": ("KEY_MINUS", False),
            "_": ("KEY_MINUS", True), "=": ("KEY_EQUAL", False), "+": ("KEY_EQUAL", True),
            "/": ("KEY_SLASH", False), "?": ("KEY_SLASH", True), ":": ("KEY_SEMICOLON", True),
            ";": ("KEY_SEMICOLON", False), "'": ("KEY_APOSTROPHE", False), '"': ("KEY_APOSTROPHE", True),
            "(": ("KEY_9", True), ")": ("KEY_0", True), "!": ("KEY_1", True),
            "@": ("KEY_2", True), "#": ("KEY_3", True), "$": ("KEY_4", True),
            "%": ("KEY_5", True), "&": ("KEY_7", True), "*": ("KEY_8", True),
        }
        entry = sym_map.get(ch)
        if entry:
            return getattr(ecodes, entry[0], None), entry[1]
        return None

    def _normalize_key(self, key: str) -> str:
        """Normalizes key names across operating systems."""
        k = key.strip().lower().replace("_", "")

        # Cross-platform modifier remapping
        if self.is_macos:
            if k in ("super", "win", "windows", "cmd"):
                return "command"
        else:
            if k in ("cmd", "command"):
                return "ctrl"

        mapping = {
            "enter": "enter",
            "return": "enter",
            "esc": "escape",
            "escape": "escape",
            "backspace": "backspace",
            "tab": "tab",
            "space": "space",
            "pageup": "pageup",
            "pagedown": "pagedown",
            "up": "up",
            "down": "down",
            "left": "left",
            "right": "right",
        }
        return mapping.get(k, k)

    def write(
        self,
        text: str,
        fast_mode: bool = True,
        interval: float = 0.01,
        sensitive: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Types text onto the active window.

        :param fast_mode: If True (and sensitive=False), uses clipboard injection which is 10x faster
                          and avoids dropped characters on non-ASCII layouts.
        :param sensitive: If True (e.g. passwords/tokens), never pushes text to the OS clipboard
                          and forces direct keystroke typing instead.
        :param context: Optional active window/field metadata; forces sensitive=True when sensitive.
        """
        if not text:
            return

        if not sensitive and SafetyPolicy.is_sensitive_context(
            context, "type_text", {"text": text, "sensitive": sensitive}
        ):
            sensitive = True

        if fast_mode and not sensitive:
            old_clip = self.clipboard.view()
            if self.clipboard.copy(text):
                try:
                    time.sleep(0.05)
                    # Paste shortcut
                    if self.is_macos:
                        self.hotkey("command", "v")
                    else:
                        self.hotkey("ctrl", "v")
                    time.sleep(0.08)
                finally:
                    # Reliably restore previous clipboard (including empty string to clear typed text)
                    if old_clip is not None:
                        self.clipboard.copy(old_clip)
                return

        if self._is_wayland:
            uk = self._init_uinput_kbd()
            if uk:
                for ch in text:
                    resolved = self._evdev_char(ch)
                    if not resolved or resolved[0] is None:
                        continue
                    kc, need_shift = resolved
                    if need_shift:
                        uk.write(ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 1)
                        uk.syn()
                    uk.write(ecodes.EV_KEY, kc, 1)
                    uk.syn()
                    time.sleep(max(interval, 0.005))
                    uk.write(ecodes.EV_KEY, kc, 0)
                    uk.syn()
                    if need_shift:
                        uk.write(ecodes.EV_KEY, ecodes.KEY_LEFTSHIFT, 0)
                        uk.syn()
                return

        # Fallback slow keystroke typing
        if pyautogui:
            pyautogui.write(text, interval=interval)

    def press(self, key: str) -> None:
        """Presses a single key (e.g. 'enter', 'tab', 'escape')."""
        normalized = self._normalize_key(key)
        if self._is_wayland:
            uk = self._init_uinput_kbd()
            kc = self._evdev_key_code(normalized) if uk else None
            if uk and kc is not None:
                uk.write(ecodes.EV_KEY, kc, 1)
                uk.syn()
                time.sleep(0.02)
                uk.write(ecodes.EV_KEY, kc, 0)
                uk.syn()
                return
        if pyautogui:
            pyautogui.press(normalized)

    def hotkey(self, *keys: str) -> None:
        """
        Executes a key combination (e.g., 'ctrl', 'c' or 'command', 'space').
        """
        norm_keys = [self._normalize_key(k) for k in keys]

        # Native AppleScript acceleration for macOS
        if self.is_macos and len(norm_keys) > 1:
            try:
                mod_keys = [k for k in norm_keys[:-1] if k in ("command", "control", "option", "shift")]
                main_key = norm_keys[-1]
                if mod_keys:
                    modifiers_str = "{" + ", ".join(f"{m} down" for m in mod_keys) + "}"
                    escaped_key = str(main_key).replace("\\", "\\\\").replace('"', '\\"')
                    script = f'tell application "System Events" to keystroke "{escaped_key}" using {modifiers_str}'
                    subprocess.run(["osascript", "-e", script], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
            except Exception:
                pass

        if self._is_wayland:
            uk = self._init_uinput_kbd()
            codes: List[int] = []
            if uk:
                for nk in norm_keys:
                    kc = self._evdev_key_code(nk)
                    if kc is not None:
                        codes.append(kc)
            if uk and codes and len(codes) == len(norm_keys):
                for kc in codes:
                    uk.write(ecodes.EV_KEY, kc, 1)
                    uk.syn()
                    time.sleep(0.015)
                for kc in reversed(codes):
                    uk.write(ecodes.EV_KEY, kc, 0)
                    uk.syn()
                return

        if pyautogui:
            pyautogui.hotkey(*norm_keys)

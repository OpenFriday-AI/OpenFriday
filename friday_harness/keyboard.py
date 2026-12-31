"""
Friday Harness - Keyboard Control Module
========================================
Cross-platform keyboard input simulation with fast clipboard-assisted typing,
native Wayland Linux uinput keystroke injection, and cross-OS modifier normalization.
"""

import atexit
import logging
import os
import struct
import time
import platform
import subprocess
from typing import Optional, Dict, Tuple, List, Any

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import pyautogui
except Exception:
    pyautogui = None

try:
    import evdev
    from evdev import UInput, ecodes
    HAS_EVDEV = True
except Exception:
    evdev = None
    UInput = None
    ecodes = None
    HAS_EVDEV = False

from .clipboard import ClipboardController
from .safety import SafetyPolicy

# Linux input-event-codes & uinput ioctl constants (stdlib-only Wayland keyboard fallback)
_EV_SYN = 0x00
_SYN_REPORT = 0x00
_EV_KEY = 0x01
_UINPUT_BASE = ord("U")
_UI_DEV_CREATE = (_UINPUT_BASE << 8) | 1
_UI_DEV_DESTROY = (_UINPUT_BASE << 8) | 2
_UI_DEV_SETUP = (1 << 30) | (92 << 16) | (_UINPUT_BASE << 8) | 3
_UI_SET_EVBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 100
_UI_SET_KEYBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 101

# Standard Linux input-event-codes.h KEY_* values (ABI-stable across all Linux kernels)
_LINUX_KEY_CODES: Dict[str, int] = {
    "ESC": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8, "8": 9, "9": 10, "0": 11,
    "MINUS": 12, "EQUAL": 13, "BACKSPACE": 14, "TAB": 15,
    "Q": 16, "W": 17, "E": 18, "R": 19, "T": 20, "Y": 21, "U": 22, "I": 23, "O": 24, "P": 25,
    "LEFTBRACE": 26, "RIGHTBRACE": 27, "ENTER": 28, "LEFTCTRL": 29,
    "A": 30, "S": 31, "D": 32, "F": 33, "G": 34, "H": 35, "J": 36, "K": 37, "L": 38,
    "SEMICOLON": 39, "APOSTROPHE": 40, "GRAVE": 41, "LEFTSHIFT": 42, "BACKSLASH": 43,
    "Z": 44, "X": 45, "C": 46, "V": 47, "B": 48, "N": 49, "M": 50,
    "COMMA": 51, "DOT": 52, "SLASH": 53, "RIGHTSHIFT": 54, "LEFTALT": 56, "SPACE": 57,
    "CAPSLOCK": 58,
    "F1": 59, "F2": 60, "F3": 61, "F4": 62, "F5": 63, "F6": 64, "F7": 65, "F8": 66, "F9": 67, "F10": 68,
    "F11": 87, "F12": 88,
    "HOME": 102, "UP": 103, "PAGEUP": 104, "LEFT": 105, "RIGHT": 106,
    "END": 107, "DOWN": 108, "PAGEDOWN": 109, "INSERT": 110, "DELETE": 111,
    "LEFTMETA": 125, "RIGHTMETA": 126,
}


class _NativeUInputKeyboard:
    """Zero-dependency Linux /dev/uinput virtual keyboard for Wayland."""

    def __init__(self, name: str = "Friday-Keyboard") -> None:
        if fcntl is None:
            raise RuntimeError("fcntl unavailable")
        self._fd: Optional[int] = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(self._fd, _UI_SET_EVBIT, _EV_SYN)
            fcntl.ioctl(self._fd, _UI_SET_EVBIT, _EV_KEY)
            for key_code in range(1, 248):
                fcntl.ioctl(self._fd, _UI_SET_KEYBIT, key_code)
            name_bytes = name.encode("utf-8")[:79].ljust(80, b"\x00")
            dev_setup = struct.pack("HHHH80sI", 0x03, 0x1234, 0x5679, 1, name_bytes, 0)
            fcntl.ioctl(self._fd, _UI_DEV_SETUP, dev_setup)
            fcntl.ioctl(self._fd, _UI_DEV_CREATE)
            time.sleep(0.15)
            atexit.register(self.close)
        except Exception:
            self.close()
            raise

    def write(self, ev_type: int, code: int, value: int) -> None:
        if self._fd is None:
            return
        now = time.time()
        sec = int(now)
        usec = int((now - sec) * 1_000_000)
        pkt = struct.pack("llHHi", sec, usec, int(ev_type), int(code), int(value))
        os.write(self._fd, pkt)

    def syn(self) -> None:
        self.write(_EV_SYN, _SYN_REPORT, 0)

    def close(self) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            try:
                if fcntl is not None:
                    fcntl.ioctl(fd, _UI_DEV_DESTROY)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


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
        self.last_permission_error: Optional[str] = None
        self._warned_uinput: bool = False

    def _init_uinput_kbd(self) -> Optional[Any]:
        """Lazy-initializes a virtual Wayland keyboard via /dev/uinput (stdlib-first, evdev fallback)."""
        if not os.path.exists("/dev/uinput") or not os.access("/dev/uinput", os.W_OK):
            self.last_permission_error = (
                "Wayland keyboard injection unavailable: /dev/uinput is missing or not writable. "
                "Run: pkexec bash packaging/linux/setup_uinput.sh"
            )
            if not self._warned_uinput:
                self._warned_uinput = True
                logging.getLogger("FridayKeyboard").warning(self.last_permission_error)
            return None
        if self._uinput_kbd is None:
            try:
                self._uinput_kbd = _NativeUInputKeyboard(name="Friday-Keyboard")
                self.last_permission_error = None
                return self._uinput_kbd
            except Exception as exc:
                self._uinput_kbd = None
                self.last_permission_error = f"Failed to open /dev/uinput keyboard: {exc}"
            if HAS_EVDEV and UInput is not None and ecodes is not None:
                try:
                    keys = [c for c in range(1, 250) if hasattr(ecodes, "KEY") and c in ecodes.KEY]
                    self._uinput_kbd = UInput({ecodes.EV_KEY: keys}, name="Friday-Keyboard", version=0x3)
                    self.last_permission_error = None
                    time.sleep(0.15)
                except Exception as exc:
                    self._uinput_kbd = None
                    self.last_permission_error = f"Failed to initialize evdev UInput keyboard: {exc}"
            if self._uinput_kbd is None and self.last_permission_error and not self._warned_uinput:
                self._warned_uinput = True
                logging.getLogger("FridayKeyboard").warning(self.last_permission_error)
        return self._uinput_kbd

    def _evdev_key_code(self, key: str) -> Optional[int]:
        """Resolves normalized key name to Linux evdev KEY_* integer code."""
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
        token = k.upper() if (len(k) == 1 and k.isalnum()) else alias.get(k, k.upper())
        if token in _LINUX_KEY_CODES:
            return _LINUX_KEY_CODES[token]
        if HAS_EVDEV and ecodes is not None:
            return getattr(ecodes, f"KEY_{token}", None)
        return None

    def _evdev_char(self, ch: str) -> Optional[Tuple[int, bool]]:
        """Maps an ASCII character to (evdev keycode, needs_shift)."""
        if "a" <= ch <= "z":
            return _LINUX_KEY_CODES.get(ch.upper()), False
        if "A" <= ch <= "Z":
            return _LINUX_KEY_CODES.get(ch), True
        if "0" <= ch <= "9":
            return _LINUX_KEY_CODES.get(ch), False
        sym_map: Dict[str, Tuple[str, bool]] = {
            " ": ("SPACE", False), "\n": ("ENTER", False), "\t": ("TAB", False),
            ".": ("DOT", False), ",": ("COMMA", False), "-": ("MINUS", False),
            "_": ("MINUS", True), "=": ("EQUAL", False), "+": ("EQUAL", True),
            "/": ("SLASH", False), "?": ("SLASH", True), ":": ("SEMICOLON", True),
            ";": ("SEMICOLON", False), "'": ("APOSTROPHE", False), '"': ("APOSTROPHE", True),
            "(": ("9", True), ")": ("0", True), "!": ("1", True),
            "@": ("2", True), "#": ("3", True), "$": ("4", True),
            "%": ("5", True), "^": ("6", True), "&": ("7", True), "*": ("8", True),
            "[": ("LEFTBRACE", False), "{": ("LEFTBRACE", True),
            "]": ("RIGHTBRACE", False), "}": ("RIGHTBRACE", True),
            "\\": ("BACKSLASH", False), "|": ("BACKSLASH", True),
            "`": ("GRAVE", False), "~": ("GRAVE", True),
            "<": ("COMMA", True), ">": ("DOT", True),
        }
        entry = sym_map.get(ch)
        if entry:
            return _LINUX_KEY_CODES.get(entry[0]), entry[1]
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
                shift_code = _LINUX_KEY_CODES["LEFTSHIFT"]
                for ch in text:
                    resolved = self._evdev_char(ch)
                    if not resolved or resolved[0] is None:
                        continue
                    kc, need_shift = resolved
                    if need_shift:
                        uk.write(_EV_KEY, shift_code, 1)
                        uk.syn()
                    uk.write(_EV_KEY, kc, 1)
                    uk.syn()
                    time.sleep(max(interval, 0.005))
                    uk.write(_EV_KEY, kc, 0)
                    uk.syn()
                    if need_shift:
                        uk.write(_EV_KEY, shift_code, 0)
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
                uk.write(_EV_KEY, kc, 1)
                uk.syn()
                time.sleep(0.02)
                uk.write(_EV_KEY, kc, 0)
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
                    uk.write(_EV_KEY, kc, 1)
                    uk.syn()
                    time.sleep(0.015)
                for kc in reversed(codes):
                    uk.write(_EV_KEY, kc, 0)
                    uk.syn()
                return

        if pyautogui:
            pyautogui.hotkey(*norm_keys)

    def key_hold(self, key: str, duration_ms: int = 300) -> None:
        """Holds a single key down for `duration_ms` milliseconds and releases it."""
        clamped_ms = max(50, min(5000, int(duration_ms)))
        if os.environ.get("FRIDAY_HEADLESS") == "1":
            return
        normalized = self._normalize_key(key)
        if self._is_wayland:
            uk = self._init_uinput_kbd()
            kc = self._evdev_key_code(normalized) if uk else None
            if uk and kc is not None:
                uk.write(_EV_KEY, kc, 1)
                uk.syn()
                time.sleep(clamped_ms / 1000.0)
                uk.write(_EV_KEY, kc, 0)
                uk.syn()
                return
        if pyautogui:
            pyautogui.keyDown(normalized)
            try:
                time.sleep(clamped_ms / 1000.0)
            finally:
                pyautogui.keyUp(normalized)

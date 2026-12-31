"""
Friday Harness - Mouse Control Module
=====================================
Cross-platform mouse automation with smooth human-like curves,
coordinate mapping, and fail-safe protections.
"""

import atexit
import logging
import os
import math
import struct
import time
import platform
import subprocess
from pathlib import Path
from typing import Callable, Optional, Tuple, Any

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import pyautogui
    pyautogui.FAILSAFE = True
except Exception:
    pyautogui = None

try:
    import evdev
    from evdev import ecodes, UInput
    HAS_EVDEV = True
except ImportError:
    evdev = None
    ecodes = None
    UInput = None
    HAS_EVDEV = False


# Linux input-event-codes & uinput ioctl constants (stdlib-only Wayland pointer fallback)
_EV_SYN = 0x00
_SYN_REPORT = 0x00
_EV_KEY = 0x01
_EV_REL = 0x02
_EV_ABS = 0x03
_BTN_LEFT = 0x110
_BTN_RIGHT = 0x111
_BTN_MIDDLE = 0x112
_REL_HWHEEL = 0x06
_REL_WHEEL = 0x08
_ABS_X = 0x00
_ABS_Y = 0x01
_INPUT_PROP_POINTER = 0x00
_UINPUT_ABS_MAX = 32767

_UINPUT_BASE = ord("U")
_UI_DEV_CREATE = (_UINPUT_BASE << 8) | 1
_UI_DEV_DESTROY = (_UINPUT_BASE << 8) | 2
_UI_DEV_SETUP = (1 << 30) | (92 << 16) | (_UINPUT_BASE << 8) | 3
_UI_ABS_SETUP = (1 << 30) | (28 << 16) | (_UINPUT_BASE << 8) | 4
_UI_SET_EVBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 100
_UI_SET_KEYBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 101
_UI_SET_RELBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 102
_UI_SET_ABSBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 103
_UI_SET_PROPBIT = (1 << 30) | (4 << 16) | (_UINPUT_BASE << 8) | 110


class _NativeUInputMouse:
    """Zero-dependency Linux /dev/uinput absolute virtual pointer for Wayland."""

    abs_max: int = _UINPUT_ABS_MAX

    def __init__(self, name: str = "Friday-Abs-Mouse") -> None:
        if fcntl is None:
            raise RuntimeError("fcntl unavailable")
        self._fd: Optional[int] = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        try:
            for ev_bit in (_EV_SYN, _EV_KEY, _EV_ABS, _EV_REL):
                fcntl.ioctl(self._fd, _UI_SET_EVBIT, ev_bit)
            for key_bit in (_BTN_LEFT, _BTN_RIGHT, _BTN_MIDDLE):
                fcntl.ioctl(self._fd, _UI_SET_KEYBIT, key_bit)
            for abs_bit in (_ABS_X, _ABS_Y):
                fcntl.ioctl(self._fd, _UI_SET_ABSBIT, abs_bit)
            for rel_bit in (_REL_WHEEL, _REL_HWHEEL):
                fcntl.ioctl(self._fd, _UI_SET_RELBIT, rel_bit)
            try:
                fcntl.ioctl(self._fd, _UI_SET_PROPBIT, _INPUT_PROP_POINTER)
            except OSError:
                pass

            for axis in (_ABS_X, _ABS_Y):
                abs_setup = struct.pack("HHiiiiii", axis, 0, 0, 0, self.abs_max, 0, 0, 1)
                fcntl.ioctl(self._fd, _UI_ABS_SETUP, abs_setup)

            name_bytes = name.encode("utf-8")[:79].ljust(80, b"\x00")
            dev_setup = struct.pack("HHHH80sI", 0x03, 0x1234, 0x5678, 1, name_bytes, 0)
            fcntl.ioctl(self._fd, _UI_DEV_SETUP, dev_setup)
            fcntl.ioctl(self._fd, _UI_DEV_CREATE)
            # Allow udev + libinput + KWin/compositor to attach the new virtual pointer.
            time.sleep(0.25)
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


class MouseController:
    """Controls mouse movement, clicks, drags, and scrolling across OSes."""

    def __init__(
        self,
        display_controller=None,
        on_cursor_move: Optional[Callable[[int, int, str], None]] = None,
    ):
        self.display = display_controller
        self._uinput: Optional[Any] = None
        self._is_wayland = platform.system() == "Linux" and bool(os.environ.get("WAYLAND_DISPLAY"))
        self._last_known_pos = (960, 540)
        self._kwin_script_path: Optional[Path] = None
        self._on_cursor_move: Optional[Callable[[int, int, str], None]] = on_cursor_move
        self._last_cursor_emit_ts: float = 0.0
        self.last_permission_error: Optional[str] = None
        self._warned_uinput: bool = False

    def set_cursor_callback(
        self,
        callback: Optional[Callable[[int, int, str], None]],
    ) -> None:
        """Registers (or clears) a live cursor telemetry callback `(phys_x, phys_y, state)`."""
        self._on_cursor_move = callback

    def _emit_cursor(
        self,
        phys_x: int,
        phys_y: int,
        state: str = "moving",
        *,
        force: bool = False,
    ) -> None:
        cb = self._on_cursor_move
        if cb is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_cursor_emit_ts) < 0.028:
            return
        self._last_cursor_emit_ts = now
        try:
            cb(int(phys_x), int(phys_y), str(state or "moving"))
        except Exception:
            pass

    def _init_uinput(self) -> Optional[Any]:
        """Initializes a virtual absolute pointer via Linux /dev/uinput (stdlib-first, evdev fallback)."""
        if not os.path.exists("/dev/uinput") or not os.access("/dev/uinput", os.W_OK):
            self.last_permission_error = (
                "Wayland mouse injection unavailable: /dev/uinput is missing or not writable. "
                "Run: pkexec bash packaging/linux/setup_uinput.sh"
            )
            if not self._warned_uinput:
                self._warned_uinput = True
                logging.getLogger("FridayMouse").warning(self.last_permission_error)
            return None
        if self._uinput is None:
            try:
                self._uinput = _NativeUInputMouse(name="Friday-Abs-Mouse")
                self.last_permission_error = None
                return self._uinput
            except Exception as exc:
                self._uinput = None
                self.last_permission_error = f"Failed to open /dev/uinput mouse: {exc}"
            if HAS_EVDEV and UInput is not None and ecodes is not None:
                try:
                    cap = {
                        ecodes.EV_KEY: [ecodes.BTN_LEFT, ecodes.BTN_RIGHT, ecodes.BTN_MIDDLE],
                        ecodes.EV_ABS: [
                            (ecodes.ABS_X, evdev.AbsInfo(value=0, min=0, max=_UINPUT_ABS_MAX, fuzz=0, flat=0, resolution=1)),
                            (ecodes.ABS_Y, evdev.AbsInfo(value=0, min=0, max=_UINPUT_ABS_MAX, fuzz=0, flat=0, resolution=1)),
                        ],
                        ecodes.EV_REL: [ecodes.REL_WHEEL, ecodes.REL_HWHEEL],
                    }
                    input_props = [ecodes.INPUT_PROP_POINTER] if hasattr(ecodes, "INPUT_PROP_POINTER") else None
                    try:
                        self._uinput = UInput(
                            cap, name="Friday-Abs-Mouse", version=0x3, input_props=input_props
                        ) if input_props else UInput(cap, name="Friday-Abs-Mouse", version=0x3)
                    except TypeError:
                        self._uinput = UInput(cap, name="Friday-Abs-Mouse", version=0x3)
                    self.last_permission_error = None
                    time.sleep(0.25)
                except Exception as exc:
                    self._uinput = None
                    self.last_permission_error = f"Failed to initialize evdev UInput mouse: {exc}"
            if self._uinput is None and self.last_permission_error and not self._warned_uinput:
                self._warned_uinput = True
                logging.getLogger("FridayMouse").warning(self.last_permission_error)
        return self._uinput

    def _phys_to_uinput_abs(self, phys_x: int, phys_y: int) -> Tuple[int, int]:
        """Maps physical screen coordinates into the virtual pointer's normalized 0..32767 ABS range."""
        phys_w, phys_h = self.display.physical_resolution if self.display else (1920, 1080)
        abs_x = int(round((max(0, min(phys_w - 1, phys_x)) / max(1, phys_w - 1)) * _UINPUT_ABS_MAX))
        abs_y = int(round((max(0, min(phys_h - 1, phys_y)) / max(1, phys_h - 1)) * _UINPUT_ABS_MAX))
        return abs_x, abs_y

    def _get_wayland_cursor(self) -> Tuple[int, int]:
        """Queries true physical cursor position from KWin via sub-40ms script."""
        if not self._kwin_script_path:
            try:
                script_dir = Path.home() / ".local/share/kwin/scripts/friday_mouse"
                script_dir.mkdir(parents=True, exist_ok=True)
                self._kwin_script_path = script_dir / "check_pos.js"
                self._kwin_script_path.write_text("console.log('CURRENT_KWIN_CURSOR:', workspace.cursorPos.x, workspace.cursorPos.y);\n")
            except Exception:
                try:
                    script_dir = Path("/tmp/kwin_scripts/friday_mouse")
                    script_dir.mkdir(parents=True, exist_ok=True)
                    self._kwin_script_path = script_dir / "check_pos.js"
                    self._kwin_script_path.write_text("console.log('CURRENT_KWIN_CURSOR:', workspace.cursorPos.x, workspace.cursorPos.y);\n")
                except Exception:
                    self._kwin_script_path = None

        try:
            subprocess.call(
                ["qdbus6", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.unloadScript", "friday_pos"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            res = subprocess.check_output(
                ["qdbus6", "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.loadScript", str(self._kwin_script_path), "friday_pos"],
                stderr=subprocess.DEVNULL
            ).decode().strip()
            subprocess.check_output(
                ["qdbus6", "org.kde.KWin", f"/Scripting/Script{res}", "org.kde.kwin.Script.run"],
                stderr=subprocess.DEVNULL
            )
            lines = subprocess.check_output(["journalctl", "--user", "-b", "-g", "CURRENT_KWIN_CURSOR:", "-n", "3", "-o", "cat"]).decode().splitlines()
            for l in reversed(lines):
                if "CURRENT_KWIN_CURSOR:" in l:
                    parts = l.split("CURRENT_KWIN_CURSOR:")[1].strip().split()
                    pos = (int(parts[0]), int(parts[1]))
                    self._last_known_pos = pos
                    return pos
        except Exception:
            pass
        return self._last_known_pos

    def position(self) -> Tuple[int, int]:
        """Returns current physical mouse coordinates."""
        if self._is_wayland and self._init_uinput():
            return self._get_wayland_cursor()
        if pyautogui:
            try:
                return pyautogui.position()
            except Exception:
                pass
        return self._last_known_pos

    def move(
        self,
        x: int,
        y: int,
        smooth: bool = True,
        duration: float = 0.25,
        from_model_coords: bool = True,
    ) -> Tuple[int, int]:
        """Moves the mouse cursor to (x, y); instant when motor_profile == 'ultrafast'."""
        if getattr(self, "motor_profile", "standard") == "ultrafast":
            smooth = False
            duration = 0.0
        if self.display and from_model_coords:
            scaled_w, scaled_h = self.display.model_resolution
            if x <= scaled_w and y <= scaled_h:
                target_x, target_y = self.display.model_to_physical(x, y)
            else:
                target_x, target_y = x, y
        else:
            target_x, target_y = x, y

        if os.environ.get("FRIDAY_HEADLESS") == "1":
            self._last_known_pos = (target_x, target_y)
            self._emit_cursor(target_x, target_y, "hovering", force=True)
            return target_x, target_y

        ui = self._init_uinput() if self._is_wayland else None
        if ui:
            start_x, start_y = self._last_known_pos if self._last_known_pos is not None else self._get_wayland_cursor()
            steps = max(5, int(duration * 60)) if smooth else 1
            sleep_step = (duration / steps) if (smooth and duration > 0) else 0.0
            self._emit_cursor(start_x, start_y, "moving", force=True)

            for i in range(1, steps + 1):
                t = i / steps
                cur_x = int(start_x + (target_x - start_x) * t)
                cur_y = int(start_y + (target_y - start_y) * t)
                abs_x, abs_y = self._phys_to_uinput_abs(cur_x, cur_y)
                ui.write(_EV_ABS, _ABS_X, abs_x)
                ui.write(_EV_ABS, _ABS_Y, abs_y)
                ui.syn()
                self._emit_cursor(cur_x, cur_y, "moving")
                if sleep_step > 0:
                    time.sleep(sleep_step)

            abs_tx, abs_ty = self._phys_to_uinput_abs(target_x, target_y)
            ui.write(_EV_ABS, _ABS_X, abs_tx)
            ui.write(_EV_ABS, _ABS_Y, abs_ty)
            ui.syn()
            if smooth:
                time.sleep(0.03)
            self._last_known_pos = (target_x, target_y)
            self._emit_cursor(target_x, target_y, "hovering", force=True)
            return target_x, target_y

        if not pyautogui:
            self._last_known_pos = (target_x, target_y)
            self._emit_cursor(target_x, target_y, "hovering", force=True)
            return target_x, target_y

        if not smooth or duration <= 0:
            pyautogui.moveTo(target_x, target_y)
            self._last_known_pos = (target_x, target_y)
            self._emit_cursor(target_x, target_y, "hovering", force=True)
            return target_x, target_y

        # Smooth ease-in-out sine movement
        start_x, start_y = pyautogui.position()
        dx = target_x - start_x
        dy = target_y - start_y
        start_time = time.time()
        self._emit_cursor(start_x, start_y, "moving", force=True)

        while True:
            elapsed = time.time() - start_time
            if elapsed >= duration:
                break
            t = elapsed / duration
            eased_t = (1 - math.cos(t * math.pi)) / 2.0
            cur_x = int(start_x + dx * eased_t)
            cur_y = int(start_y + dy * eased_t)
            pyautogui.moveTo(cur_x, cur_y)
            self._emit_cursor(cur_x, cur_y, "moving")
            time.sleep(0.005)

        pyautogui.moveTo(target_x, target_y)
        self._last_known_pos = (target_x, target_y)
        self._emit_cursor(target_x, target_y, "hovering", force=True)
        return target_x, target_y

    def set_motor_profile(self, profile: str) -> None:
        self.motor_profile = "ultrafast" if str(profile).lower() == "ultrafast" else "standard"

    def click(
        self,
        x: Optional[int] = None,
        y: Optional[int] = None,
        button: str = "left",
        clicks: int = 1,
        from_model_coords: bool = True,
        action: str = "click",
        modifier: str = "none",
    ) -> None:
        """Clicks or presses/releases a mouse button at (x, y) with optional modifier."""
        ultrafast = getattr(self, "motor_profile", "standard") == "ultrafast"
        if x is not None and y is not None:
            tx, ty = self.move(x, y, smooth=not ultrafast, duration=0.0 if ultrafast else 0.25, from_model_coords=from_model_coords)
            self._emit_cursor(tx, ty, "clicking", force=True)
        else:
            cx, cy = self._last_known_pos
            self._emit_cursor(cx, cy, "clicking", force=True)

        if os.environ.get("FRIDAY_HEADLESS") == "1":
            return

        mod_key = str(modifier or "none").strip().lower()
        mod_active = mod_key in {"shift", "ctrl", "alt", "cmd"}
        pg_mod = {"cmd": "command"}.get(mod_key, mod_key)

        ui = self._init_uinput() if self._is_wayland else None
        if ui:
            if x is not None and y is not None and not ultrafast:
                time.sleep(0.05)
            btn_code = _BTN_RIGHT if button == "right" else (_BTN_MIDDLE if button == "middle" else _BTN_LEFT)
            if action == "down":
                ui.write(_EV_KEY, btn_code, 1)
                ui.syn()
                return
            if action == "up":
                ui.write(_EV_KEY, btn_code, 0)
                ui.syn()
                return
            for idx in range(clicks):
                ui.write(_EV_KEY, btn_code, 1)
                ui.syn()
                if not ultrafast:
                    time.sleep(0.06)
                ui.write(_EV_KEY, btn_code, 0)
                ui.syn()
                if not ultrafast:
                    time.sleep(0.08 if idx + 1 < clicks else 0.04)
            return

        if pyautogui:
            try:
                if mod_active:
                    pyautogui.keyDown(pg_mod)
                if action == "down":
                    pyautogui.mouseDown(button=button)
                elif action == "up":
                    pyautogui.mouseUp(button=button)
                else:
                    pyautogui.click(button=button, clicks=clicks, interval=0.0 if ultrafast else 0.08)
            finally:
                if mod_active:
                    pyautogui.keyUp(pg_mod)

    def double_click(self, x: Optional[int] = None, y: Optional[int] = None, from_model_coords: bool = True) -> None:
        """Performs a double left-click."""
        self.click(x, y, button="left", clicks=2, from_model_coords=from_model_coords)

    def right_click(self, x: Optional[int] = None, y: Optional[int] = None, from_model_coords: bool = True) -> None:
        """Performs a right-click."""
        self.click(x, y, button="right", clicks=1, from_model_coords=from_model_coords)

    def drag(
        self,
        to_x: int,
        to_y: int,
        button: str = "left",
        duration: float = 0.5,
        from_model_coords: bool = True,
        from_x: Optional[int] = None,
        from_y: Optional[int] = None,
        modifier: str = "none",
    ) -> None:
        """Drags mouse from (from_x, from_y) to (to_x, to_y) with optional modifier."""
        ultrafast = getattr(self, "motor_profile", "standard") == "ultrafast"
        eff_duration = 0.05 if ultrafast else duration
        if from_x is not None and from_y is not None:
            self.move(from_x, from_y, smooth=not ultrafast, duration=0.0 if ultrafast else 0.12, from_model_coords=from_model_coords)

        if self.display and from_model_coords:
            phys_x, phys_y = self.display.model_to_physical(to_x, to_y)
        else:
            phys_x, phys_y = to_x, to_y

        if os.environ.get("FRIDAY_HEADLESS") == "1":
            self._last_known_pos = (phys_x, phys_y)
            self._emit_cursor(phys_x, phys_y, "hovering", force=True)
            return

        mod_key = str(modifier or "none").strip().lower()
        mod_active = mod_key in {"shift", "ctrl", "alt", "cmd"}
        pg_mod = {"cmd": "command"}.get(mod_key, mod_key)

        ui = self._init_uinput() if self._is_wayland else None
        if ui:
            btn_code = _BTN_RIGHT if button == "right" else (_BTN_MIDDLE if button == "middle" else _BTN_LEFT)
            start_x, start_y = self._last_known_pos if self._last_known_pos is not None else self._get_wayland_cursor()
            steps = max(4 if ultrafast else 8, int(eff_duration * 60))
            self._emit_cursor(start_x, start_y, "dragging", force=True)
            ui.write(_EV_KEY, btn_code, 1)
            ui.syn()
            sleep_step = (eff_duration / steps) if eff_duration > 0 else 0.0
            for i in range(1, steps + 1):
                t = i / steps
                cur_x = int(start_x + (phys_x - start_x) * t)
                cur_y = int(start_y + (phys_y - start_y) * t)
                abs_x, abs_y = self._phys_to_uinput_abs(cur_x, cur_y)
                ui.write(_EV_ABS, _ABS_X, abs_x)
                ui.write(_EV_ABS, _ABS_Y, abs_y)
                ui.syn()
                self._emit_cursor(cur_x, cur_y, "dragging")
                if sleep_step > 0:
                    time.sleep(sleep_step)
            ui.write(_EV_KEY, btn_code, 0)
            ui.syn()
            self._last_known_pos = (phys_x, phys_y)
            self._emit_cursor(phys_x, phys_y, "hovering", force=True)
            return

        if pyautogui:
            start_x, start_y = pyautogui.position()
            self._emit_cursor(start_x, start_y, "dragging", force=True)
            try:
                if mod_active:
                    pyautogui.keyDown(pg_mod)
                pyautogui.dragTo(phys_x, phys_y, button=button, duration=eff_duration)
            finally:
                if mod_active:
                    pyautogui.keyUp(pg_mod)
        self._last_known_pos = (phys_x, phys_y)
        self._emit_cursor(phys_x, phys_y, "hovering", force=True)

    def scroll(
        self,
        clicks: int = 0,
        *,
        x: Optional[int] = None,
        y: Optional[int] = None,
        dx: int = 0,
        dy: int = 0,
        axis: str = "vertical",
        from_model_coords: bool = True,
    ) -> None:
        """Scrolls vertically or horizontally, optionally targeting normalized/physical (x, y)."""
        ultrafast = getattr(self, "motor_profile", "standard") == "ultrafast"
        if x is not None and y is not None:
            self.move(x, y, smooth=not ultrafast, duration=0.0 if ultrafast else 0.1, from_model_coords=from_model_coords)
        cx, cy = self._last_known_pos
        self._emit_cursor(cx, cy, "scrolling", force=True)
        if os.environ.get("FRIDAY_HEADLESS") == "1":
            return

        eff_dy = int(dy) if dy else (int(clicks) if axis != "horizontal" else 0)
        eff_dx = int(dx) if dx else (int(clicks) if axis == "horizontal" else 0)

        ui = self._init_uinput() if self._is_wayland else None
        if ui:
            if eff_dy:
                step_dir = 1 if eff_dy > 0 else -1
                for _ in range(abs(eff_dy)):
                    ui.write(_EV_REL, _REL_WHEEL, step_dir)
                    ui.syn()
                    if not ultrafast:
                        time.sleep(0.02)
            if eff_dx:
                step_dir = 1 if eff_dx > 0 else -1
                for _ in range(abs(eff_dx)):
                    ui.write(_EV_REL, _REL_HWHEEL, step_dir)
                    ui.syn()
                    if not ultrafast:
                        time.sleep(0.02)
            return
        if pyautogui:
            if eff_dy:
                pyautogui.scroll(eff_dy)
            if eff_dx and hasattr(pyautogui, "hscroll"):
                pyautogui.hscroll(eff_dx)

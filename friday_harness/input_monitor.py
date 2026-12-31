"""
OpenFriday — Cross-Platform User Input Override Monitor
=======================================================
Detects real *human* mouse/keyboard activity so Friday Mode yields control
(`GuiLease` revocation + `user.input_override`) within `< 100 ms` the moment
the user grabs the mouse or hits a key.

Design principles:
- **Never logs or stores raw keystrokes** — emits only `"mouse"` or `"keyboard"`.
- **Self-injection suppression:** callers (`ToolExecutor` / GUI controllers)
  call `mark_synthetic_input(duration_ms=...)` around injected events so Friday's
  own virtual clicks/keystrokes never trigger self-revocation.
- **Linux Wayland-first:** prefers read-only `/dev/input/event*` (requires
  `input` group membership or equivalent read ACL), filtering out Friday's own
  virtual uinput devices (`Friday-Abs-Mouse`, `Friday-*`). Falls back cleanly
  to pointer-position delta polling (X11 / PyQt cursor / pyautogui) when
  `/dev/input` is unreadable.
- **macOS:** Quartz/AppKit pointer delta + optional CGEvent idle time polling.
- **Windows:** `GetLastInputInfo` + `GetCursorPos` delta polling.
- **Headless-safe:** returns cleanly with `backend="headless"` when disabled.
"""

from __future__ import annotations

import errno
import logging
import os
import platform
import select
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("FridayInputMonitor")

# Linux input event constants (64-bit struct input_event = llHHi = 24 bytes)
_EV_KEY = 0x01
_EV_REL = 0x02
_EV_ABS = 0x03
_REL_X = 0x00
_REL_Y = 0x01
_ABS_X = 0x00
_ABS_Y = 0x01
_BTN_TOUCH = 0x14A
_ABS_IDLE_RESET_NS = 150_000_000  # 150 ms gap resets touchpad anchor so new tap isn't a jump
# EVIOCGABS(axis) = _IOR('E', 0x40 + axis, struct input_absinfo[24 bytes])
_EVIOCGABS_BASE = (2 << 30) | (24 << 16) | (ord("E") << 8) | 0x40

_IGNORED_DEVICE_TOKENS = (
    "friday",
    "uinput",
    "virtual",
    "lid switch",
    "power button",
    "sleep button",
    "video bus",
    "pc speaker",
    "hdmi",
    "headphone",
    "sof-hda-dsp",
    "microphone",
    "acpi",
    "wmi",
    "hotkeys",
)


def _is_ignored_evdev_name(name: str) -> bool:
    low = str(name or "").strip().lower()
    if not low:
        return False
    return any(tok in low for tok in _IGNORED_DEVICE_TOKENS)


def _read_sysfs_device_name(event_name: str) -> str:
    name_path = Path(f"/sys/class/input/{event_name}/device/name")
    try:
        return name_path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _linux_input_event_struct() -> struct.Struct:
    # `timeval` is two C `long`s (16 bytes on 64-bit Linux, 8 bytes on 32-bit)
    return struct.Struct("llHHi")


def _discover_linux_evdev_paths() -> List[Tuple[str, str]]:
    """Return readable `(path, name)` physical `/dev/input/event*` devices, skipping Friday's own virtual devices."""
    dev_dir = Path("/dev/input")
    if not dev_dir.is_dir():
        return []
    found: List[Tuple[str, str]] = []
    for entry in sorted(dev_dir.glob("event*")):
        name = _read_sysfs_device_name(entry.name)
        if _is_ignored_evdev_name(name):
            continue
        if os.access(entry, os.R_OK):
            found.append((str(entry), name or entry.name))
    return found


def _default_cursor_pos() -> Optional[Tuple[int, int]]:
    """Best-effort cross-platform global pointer position lookup."""
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            import ctypes

            class _POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

            pt = _POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return (int(pt.x), int(pt.y))
        except Exception:
            return None
    if sys_name == "Darwin":
        try:
            from AppKit import NSEvent  # type: ignore[import-not-found]

            loc = NSEvent.mouseLocation()
            return (int(loc.x), int(loc.y))
        except Exception:
            pass
    try:
        import pyautogui  # type: ignore[import-not-found]

        p = pyautogui.position()
        return (int(p.x), int(p.y))
    except Exception:
        return None


def _windows_last_input_tick() -> Optional[int]:
    if platform.system() != "Windows":
        return None
    try:
        import ctypes

        class _LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(lii)):
            return int(lii.dwTime)
    except Exception:
        pass
    return None


class UserInputOverrideMonitor:
    """
    Lightweight background monitor that fires `on_override(input_kind)` when
    real human mouse or keyboard input occurs outside Friday's synthetic window.
    """

    def __init__(
        self,
        *,
        on_override: Callable[[str], Any],
        pointer_threshold_px: int = 12,
        debounce_sec: float = 0.25,
        poll_interval_sec: float = 0.03,
        cursor_pos_fn: Optional[Callable[[], Optional[Tuple[int, int]]]] = None,
        prefer_evdev: bool = True,
        should_report_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._on_override = on_override
        self.pointer_threshold_px = max(2, int(pointer_threshold_px))
        self.debounce_sec = max(0.05, float(debounce_sec))
        self.poll_interval_sec = max(0.01, float(poll_interval_sec))
        self._cursor_pos_fn = cursor_pos_fn or _default_cursor_pos
        self._prefer_evdev = bool(prefer_evdev)
        self._should_report_fn = should_report_fn

        self._lock = threading.Lock()
        self._synthetic_until_ns: int = 0
        self._last_override_ns: int = 0
        self._running: bool = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._backend: str = "stopped"
        self.override_count: int = 0
        self.suppressed_synthetic_count: int = 0
        self.degraded_reason: str = ""

    @property
    def running(self) -> bool:
        return self._running

    @property
    def backend(self) -> str:
        return self._backend

    def mark_synthetic_input(self, duration_ms: float = 220.0) -> None:
        """Suppress override detection while Friday's own virtual mouse/keyboard fires."""
        extend_ns = time.monotonic_ns() + int(max(10.0, float(duration_ms)) * 1_000_000.0)
        with self._lock:
            if extend_ns > self._synthetic_until_ns:
                self._synthetic_until_ns = extend_ns

    def is_synthetic_active(self, now_ns: Optional[int] = None) -> bool:
        ts = time.monotonic_ns() if now_ns is None else now_ns
        with self._lock:
            return ts < self._synthetic_until_ns

    def set_should_report_fn(self, fn: Optional[Callable[[], bool]]) -> None:
        """Set or clear the predicate gating when raw input counts as a takeover."""
        self._should_report_fn = fn

    def report_raw_activity(self, input_kind: str, *, delta_px: int = 0, now_ns: Optional[int] = None) -> bool:
        """
        Evaluate a raw activity signal (also used directly by unit tests).
        Returns True if `on_override` was fired.
        """
        if self._should_report_fn is not None:
            try:
                if not self._should_report_fn():
                    return False
            except Exception:
                return False
        kind = "keyboard" if str(input_kind).lower().startswith("key") else "mouse"
        ts = time.monotonic_ns() if now_ns is None else now_ns
        if kind == "mouse" and delta_px and delta_px < self.pointer_threshold_px:
            return False
        with self._lock:
            if ts < self._synthetic_until_ns:
                self.suppressed_synthetic_count += 1
                return False
            if self._last_override_ns and (ts - self._last_override_ns) < int(self.debounce_sec * 1_000_000_000):
                return False
            self._last_override_ns = ts
            self.override_count += 1
        try:
            self._on_override(kind)
        except Exception:
            logger.debug("on_override callback failed", exc_info=True)
        return True

    def start(self) -> str:
        """Start monitoring on a daemon thread. Returns active backend name."""
        with self._lock:
            if self._running:
                return self._backend
            if os.environ.get("FRIDAY_HEADLESS", "").strip().lower() in ("1", "true", "yes"):
                self._backend = "headless"
                self._running = True
                return self._backend

            self._stop_event.clear()
            self._running = True

            sys_name = platform.system()
            if sys_name == "Linux" and self._prefer_evdev:
                devices = _discover_linux_evdev_paths()
                if devices:
                    self._backend = f"linux_evdev ({len(devices)} devices)"
                    self.degraded_reason = ""
                    self._thread = threading.Thread(
                        target=self._run_linux_evdev,
                        args=(devices,),
                        name="FridayInputMonitor",
                        daemon=True,
                    )
                    self._thread.start()
                    return self._backend
                self.degraded_reason = (
                    "No readable /dev/input/event* devices (add user to 'input' group "
                    "for full physical keyboard/mouse takeover detection on Wayland)."
                )

            if sys_name == "Windows":
                self._backend = "windows_poll"
                self._thread = threading.Thread(
                    target=self._run_windows_poll,
                    name="FridayInputMonitor",
                    daemon=True,
                )
            elif sys_name == "Darwin":
                self._backend = "macos_pointer_poll"
                self._thread = threading.Thread(
                    target=self._run_pointer_poll,
                    name="FridayInputMonitor",
                    daemon=True,
                )
            else:
                self._backend = "pointer_poll"
                self._thread = threading.Thread(
                    target=self._run_pointer_poll,
                    name="FridayInputMonitor",
                    daemon=True,
                )
            self._thread.start()
            return self._backend

    def stop(self, timeout: float = 0.5) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None
            self._backend = "stopped"
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.05, float(timeout)))

    def _query_evdev_abs_threshold(self, fd: int, axis: int) -> int:
        """Compute axis-proportional jitter threshold via EVIOCGABS (fallback: pointer_threshold_px)."""
        if fcntl is None:
            return self.pointer_threshold_px
        try:
            buf = bytearray(24)
            fcntl.ioctl(fd, _EVIOCGABS_BASE + int(axis), buf, True)
            _val, minimum, maximum, _fuzz, _flat, _res = struct.unpack("6i", buf)
            span = max(0, int(maximum) - int(minimum))
            if span > 0:
                return max(self.pointer_threshold_px, int(span * 0.008))
        except Exception:
            pass
        return self.pointer_threshold_px

    def _run_linux_evdev(self, devices: List[Tuple[str, str]]) -> None:
        fds: List[int] = []
        fd_names: Dict[int, str] = {}
        ev_struct = _linux_input_event_struct()
        ev_size = ev_struct.size
        rel_accum: Dict[int, int] = {}
        abs_last: Dict[int, Dict[int, int]] = {}
        abs_last_ns: Dict[int, int] = {}
        abs_thresholds: Dict[int, Dict[int, int]] = {}
        try:
            for path, dev_name in devices:
                try:
                    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                    fds.append(fd)
                    fd_names[fd] = dev_name or path
                    rel_accum[fd] = 0
                    abs_last[fd] = {}
                    abs_last_ns[fd] = 0
                    abs_thresholds[fd] = {
                        _ABS_X: self._query_evdev_abs_threshold(fd, _ABS_X),
                        _ABS_Y: self._query_evdev_abs_threshold(fd, _ABS_Y),
                    }
                except OSError:
                    continue
            if not fds:
                # Fall back immediately if devices vanished or raced permissions.
                self._backend = "pointer_poll"
                self._run_pointer_poll()
                return

            while not self._stop_event.is_set() and fds:
                try:
                    readable, _, _ = select.select(fds, [], [], 0.05)
                except (OSError, ValueError):
                    break
                if not readable:
                    for key in rel_accum:
                        rel_accum[key] = 0
                    continue
                dead_fds: List[int] = []
                for fd in readable:
                    try:
                        data = os.read(fd, ev_size * 16)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        if exc.errno in (errno.ENODEV, errno.EBADF, errno.EIO):
                            dead_fds.append(fd)
                        continue
                    offset = 0
                    now_ns = time.monotonic_ns()
                    while offset + ev_size <= len(data):
                        _sec, _usec, ev_type, code, value = ev_struct.unpack_from(data, offset)
                        offset += ev_size
                        if ev_type == _EV_KEY:
                            if code == _BTN_TOUCH:
                                # Touch start/release resets per-device ABS anchor cleanly.
                                abs_last[fd].clear()
                                abs_last_ns[fd] = now_ns
                            elif value == 1:
                                # Never inspect or store `code` beyond distinguishing mouse button vs key.
                                kind = "mouse" if 0x110 <= code <= 0x117 else "keyboard"
                                if self.report_raw_activity(kind):
                                    logger.info(
                                        "Input override source device=%r kind=%s",
                                        fd_names.get(fd, "?"),
                                        kind,
                                    )
                        elif ev_type == _EV_REL and code in (_REL_X, _REL_Y):
                            rel_accum[fd] = rel_accum.get(fd, 0) + abs(int(value))
                            if rel_accum[fd] >= self.pointer_threshold_px:
                                rel_accum[fd] = 0
                                self.report_raw_activity("mouse", delta_px=self.pointer_threshold_px)
                        elif ev_type == _EV_ABS and code in (_ABS_X, _ABS_Y):
                            prev_ts = abs_last_ns.get(fd, 0)
                            if prev_ts and (now_ns - prev_ts) > _ABS_IDLE_RESET_NS:
                                abs_last[fd].clear()
                            abs_last_ns[fd] = now_ns
                            prev_val = abs_last[fd].get(code)
                            abs_last[fd][code] = int(value)
                            if prev_val is None:
                                # First contact sample only establishes the anchor; never false-triggers.
                                continue
                            delta = abs(int(value) - prev_val)
                            thresh = abs_thresholds.get(fd, {}).get(code, self.pointer_threshold_px)
                            if delta >= thresh:
                                # Advance anchor threshold check cleanly and report takeover.
                                self.report_raw_activity("mouse", delta_px=max(delta, self.pointer_threshold_px))
                for fd in dead_fds:
                    if fd in fds:
                        fds.remove(fd)
                    rel_accum.pop(fd, None)
                    abs_last.pop(fd, None)
                    abs_last_ns.pop(fd, None)
                    abs_thresholds.pop(fd, None)
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        finally:
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _run_pointer_poll(self) -> None:
        last_pos = self._cursor_pos_fn()
        while not self._stop_event.is_set():
            time.sleep(self.poll_interval_sec)
            if self._stop_event.is_set():
                break
            cur = self._cursor_pos_fn()
            if cur is None:
                continue
            if last_pos is None:
                last_pos = cur
                continue
            delta = abs(cur[0] - last_pos[0]) + abs(cur[1] - last_pos[1])
            if delta >= self.pointer_threshold_px:
                self.report_raw_activity("mouse", delta_px=delta)
            last_pos = cur

    def _run_windows_poll(self) -> None:
        last_tick = _windows_last_input_tick()
        last_pos = self._cursor_pos_fn()
        while not self._stop_event.is_set():
            time.sleep(self.poll_interval_sec)
            if self._stop_event.is_set():
                break
            cur_tick = _windows_last_input_tick()
            cur_pos = self._cursor_pos_fn()
            if cur_tick is not None and last_tick is not None and cur_tick != last_tick:
                if cur_pos is not None and last_pos is not None:
                    delta = abs(cur_pos[0] - last_pos[0]) + abs(cur_pos[1] - last_pos[1])
                    if delta >= self.pointer_threshold_px:
                        self.report_raw_activity("mouse", delta_px=delta)
                    else:
                        self.report_raw_activity("keyboard")
                else:
                    self.report_raw_activity("keyboard")
            last_tick = cur_tick
            last_pos = cur_pos

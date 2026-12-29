"""
Persistent Async Runtime — PerceptionService (Adaptive Screen + Accessibility)
==============================================================================
Bridges `friday_harness.perception` (`AdaptiveScreenBuffer`, `CoordinateBinder`,
`AccessibilityProvider`) into the shared `FridayRuntime`:

- Captures desktop frames at <= 2 FPS ONLY when capture consent is active
  (Screen Mode explicit toggle / always-on consent, or Friday Mode active task).
- Enforces per-app privacy exclusions BEFORE hashing/buffering/prompting.
- Emits `frame.changed` and `window.changed` events to `FridayRuntime` so
  `WorldState.environment` and `CoordinateBinder` stay in sync and stale
  coordinates are rejected fail-closed by `PolicyBroker`.
- Exposes accessibility-first element queries (`AccessibilityProvider`) ahead
  of OCR/visual fallback.
- Never persists raw screen frames to disk or SQLite (volatile RAM ring only).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from friday_harness.perception import (
    DEFAULT_EXCLUDED_APPS,
    AccessibilityProvider,
    AccessibleNode,
    AdaptiveScreenBuffer,
    CoordinateBinder,
    FrameBinding,
)

from .events import EventPriority
from .runtime import FridayRuntime

logger = logging.getLogger("FridayPerceptionService")


def _is_own_overlay_title(title: str) -> bool:
    """Ignore OpenFriday's own detached overlay/pill windows without blocking user tabs mentioning 'friday'."""
    low = str(title or "").strip().lower()
    if not low:
        return True
    if low == "unknown":
        return True
    return low in (
        "friday",
        "openfriday",
        "friday mode",
        "friday action hud",
        "friday pill",
    ) or low.startswith("openfriday —") or low.startswith("openfriday -")


def _default_capture_frame(
    *,
    capture_mute_cb: Optional[Callable[[bool], Any]] = None,
    mute_settle_sec: float = 0.008,
    display_controller: Optional[Any] = None,
    os_controller: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """
    Best-effort desktop frame capture using cached `DisplayController` & `OsController`.
    Mutes any attached HUD overlay via `capture_mute_cb` inside `try/finally`
    so Friday never screenshots its own cursor beacon, ripples, or highlights.
    Returns None in headless/unavailable environments without raising.
    """
    muted = False
    try:
        from friday_harness.os_control import OsController

        if OsController.is_headless():
            return None
        from friday_harness.display import DisplayController

        if capture_mute_cb is not None:
            with contextlib.suppress(Exception):
                capture_mute_cb(True)
                muted = True
            if muted and mute_settle_sec > 0:
                time.sleep(mute_settle_sec)

        dc = display_controller if display_controller is not None else DisplayController()
        img, meta = dc.capture(return_format="pil")
        if img is None:
            return None
        meta_dict = meta if isinstance(meta, dict) else {}
        phys_w = int(meta_dict.get("physical_width") or 0)
        phys_h = int(meta_dict.get("physical_height") or 0)
        if phys_w <= 0 or phys_h <= 0:
            phys_w, phys_h = getattr(dc, "physical_resolution", getattr(img, "size", (1920, 1080)))

        window_id = ""
        window_title = ""
        app_name = ""
        try:
            osc = os_controller if os_controller is not None else OsController()
            win_info = osc.get_active_window()
            if isinstance(win_info, dict):
                raw_id = str(win_info.get("window_id") or win_info.get("id") or "").strip()
                raw_title = str(win_info.get("title") or "").strip()
                if raw_title and not _is_own_overlay_title(raw_title):
                    window_title = raw_title
                    window_id = raw_id
                    # Best-effort app name from trailing " - App" / " — App" segment
                    for sep in (" — ", " - ", " – "):
                        if sep in raw_title:
                            app_name = raw_title.rsplit(sep, 1)[-1].strip()
                            break
                    if not app_name:
                        app_name = raw_title[:48]
                    if not window_id:
                        # Stable fingerprint fallback when Wayland compositor hides raw window IDs
                        window_id = f"win:{app_name.lower()[:24]}:{raw_title.lower()[:32]}"
        except Exception:
            logger.debug("Active window lookup failed during frame capture", exc_info=True)

        return {
            "image": img,
            "display_id": "primary",
            "window_id": window_id,
            "app_name": app_name,
            "window_title": window_title,
            "dimensions": (int(phys_w), int(phys_h)),
            "scale": float(getattr(dc, "scale_factor", 1.0) or 1.0),
            "origin": (0, 0),
            "cursor_pos": None,
        }
    except Exception:
        logger.debug("Default frame capture failed", exc_info=True)
        return None
    finally:
        if muted and capture_mute_cb is not None:
            with contextlib.suppress(Exception):
                capture_mute_cb(False)


class PerceptionService:
    """
    Manages consent-gated screen observation, per-app privacy exclusions,
    coordinate binding/invalidation, and accessibility-first UI grounding.
    """

    MAX_FPS = 2.0

    def __init__(
        self,
        *,
        runtime: FridayRuntime,
        max_frames: int = 16,
        active_fps: float = 2.0,
        hash_threshold: int = 4,
        excluded_apps: Iterable[str] = DEFAULT_EXCLUDED_APPS,
        frame_capture_fn: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        accessibility_provider: Optional[AccessibilityProvider] = None,
        capture_mute_cb: Optional[Callable[[bool], Any]] = None,
        capture_mute_settle_sec: float = 0.008,
    ) -> None:
        self.runtime = runtime
        self.active_fps = max(0.1, min(self.MAX_FPS, float(active_fps)))
        self.buffer = AdaptiveScreenBuffer(
            max_frames=max_frames,
            active_fps=self.active_fps,
            hash_threshold=hash_threshold,
            excluded_apps=excluded_apps,
        )
        self.accessibility = accessibility_provider or AccessibilityProvider()
        self.cached_display = None
        self.cached_os = None
        self._capture_mute_cb = capture_mute_cb
        self._capture_mute_settle_sec = max(0.0, float(capture_mute_settle_sec))
        self._custom_capture_fn = frame_capture_fn
        self._frame_capture_fn = frame_capture_fn or self._run_default_capture
        self._consent_enabled: bool = False
        self._paused: bool = False
        self._poll_task: Optional[asyncio.Task[Any]] = None
        self._last_window_key: Tuple[str, str, str] = ("", "", "")
        self._active_loop_probe: Optional[Callable[[], bool]] = None

    def set_active_loop_probe(self, probe: Optional[Callable[[], bool]]) -> None:
        """Register a probe returning True while `LiveActionLoop` holds a pinned tick frame."""
        self._active_loop_probe = probe

    def set_capture_mute_callback(self, cb: Optional[Callable[[bool], Any]]) -> None:
        """Attach/clear the HUD capture-mute hook invoked around desktop captures."""
        self._capture_mute_cb = cb

    def _run_default_capture(self) -> Optional[Dict[str, Any]]:
        if self.cached_display is None:
            with contextlib.suppress(Exception):
                from friday_harness.display import DisplayController

                self.cached_display = DisplayController()
        if self.cached_os is None:
            with contextlib.suppress(Exception):
                from friday_harness.os_control import OsController

                self.cached_os = OsController()
        return _default_capture_frame(
            capture_mute_cb=self._capture_mute_cb,
            mute_settle_sec=self._capture_mute_settle_sec,
            display_controller=self.cached_display,
            os_controller=self.cached_os,
        )

    def latest_dhash(self) -> Optional[int]:
        latest = self.buffer.latest()
        return latest.binding.dhash if latest is not None else None

    def has_frame_changed(self, since_dhash: Optional[int], *, threshold: Optional[int] = None) -> bool:
        """Return True if the latest buffered frame differs from `since_dhash` by >= threshold bits."""
        latest = self.buffer.latest()
        if latest is None:
            return False
        if since_dhash is None:
            return True
        from friday_harness.perception import hamming_distance

        min_bits = self.buffer._hash_threshold if threshold is None else max(0, int(threshold))
        return hamming_distance(latest.binding.dhash, since_dhash) >= min_bits

    @property
    def binder(self) -> CoordinateBinder:
        return self.buffer.binder

    @property
    def consent_enabled(self) -> bool:
        return self._consent_enabled

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def excluded_apps(self) -> List[str]:
        with self.buffer._lock:
            return sorted(self.buffer._excluded_apps)

    def set_excluded_apps(self, apps: Iterable[str]) -> None:
        with self.buffer._lock:
            self.buffer._excluded_apps = {
                str(a).strip().lower() for a in apps if str(a).strip()
            }

    def add_excluded_app(self, app_name: str) -> None:
        self.buffer.add_excluded_app(app_name)

    def remove_excluded_app(self, app_name: str) -> None:
        self.buffer.remove_excluded_app(app_name)

    def set_consent(self, enabled: bool) -> None:
        self._consent_enabled = bool(enabled)
        if not self._consent_enabled:
            self.buffer.clear()

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def should_capture(self) -> bool:
        """
        Screen Mode captures only when user enabled screen_context consent.
        Friday Mode captures during an authorized active task or explicit consent.
        """
        if self._paused:
            return False
        if self._consent_enabled:
            return True
        if self.runtime.state.ui_mode == "friday_mode":
            # Avoid overwriting LiveActionLoop's pinned snapshot mid-inference; the loop
            # captures its own fresh frame at the start of every tick via capture_once(force=True).
            if self._active_loop_probe is not None and self._active_loop_probe():
                return False
            return any(
                t.status.value in ("running", "waiting_approval", "verifying")
                for t in self.runtime.state.tasks
            )
        return False

    async def ingest_frame(
        self,
        image: Any,
        *,
        display_id: str = "primary",
        window_id: str = "",
        app_name: str = "",
        window_title: str = "",
        dimensions: Optional[Tuple[int, int]] = None,
        scale: float = 1.0,
        origin: Tuple[int, int] = (0, 0),
        cursor_pos: Optional[Tuple[int, int]] = None,
        force: bool = False,
        monotonic_ns: Optional[int] = None,
    ) -> Optional[FrameBinding]:
        """
        Ingest a frame through `AdaptiveScreenBuffer` (enforcing per-app exclusions
        before hashing/buffering) and synchronize `WorldState` via runtime events.
        """
        # Detect active window/focus change before ingesting
        win_key = (str(window_id or ""), str(app_name or ""), str(window_title or ""))
        window_changed = self._last_window_key != ("", "", "") and win_key != self._last_window_key
        if window_changed:
            await self.on_window_changed(
                window_id=win_key[0],
                app_name=win_key[1],
                window_title=win_key[2],
                reason="focus_changed",
            )
        self._last_window_key = win_key

        binding = self.buffer.ingest(
            image,
            display_id=display_id,
            window_id=window_id,
            app_name=app_name,
            window_title=window_title,
            dimensions=dimensions,
            scale=scale,
            origin=origin,
            cursor_pos=cursor_pos,
            force=bool(force or window_changed),
            monotonic_ns=monotonic_ns,
        )
        if binding is None:
            if self.buffer.binder.invalidation_reason == "excluded_app_active":
                await self.on_window_changed(
                    window_id=window_id,
                    app_name="",
                    window_title="",
                    reason="excluded_app_active",
                )
            return None

        await self.runtime.emit(
            "frame.changed",
            {
                "frame_id": binding.frame_id,
                "display_id": binding.display_id,
                "window_id": binding.window_id,
                "dimensions": list(binding.dimensions),
                "scale": binding.scale,
                "origin": list(binding.origin),
                "app_name": binding.app_name,
                "window_title": binding.window_title,
            },
            source="perception",
            priority=EventPriority.BACKGROUND_TASK,
        )
        return binding

    async def on_window_changed(
        self,
        *,
        window_id: str = "",
        app_name: str = "",
        window_title: str = "",
        reason: str = "window_changed",
    ) -> None:
        """Invalidate active GUI coordinates and notify `FridayRuntime`."""
        self.buffer.binder.invalidate(reason)
        await self.runtime.emit(
            "window.changed",
            {
                "window_id": window_id,
                "app_name": app_name,
                "window_title": window_title,
                "reason": reason,
            },
            source="perception",
            priority=EventPriority.FOREGROUND_TASK,
        )

    async def capture_once(self, *, force: bool = False) -> Optional[FrameBinding]:
        """Run one capture sample via `frame_capture_fn` off the event loop."""
        if not force and not self.should_capture():
            return None
        if self._custom_capture_fn is not None and self._capture_mute_cb is not None:
            def _wrapped_capture() -> Optional[Dict[str, Any]]:
                muted = False
                try:
                    with contextlib.suppress(Exception):
                        self._capture_mute_cb(True)
                        muted = True
                    return self._custom_capture_fn()
                finally:
                    if muted:
                        with contextlib.suppress(Exception):
                            self._capture_mute_cb(False)

            sample = await asyncio.to_thread(_wrapped_capture)
        else:
            sample = await asyncio.to_thread(self._frame_capture_fn)
        if not isinstance(sample, dict) or sample.get("image") is None:
            return None
        return await self.ingest_frame(
            sample["image"],
            display_id=str(sample.get("display_id") or "primary"),
            window_id=str(sample.get("window_id") or ""),
            app_name=str(sample.get("app_name") or ""),
            window_title=str(sample.get("window_title") or ""),
            dimensions=sample.get("dimensions"),
            scale=float(sample.get("scale", 1.0) or 1.0),
            origin=tuple(sample.get("origin") or (0, 0)),
            cursor_pos=sample.get("cursor_pos"),
            force=force,
        )

    def start_loop(self) -> None:
        if self._poll_task is not None and not self._poll_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._poll_task = loop.create_task(self._poll_loop())

    async def stop_loop(self) -> None:
        if self._poll_task is not None and not self._poll_task.done():
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._poll_task
        self._poll_task = None
        self.buffer.clear()

    async def _poll_loop(self) -> None:
        interval = 1.0 / self.active_fps
        try:
            while True:
                if self.should_capture():
                    with contextlib.suppress(Exception):
                        await self.capture_once(force=False)
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            return

    def query_accessible_elements(self, query: Optional[str] = None) -> Tuple[List[AccessibleNode], str]:
        """Accessibility-first element query ahead of OCR/visual fallback."""
        nodes, backend = self.accessibility.query_elements(query=query)
        if self.runtime.telemetry_collector is not None:
            with contextlib.suppress(Exception):
                self.runtime.telemetry_collector.record_gui_action(grounded=bool(nodes))
        return nodes, backend

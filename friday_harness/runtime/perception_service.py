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


def _default_capture_frame() -> Optional[Dict[str, Any]]:
    """
    Best-effort desktop frame capture using `DisplayController`.
    Returns None in headless/unavailable environments without raising.
    """
    try:
        from friday_harness.os_control import OsController

        if OsController.is_headless():
            return None
        from friday_harness.display import DisplayController

        dc = DisplayController()
        img, meta = dc.capture(return_format="pil")
        if img is None:
            return None
        meta_dict = meta if isinstance(meta, dict) else {}
        phys_w = int(meta_dict.get("physical_width") or 0)
        phys_h = int(meta_dict.get("physical_height") or 0)
        if phys_w <= 0 or phys_h <= 0:
            phys_w, phys_h = getattr(dc, "physical_resolution", getattr(img, "size", (1920, 1080)))

        window_title = ""
        app_name = ""
        try:
            win_info = OsController().get_active_window()
            if isinstance(win_info, dict):
                raw_title = str(win_info.get("title") or "").strip()
                if raw_title and raw_title.lower() != "unknown" and "friday" not in raw_title.lower():
                    window_title = raw_title
                    # Best-effort app name from trailing " - App" / " — App" segment
                    for sep in (" — ", " - ", " – "):
                        if sep in raw_title:
                            app_name = raw_title.rsplit(sep, 1)[-1].strip()
                            break
                    if not app_name:
                        app_name = raw_title[:48]
        except Exception:
            logger.debug("Active window lookup failed during frame capture", exc_info=True)

        return {
            "image": img,
            "display_id": "primary",
            "window_id": "",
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
        self._frame_capture_fn = frame_capture_fn or _default_capture_frame
        self._consent_enabled: bool = False
        self._paused: bool = False
        self._poll_task: Optional[asyncio.Task[Any]] = None
        self._last_window_key: Tuple[str, str, str] = ("", "", "")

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

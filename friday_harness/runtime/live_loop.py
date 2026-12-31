"""
Persistent Async Runtime — Friday Mode LiveActionLoop
=====================================================
Dedicated Skydive-style sensory-motor loop for Friday Mode (`friday_mode`).

Runs in an isolated rolling context (`LiveMotorContextBuilder`) with:
- Zero `<think>` tokens and mutually-exclusive GBNF (`root ::= (tool-call | plain-text)`)
- Static system prefix (`FRIDAY_MODE_SYSTEM_PROMPT` + 7 tool schemas) for KV /
  `ShortConv` prefix-cache hits across every tick
- Pinned `BoundFrameSnapshot` captured **before** inference (prevents stale-frame
  spoofing when background perception captures a newer frame mid-generation)
- Delta visual continuity (`prev_image_base64` + `ui_changed` + `delta_summary`)
- Safe micro-batches (`max_actions_per_tick=3`) with strict pre-step stop,
  override, steering, and frame/window validity checks between every step
- Live steering inbox (`steer(...)`) so mid-task voice/text redirects the active
  loop immediately with `[INTERRUPTED]` / `[USER_UPDATE]` instead of blocking
  behind a global turn lock
- Adaptive post-action visual settle waking immediately on `dHash` change
- Direct `plain-text` replies routed by System 0 to native 24 kHz Omni voice
  (`output_mode="voice"`) or stacked dark OLED bubbles (`output_mode="text"`),
  with `output_mode` kept completely outside the model's context window.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

from friday_bridge.omni_adapter import OmniChunk
from friday_harness.perception import hamming_distance
from friday_harness.safety import redact_secrets

from .context import LiveMotorContextBuilder
from .events import EventPriority
from .policy import COORDINATE_GUI_TOOLS, PolicyDecision, RiskClass, scale_coordinate_args
from .runtime import FridayRuntime
from .tools import (
    ParsedToolCall,
    ToolExecutionResult,
    ToolExecutor,
    parse_tool_calls,
)
from .turns import TurnRunResult, TurnStepRecord

logger = logging.getLogger("FridayLiveActionLoop")

_MIDSTREAM_FUNC_RE = re.compile(r"<function\s*=\s*([A-Za-z0-9_.:-]+)\s*>", re.IGNORECASE)


@dataclass(frozen=True)
class BoundFrameSnapshot:
    """Immutable frame binding pinned *before* inference starts."""

    frame_id: str = ""
    window_id: str = ""
    app_name: str = ""
    window_title: str = ""
    dimensions: Tuple[int, int] = (1920, 1080)
    origin: Tuple[int, int] = (0, 0)
    coordinates_valid: bool = False
    dhash: Optional[int] = None
    image_path: Optional[str] = None
    image_base64: Optional[str] = None

    def to_state_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "window_id": self.window_id,
            "app_name": self.app_name,
            "window_title": self.window_title,
            "dimensions": list(self.dimensions),
            "origin": list(self.origin),
            "coordinates_valid": self.coordinates_valid,
        }


@dataclass(frozen=True)
class SteeringMessage:
    """Live mid-task user redirection injected into the active Friday Mode loop."""

    text: str = ""
    audio_16k_pcm: Optional[bytes] = None
    interrupt: bool = True
    monotonic_ns: int = 0


def _split_response_bubbles(text: str) -> List[str]:
    """Split a concise Friday Mode reply into stacked OLED bubble segments."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    parts = [seg.strip() for seg in re.split(r"\n\s*\n", cleaned) if seg.strip()]
    return parts or [cleaned]


def _format_action_brief(call: ParsedToolCall, ok: bool, detail: str = "") -> str:
    args_str = ", ".join(f"{k}={v!r}" for k, v in list(call.args.items())[:3])
    status = "ok" if ok else f"err({detail[:40]})"
    return f"{call.tool}({args_str}) -> {status}"


def _make_diff_thumbnail(image: Any, size: int = 64) -> Optional[Any]:
    """Build a tiny grayscale numpy array (~4 KB) for fast change-bbox detection."""
    if image is None or not hasattr(image, "convert") or not hasattr(image, "resize"):
        return None
    try:
        import numpy as np

        gray = image.convert("L").resize((size, size))
        return np.asarray(gray, dtype=np.int16)
    except Exception:
        return None


def _compute_diff_bbox_norm(
    prev_thumb: Any,
    curr_thumb: Any,
    *,
    pixel_threshold: int = 18,
    min_changed_pixels: int = 6,
) -> Optional[Tuple[int, int, int, int]]:
    """Return normalized (x1, y1, x2, y2) in 0-1000 of the changed UI region, or None."""
    if prev_thumb is None or curr_thumb is None:
        return None
    try:
        import numpy as np

        if prev_thumb.shape != curr_thumb.shape:
            return None
        diff = np.abs(curr_thumb - prev_thumb)
        ys, xs = np.nonzero(diff >= pixel_threshold)
        if xs.size < min_changed_pixels:
            return None
        h, w = diff.shape
        x1 = int(round(int(xs.min()) * 1000.0 / max(1, w - 1)))
        y1 = int(round(int(ys.min()) * 1000.0 / max(1, h - 1)))
        x2 = int(round(int(xs.max()) * 1000.0 / max(1, w - 1)))
        y2 = int(round(int(ys.max()) * 1000.0 / max(1, h - 1)))
        return (x1, y1, x2, y2)
    except Exception:
        return None


def _encode_frame_image_base64(image: Any, max_dimension: int = 1024, quality: int = 82) -> Optional[str]:
    """Encode a volatile PIL Image or JPEG/PNG bytes frame to base64 JPEG for vision inference."""
    if image is None:
        return None
    if isinstance(image, (bytes, bytearray)):
        return base64.b64encode(bytes(image)).decode("ascii")
    if hasattr(image, "save"):
        try:
            work = image
            if getattr(work, "mode", None) != "RGB" and hasattr(work, "convert"):
                work = work.convert("RGB")
            size = getattr(work, "size", None)
            if isinstance(size, (tuple, list)) and len(size) == 2:
                w, h = int(size[0]), int(size[1])
                longest = max(w, h)
                if longest > max_dimension and longest > 0:
                    scale = max_dimension / float(longest)
                    nw = max(2, int(round(w * scale)) & ~1)
                    nh = max(2, int(round(h * scale)) & ~1)
                    work = work.resize((nw, nh))
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=quality)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            logger.debug("Failed to encode live frame to base64", exc_info=True)
    return None


class LiveActionLoop:
    """
    Isolated, steerable sensory-motor action loop for Friday Mode (`friday_mode`).

    Does NOT inherit Docked Mode chat history or backend/MCP tool schemas.
    """

    DEFAULT_MAX_TICKS = 20
    DEFAULT_MAX_RETRIES = 2
    DEFAULT_MAX_ACTIONS_PER_TICK = 3
    DEFAULT_ULTRAFAST_ACTIONS_PER_TICK = 4
    DEFAULT_DEADLINE_SEC = 120.0
    DEFAULT_MAX_NEW_TOKENS = 224
    DEFAULT_DELTA_MAX_DIM = 320

    def __init__(
        self,
        *,
        runtime: FridayRuntime,
        context_builder: LiveMotorContextBuilder,
        tool_executor: ToolExecutor,
        perception: Optional[Any] = None,
        max_ticks: int = DEFAULT_MAX_TICKS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_actions_per_tick: int = DEFAULT_MAX_ACTIONS_PER_TICK,
        deadline_sec: float = DEFAULT_DEADLINE_SEC,
        post_action_settle_min_sec: float = 0.04,
        post_action_settle_sec: float = 0.25,
        settle_poll_sec: float = 0.03,
        enable_delta_frames: Any = "auto",
        enable_accessibility_hints: bool = True,
        include_episodic_memory: bool = True,
        max_no_progress_ticks: int = 3,
        persist_episodic_outcomes: bool = True,
        motor_profile: str = "standard",
        atomic_coord_batch: bool = False,
        docked_delegate_cb: Optional[Callable[[str, bool], Any]] = None,
        cancel_cb: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.runtime = runtime
        self.context_builder = context_builder
        self.tool_executor = tool_executor
        self.perception = perception
        self.max_ticks = max(1, int(max_ticks))
        self.max_retries = max(0, int(max_retries))
        self.motor_profile = "ultrafast" if str(motor_profile or "").lower() == "ultrafast" else "standard"
        self.atomic_coord_batch = bool(atomic_coord_batch) or (self.motor_profile == "ultrafast")
        eff_batch = max_actions_per_tick
        if self.motor_profile == "ultrafast" and max_actions_per_tick == self.DEFAULT_MAX_ACTIONS_PER_TICK:
            eff_batch = self.DEFAULT_ULTRAFAST_ACTIONS_PER_TICK
        self.max_actions_per_tick = max(1, min(5, int(eff_batch)))
        if hasattr(self.context_builder, "max_actions_per_tick"):
            self.context_builder.max_actions_per_tick = self.max_actions_per_tick
        self.deadline_sec = max(1.0, float(deadline_sec))
        self.post_action_settle_min_sec = 0.01 if self.motor_profile == "ultrafast" else max(0.0, float(post_action_settle_min_sec))
        self.post_action_settle_sec = (
            0.05
            if self.motor_profile == "ultrafast"
            else max(self.post_action_settle_min_sec, float(post_action_settle_sec))
        )
        self.settle_poll_sec = 0.01 if self.motor_profile == "ultrafast" else max(0.01, float(settle_poll_sec))
        self.enable_delta_frames = enable_delta_frames
        self.enable_accessibility_hints = False if self.motor_profile == "ultrafast" else bool(enable_accessibility_hints)
        self.include_episodic_memory = bool(include_episodic_memory)
        self.max_no_progress_ticks = max(2, int(max_no_progress_ticks))
        self.persist_episodic_outcomes = bool(persist_episodic_outcomes)
        self._docked_delegate_cb = docked_delegate_cb
        self._cancel_cb = cancel_cb

        self._recent_actions: Deque[str] = deque(maxlen=max(1, context_builder.max_recent_actions))
        max_turns = max(1, getattr(context_builder, "max_session_turns", 6))
        self._session_turns: Deque[Tuple[str, str]] = deque(maxlen=max_turns)
        self._steering_queue: Deque[SteeringMessage] = deque(maxlen=16)
        self._encoded_cache: Dict[str, Tuple[str, Optional[str]]] = {}  # frame_id -> (full_b64, delta_b64)
        self._thumb_cache: Dict[str, Any] = {}  # frame_id -> 64x64 grayscale ndarray
        self._image_cache: Dict[str, Any] = {}  # frame_id -> volatile PIL image (for lazy delta JPEG)
        self._prev_snapshot: Optional[BoundFrameSnapshot] = None
        self._runtime_loop: Optional[asyncio.AbstractEventLoop] = None
        self._active: bool = False
        self._motor_active: bool = False
        self._interrupt_requested: bool = False
        self.last_settle_ms: float = 0.0
        self.last_steering_pivots: int = 0

    def set_cancel_callback(self, cb: Optional[Callable[[], Any]]) -> None:
        self._cancel_cb = cb

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def has_motor_activity(self) -> bool:
        """True only while a Friday Mode turn is actively driving desktop I/O."""
        return self._active and self._motor_active

    @property
    def recent_actions(self) -> List[str]:
        return list(self._recent_actions)

    @property
    def session_turns(self) -> List[Tuple[str, str]]:
        return list(self._session_turns)

    def reset_session(self) -> None:
        """Clear rolling motor & dialogue state when entering/exiting a Friday Mode session."""
        self._recent_actions.clear()
        self._session_turns.clear()
        self._steering_queue.clear()
        self._encoded_cache.clear()
        self._thumb_cache.clear()
        self._image_cache.clear()
        self._prev_snapshot = None
        self._motor_active = False
        self._interrupt_requested = False

    def _retrieve_friday_episodic_refs(self, query: str) -> List[Any]:
        """Retrieve strictly Friday Mode-scoped verified episodic records (never Docked history)."""
        if not self.include_episodic_memory or not query.strip():
            return []
        try:
            hits = self.runtime.memory.search(query, tiers=["episodic"], limit=6)
        except Exception:
            return []
        scoped = [
            rec
            for rec in hits
            if getattr(rec, "status", "") == "verified"
            and getattr(rec, "provenance", "") == "observed_result"
            and str(getattr(rec, "content", "") or "").startswith("FridayMode:")
            and "Actions:" in str(getattr(rec, "content", "") or "")
        ]
        return scoped[:2]

    def steer(
        self,
        *,
        text: str = "",
        audio_16k_pcm: Optional[bytes] = None,
        interrupt: bool = True,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> bool:
        """
        Thread-safe live mid-task steering injection. Works identically whether
        called from the service asyncio loop, the Qt main thread, or an audio thread.
        """
        clean = str(text or "").strip()
        if not clean and not audio_16k_pcm:
            return False
        self._steering_queue.append(
            SteeringMessage(
                text=clean,
                audio_16k_pcm=audio_16k_pcm,
                interrupt=bool(interrupt),
                monotonic_ns=time.monotonic_ns(),
            )
        )
        if interrupt:
            self._interrupt_requested = True
            sess = self.runtime.session
            if sess is not None and not sess.closed:
                # Immediately trip abort flag & socket close synchronously (<1 ms) from ANY thread.
                sess._abort_event.set()
                if self._cancel_cb is not None:
                    with contextlib.suppress(Exception):
                        self._cancel_cb()
                target_loop = loop or self._runtime_loop
                if target_loop is None:
                    with contextlib.suppress(RuntimeError):
                        target_loop = asyncio.get_running_loop()
                if target_loop is not None and not target_loop.is_closed():
                    running_here = None
                    with contextlib.suppress(RuntimeError):
                        running_here = asyncio.get_running_loop()
                    if running_here is target_loop:
                        target_loop.create_task(self.runtime.adapter.cancel(sess))
                    else:
                        with contextlib.suppress(Exception):
                            asyncio.run_coroutine_threadsafe(
                                self.runtime.adapter.cancel(sess), target_loop
                            )
        return self._active

    def _drain_steering(self) -> Tuple[List[str], Optional[bytes], bool]:
        texts: List[str] = []
        audio: Optional[bytes] = None
        had_interrupt = False
        while self._steering_queue:
            msg = self._steering_queue.popleft()
            if msg.text:
                texts.append(msg.text)
            if msg.audio_16k_pcm:
                audio = msg.audio_16k_pcm
            if msg.interrupt:
                had_interrupt = True
        self._interrupt_requested = False
        return texts, audio, had_interrupt

    def _should_abort_now(self) -> bool:
        em = bool(self.runtime.state.emergency_stopped)
        sched = bool(self.runtime.scheduler.is_stopped)
        ov = bool(self.runtime.state.user.override)
        if em or sched or ov:
            logger.info(
                "FridayMode abort latch observed: emergency_stopped=%s scheduler_stopped=%s user_override=%s",
                em,
                sched,
                ov,
            )
            return True
        return False

    def _cache_encoded_frame(self, frame_id: str, full_b64: Optional[str], delta_b64: Optional[str]) -> None:
        if not frame_id or not full_b64:
            return
        if len(self._encoded_cache) >= 4:
            self._encoded_cache.pop(next(iter(self._encoded_cache)), None)
        self._encoded_cache[frame_id] = (full_b64, delta_b64)

    async def _acquire_tick_snapshot(
        self,
        *,
        tick_idx: int,
        explicit_path: Optional[str],
        explicit_b64: Optional[str],
        prev_dhash: Optional[int],
    ) -> BoundFrameSnapshot:
        """
        Capture/bind a fresh desktop frame and return an immutable
        `BoundFrameSnapshot` pinned **before** inference starts.
        """
        env = self.runtime.state.environment
        dims = tuple(env.dimensions) if isinstance(env.dimensions, (tuple, list)) and len(env.dimensions) == 2 else (1920, 1080)
        origin = tuple(env.origin) if isinstance(env.origin, (tuple, list)) and len(env.origin) == 2 else (0, 0)

        if tick_idx == 1 and (explicit_path or explicit_b64):
            return BoundFrameSnapshot(
                frame_id=str(env.frame_id or ""),
                window_id=str(env.window_id or ""),
                app_name=str(env.app_name or ""),
                window_title=str(env.window_title or ""),
                dimensions=(int(dims[0]), int(dims[1])),
                origin=(int(origin[0]), int(origin[1])),
                coordinates_valid=bool(env.coordinates_valid),
                dhash=self.perception.latest_dhash() if (self.perception is not None and hasattr(self.perception, "latest_dhash")) else None,
                image_path=explicit_path,
                image_base64=explicit_b64,
            )

        if self.perception is None:
            return BoundFrameSnapshot(
                frame_id=str(env.frame_id or ""),
                window_id=str(env.window_id or ""),
                app_name=str(env.app_name or ""),
                window_title=str(env.window_title or ""),
                dimensions=(int(dims[0]), int(dims[1])),
                origin=(int(origin[0]), int(origin[1])),
                coordinates_valid=bool(env.coordinates_valid),
            )

        try:
            if tick_idx > 1:
                await self._wait_for_visual_settle(prev_dhash)
                await self.perception.capture_once(force=True)
            else:
                if not env.coordinates_valid or self.perception.buffer.latest() is None:
                    await self.perception.capture_once(force=True)

            buffered = self.perception.buffer.latest()
            if buffered is not None:
                b = buffered.binding
                cached = self._encoded_cache.get(b.frame_id)
                if cached is not None:
                    full_b64 = cached[0]
                elif buffered.image is not None:
                    full_b64 = await asyncio.to_thread(_encode_frame_image_base64, buffered.image, 1024, 82)
                    # Store lightweight 64x64 thumbnail + raw image ref for lazy delta encoding
                    # instead of double-JPEG-encoding every frame unconditionally.
                    thumb = await asyncio.to_thread(_make_diff_thumbnail, buffered.image, 64)
                    if len(self._thumb_cache) >= 4:
                        self._thumb_cache.pop(next(iter(self._thumb_cache)), None)
                    if len(self._image_cache) >= 4:
                        self._image_cache.pop(next(iter(self._image_cache)), None)
                    if b.frame_id:
                        if thumb is not None:
                            self._thumb_cache[b.frame_id] = thumb
                        self._image_cache[b.frame_id] = buffered.image
                    self._cache_encoded_frame(b.frame_id, full_b64, None)
                else:
                    full_b64 = None
                return BoundFrameSnapshot(
                    frame_id=str(b.frame_id),
                    window_id=str(b.window_id),
                    app_name=str(b.app_name),
                    window_title=str(b.window_title),
                    dimensions=(int(b.dimensions[0]), int(b.dimensions[1])),
                    origin=(int(b.origin[0]), int(b.origin[1])),
                    coordinates_valid=True,
                    dhash=b.dhash,
                    image_base64=full_b64,
                )
        except Exception:
            logger.debug("LiveActionLoop tick %d frame acquisition failed", tick_idx, exc_info=True)

        env = self.runtime.state.environment
        dims = tuple(env.dimensions) if isinstance(env.dimensions, (tuple, list)) and len(env.dimensions) == 2 else (1920, 1080)
        origin = tuple(env.origin) if isinstance(env.origin, (tuple, list)) and len(env.origin) == 2 else (0, 0)
        return BoundFrameSnapshot(
            frame_id=str(env.frame_id or ""),
            window_id=str(env.window_id or ""),
            app_name=str(env.app_name or ""),
            window_title=str(env.window_title or ""),
            dimensions=(int(dims[0]), int(dims[1])),
            origin=(int(origin[0]), int(origin[1])),
            coordinates_valid=bool(env.coordinates_valid),
        )

    async def _wait_for_visual_settle(self, prev_dhash: Optional[int]) -> None:
        """
        Adaptive settle after an action: sleeps at least `post_action_settle_min_sec`,
        then wakes as soon as a visual dHash change appears or `post_action_settle_sec`
        elapses (or immediately on stop/override/steering).
        """
        start_ns = time.monotonic_ns()
        max_ns = int(self.post_action_settle_sec * 1_000_000_000)
        min_ns = int(self.post_action_settle_min_sec * 1_000_000_000)
        if max_ns <= 0:
            self.last_settle_ms = 0.0
            return

        while True:
            if self._should_abort_now() or self._interrupt_requested:
                break
            elapsed_ns = time.monotonic_ns() - start_ns
            if elapsed_ns >= max_ns:
                break
            if (
                elapsed_ns >= min_ns
                and prev_dhash is not None
                and self.perception is not None
                and hasattr(self.perception, "has_frame_changed")
            ):
                if self.perception.has_frame_changed(prev_dhash):
                    break
            remaining = (max_ns - elapsed_ns) / 1_000_000_000.0
            await asyncio.sleep(min(self.settle_poll_sec, max(0.005, remaining)))

        self.last_settle_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0

    async def _interruptible_sleep(
        self,
        seconds: float,
        *,
        until: str = "timeout",
        prev_dhash: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Sleep up to `seconds`, waking on stop/override/steering or event trigger (`change`/`speech`)."""
        remaining = max(0.0, float(seconds))
        mode = str(until or "timeout").strip().lower()
        while remaining > 0.0:
            if self._should_abort_now() or self._interrupt_requested or self._steering_queue:
                return True, "interrupted"
            if mode == "speech" and bool(self.runtime.state.user.speaking):
                return False, "speech"
            if (
                mode == "change"
                and prev_dhash is not None
                and self.perception is not None
                and hasattr(self.perception, "has_frame_changed")
                and self.perception.has_frame_changed(prev_dhash)
            ):
                return False, "change"
            step = min(0.025, remaining)
            await asyncio.sleep(step)
            remaining -= step
        return False, "timeout"

    async def _query_accessibility_hint(self) -> str:
        """Time-bounded (<= 25 ms) focused element hint from AccessibilityProvider."""
        if not self.enable_accessibility_hints or self.perception is None:
            return ""
        acc = getattr(self.perception, "accessibility", None)
        if acc is None or not hasattr(acc, "query_elements"):
            return ""
        # Skip expensive external queries when default provider has no custom hook in headless mode.
        try:
            nodes, _backend = await asyncio.wait_for(
                asyncio.to_thread(acc.query_elements),
                timeout=0.025,
            )
            if not nodes:
                return ""
            focused = next((n for n in nodes if getattr(n, "focused", False)), None)
            if focused is not None:
                return f"{focused.role}: {focused.name}"[:120]
            return f"{len(nodes)} elements visible"
        except Exception:
            return ""

    @staticmethod
    def _bind_frame_args(call: ParsedToolCall, snapshot: BoundFrameSnapshot) -> Dict[str, Any]:
        """
        Inject the **pinned** pre-inference `(frame_id, window_id)` for coordinate
        tools so `PolicyBroker` / `CoordinateBinder` genuinely catch stale frames.
        """
        args = dict(call.args)
        if call.tool not in COORDINATE_GUI_TOOLS:
            return args
        if "frame_id" not in args and snapshot.frame_id:
            args["frame_id"] = snapshot.frame_id
        if "window_id" not in args and snapshot.window_id:
            args["window_id"] = snapshot.window_id
        return args

    async def _compute_delta_info(
        self,
        snapshot: BoundFrameSnapshot,
        *,
        prior_action_was_mutating: bool = False,
    ) -> Tuple[Optional[bool], str, Optional[str]]:
        prev = self._prev_snapshot
        if prev is None:
            return None, "", None
        ui_changed: Optional[bool] = None
        delta_summary = ""
        if prev.dhash is not None and snapshot.dhash is not None:
            dist = hamming_distance(prev.dhash, snapshot.dhash)
            ui_changed = dist >= 4
            delta_summary = f"dhash_diff={dist}"
            bbox = _compute_diff_bbox_norm(
                self._thumb_cache.get(prev.frame_id),
                self._thumb_cache.get(snapshot.frame_id),
            )
            if bbox is not None:
                delta_summary += f" region={bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"
            if prev.window_title and snapshot.window_title and prev.window_title != snapshot.window_title:
                delta_summary += " window_switched"

        prev_b64: Optional[str] = None
        mode = self.enable_delta_frames
        want_second_image = False
        if mode is True or str(mode).lower() == "always":
            want_second_image = True
        elif str(mode).lower() == "auto":
            # On iGPU, only pay second-image vision prefill when an actual action changed the UI!
            want_second_image = bool(prior_action_was_mutating and ui_changed)

        if want_second_image and prev.frame_id and prev.frame_id != snapshot.frame_id:
            cached = self._encoded_cache.get(prev.frame_id)
            if cached is not None and cached[1]:
                prev_b64 = cached[1]
            else:
                prev_img = self._image_cache.get(prev.frame_id)
                if prev_img is not None:
                    prev_b64 = await asyncio.to_thread(
                        _encode_frame_image_base64, prev_img, self.DEFAULT_DELTA_MAX_DIM, 65
                    )
                    if cached is not None and prev_b64:
                        self._encoded_cache[prev.frame_id] = (cached[0], prev_b64)
                elif cached is not None:
                    prev_b64 = cached[0]
                elif prev.image_base64:
                    prev_b64 = prev.image_base64
        return ui_changed, delta_summary, prev_b64

    async def run(
        self,
        *,
        task_id: str,
        text: str = "",
        audio_16k_pcm: Optional[bytes] = None,
        audio_path: Optional[str] = None,
        image_path: Optional[str] = None,
        image_base64: Optional[str] = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        request_speech_out: bool = True,
        output_mode: str = "voice",
        metadata: Optional[Dict[str, Any]] = None,
        on_token: Optional[Callable[[str], Any]] = None,
        on_audio: Optional[Callable[[bytes, Dict[str, Any]], Any]] = None,
        on_tool_intent: Optional[Callable[[str], Any]] = None,
        on_highlight: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_draw_overlay: Optional[Callable[[Dict[str, Any]], Any]] = None,
        on_response: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> TurnRunResult:
        started_ns = time.monotonic_ns()
        prev_tick_ns: Optional[int] = None
        pending_inspect_crop_b64: Optional[str] = None
        pending_inspect_crop_bounds: Optional[Tuple[int, int, int, int]] = None
        deadline_ns = started_ns + int(self.deadline_sec * 1_000_000_000)
        resolved_output_mode = "text" if str(output_mode).strip().lower() == "text" else "voice"
        effective_speech_out = bool(request_speech_out) and (resolved_output_mode == "voice")

        all_chunks: List[OmniChunk] = []
        all_audio: List[bytes] = []
        steps: List[TurnStepRecord] = []
        all_tool_results: List[ToolExecutionResult] = []
        last_meta: Dict[str, Any] = dict(metadata or {})

        active_text = str(text or "").strip()
        pending_updates: List[str] = []
        pending_audio: Optional[bytes] = audio_16k_pcm
        pending_interrupted = False
        unhandled_updates = False

        retries_used = 0
        no_progress_streak = 0
        last_action_sig = ""
        final_text = ""
        status = "completed"
        error_message = ""
        cancelled = False

        self._active = True
        self._motor_active = False
        self._interrupt_requested = False
        with contextlib.suppress(RuntimeError):
            self._runtime_loop = asyncio.get_running_loop()
        try:
            for tick_idx in range(1, self.max_ticks + 1):
                if time.monotonic_ns() > deadline_ns:
                    status = "failed"
                    error_message = f"Friday Mode tick loop exceeded deadline ({self.deadline_sec:.0f}s)."
                    break

                if self._should_abort_now():
                    cancelled = True
                    status = "cancelled"
                    break

                # Drain any mid-task steering messages before capturing/thinking.
                upd_texts, upd_audio, upd_int = self._drain_steering()
                if upd_texts:
                    pending_updates.extend(upd_texts)
                    unhandled_updates = True
                    self.last_steering_pivots += 1
                    no_progress_streak = 0
                if upd_audio is not None:
                    pending_audio = upd_audio
                    unhandled_updates = True
                    no_progress_streak = 0
                if upd_int:
                    pending_interrupted = True

                prev_dhash = self._prev_snapshot.dhash if self._prev_snapshot is not None else None
                tick_t0_ns = time.monotonic_ns()
                snapshot = await self._acquire_tick_snapshot(
                    tick_idx=tick_idx,
                    explicit_path=image_path,
                    explicit_b64=image_base64,
                    prev_dhash=prev_dhash,
                )
                capture_ms = (time.monotonic_ns() - tick_t0_ns) / 1_000_000.0
                prior_mutating = bool(
                    last_action_sig
                    and not last_action_sig.startswith(("wait(", "highlight("))
                )
                ui_changed, delta_summary, prev_delta_b64 = await self._compute_delta_info(
                    snapshot, prior_action_was_mutating=prior_mutating
                )
                acc_hint = await self._query_accessibility_hint()
                memory_refs = (
                    self._retrieve_friday_episodic_refs(active_text)
                    if tick_idx == 1 and active_text
                    else []
                )

                # Track no-progress only when a non-wait action ran on the prior tick.
                if tick_idx > 1 and ui_changed is False and last_action_sig and not last_action_sig.startswith("wait("):
                    no_progress_streak += 1
                elif ui_changed is True:
                    no_progress_streak = 0

                if no_progress_streak >= self.max_no_progress_ticks and not unhandled_updates:
                    final_text = "I tried a few times, but the screen did not change. Should I try a different spot?"
                    resp_payload = {
                        "task_id": task_id,
                        "text": final_text,
                        "bubbles": _split_response_bubbles(final_text),
                        "output_mode": resolved_output_mode,
                        "no_progress": True,
                    }
                    if on_response is not None:
                        with contextlib.suppress(Exception):
                            on_response(resp_payload)
                    with contextlib.suppress(Exception):
                        await self.runtime.emit(
                            "friday.response",
                            resp_payload,
                            source="live_loop",
                            priority=EventPriority.LIVE_CONVERSATION,
                            task_id=task_id,
                        )
                    break

                user_speaking = bool(self.runtime.state.user.speaking)
                session_turns_snapshot = list(self._session_turns)
                now_ns = time.monotonic_ns()
                ts_ms = int((now_ns - started_ns) // 1_000_000)
                dt_ms = int((now_ns - prev_tick_ns) // 1_000_000) if prev_tick_ns is not None else 0
                prev_tick_ns = now_ns
                logger.info(
                    "FridayMode tick=%d task=%s frame=%s win=%s coords_valid=%s has_image=%s has_delta=%s session_turns=%d mem_refs=%d updates=%d capture_ms=%.0f",
                    tick_idx,
                    task_id,
                    snapshot.frame_id or "none",
                    snapshot.window_id or "none",
                    snapshot.coordinates_valid,
                    bool(snapshot.image_base64 or snapshot.image_path),
                    bool(prev_delta_b64),
                    len(session_turns_snapshot),
                    len(memory_refs),
                    len(pending_updates),
                    capture_ms,
                )
                inputs = self.context_builder.build(
                    text=active_text,
                    recent_actions=list(self._recent_actions),
                    session_turns=session_turns_snapshot,
                    memory_refs=memory_refs,
                    frame=snapshot.to_state_dict(),
                    user_speaking=user_speaking,
                    interrupted=pending_interrupted,
                    user_updates=pending_updates,
                    ui_changed=ui_changed,
                    delta_summary=delta_summary,
                    accessibility_hint=acc_hint,
                    ts_ms=ts_ms,
                    dt_ms=dt_ms,
                    motor_profile=self.motor_profile,
                    audio_16k_pcm=pending_audio,
                    audio_path=audio_path if tick_idx == 1 else None,
                    image_path=snapshot.image_path,
                    image_base64=snapshot.image_base64,
                    prev_image_base64=prev_delta_b64,
                    inspect_crop_base64=pending_inspect_crop_b64,
                    inspect_crop_bounds=pending_inspect_crop_bounds,
                    max_new_tokens=min(max(32, int(max_new_tokens)), 384),
                    request_speech_out=effective_speech_out,
                    metadata={**last_meta, "tick": tick_idx, "ui_mode": "friday_mode"},
                )
                pending_inspect_crop_b64 = None
                pending_inspect_crop_bounds = None
                last_meta = dict(inputs.metadata or {})
                # Clear one-shot audio, interrupt, and steering-guard flags after attaching to this tick.
                # Keep `pending_updates` for turn context and final session history recording.
                pending_audio = None
                pending_interrupted = False
                unhandled_updates = False

                step_tokens: List[str] = []
                step_done_text = ""
                step_error = ""
                step_cancelled = False
                intent_emitted = False
                gen_t0_ns = time.monotonic_ns()
                first_tok_ms: Optional[float] = None

                async def _on_chunk(chunk: OmniChunk) -> None:
                    nonlocal step_done_text, step_error, step_cancelled, intent_emitted, first_tok_ms
                    if chunk.kind == "text":
                        if chunk.text:
                            if first_tok_ms is None:
                                first_tok_ms = (time.monotonic_ns() - gen_t0_ns) / 1_000_000.0
                            step_tokens.append(chunk.text)
                            if not intent_emitted:
                                joined = "".join(step_tokens)
                                m = _MIDSTREAM_FUNC_RE.search(joined)
                                if m:
                                    intent_emitted = True
                                    tool_name = m.group(1).strip()
                                    if on_tool_intent is not None:
                                        with contextlib.suppress(Exception):
                                            on_tool_intent(tool_name)
                                    with contextlib.suppress(Exception):
                                        await self.runtime.emit(
                                            "tool.intent_started",
                                            {"task_id": task_id, "tool": tool_name, "tick": tick_idx},
                                            source="live_loop",
                                            priority=EventPriority.LIVE_CONVERSATION,
                                            task_id=task_id,
                                        )
                            if on_token is not None:
                                on_token(chunk.text)
                    elif chunk.kind == "done":
                        step_done_text = chunk.text or step_done_text
                        cache_n = (chunk.metadata or {}).get("cache_n")
                        if cache_n is not None:
                            last_meta["cache_n"] = cache_n
                    elif chunk.kind == "audio_24k":
                        if chunk.audio_24k_pcm:
                            all_audio.append(chunk.audio_24k_pcm)
                            if on_audio is not None:
                                on_audio(chunk.audio_24k_pcm, dict(chunk.metadata or {}))
                    elif chunk.kind == "cancelled":
                        step_cancelled = True
                    elif chunk.kind == "error":
                        step_error = chunk.text or "Generation failed."

                try:
                    step_chunks = await self.runtime.run_turn(inputs, on_chunk=_on_chunk)
                    all_chunks.extend(step_chunks)
                except asyncio.CancelledError:
                    cancelled = True
                    status = "cancelled"
                    raise
                except Exception as exc:
                    error_message = str(exc)
                    status = "failed"
                    logger.exception("LiveActionLoop tick %d failed", tick_idx)
                    break
                gen_ms = (time.monotonic_ns() - gen_t0_ns) / 1_000_000.0
                logger.info(
                    "FridayMode tick=%d task=%s gen_done ttft_ms=%.0f gen_ms=%.0f cache_n=%s cancelled=%s steering_q=%d",
                    tick_idx,
                    task_id,
                    first_tok_ms if first_tok_ms is not None else -1.0,
                    gen_ms,
                    last_meta.get("cache_n"),
                    step_cancelled,
                    len(self._steering_queue),
                )

                # Steering interrupt during generation pivots cleanly to next tick (does not cancel session).
                if self._steering_queue and not self._should_abort_now():
                    pending_interrupted = True
                    self._prev_snapshot = snapshot
                    continue

                if step_cancelled or self._should_abort_now():
                    cancelled = True
                    status = "cancelled"
                    break

                if step_error:
                    error_message = step_error
                    status = "failed"
                    break

                raw_output = "".join(step_tokens) if step_tokens else step_done_text
                parsed_calls = parse_tool_calls(raw_output)
                step_rec = TurnStepRecord(
                    step_index=tick_idx,
                    raw_model_text=raw_output,
                    tool_calls=parsed_calls,
                )
                steps.append(step_rec)
                self._prev_snapshot = snapshot

                # Direct plain-text reply (non-tool branch of `root ::= (tool-call | plain-text)`):
                if not parsed_calls:
                    final_text = raw_output.strip()
                    logger.info(
                        "FridayMode tick=%d task=%s reply=%r",
                        tick_idx,
                        task_id,
                        final_text[:160],
                    )
                    if final_text:
                        resp_payload = {
                            "task_id": task_id,
                            "text": final_text,
                            "bubbles": _split_response_bubbles(final_text),
                            "output_mode": resolved_output_mode,
                        }
                        if on_response is not None:
                            with contextlib.suppress(Exception):
                                on_response(resp_payload)
                        with contextlib.suppress(Exception):
                            await self.runtime.emit(
                                "friday.response",
                                resp_payload,
                                source="live_loop",
                                priority=EventPriority.LIVE_CONVERSATION,
                                task_id=task_id,
                            )
                    if self._steering_queue and not self._should_abort_now():
                        pending_interrupted = True
                        continue
                    break

                # Execute safe micro-batch (up to `max_actions_per_tick`) with strict
                # pre-step cancellation, override, steering, and coordinate freshness checks.
                batch = parsed_calls[: self.max_actions_per_tick]
                coord_action_executed = False
                should_break_turn = False
                pivoted_mid_batch = False

                for batch_idx, call in enumerate(batch):
                    if self._should_abort_now():
                        cancelled = True
                        status = "cancelled"
                        should_break_turn = True
                        break
                    if self._steering_queue:
                        pending_interrupted = True
                        pivoted_mid_batch = True
                        break

                    if call.tool == "wait":
                        seconds = call.args.get("seconds", 0.5)
                        until = str(call.args.get("until", "timeout") or "timeout")
                        try:
                            delay = min(max(0.0, float(seconds)), 10.0 if until != "timeout" else 2.0)
                        except (TypeError, ValueError):
                            delay = 0.5
                        logger.info("FridayMode tick=%d task=%s tool=wait seconds=%.2f until=%s", tick_idx, task_id, delay, until)
                        last_action_sig = _format_action_brief(call, True)
                        self._recent_actions.append(last_action_sig)
                        waited_interrupted, wake_reason = await self._interruptible_sleep(
                            delay, until=until, prev_dhash=snapshot.dhash
                        )
                        if waited_interrupted and self._should_abort_now():
                            cancelled = True
                            status = "cancelled"
                            should_break_turn = True
                        elif waited_interrupted and self._steering_queue:
                            pending_interrupted = True
                            pivoted_mid_batch = True
                        last_meta["last_wait_wake"] = wake_reason
                        break

                    if call.tool == "inspect_region":
                        rx = int(call.args.get("x", 500) or 500)
                        ry = int(call.args.get("y", 500) or 500)
                        rad = max(40, min(400, int(call.args.get("radius", 160) or 160)))
                        raw_img = self._image_cache.get(snapshot.frame_id)
                        crop_b64: Optional[str] = None
                        bounds = (max(0, rx - rad), max(0, ry - rad), min(1000, rx + rad), min(1000, ry + rad))
                        disp = getattr(self.tool_executor.computer, "display", None)
                        if disp is not None and hasattr(disp, "capture_region"):
                            crop_b64, bounds = await asyncio.to_thread(
                                disp.capture_region, rx, ry, rad, raw_image=raw_img, return_format="base64"
                            )
                        pending_inspect_crop_b64 = crop_b64
                        pending_inspect_crop_bounds = bounds
                        proposal = self.tool_executor.build_proposal(
                            task_id=task_id,
                            tool="inspect_region",
                            args=dict(call.args),
                            expected_effect=f"Inspect native-res region {bounds}.",
                        )
                        res = ToolExecutionResult(
                            proposal=proposal,
                            decision=PolicyDecision(allowed=True, risk_class=RiskClass.READ_ONLY, reason="Read-only foveation crop."),
                            executed=True,
                            success=True,
                            verified=True,
                            output={"bounds": list(bounds), "has_crop": bool(crop_b64)},
                            untrusted_summary=f"Captured high-res crop for normalized region {bounds}.",
                        )
                        step_rec.tool_results.append(res)
                        all_tool_results.append(res)
                        last_action_sig = _format_action_brief(call, True)
                        self._recent_actions.append(last_action_sig)
                        break

                    if call.tool == "draw_overlay":
                        payload = {
                            "task_id": task_id,
                            "primitives": list(call.args.get("primitives") or []) if isinstance(call.args.get("primitives"), list) else [],
                            "frames": list(call.args.get("frames") or []) if isinstance(call.args.get("frames"), list) else None,
                            "fps": float(call.args.get("fps", 4.0) or 4.0),
                            "ttl_ms": int(call.args.get("ttl_ms", 3000) or 3000),
                            "clear": bool(call.args.get("clear", False)),
                        }
                        if on_draw_overlay is not None:
                            with contextlib.suppress(Exception):
                                on_draw_overlay(payload)
                        with contextlib.suppress(Exception):
                            await self.runtime.emit(
                                "hud.draw_overlay",
                                payload,
                                source="live_loop",
                                priority=EventPriority.LIVE_CONVERSATION,
                                task_id=task_id,
                            )
                        proposal = self.tool_executor.build_proposal(
                            task_id=task_id,
                            tool="draw_overlay",
                            args=dict(call.args),
                            expected_effect="Render vector overlay on HUD.",
                        )
                        res = ToolExecutionResult(
                            proposal=proposal,
                            decision=PolicyDecision(allowed=True, risk_class=RiskClass.READ_ONLY, reason="Read-only HUD overlay."),
                            executed=True,
                            success=True,
                            verified=True,
                            output=payload,
                            untrusted_summary="Rendered vector overlay on screen.",
                        )
                        step_rec.tool_results.append(res)
                        all_tool_results.append(res)
                        last_action_sig = _format_action_brief(call, True)
                        self._recent_actions.append(last_action_sig)
                        if batch_idx == len(batch) - 1 and not self._steering_queue:
                            should_break_turn = True
                        continue

                    if call.tool == "delegate_docked":
                        goal = str(call.args.get("goal") or "").strip()
                        wait_flag = bool(call.args.get("wait", False))
                        delegate_out: Dict[str, Any] = {"goal": goal, "wait": wait_flag, "dispatched": True}
                        if self._docked_delegate_cb is not None:
                            cb_res = self._docked_delegate_cb(goal, wait_flag)
                            if asyncio.iscoroutine(cb_res):
                                cb_res = await cb_res
                            delegate_out["result"] = cb_res
                        with contextlib.suppress(Exception):
                            await self.runtime.emit(
                                "friday.delegate_docked",
                                {"task_id": task_id, "goal": goal, "wait": wait_flag},
                                source="live_loop",
                                priority=EventPriority.FOREGROUND_TASK,
                                task_id=task_id,
                            )
                        proposal = self.tool_executor.build_proposal(
                            task_id=task_id,
                            tool="delegate_docked",
                            args={"goal": goal, "wait": wait_flag},
                            expected_effect=f"Delegate '{goal[:80]}' to Docked Mode.",
                        )
                        res = ToolExecutionResult(
                            proposal=proposal,
                            decision=PolicyDecision(allowed=True, risk_class=RiskClass.READ_ONLY, reason="Async Docked Mode handoff."),
                            executed=True,
                            success=bool(goal),
                            verified=bool(goal),
                            output=delegate_out,
                            untrusted_summary=f"Delegated to Docked Mode: {goal[:120]}",
                        )
                        step_rec.tool_results.append(res)
                        all_tool_results.append(res)
                        last_action_sig = _format_action_brief(call, bool(goal))
                        self._recent_actions.append(last_action_sig)
                        if not wait_flag and batch_idx == len(batch) - 1 and not self._steering_queue:
                            final_text = f"Started in background: {goal}"
                            should_break_turn = True
                        continue

                    if call.tool == "highlight":
                        raw_x = call.args.get("x")
                        raw_y = call.args.get("y")
                        if snapshot.coordinates_valid:
                            scaled_hl = scale_coordinate_args(
                                "highlight",
                                {"x": raw_x, "y": raw_y},
                                snapshot.dimensions,
                                snapshot.origin,
                            )
                            hl_x, hl_y = scaled_hl.get("x"), scaled_hl.get("y")
                        else:
                            hl_x, hl_y = raw_x, raw_y
                        payload = {
                            "task_id": task_id,
                            "x": hl_x,
                            "y": hl_y,
                            "label": str(call.args.get("label") or ""),
                        }
                        if snapshot.coordinates_valid:
                            payload["x_norm"] = raw_x
                            payload["y_norm"] = raw_y
                        if on_highlight is not None:
                            with contextlib.suppress(Exception):
                                on_highlight(payload)
                        with contextlib.suppress(Exception):
                            await self.runtime.emit(
                                "hud.highlight",
                                payload,
                                source="live_loop",
                                priority=EventPriority.LIVE_CONVERSATION,
                                task_id=task_id,
                            )
                        proposal = self.tool_executor.build_proposal(
                            task_id=task_id,
                            tool="highlight",
                            args=dict(call.args),
                            expected_effect=f"Highlight ({payload['x']}, {payload['y']}) on HUD overlay.",
                        )
                        decision = PolicyDecision(
                            allowed=True,
                            risk_class=RiskClass.READ_ONLY,
                            reason="Read-only HUD highlight.",
                        )
                        hl_res = ToolExecutionResult(
                            proposal=proposal,
                            decision=decision,
                            executed=True,
                            success=True,
                            verified=True,
                            output=payload,
                            untrusted_summary=f"Highlighted ({payload['x']}, {payload['y']}).",
                        )
                        step_rec.tool_results.append(hl_res)
                        all_tool_results.append(hl_res)
                        last_action_sig = _format_action_brief(call, True)
                        self._recent_actions.append(last_action_sig)
                        final_text = payload["label"] or f"Highlighted ({payload['x']}, {payload['y']})."
                        logger.info(
                            "FridayMode tick=%d task=%s tool=highlight x=%s y=%s label=%r",
                            tick_idx,
                            task_id,
                            payload["x"],
                            payload["y"],
                            payload["label"],
                        )
                        # Only exit cleanly if `highlight` was the sole/final action in this batch;
                        # if more actions follow, keep going!
                        if batch_idx == len(batch) - 1 and not self._steering_queue:
                            should_break_turn = True
                        continue

                    if call.tool in COORDINATE_GUI_TOOLS and coord_action_executed and not self.atomic_coord_batch:
                        logger.info(
                            "FridayMode tick=%d splitting micro-batch before second coordinate tool=%s to re-observe.",
                            tick_idx,
                            call.tool,
                        )
                        break

                    # Execute motor tool through shared PolicyBroker + ToolExecutor using **pinned** frame_id.
                    # Keep `_motor_active` scoped strictly to active motor execution so moving the mouse
                    # during subsequent model inference (post-action observation) does not self-pause.
                    exec_res = None
                    try:
                        self._motor_active = True
                        bound_args = self._bind_frame_args(call, snapshot)
                        proposal = self.tool_executor.build_proposal(
                            task_id=task_id,
                            tool=call.tool,
                            args=bound_args,
                        )
                        exec_res = await self.tool_executor.execute(proposal)
                    finally:
                        self._motor_active = False
                    logger.info(
                        "FridayMode tick=%d batch=%d/%d tool=%s args=%s ok=%s err=%s",
                        tick_idx,
                        batch_idx + 1,
                        len(batch),
                        call.tool,
                        call.args,
                        exec_res.success,
                        exec_res.error or ("" if exec_res.decision.allowed else exec_res.decision.reason),
                    )
                    step_rec.tool_results.append(exec_res)
                    all_tool_results.append(exec_res)
                    last_action_sig = _format_action_brief(
                        call, exec_res.success, exec_res.error or exec_res.decision.reason
                    )
                    self._recent_actions.append(last_action_sig)
                    if call.tool in COORDINATE_GUI_TOOLS and exec_res.success:
                        coord_action_executed = True

                    if self._should_abort_now():
                        cancelled = True
                        status = "cancelled"
                        should_break_turn = True
                        break

                    if not exec_res.success:
                        retries_used += 1
                        error_message = exec_res.error or exec_res.decision.reason
                        if retries_used > self.max_retries:
                            status = "failed"
                            should_break_turn = True
                        # Re-observe after any failure rather than running remaining micro-batch blindly.
                        break

                if pivoted_mid_batch:
                    continue
                if should_break_turn:
                    break

                if tick_idx >= self.max_ticks:
                    final_text = f"Completed {tick_idx} live actions."
                    break
        finally:
            self._motor_active = False
            self._active = False
            self._interrupt_requested = False
            self._runtime_loop = None

        if cancelled or self.runtime.state.emergency_stopped:
            status = "cancelled"
        elif status == "completed" and not final_text and not all_tool_results and not error_message:
            if not any(s.tool_calls and s.tool_calls[0].tool == "wait" for s in steps):
                status = "failed"
                error_message = "Model returned an empty response."

        duration_ms = (time.monotonic_ns() - started_ns) / 1_000_000.0

        # Persist this turn into Friday Mode's isolated in-session rolling dialogue buffer.
        if status == "completed" and (active_text or pending_updates):
            effective_user_turn = active_text
            if pending_updates:
                joined_updates = "; ".join(pending_updates[-3:])
                effective_user_turn = (
                    f"{effective_user_turn} [update: {joined_updates}]"
                    if effective_user_turn
                    else joined_updates
                )
            if final_text:
                reply_summary = final_text
            elif all_tool_results:
                done_tools = ", ".join(r.proposal.tool for r in all_tool_results if r.success)
                reply_summary = f"Completed: {done_tools}." if done_tools else "Attempted action."
            else:
                reply_summary = ""
            if effective_user_turn or reply_summary:
                self._session_turns.append((effective_user_turn[:240], reply_summary[:280]))

        # Only persist verified episodic records when real tool actions succeeded
        # (avoids polluting SQLite FTS5 with misheard bare conversational chatter).
        has_successful_action = any(r.success for r in all_tool_results)
        if self.persist_episodic_outcomes and status == "completed" and has_successful_action:
            self._persist_episodic_summary(
                task_id=task_id,
                goal=active_text or "[live_voice]",
                answer=final_text or "live action completed",
                tool_results=all_tool_results,
            )

        logger.info(
            "FridayMode task=%s ended status=%s duration_ms=%.0f ticks=%d tools=%d cache_n=%s error=%r",
            task_id,
            status,
            duration_ms,
            len(steps),
            len(all_tool_results),
            last_meta.get("cache_n"),
            error_message[:120] if error_message else "",
        )

        return TurnRunResult(
            task_id=task_id,
            text=final_text,
            status=status,
            error=error_message,
            chunks=all_chunks,
            audio_chunks=all_audio,
            steps=steps,
            tool_results=all_tool_results,
            memory_ids=[],
            duration_ms=duration_ms,
            metadata=last_meta,
        )

    def _persist_episodic_summary(
        self,
        *,
        task_id: str,
        goal: str,
        answer: str,
        tool_results: Sequence[ToolExecutionResult],
    ) -> None:
        tools_used = ", ".join(r.proposal.tool for r in tool_results[:8])
        summary_parts = [f"FridayMode: {redact_secrets(goal)[:180]}"]
        if tools_used:
            summary_parts.append(f"Actions: {tools_used}")
        summary_parts.append(f"Outcome: {redact_secrets(answer)[:240]}")
        with contextlib.suppress(Exception):
            self.runtime.memory.put(
                tier="episodic",
                kind="task_outcome",
                content=" | ".join(summary_parts),
                provenance="observed_result",
                status="verified",
                task_id=task_id,
            )

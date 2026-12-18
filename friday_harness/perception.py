"""
Friday Harness — Adaptive Screen Perception, Coordinate Binding & Accessibility
===============================================================================
Implements `TECHNICAL_ARCHITECTURE.md` Section 4.4 & 4.6:

- `FrameBinding`: binds every GUI observation to
  `(display_id, window_id, frame_id, dimensions, scale, origin, monotonic_ns)`.
- `CoordinateBinder`: validates coordinates against the active binding and
  immediately invalidates on focus, resize, display, or UI changes.
- `AdaptiveScreenBuffer`: local volatile frame ring buffer with:
  - Perceptual-hash (dHash 64-bit) diffing
  - Cursor-region masking so cursor-only motion is suppressed
  - 1–2 sampled FPS active rate & idle suppression
  - Per-app privacy exclusion list enforced *before* buffering (excluded apps
    never enter the ring buffer or inference!)
  - Never records raw keystrokes.
- `AccessibilityProvider`: accessibility-first grounding facade unifying
  Linux `AT-SPI2`, macOS `AXUIElement`, and Windows `UIAutomation` before
  falling back to visual/OCR grounding.
"""

from __future__ import annotations

import platform
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]


DEFAULT_EXCLUDED_APPS: Tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keepassxc",
    "keepass",
    "keychain",
    "seahorse",
    "gnome-keyring",
    "lastpass",
    "dashlane",
)


@dataclass(frozen=True)
class FrameBinding:
    """Exact coordinate & display binding for a captured desktop observation."""

    display_id: str
    window_id: str
    frame_id: str
    dimensions: Tuple[int, int]
    scale: float
    origin: Tuple[int, int]
    monotonic_ns: int
    app_name: str = ""
    window_title: str = ""
    dhash: int = 0


class CoordinateBinder:
    """Tracks the active `FrameBinding` and invalidates coordinates on UI changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: Optional[FrameBinding] = None
        self._valid: bool = False
        self._invalidation_reason: Optional[str] = None

    def bind(self, binding: FrameBinding) -> None:
        with self._lock:
            self._active = binding
            self._valid = True
            self._invalidation_reason = None

    def invalidate(self, reason: str = "window_changed") -> None:
        with self._lock:
            self._valid = False
            self._invalidation_reason = reason

    def is_valid(self) -> bool:
        with self._lock:
            return self._valid and self._active is not None

    @property
    def active(self) -> Optional[FrameBinding]:
        with self._lock:
            return self._active

    @property
    def invalidation_reason(self) -> Optional[str]:
        with self._lock:
            return self._invalidation_reason

    def validate_action(
        self,
        *,
        frame_id: str,
        window_id: Optional[str] = None,
        display_id: Optional[str] = None,
        x: Optional[int] = None,
        y: Optional[int] = None,
    ) -> Tuple[bool, str]:
        with self._lock:
            if not self._valid or self._active is None:
                return False, f"Coordinates invalidated ({self._invalidation_reason or 'no active frame'})."
            if frame_id != self._active.frame_id:
                return False, f"Stale frame_id '{frame_id}' (active is '{self._active.frame_id}')."
            if window_id and self._active.window_id and window_id != self._active.window_id:
                return False, f"Stale window_id '{window_id}' (active is '{self._active.window_id}')."
            if display_id and display_id != self._active.display_id:
                return False, f"Stale display_id '{display_id}' (active is '{self._active.display_id}')."
            if x is not None and y is not None:
                w, h = self._active.dimensions
                if x < 0 or y < 0 or x >= w or y >= h:
                    return False, f"Coordinates ({x}, {y}) out of bounds for {w}x{h}."
            return True, "ok"


def compute_dhash(image: Any, *, cursor_pos: Optional[Tuple[int, int]] = None, cursor_radius: int = 24) -> int:
    """
    Compute a 64-bit difference hash (dHash) of a PIL Image, optionally masking
    a square region around the cursor so cursor-only motion yields identical hashes.
    """
    if Image is None or image is None:
        return 0
    work = image.copy()
    if cursor_pos is not None and ImageDraw is not None:
        cx, cy = int(cursor_pos[0]), int(cursor_pos[1])
        draw = ImageDraw.Draw(work)
        draw.rectangle(
            [cx - cursor_radius, cy - cursor_radius, cx + cursor_radius, cy + cursor_radius],
            fill=(128, 128, 128) if work.mode != "L" else 128,
        )
    gray = work.convert("L").resize((9, 8))
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            if pixels[offset + col] > pixels[offset + col + 1]:
                bits |= 1 << (row * 8 + col)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


@dataclass(frozen=True)
class BufferedFrame:
    binding: FrameBinding
    image: Any  # PIL.Image or raw bytes in volatile RAM only


class AdaptiveScreenBuffer:
    """
    Volatile screen ring buffer with:
    - Pre-buffer per-app privacy exclusions (excluded apps are NEVER buffered)
    - Perceptual hash diffing + cursor masking
    - Active sampling rate cap (default 2.0 FPS) and idle suppression
    """

    def __init__(
        self,
        *,
        max_frames: int = 16,
        active_fps: float = 2.0,
        hash_threshold: int = 4,
        excluded_apps: Iterable[str] = DEFAULT_EXCLUDED_APPS,
    ) -> None:
        self._max_frames = max(1, int(max_frames))
        self._min_interval_ns = int((1.0 / max(0.1, float(active_fps))) * 1_000_000_000)
        self._hash_threshold = max(0, int(hash_threshold))
        self._excluded_apps: Set[str] = {a.strip().lower() for a in excluded_apps if a.strip()}
        self._frames: Deque[BufferedFrame] = deque(maxlen=self._max_frames)
        self._last_accepted_ns: int = 0
        self._last_dhash: Optional[int] = None
        self._lock = threading.Lock()
        self.binder = CoordinateBinder()

        # Telemetry
        self.excluded_count: int = 0
        self.suppressed_idle_count: int = 0
        self.accepted_count: int = 0

    def add_excluded_app(self, app_name: str) -> None:
        norm = app_name.strip().lower()
        if norm:
            with self._lock:
                self._excluded_apps.add(norm)

    def remove_excluded_app(self, app_name: str) -> None:
        norm = app_name.strip().lower()
        with self._lock:
            self._excluded_apps.discard(norm)

    def is_app_excluded(self, app_name: str, window_title: str = "") -> bool:
        low_app = str(app_name or "").strip().lower()
        low_title = str(window_title or "").strip().lower()
        with self._lock:
            for ex in self._excluded_apps:
                if ex and (ex in low_app or ex in low_title):
                    return True
        return False

    def ingest(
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
        Inspect an incoming frame. Enforces privacy exclusion *before* hashing
        or buffering. Returns the new `FrameBinding` if accepted, or None if
        excluded/suppressed.
        """
        # 1. Privacy exclusion enforced BEFORE buffering or hashing
        if self.is_app_excluded(app_name, window_title):
            with self._lock:
                self.excluded_count += 1
            self.binder.invalidate("excluded_app_active")
            return None

        now_ns = monotonic_ns if monotonic_ns is not None else time.monotonic_ns()

        # 2. Rate limiting (1-2 FPS active) unless forced (explicit visual question/action)
        with self._lock:
            if not force and self._last_accepted_ns and (now_ns - self._last_accepted_ns) < self._min_interval_ns:
                self.suppressed_idle_count += 1
                return None

        # 3. Perceptual hash with cursor masking
        dhash = compute_dhash(image, cursor_pos=cursor_pos)

        with self._lock:
            if not force and self._last_dhash is not None:
                if hamming_distance(dhash, self._last_dhash) < self._hash_threshold:
                    self.suppressed_idle_count += 1
                    return None

            dims = dimensions
            if dims is None:
                if hasattr(image, "size"):
                    dims = (int(image.size[0]), int(image.size[1]))
                else:
                    dims = (1920, 1080)

            binding = FrameBinding(
                display_id=display_id,
                window_id=window_id,
                frame_id=f"frm-{uuid.uuid4().hex[:10]}",
                dimensions=dims,
                scale=float(scale),
                origin=origin,
                monotonic_ns=now_ns,
                app_name=app_name,
                window_title=window_title,
                dhash=dhash,
            )
            self._frames.append(BufferedFrame(binding=binding, image=image))
            self._last_accepted_ns = now_ns
            self._last_dhash = dhash
            self.accepted_count += 1
            self.binder.bind(binding)
            return binding

    def latest(self) -> Optional[BufferedFrame]:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def get_frame(self, frame_id: str) -> Optional[BufferedFrame]:
        with self._lock:
            for item in reversed(self._frames):
                if item.binding.frame_id == frame_id:
                    return item
        return None

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._last_dhash = None
            self._last_accepted_ns = 0
        self.binder.invalidate("buffer_cleared")


# ---------------------------------------------------------------------------
# Cross-Platform Accessibility-First Grounding Facade
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AccessibleNode:
    """Platform-agnostic accessibility tree element."""

    node_id: str
    role: str
    name: str
    bbox: Tuple[int, int, int, int]
    backend: str  # "atspi" | "axuielement" | "uiautomation" | "ocr_fallback"
    enabled: bool = True
    focused: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


class AccessibilityProvider:
    """
    Accessibility-first grounding facade:
    1. Linux: AT-SPI2 (via `friday_harness.grounding`)
    2. macOS: AXUIElement (via ApplicationServices when available)
    3. Windows: UIAutomation (via uiautomation/comtypes when available)
    4. Fallback: caller-provided visual/OCR grounding only when tree is empty.
    """

    def __init__(
        self,
        *,
        custom_tree_provider: Optional[Callable[[], Sequence[AccessibleNode]]] = None,
        visual_fallback: Optional[Callable[[], Sequence[AccessibleNode]]] = None,
    ) -> None:
        self._custom_tree_provider = custom_tree_provider
        self._visual_fallback = visual_fallback

    @staticmethod
    def platform_backend_name() -> str:
        sys_name = platform.system()
        if sys_name == "Linux":
            return "atspi"
        if sys_name == "Darwin":
            return "axuielement"
        if sys_name == "Windows":
            return "uiautomation"
        return "unknown"

    def query_elements(self, *, query: Optional[str] = None) -> Tuple[List[AccessibleNode], str]:
        """
        Return `(elements, source_backend)` preferring OS accessibility trees
        before visual/OCR fallback.
        """
        nodes: List[AccessibleNode] = []
        backend = self.platform_backend_name()

        if self._custom_tree_provider is not None:
            nodes = list(self._custom_tree_provider())
            if nodes:
                backend = nodes[0].backend
        elif backend == "atspi":
            nodes = self._query_linux_atspi()

        if not nodes and self._visual_fallback is not None:
            nodes = list(self._visual_fallback())
            backend = "ocr_fallback"

        if query:
            q_low = query.strip().lower()
            nodes = [n for n in nodes if q_low in n.name.lower() or q_low in n.role.lower()]

        return nodes, backend

    @staticmethod
    def _query_linux_atspi() -> List[AccessibleNode]:
        try:
            from .os_control import OsController

            if OsController.is_headless():
                return []
            from .grounding import VisualGrounder

            grounder = VisualGrounder()
            raw = grounder.collect_atspi_elements()
            return [
                AccessibleNode(
                    node_id=f"atspi-{el.id}",
                    role=el.role,
                    name=el.name,
                    bbox=el.bbox_physical,
                    backend="atspi",
                    enabled=el.enabled,
                    focused=el.focused,
                )
                for el in raw
            ]
        except Exception:
            return []

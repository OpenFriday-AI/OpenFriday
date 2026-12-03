"""
Friday Harness - Visual Grounding (AT-SPI2 + OCR + Set-of-Marks)
================================================================
Provides a fast, 3-tier desktop grounding layer for multimodal agents:
  1. Linux AT-SPI2 accessibility tree inspection (exact widget bboxes & roles)
  2. OCR fallback via pytesseract with line-level phrase grouping
  3. Set-of-Marks (SoM) screenshot overlay + compact text element index
"""

from __future__ import annotations

import base64
import io
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

from .os_control import OsController
from .safety import redact_secrets


# Emoji, pictograph, variation selector, and control character stripping
_EMOJI_AND_CTRL_RE = re.compile(
    "["
    "\x00-\x1f\x7f"
    "\u200d\ufe0e\ufe0f"
    "\u2600-\u27bf"
    "\U0001f000-\U0001faff"
    "\U0001fc00-\U0001ffff"
    "]+",
    flags=re.UNICODE,
)

# Canonical role mapping for AT-SPI2 role names
_ATSPI_ROLE_NAME_MAP: Dict[str, str] = {
    "push button": "button",
    "toggle button": "button",
    "button": "button",
    "text": "text_input",
    "entry": "text_input",
    "password text": "text_input",
    "search": "text_input",
    "spin button": "text_input",
    "link": "link",
    "page tab": "tab",
    "tab": "tab",
    "menu item": "menu_item",
    "check menu item": "menu_item",
    "radio menu item": "menu_item",
    "check box": "checkbox",
    "checkbox": "checkbox",
    "radio button": "radio",
    "combo box": "combobox",
    "combobox": "combobox",
    "list item": "list_item",
    "tree item": "list_item",
}

# High-contrast badge & box palette per canonical role
_ROLE_COLORS: Dict[str, Tuple[int, int, int]] = {
    "button": (220, 38, 38),      # Crimson red
    "text_input": (37, 99, 235),  # Royal blue
    "link": (22, 163, 74),        # Emerald green
    "tab": (147, 51, 234),        # Purple
    "menu_item": (217, 119, 6),   # Amber
    "checkbox": (13, 148, 136),   # Teal
    "radio": (13, 148, 136),      # Teal
    "combobox": (79, 70, 229),    # Indigo
    "list_item": (2, 132, 199),   # Sky blue
    "text": (225, 29, 72),        # Rose
}


_FRIDAY_WINDOW_MARKERS = ("friday.ai", "friday assistant", "io.friday.assistant")


def _is_friday_window_name(name: str) -> bool:
    low = str(name or "").strip().lower()
    return bool(low and any(marker in low for marker in _FRIDAY_WINDOW_MARKERS))


def clean_element_name(
    raw_name: Any,
    *,
    is_password: bool = False,
    max_len: int = 60,
) -> str:
    """
    Cleans an element label:
    - Masks password fields as '***'
    - Strips emojis and control characters
    - Applies secret redaction
    - Collapses whitespace and truncates to <= max_len chars
    """
    if is_password:
        return "***"
    text = str(raw_name or "")
    text = _EMOJI_AND_CTRL_RE.sub("", text)
    text = " ".join(text.split()).strip()
    if not text:
        return ""
    text = str(redact_secrets(text))
    text = " ".join(text.split()).strip()
    if len(text) > max_len:
        if max_len <= 3:
            text = text[:max_len]
        else:
            text = text[: max_len - 3].rstrip() + "..."
    return text


def compute_iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Computes Intersection-over-Union (IoU) for two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / float(union)


def _boxes_intersect(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _overlap_area(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> int:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


@dataclass
class UIElement:
    """Serializable representation of a grounded on-screen UI element."""

    id: int
    role: str
    name: str
    bbox_physical: Tuple[int, int, int, int]
    bbox_model: Tuple[int, int, int, int]
    source: str
    focused: bool = False
    enabled: bool = True

    @property
    def center_model(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox_model
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def center_physical(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox_physical
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "name": self.name,
            "bbox_physical": list(self.bbox_physical),
            "bbox_model": list(self.bbox_model),
            "center_model": list(self.center_model),
            "center_physical": list(self.center_physical),
            "source": self.source,
            "focused": self.focused,
            "enabled": self.enabled,
        }


@dataclass
class GroundedFrame:
    """Complete visual grounding output for one desktop step."""

    raw_b64: str
    annotated_b64: str
    elements: List[UIElement]
    element_map: Dict[int, UIElement]
    index_text: str
    window_title: str
    screen_width: int
    screen_height: int
    source: str  # "atspi" | "ocr" | "hybrid" | "none"


class ScreenGrounder:
    """
    Unified 3-tier desktop visual grounder:
      - Tier A: Linux AT-SPI2 accessibility tree (_collect_atspi_elements)
      - Tier B: Tesseract OCR fallback with line-level merging (_collect_ocr_elements)
      - Tier C: Set-of-Marks (SoM) image annotator + compact text index
    """

    def __init__(
        self,
        max_elements: int = 45,
        atspi_max_depth: int = 12,
        atspi_max_nodes: int = 400,
        atspi_timeout_ms: int = 250,
        ocr_min_conf: int = 55,
    ):
        self.max_elements = max(1, int(max_elements))
        self.atspi_max_depth = max(1, int(atspi_max_depth))
        self.atspi_max_nodes = max(1, int(atspi_max_nodes))
        self.atspi_timeout_ms = max(10, int(atspi_timeout_ms))
        self.ocr_min_conf = int(ocr_min_conf)

    # ------------------------------------------------------------------
    # Coordinate & deduplication helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_physical_size(
        computer: Any,
        screen_width: int,
        screen_height: int,
        physical_width: Optional[int],
        physical_height: Optional[int],
    ) -> Tuple[int, int]:
        if physical_width is not None and physical_height is not None:
            return max(1, int(physical_width)), max(1, int(physical_height))
        if computer is not None and getattr(computer, "display", None) is not None:
            try:
                pw, ph = computer.display.physical_resolution
                if pw > 0 and ph > 0:
                    return int(pw), int(ph)
            except Exception:
                pass
        return max(1, int(screen_width)), max(1, int(screen_height))

    @staticmethod
    def _scale_bbox(
        bbox: Tuple[int, int, int, int],
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
    ) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = bbox
        sx = dst_w / float(max(1, src_w))
        sy = dst_h / float(max(1, src_h))
        nx1 = max(0, min(dst_w - 1, int(round(x1 * sx))))
        ny1 = max(0, min(dst_h - 1, int(round(y1 * sy))))
        nx2 = max(nx1 + 1, min(dst_w, int(round(x2 * sx))))
        ny2 = max(ny1 + 1, min(dst_h, int(round(y2 * sy))))
        return (nx1, ny1, nx2, ny2)

    @staticmethod
    def _deduplicate_elements(
        elements: Sequence[UIElement],
        iou_threshold: float = 0.85,
    ) -> List[UIElement]:
        """
        Deduplicates overlapping UIElements whose IoU exceeds iou_threshold.
        Prefers elements with non-empty accessible names, then AT-SPI2 over OCR.
        """
        kept: List[UIElement] = []
        for cand in elements:
            dup_idx: Optional[int] = None
            for idx, existing in enumerate(kept):
                iou_model = compute_iou(existing.bbox_model, cand.bbox_model)
                iou_phys = compute_iou(existing.bbox_physical, cand.bbox_physical)
                if max(iou_model, iou_phys) > iou_threshold:
                    dup_idx = idx
                    break
            if dup_idx is None:
                kept.append(cand)
            else:
                existing = kept[dup_idx]
                ex_named = bool(existing.name.strip())
                cand_named = bool(cand.name.strip())
                if cand_named and not ex_named:
                    kept[dup_idx] = cand
                elif cand_named == ex_named:
                    if existing.source != "atspi" and cand.source == "atspi":
                        kept[dup_idx] = cand
        return kept

    def _finalize_elements(self, elements: Sequence[UIElement]) -> List[UIElement]:
        """Deduplicates, sorts top-to-bottom left-to-right, caps, and assigns 1-based IDs."""
        deduped = self._deduplicate_elements(elements, iou_threshold=0.85)
        deduped.sort(key=lambda el: (el.bbox_model[1] // 12, el.bbox_model[0], el.bbox_model[1]))
        capped = deduped[: self.max_elements]
        finalized: List[UIElement] = []
        for idx, el in enumerate(capped, start=1):
            finalized.append(
                UIElement(
                    id=idx,
                    role=el.role,
                    name=el.name,
                    bbox_physical=el.bbox_physical,
                    bbox_model=el.bbox_model,
                    source=el.source,
                    focused=el.focused,
                    enabled=el.enabled,
                )
            )
        return finalized

    # ------------------------------------------------------------------
    # Tier A: Linux AT-SPI2 Accessibility Tree
    # ------------------------------------------------------------------

    def _collect_atspi_elements(
        self,
        computer=None,
        *,
        screen_width: int = 1024,
        screen_height: int = 576,
        physical_width: Optional[int] = None,
        physical_height: Optional[int] = None,
    ) -> List[UIElement]:
        """
        Walks the active application window in Linux AT-SPI2 with strict depth,
        node-count, and wall-clock timeout budgets. Returns [] immediately when
        running headless or if pyatspi is unavailable.
        """
        if OsController.is_headless():
            return []
        if computer is not None and getattr(computer, "headless", None) is True:
            return []

        try:
            import pyatspi  # type: ignore[import-not-found]
        except Exception:
            return []

        phys_w, phys_h = self._resolve_physical_size(
            computer, screen_width, screen_height, physical_width, physical_height
        )
        deadline = time.monotonic() + (self.atspi_timeout_ms / 1000.0)

        try:
            desktop = pyatspi.Registry.getDesktop(0)
        except Exception:
            return []
        if desktop is None:
            return []

        state_active = getattr(pyatspi, "STATE_ACTIVE", None)
        state_visible = getattr(pyatspi, "STATE_VISIBLE", None)
        state_showing = getattr(pyatspi, "STATE_SHOWING", None)
        state_sensitive = getattr(pyatspi, "STATE_SENSITIVE", None)
        state_focused = getattr(pyatspi, "STATE_FOCUSED", None)
        state_enabled = getattr(pyatspi, "STATE_ENABLED", None)
        desktop_coords = getattr(pyatspi, "DESKTOP_COORDS", 0)
        role_password_const = getattr(pyatspi, "ROLE_PASSWORD_TEXT", None)

        # Build role constant -> canonical role lookup when constants exist
        role_const_map: Dict[Any, str] = {}
        for attr, canonical in (
            ("ROLE_PUSH_BUTTON", "button"),
            ("ROLE_TOGGLE_BUTTON", "button"),
            ("ROLE_TEXT", "text_input"),
            ("ROLE_ENTRY", "text_input"),
            ("ROLE_PASSWORD_TEXT", "text_input"),
            ("ROLE_SPIN_BUTTON", "text_input"),
            ("ROLE_LINK", "link"),
            ("ROLE_PAGE_TAB", "tab"),
            ("ROLE_MENU_ITEM", "menu_item"),
            ("ROLE_CHECK_MENU_ITEM", "menu_item"),
            ("ROLE_RADIO_MENU_ITEM", "menu_item"),
            ("ROLE_CHECK_BOX", "checkbox"),
            ("ROLE_RADIO_BUTTON", "radio"),
            ("ROLE_COMBO_BOX", "combobox"),
            ("ROLE_LIST_ITEM", "list_item"),
            ("ROLE_TREE_ITEM", "list_item"),
        ):
            val = getattr(pyatspi, attr, None)
            if val is not None:
                role_const_map[val] = canonical

        # 1. Locate active top-level window(s), falling back to visible windows
        active_roots: List[Any] = []
        fallback_roots: List[Any] = []
        try:
            app_count = int(getattr(desktop, "childCount", 0) or 0)
        except Exception:
            app_count = 0

        for i in range(app_count):
            if time.monotonic() >= deadline:
                break
            try:
                app = desktop.getChildAtIndex(i)
                if app is None:
                    continue
                app_name = str(getattr(app, "name", "") or "").strip().lower()
                if _is_friday_window_name(app_name):
                    continue
                win_count = int(getattr(app, "childCount", 0) or 0)
                for j in range(win_count):
                    if time.monotonic() >= deadline:
                        break
                    win = app.getChildAtIndex(j)
                    if win is None:
                        continue
                    win_name = str(getattr(win, "name", "") or "").strip().lower()
                    if _is_friday_window_name(win_name):
                        continue
                    try:
                        st = win.getState()
                    except Exception:
                        st = None
                    if st is not None and state_active is not None and st.contains(state_active):
                        active_roots.append(win)
                    elif (
                        st is not None
                        and (state_visible is None or st.contains(state_visible))
                        and (state_showing is None or st.contains(state_showing))
                    ):
                        fallback_roots.append(win)
            except Exception:
                continue

        roots = active_roots if active_roots else fallback_roots[:2]
        if not roots:
            return []

        # 2. Bounded BFS traversal
        raw_elements: List[UIElement] = []
        queue: deque[Tuple[Any, int]] = deque((r, 0) for r in roots)
        visited = 0

        while queue and visited < self.atspi_max_nodes and time.monotonic() < deadline:
            node, depth = queue.popleft()
            visited += 1
            if node is None:
                continue

            # Enqueue children if within depth budget
            if depth < self.atspi_max_depth:
                try:
                    c_count = int(getattr(node, "childCount", 0) or 0)
                    for idx in range(c_count):
                        if visited + len(queue) >= self.atspi_max_nodes * 2:
                            break
                        child = node.getChildAtIndex(idx)
                        if child is not None:
                            queue.append((child, depth + 1))
                except Exception:
                    pass

            # Check role
            try:
                role_obj = node.getRole()
            except Exception:
                role_obj = None
            try:
                role_name = str(node.getRoleName() or "").strip().lower()
            except Exception:
                role_name = ""

            is_password = (
                (role_password_const is not None and role_obj == role_password_const)
                or ("password" in role_name)
            )
            canonical_role = role_const_map.get(role_obj) or _ATSPI_ROLE_NAME_MAP.get(role_name)
            if is_password and not canonical_role:
                canonical_role = "text_input"
            if not canonical_role:
                continue

            # Check states
            try:
                st = node.getState()
            except Exception:
                st = None
            if st is None:
                continue
            try:
                if state_visible is not None and not st.contains(state_visible):
                    continue
                if state_showing is not None and not st.contains(state_showing):
                    continue
                if state_sensitive is not None and not st.contains(state_sensitive):
                    continue
                focused = bool(state_focused is not None and st.contains(state_focused))
                enabled = bool(state_enabled is None or st.contains(state_enabled))
            except Exception:
                continue

            # Check geometry
            try:
                comp = node.queryComponent()
                ext = comp.getExtents(desktop_coords)
                x, y, w, h = int(ext.x), int(ext.y), int(ext.width), int(ext.height)
            except Exception:
                continue

            if w <= 1 or h <= 1:
                continue
            x1, y1, x2, y2 = x, y, x + w, y + h
            if x2 <= 0 or y2 <= 0 or x1 >= phys_w or y1 >= phys_h:
                continue
            # Ignore full-screen container frames
            if w >= int(phys_w * 0.98) and h >= int(phys_h * 0.98):
                continue

            bbox_phys = (
                max(0, min(phys_w - 1, x1)),
                max(0, min(phys_h - 1, y1)),
                max(1, min(phys_w, x2)),
                max(1, min(phys_h, y2)),
            )
            if bbox_phys[2] <= bbox_phys[0] or bbox_phys[3] <= bbox_phys[1]:
                continue

            bbox_mod = self._scale_bbox(bbox_phys, phys_w, phys_h, screen_width, screen_height)

            # Extract & sanitize accessible label (strictly mask passwords)
            if is_password:
                name = "***"
            else:
                raw_label = getattr(node, "name", "") or ""
                if not str(raw_label).strip():
                    raw_label = getattr(node, "description", "") or ""
                name = clean_element_name(raw_label, is_password=False)

            raw_elements.append(
                UIElement(
                    id=0,
                    role=canonical_role,
                    name=name,
                    bbox_physical=bbox_phys,
                    bbox_model=bbox_mod,
                    source="atspi",
                    focused=focused,
                    enabled=enabled,
                )
            )

        return self._finalize_elements(raw_elements)

    # ------------------------------------------------------------------
    # Tier B: OCR Fallback Provider (pytesseract)
    # ------------------------------------------------------------------

    def _collect_ocr_elements(
        self,
        pil_img: Any,
        *,
        computer=None,
        screen_width: int = 1024,
        screen_height: int = 576,
        physical_width: Optional[int] = None,
        physical_height: Optional[int] = None,
    ) -> List[UIElement]:
        """
        Runs pytesseract.image_to_data on pil_img, filters low-confidence boxes,
        merges adjacent words on the same line into coherent clickable phrases,
        and returns up to max_elements sorted top-to-bottom, left-to-right.
        """
        if pil_img is None:
            return []

        try:
            import pytesseract  # type: ignore[import-not-found]
            from pytesseract import Output  # type: ignore[import-not-found]
        except Exception:
            return []

        try:
            img_w, img_h = pil_img.size
        except Exception:
            return []
        if img_w <= 0 or img_h <= 0:
            return []

        eff_model_w = int(screen_width or img_w)
        eff_model_h = int(screen_height or img_h)
        phys_w, phys_h = self._resolve_physical_size(
            computer, eff_model_w, eff_model_h, physical_width, physical_height
        )

        # Downscale very large images before OCR to stay within latency budget
        ocr_img = pil_img
        if getattr(ocr_img, "mode", "RGB") != "RGB":
            ocr_img = ocr_img.convert("RGB")
        ocr_w, ocr_h = ocr_img.size
        max_ocr_dim = 1280
        if max(ocr_w, ocr_h) > max_ocr_dim and Image is not None:
            ratio = max_ocr_dim / float(max(ocr_w, ocr_h))
            new_w = max(1, int(round(ocr_w * ratio)))
            new_h = max(1, int(round(ocr_h * ratio)))
            resample = getattr(Image, "Resampling", Image).LANCZOS
            ocr_img = ocr_img.resize((new_w, new_h), resample)
            ocr_w, ocr_h = ocr_img.size

        try:
            data = pytesseract.image_to_data(ocr_img, output_type=Output.DICT, config="--psm 11")
        except Exception:
            return []

        texts = data.get("text", [])
        confs = data.get("conf", [])
        lefts = data.get("left", [])
        tops = data.get("top", [])
        widths = data.get("width", [])
        heights = data.get("height", [])
        blocks = data.get("block_num", [0] * len(texts))
        pars = data.get("par_num", [0] * len(texts))
        lines = data.get("line_num", [0] * len(texts))

        # Collect valid word detections grouped by line key
        line_groups: Dict[Tuple[int, int, int], List[Dict[str, Any]]] = {}
        for i in range(len(texts)):
            raw_txt = str(texts[i] or "").strip()
            if not raw_txt:
                continue
            try:
                conf_val = float(confs[i])
            except (TypeError, ValueError):
                continue
            if conf_val < self.ocr_min_conf:
                continue

            x = int(lefts[i])
            y = int(tops[i])
            w = int(widths[i])
            h = int(heights[i])
            if w < 4 or h < 6:
                continue

            cleaned_word = clean_element_name(raw_txt, max_len=60)
            if not cleaned_word or not any(ch.isalnum() for ch in cleaned_word):
                continue

            key = (int(blocks[i]), int(pars[i]), int(lines[i]))
            line_groups.setdefault(key, []).append(
                {
                    "text": cleaned_word,
                    "x1": x,
                    "y1": y,
                    "x2": x + w,
                    "y2": y + h,
                    "h": h,
                }
            )

        # Merge adjacent words on the same line into coherent clickable phrases
        # Split phrases when horizontal gap indicates separate buttons/controls
        raw_elements: List[UIElement] = []
        for words in line_groups.values():
            words.sort(key=lambda item: item["x1"])
            phrases: List[List[Dict[str, Any]]] = []
            for word in words:
                if not phrases:
                    phrases.append([word])
                    continue
                prev = phrases[-1][-1]
                gap = word["x1"] - prev["x2"]
                max_gap = max(int(max(prev["h"], word["h"]) * 1.4), 16)
                if gap <= max_gap:
                    phrases[-1].append(word)
                else:
                    phrases.append([word])

            for group in phrases:
                phrase_text = clean_element_name(
                    " ".join(w["text"] for w in group),
                    max_len=60,
                )
                if not phrase_text:
                    continue
                px1 = min(w["x1"] for w in group)
                py1 = min(w["y1"] for w in group)
                px2 = max(w["x2"] for w in group)
                py2 = max(w["y2"] for w in group)

                # Add slight padding so click box comfortably frames the label
                pad = 3
                ox1 = max(0, px1 - pad)
                oy1 = max(0, py1 - pad)
                ox2 = min(ocr_w, px2 + pad)
                oy2 = min(ocr_h, py2 + pad)

                bbox_mod = self._scale_bbox((ox1, oy1, ox2, oy2), ocr_w, ocr_h, eff_model_w, eff_model_h)
                bbox_phys = self._scale_bbox(bbox_mod, eff_model_w, eff_model_h, phys_w, phys_h)

                raw_elements.append(
                    UIElement(
                        id=0,
                        role="text",
                        name=phrase_text,
                        bbox_physical=bbox_phys,
                        bbox_model=bbox_mod,
                        source="ocr",
                        focused=False,
                        enabled=True,
                    )
                )

        return self._finalize_elements(raw_elements)

    # ------------------------------------------------------------------
    # Tier C: Set-of-Marks (SoM) Image Annotator & Index Formatter
    # ------------------------------------------------------------------

    @staticmethod
    def _load_badge_font() -> Any:
        if ImageFont is None:
            return None
        for font_path in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ):
            try:
                return ImageFont.truetype(font_path, 12)
            except Exception:
                continue
        return ImageFont.load_default()

    def annotate_screenshot_som(
        self,
        pil_img: Any,
        elements: Sequence[UIElement],
    ) -> Tuple[str, Any]:
        """
        Draws thin high-contrast bounding boxes and opaque numbered badges (1, 2, ...)
        on a COPY of pil_img, avoiding badge overlap. Returns (base64_png, annotated_img).
        """
        if Image is None or ImageDraw is None or pil_img is None:
            return "", pil_img

        annotated = pil_img.convert("RGB").copy()
        draw = ImageDraw.Draw(annotated)
        font = self._load_badge_font()
        img_w, img_h = annotated.size

        placed_badges: List[Tuple[int, int, int, int]] = []

        for el in elements:
            x1, y1, x2, y2 = el.bbox_model
            x1 = max(0, min(img_w - 1, int(x1)))
            y1 = max(0, min(img_h - 1, int(y1)))
            x2 = max(x1 + 1, min(img_w - 1, int(x2)))
            y2 = max(y1 + 1, min(img_h - 1, int(y2)))

            color = _ROLE_COLORS.get(el.role, (220, 38, 38))

            # Thin high-contrast bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

            # Measure badge text
            label = str(el.id)
            try:
                tb = draw.textbbox((0, 0), label, font=font)
                tw = max(6, tb[2] - tb[0])
                th = max(8, tb[3] - tb[1])
            except Exception:
                tw, th = len(label) * 7, 11

            pad_x, pad_y = 4, 2
            bw = tw + pad_x * 2
            bh = th + pad_y * 2

            # Candidate positions around the top-left / perimeter of the box
            raw_candidates = [
                (x1, y1 - bh),
                (x1, y1),
                (x2 - bw, y1 - bh),
                (x1, y2),
                (x1 - bw, y1),
                (x2, y1),
                (x2 - bw, y2),
            ]
            clamped_candidates: List[Tuple[int, int, int, int]] = []
            for cx, cy in raw_candidates:
                bx1 = max(0, min(max(0, img_w - bw), cx))
                by1 = max(0, min(max(0, img_h - bh), cy))
                clamped_candidates.append((bx1, by1, bx1 + bw, by1 + bh))

            # Pick first non-overlapping badge position, else minimum overlap
            chosen = clamped_candidates[0]
            best_overlap = None
            for cand in clamped_candidates:
                if not any(_boxes_intersect(cand, pb) for pb in placed_badges):
                    chosen = cand
                    best_overlap = 0
                    break
                total_ov = sum(_overlap_area(cand, pb) for pb in placed_badges)
                if best_overlap is None or total_ov < best_overlap:
                    best_overlap = total_ov
                    chosen = cand

            placed_badges.append(chosen)
            bx1, by1, bx2, by2 = chosen

            # Opaque badge with crisp white border & label
            draw.rectangle([bx1, by1, bx2, by2], fill=color, outline=(255, 255, 255), width=1)
            draw.text((bx1 + pad_x, by1 + pad_y - 1), label, fill=(255, 255, 255), font=font)

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
        return b64_png, annotated

    def format_element_index(
        self,
        elements: Sequence[UIElement],
        max_items: Optional[int] = None,
    ) -> str:
        """
        Formats grounded UI elements into a compact, zero-emoji prompt index.
        """
        header = "Visible UI Elements (use click_element(id) or type_into_element(id, text)):"
        limit = self.max_elements if max_items is None else max(0, int(max_items))
        selected = list(elements)[:limit]
        if not selected:
            return f"{header}\n(none)"

        lines = [header]
        for el in selected:
            is_pw = "password" in str(el.role or "").lower() or el.name == "***"
            safe_name = clean_element_name(el.name, is_password=is_pw, max_len=60)
            safe_name = safe_name.replace('"', "'")
            suffix = ""
            if el.focused:
                suffix += " (focused)"
            if not el.enabled:
                suffix += " (disabled)"
            lines.append(f'[{el.id}] {el.role}: "{safe_name}"{suffix}')
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Orchestration: ground_frame & capture_and_ground
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_b64_image(raw_b64: str) -> Optional[Any]:
        if not raw_b64 or Image is None:
            return None
        payload = raw_b64.strip()
        if "," in payload and payload.lower().startswith("data:image"):
            payload = payload.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(payload)
            img = Image.open(io.BytesIO(raw_bytes))
            img.load()
            return img.convert("RGB")
        except Exception:
            return None

    def ground_frame(
        self,
        raw_b64: str,
        *,
        computer=None,
        window_title: str = "",
        screen_width: int = 1024,
        screen_height: int = 576,
        physical_width: Optional[int] = None,
        physical_height: Optional[int] = None,
        use_atspi: bool = True,
        use_ocr_fallback: bool = True,
    ) -> GroundedFrame:
        """
        Grounds an already-captured base64 screenshot using AT-SPI2 (if enabled),
        falling back to OCR when AT-SPI2 yields fewer than 3 elements, then
        draws the Set-of-Marks overlay and compact text index.
        """
        pil_img = self._decode_b64_image(raw_b64)
        eff_screen_w = int(pil_img.size[0]) if pil_img is not None else int(screen_width)
        eff_screen_h = int(pil_img.size[1]) if pil_img is not None else int(screen_height)
        eff_phys_w, eff_phys_h = self._resolve_physical_size(
            computer, eff_screen_w, eff_screen_h, physical_width, physical_height
        )

        atspi_elements: List[UIElement] = []
        if use_atspi:
            atspi_elements = self._collect_atspi_elements(
                computer=computer,
                screen_width=eff_screen_w,
                screen_height=eff_screen_h,
                physical_width=eff_phys_w,
                physical_height=eff_phys_h,
            )

        ocr_elements: List[UIElement] = []
        if use_ocr_fallback and len(atspi_elements) < 3 and pil_img is not None:
            ocr_elements = self._collect_ocr_elements(
                pil_img,
                computer=computer,
                screen_width=eff_screen_w,
                screen_height=eff_screen_h,
                physical_width=eff_phys_w,
                physical_height=eff_phys_h,
            )

        if atspi_elements and ocr_elements:
            elements = self._finalize_elements(atspi_elements + ocr_elements)
            source = "hybrid"
        elif atspi_elements:
            elements = self._finalize_elements(atspi_elements)
            source = "atspi"
        elif ocr_elements:
            elements = self._finalize_elements(ocr_elements)
            source = "ocr"
        else:
            elements = []
            source = "none"

        element_map = {el.id: el for el in elements}
        index_text = self.format_element_index(elements)

        if pil_img is not None and elements:
            annotated_b64, _ = self.annotate_screenshot_som(pil_img, elements)
        else:
            annotated_b64 = raw_b64

        return GroundedFrame(
            raw_b64=raw_b64,
            annotated_b64=annotated_b64,
            elements=elements,
            element_map=element_map,
            index_text=index_text,
            window_title=str(window_title or ""),
            screen_width=eff_screen_w,
            screen_height=eff_screen_h,
            source=source,
        )

    def capture_and_ground(
        self,
        computer,
        *,
        use_atspi: bool = True,
        use_ocr_fallback: bool = True,
    ) -> GroundedFrame:
        """
        Captures a live screenshot from `computer` and returns a fully grounded
        GroundedFrame with Set-of-Marks overlay and element index.
        """
        raw_b64, meta = computer.screenshot(return_format="base64")
        meta = meta or {}
        screen_w = int(meta.get("scaled_width", 1024))
        screen_h = int(meta.get("scaled_height", 576))
        phys_w = meta.get("physical_width")
        phys_h = meta.get("physical_height")

        window_title = ""
        try:
            if getattr(computer, "os", None) is not None:
                win_info = computer.os.get_active_window()
                if isinstance(win_info, dict):
                    window_title = str(win_info.get("title", "") or "")
        except Exception:
            window_title = ""

        return self.ground_frame(
            raw_b64=raw_b64 or "",
            computer=computer,
            window_title=window_title,
            screen_width=screen_w,
            screen_height=screen_h,
            physical_width=int(phys_w) if phys_w else None,
            physical_height=int(phys_h) if phys_h else None,
            use_atspi=use_atspi,
            use_ocr_fallback=use_ocr_fallback,
        )


def detect_spotify_play_button(
    image_or_b64: Any,
    *,
    target_width: Optional[int] = None,
    target_height: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Fast, pure-Pillow detector for Spotify's iconic bright-green circular Play button
    (#1ED760 / #1DB954) in a desktop screenshot. Returns exact center coordinates
    and bounding box in (target_width, target_height) model coordinate space, or None
    when no confident Play button is visible.
    """
    if Image is None or not image_or_b64:
        return None
    from collections import deque

    pil_img = (
        ScreenGrounder._decode_b64_image(image_or_b64)
        if isinstance(image_or_b64, str)
        else image_or_b64
    )
    if pil_img is None or not hasattr(pil_img, "size"):
        return None

    rgb = pil_img.convert("RGB")
    out_w = int(target_width or rgb.width)
    out_h = int(target_height or rgb.height)
    if out_w < 64 or out_h < 64:
        return None

    if (rgb.width, rgb.height) != (out_w, out_h):
        rgb = rgb.resize((out_w, out_h), Image.Resampling.LANCZOS)

    # Coarse 256x144 connected-component scan (<15ms in pure Python)
    gw, gh = 256, 144
    small = rgb.resize((gw, gh), Image.Resampling.BILINEAR)
    px = small.load()

    def _is_spotify_green(r: int, g: int, b: int) -> bool:
        return g >= 150 and (g - r) >= 60 and (g - b) >= 40 and r <= 120

    mask = [[_is_spotify_green(*px[x, y]) for x in range(gw)] for y in range(gh)]
    visited = [[False] * gw for _ in range(gh)]

    best: Optional[Tuple[float, int, int, int, int]] = None
    for y in range(gh):
        for x in range(gw):
            if not mask[y][x] or visited[y][x]:
                continue
            q = deque([(x, y)])
            visited[y][x] = True
            min_x = max_x = x
            min_y = max_y = y
            count = 0
            while q:
                cx, cy = q.popleft()
                count += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < gw and 0 <= ny < gh and mask[ny][nx] and not visited[ny][nx]:
                        visited[ny][nx] = True
                        q.append((nx, ny))

            bw = max_x - min_x + 1
            bh = max_y - min_y + 1
            if count < 20 or bw < 5 or bh < 5 or bw > 26 or bh > 26:
                continue
            aspect = bw / max(1.0, float(bh))
            fill = count / max(1.0, float(bw * bh))
            if not (0.72 <= aspect <= 1.38 and 0.45 <= fill <= 0.92):
                continue

            norm_x = ((min_x + max_x) / 2.0) / gw
            norm_y = ((min_y + max_y) / 2.0) / gh
            # Exclude top browser chrome, bottom player bar/dock, and far-right avatar/sidebar
            if not (0.10 <= norm_x <= 0.85 and 0.18 <= norm_y <= 0.86):
                continue

            # Prefer large, circular blobs with high green pixel count
            score = float(count) * (1.0 - min(0.5, abs(1.0 - aspect)))
            if best is None or score > best[0]:
                best = (score, min_x, min_y, max_x, max_y)

    if best is None:
        return None

    score, min_x, min_y, max_x, max_y = best
    scale_x = out_w / float(gw)
    scale_y = out_h / float(gh)
    rx1 = max(0, int(min_x * scale_x) - 8)
    ry1 = max(0, int(min_y * scale_y) - 8)
    rx2 = min(out_w - 1, int((max_x + 1) * scale_x) + 8)
    ry2 = min(out_h - 1, int((max_y + 1) * scale_y) + 8)

    # Refine bounding box and center at full model resolution for +-1px accuracy
    full_px = rgb.load()
    f_min_x, f_max_x = rx2, rx1
    f_min_y, f_max_y = ry2, ry1
    f_cnt = 0
    for yy in range(ry1, ry2 + 1):
        for xx in range(rx1, rx2 + 1):
            if _is_spotify_green(*full_px[xx, yy]):
                f_cnt += 1
                if xx < f_min_x:
                    f_min_x = xx
                if xx > f_max_x:
                    f_max_x = xx
                if yy < f_min_y:
                    f_min_y = yy
                if yy > f_max_y:
                    f_max_y = yy

    if f_cnt < 100:
        return None

    cx = int(round((f_min_x + f_max_x) / 2.0))
    cy = int(round((f_min_y + f_max_y) / 2.0))

    # Reject Spotify's Pause button (||): two dark vertical bars with a bright
    # green vertical gap down the center. Play (▶) has a solid dark center.
    bw_f = f_max_x - f_min_x + 1
    bh_f = f_max_y - f_min_y + 1
    if bw_f >= 12 and bh_f >= 12:
        def _is_dark_glyph(x: int, y: int) -> bool:
            r, g, b = full_px[x, y]
            return not _is_spotify_green(r, g, b) and max(r, g, b) < 140

        half_y = max(2, int(bh_f * 0.18))
        y_span = range(max(f_min_y, cy - half_y), min(f_max_y, cy + half_y) + 1)
        span_len = max(1, len(y_span))
        center_green = sum(1 for yy in y_span if _is_spotify_green(*full_px[cx, yy]))
        left_x = max(f_min_x, int(round(cx - bw_f * 0.14)))
        right_x = min(f_max_x, int(round(cx + bw_f * 0.14)))
        left_dark = sum(1 for yy in y_span if _is_dark_glyph(left_x, yy))
        right_dark = sum(1 for yy in y_span if _is_dark_glyph(right_x, yy))
        if (
            center_green >= span_len * 0.6
            and left_dark >= span_len * 0.5
            and right_dark >= span_len * 0.5
        ):
            return None

    return {
        "x": cx,
        "y": cy,
        "bbox": (f_min_x, f_min_y, f_max_x, f_max_y),
        "confidence": round(min(0.99, 0.6 + score / 100.0), 3),
    }

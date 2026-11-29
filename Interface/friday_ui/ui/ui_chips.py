"""
Shared file-reference chip, path shortening, and vector micro-icon helpers
for Friday's matte dark AI assistant interface.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

try:
    from PyQt6.QtCore import QPointF, QRectF, Qt
    from PyQt6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetricsF,
        QPainter,
        QPainterPath,
        QPen,
    )
except ImportError:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import (
        QBrush,
        QColor,
        QFont,
        QFontMetricsF,
        QPainter,
        QPainterPath,
        QPen,
    )


_BACKTICK_OR_PATH_RE = re.compile(
    r"(`[^`]+`"
    r"|(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}"
    r"|\b[A-Za-z0-9_.-]+\.(?:py|md|json|ts|tsx|js|jsx|sh|cpp|hpp|h|c|txt|csv|yaml|yml|toml|html|css|log)\b)"
)

_UI_FONT_FAMILIES = [
    "Inter",
    "Geist",
    "Adwaita Sans",
    "Fira Sans",
    "Segoe UI",
    "Sans Serif",
]

_MONO_FONT_FAMILIES = [
    "JetBrains Mono",
    "JetBrains Mono NL",
    "Adwaita Mono",
    "Fira Code",
    "Monospace",
]


def make_ui_font(
    pixel_size: int,
    weight: QFont.Weight = QFont.Weight.Normal,
    letter_spacing_px: float = 0.0,
) -> QFont:
    """Create a DPI-consistent geometric sans-serif QFont using exact pixel sizing."""
    font = QFont()
    if hasattr(font, "setFamilies"):
        font.setFamilies(_UI_FONT_FAMILIES)
    else:
        font.setFamily(_UI_FONT_FAMILIES[0])
    font.setStyleHint(QFont.StyleHint.SansSerif)
    font.setPixelSize(max(1, int(pixel_size)))
    font.setWeight(weight)
    if letter_spacing_px != 0.0:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(letter_spacing_px))
    return font


def make_mono_font(
    pixel_size: int,
    weight: QFont.Weight = QFont.Weight.Normal,
) -> QFont:
    """Create a DPI-consistent tabular monospace QFont using exact pixel sizing."""
    font = QFont()
    if hasattr(font, "setFamilies"):
        font.setFamilies(_MONO_FONT_FAMILIES)
    else:
        font.setFamily(_MONO_FONT_FAMILIES[0])
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(max(1, int(pixel_size)))
    font.setWeight(weight)
    return font

_FILE_EXT_RE = re.compile(
    r"\.(?:py|md|json|ts|tsx|js|jsx|sh|cpp|hpp|h|c|txt|csv|yaml|yml|toml|html|css|log)$",
    re.IGNORECASE,
)


def smart_short_path(raw: str, max_segments: int = 2) -> str:
    """Shorten a long filesystem path to its trailing ``max_segments`` components."""
    text = " ".join((raw or "").split()).strip("`")
    if not text:
        return ""
    if text.startswith(">_ "):
        return text
    if "/" not in text or " " in text:
        return text
    parts = [p for p in text.split("/") if p]
    if len(parts) <= max_segments:
        return text
    return "/".join(parts[-max_segments:])


def format_elapsed(seconds: float) -> str:
    """Format elapsed duration cleanly (e.g. '25s', '42.5s', '4m')."""
    secs = max(0.0, float(seconds or 0.0))
    if secs >= 60.0:
        mins = int(secs // 60)
        rem = int(secs % 60)
        return f"{mins}m {rem}s" if rem > 0 else f"{mins}m"
    if secs >= 10.0:
        return f"{int(round(secs))}s"
    return f"{secs:.1f}s"


def classify_chip_kind(token: str) -> str:
    """Classify whether a token represents a 'file' or 'cmd' reference."""
    clean = (token or "").strip().strip("`")
    if clean.startswith(">_") or " " in clean or "(" in clean:
        if _FILE_EXT_RE.search(clean) and " " not in clean:
            return "file"
        return "cmd"
    if _FILE_EXT_RE.search(clean) or "/" in clean:
        return "file"
    return "cmd"


def tokenize_file_refs(text: str) -> List[Tuple[str, bool, str]]:
    """Split text into ``(segment, is_chip, kind)`` tuples for inline pill rendering."""
    raw = text or ""
    if not raw:
        return []
    tokens: List[Tuple[str, bool, str]] = []
    pos = 0
    for match in _BACKTICK_OR_PATH_RE.finditer(raw):
        start, end = match.span()
        if start > pos:
            tokens.append((raw[pos:start], False, ""))
        matched = match.group(0)
        clean = matched.strip("`")
        kind = classify_chip_kind(clean)
        display = smart_short_path(clean) if kind == "file" else clean
        tokens.append((display, True, kind))
        pos = end
    if pos < len(raw):
        tokens.append((raw[pos:], False, ""))
    return tokens


def draw_ref_icon(
    p: QPainter,
    rect: QRectF,
    color: QColor,
    kind: str = "file",
) -> None:
    """Draw a crisp 10px vector file or terminal glyph inside ``rect``."""
    p.save()
    cx = rect.center().x()
    cy = rect.center().y()
    pen = QPen(color, 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "cmd":
        # Mini terminal chevron '>_'
        p.drawLine(QPointF(cx - 3.6, cy - 2.4), QPointF(cx - 1.0, cy))
        p.drawLine(QPointF(cx - 1.0, cy), QPointF(cx - 3.6, cy + 2.4))
        p.drawLine(QPointF(cx + 0.4, cy + 2.4), QPointF(cx + 3.6, cy + 2.4))
    else:
        # Mini document page with folded corner
        w = 7.4
        h = 9.0
        left = cx - w * 0.5
        top = cy - h * 0.5
        fold = 2.4
        doc = QPainterPath()
        doc.moveTo(left, top)
        doc.lineTo(left + w - fold, top)
        doc.lineTo(left + w, top + fold)
        doc.lineTo(left + w, top + h)
        doc.lineTo(left, top + h)
        doc.closeSubpath()
        p.drawPath(doc)
        p.drawLine(QPointF(left + w - fold, top), QPointF(left + w - fold, top + fold))
        p.drawLine(QPointF(left + w - fold, top + fold), QPointF(left + w, top + fold))
    p.restore()


def draw_file_chip(
    p: QPainter,
    rect: QRectF,
    label: str,
    font: QFont,
    bg_color: QColor,
    border_color: QColor,
    text_color: QColor,
    icon_color: Optional[QColor] = None,
    kind: str = "file",
    radius: float = 5.0,
) -> None:
    """Paint a single rounded file/command reference chip inside ``rect``."""
    path = QPainterPath()
    path.addRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
    p.fillPath(path, QBrush(bg_color))
    p.setPen(QPen(border_color, 1.0))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)

    icon_r = QRectF(rect.left() + 5.0, rect.top() + (rect.height() - 11.0) * 0.5, 11.0, 11.0)
    draw_ref_icon(p, icon_r, icon_color or text_color, kind=kind)

    text_left = icon_r.right() + 4.0
    text_w = max(8.0, rect.right() - 6.0 - text_left)
    fm = QFontMetricsF(font)
    elided = fm.elidedText(label, Qt.TextElideMode.ElideMiddle, text_w)
    p.setFont(font)
    p.setPen(text_color)
    p.drawText(
        QRectF(text_left, rect.top(), text_w, rect.height()),
        int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
        elided,
    )


def draw_inline_chips_text(
    p: QPainter,
    rect: QRectF,
    text: str,
    text_font: QFont,
    chip_font: QFont,
    text_color: QColor,
    chip_bg: QColor,
    chip_border: QColor,
    chip_text: QColor,
) -> None:
    """Render a single-line string containing inline file/code reference pills."""
    tokens = tokenize_file_refs(text)
    if not tokens:
        return

    fm_text = QFontMetricsF(text_font)
    fm_chip = QFontMetricsF(chip_font)
    cur_x = rect.left()
    max_x = rect.right()
    cy = rect.center().y()
    chip_h = min(rect.height() - 2.0, 19.0)

    for idx, (seg, is_chip, kind) in enumerate(tokens):
        avail = max_x - cur_x
        has_more = idx < (len(tokens) - 1)
        if avail <= 10.0:
            break

        if not is_chip:
            p.setFont(text_font)
            p.setPen(text_color)
            seg_w = fm_text.horizontalAdvance(seg)
            # If remaining space after this plain token is too narrow for the next token,
            # show clean trailing ellipsis instead of dangling words like "and".
            next_min = 34.0 if (has_more and tokens[idx + 1][1]) else 14.0
            if seg_w <= avail and (not has_more or (avail - seg_w) >= next_min):
                p.drawText(
                    QRectF(cur_x, rect.top(), seg_w + 1.0, rect.height()),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    seg,
                )
                cur_x += seg_w
            else:
                target_text = (seg.rstrip() + "...") if has_more and seg_w <= avail else seg
                elided = fm_text.elidedText(target_text, Qt.TextElideMode.ElideRight, avail)
                p.drawText(
                    QRectF(cur_x, rect.top(), avail, rect.height()),
                    int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    elided,
                )
                break
        else:
            chip_label = smart_short_path(seg) if kind == "file" else seg
            natural_w = 5.0 + 11.0 + 4.0 + fm_chip.horizontalAdvance(chip_label) + 6.0
            chip_w = min(avail, max(36.0, natural_w))
            if chip_w < 32.0:
                break
            chip_rect = QRectF(cur_x, cy - chip_h * 0.5, chip_w, chip_h)
            draw_file_chip(
                p,
                chip_rect,
                chip_label,
                chip_font,
                chip_bg,
                chip_border,
                chip_text,
                icon_color=chip_text,
                kind=kind,
                radius=5.0,
            )
            cur_x += chip_w + 2.0

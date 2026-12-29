"""Bounded local storage for visible conversation turns."""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

MAX_CONVERSATIONS = 40
MAX_TURNS = 16
MAX_MESSAGE_LENGTH = 6000
MAX_HISTORY_BYTES = 1_048_576
TERMINAL_STATUSES = frozenset({"done", "failed", "blocked", "cancelled", "interrupted"})


_MONTH_ABBR = ("", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def format_relative_time(updated_at: float, now: float | None = None) -> str:
    """Format a POSIX timestamp as a concise human-readable relative label."""
    current = time.time() if now is None else float(now)
    delta = max(0.0, current - float(updated_at))
    if delta < 60:
        return "Just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    try:
        dt = datetime.fromtimestamp(updated_at).astimezone()
        now_dt = datetime.fromtimestamp(current).astimezone()
    except (OSError, OverflowError, ValueError):
        return f"{int(delta // 3600)}h ago"
    day_diff = (now_dt.date() - dt.date()).days
    if day_diff <= 0:
        return f"{max(1, int(delta // 3600))}h ago"
    if day_diff == 1:
        return "Yesterday"
    if day_diff < 7:
        return f"{day_diff}d ago"
    month = _MONTH_ABBR[dt.month]
    if dt.year == now_dt.year:
        return f"{month} {dt.day}"
    return f"{month} {dt.day}, {dt.year}"


@dataclass
class Exchange:
    user: str
    assistant: str = ""
    status: str = ""
    task_id: str = ""
    attachments: tuple[str, ...] = ()
    include_screen: bool = False
    read_only: bool = False
    speak_reply: bool = False

    def saved_record(self) -> dict[str, str]:
        """Persist only user-visible dialogue and the outcome."""
        user, assistant = self.user, self.assistant
        for path in self.attachments:
            basename = Path(path).name
            user = user.replace(path, basename)
            assistant = assistant.replace(path, basename)
        return {
            "user": user[:MAX_MESSAGE_LENGTH],
            "assistant": assistant[:MAX_MESSAGE_LENGTH],
            "status": self.status if self.status in TERMINAL_STATUSES else "interrupted",
        }


@dataclass
class Conversation:
    id: str
    title: str
    updated_at: float = field(default_factory=time.time)
    turns: list[Exchange] = field(default_factory=list)

    def saved_record(self) -> dict:
        title = self.title
        for turn in self.turns:
            for path in turn.attachments:
                title = title.replace(path, Path(path).name)
        return {
            "id": self.id,
            "title": title[:120],
            "updated_at": self.updated_at,
            "turns": [turn.saved_record() for turn in self.turns[-MAX_TURNS:]],
        }


def load_history(path: Path) -> dict[str, Conversation]:
    """Read a versioned history file and ignore invalid or unsupported entries."""
    try:
        with path.open("rb") as stream:
            encoded = stream.read(MAX_HISTORY_BYTES + 1)
        if len(encoded) > MAX_HISTORY_BYTES:
            return {}
        data = json.loads(encoded)
    except (OSError, ValueError, RecursionError):
        return {}

    if not isinstance(data, dict) or data.get("version") != 1:
        return {}
    records = data.get("conversations")
    if not isinstance(records, list):
        return {}

    conversations = {}
    for record in records[:MAX_CONVERSATIONS]:
        if not isinstance(record, dict):
            continue
        ident, title = record.get("id"), record.get("title")
        updated = record.get("updated_at")
        turns = record.get("turns")
        if (
            not isinstance(ident, str) or not 0 < len(ident) <= 128
            or not isinstance(title, str) or not title or not isinstance(turns, list)
            or type(updated) not in (int, float) or not 0 <= updated < 253402300799
            or not math.isfinite(updated)
        ):
            continue
        items = []
        for turn in turns[-MAX_TURNS:]:
            if not isinstance(turn, dict):
                continue
            user, assistant, status = (turn.get(key) for key in ("user", "assistant", "status"))
            if isinstance(user, str) and isinstance(assistant, str) and isinstance(status, str):
                items.append(Exchange(
                    user[:MAX_MESSAGE_LENGTH],
                    assistant[:MAX_MESSAGE_LENGTH],
                    status if status in TERMINAL_STATUSES else "interrupted",
                ))
        if items:
            conversations[ident] = Conversation(ident, title[:120], float(updated), items)
    return conversations


def save_history(path: Path, records: list[dict]) -> bool:
    """Write newest entries first to a private file and atomically replace the previous snapshot."""
    prefix = b'{"version":1,"conversations":['
    size = len(prefix) + len(b"]}")
    encoded = []
    for record in records:
        entry = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace")
        added = len(entry) + bool(encoded)
        if size + added > MAX_HISTORY_BYTES:
            break
        encoded.append(entry)
        size += added

    temporary_path = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", dir=path.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(prefix + b",".join(encoded) + b"]}")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
        return True
    except OSError:
        logger.warning("Could not save conversation history", exc_info=True)
        return False
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not remove temporary history file", exc_info=True)

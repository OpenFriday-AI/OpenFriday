"""
Friday Harness - Lightweight Episodic Recipe Memory
===================================================
Private, local-only SQLite store for verified successful tool trajectories.

Privacy & safety invariants:
- Never persists trajectories from sensitive capabilities (`passwords`, `banking`)
  or trajectories that invoked sensitive tools (`lookup_password_entry`,
  `login_account`, `check_bank_balance`, `pay_bill`, `checkout_order`).
- Scrubs secrets via `redact_secrets`, strips emojis via `ActionParser.strip_emojis`,
  and parameterizes emails, URLs, file paths, quoted strings, bracketed lists,
  dates/times, and numeric literals before persistence.
- Thread-safe across background worker threads via `threading.Lock` and
  `sqlite3.connect(..., check_same_thread=False)`.
- Fast bilingual EN/ES retrieval (< 2 ms) with zero external embedding models.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from friday_harness.action_parser import ActionParser
from friday_harness.safety import redact_secrets


SENSITIVE_TOOLS = frozenset({
    "lookup_password_entry",
    "login_account",
    "check_bank_balance",
    "pay_bill",
    "checkout_order",
})

SENSITIVE_CAPABILITIES = frozenset({
    "passwords",
    "banking",
})

_DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "friday" / "episodic_recipes.db"

_HEADER_LINE = (
    "Verified Past Patterns (for reference, adapt exact values from Step Instruction):"
)

# ---------------------------------------------------------------------------
# Scrubbing & Parameterization Patterns
# ---------------------------------------------------------------------------

_REDACTED_MARKER_RE = re.compile(r"\[REDACTED(?:_[A-Z0-9_]+)?\]")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"\bhttps?://[^\s'\"<>)\]]+")

# Matches absolute paths (/a/b.ext), home-relative (~/a/b.ext), relative (./a/b, ../a/b),
# or directory-qualified paths (Downloads/invoice_raw.pdf).
_DIR_PATH_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"'=:,]))"
    r"(?:~|\.{1,2})?/(?:[^\s'\"<>)\],;:]+)"
    r"|(?:(?<=^)|(?<=[\s(\[\"'=:,]))"
    r"[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-/]+"
)

# Matches standalone filenames with common extensions (avoids version numbers like "3.14").
_STANDALONE_FILE_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[\"'=:,]))"
    r"[A-Za-z0-9_.\-]+\.(?:tar\.gz|tar\.bz2|tar\.xz|tgz|tar|csv|tsv|xlsx|xls|"
    r"png|jpg|jpeg|webp|gif|svg|pdf|py|md|txt|json|yaml|yml|docx|doc|zip|sh|log)"
    r"(?=$|[\s)\],;:\"'?!.])",
    re.IGNORECASE,
)

_BRACKET_LIST_RE = re.compile(r"\[[^\[\]]*\]")
_DOUBLE_QUOTED_RE = re.compile(r'"([^"\n\r]+)"')
_SINGLE_QUOTED_RE = re.compile(r"(?<![A-Za-z0-9_])'([^'\n\r]+)'(?![A-Za-z0-9_])")
_ISO_DATETIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:am|pm))?\b", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?:[$€£¥]\s*\d+(?:[.,]\d+)?|\b\d+(?:[xX×]\d+)+\b|\b\d+(?:[.,]\d+)?%?)"
)
_PLACEHOLDER_ONLY_RE = re.compile(r"^<[A-Z0-9_]+>$")

_PATH_ARG_KEYS = frozenset({
    "path",
    "file_path",
    "filepath",
    "src",
    "dst",
    "source",
    "dest",
    "destination",
    "output_path",
    "input_path",
    "target",
    "target_path",
    "filename",
    "file",
    "directory",
    "dir",
    "folder",
    "archive_path",
    "attachment",
    "attachments",
})

_EXT_TO_PLACEHOLDER: Tuple[Tuple[str, str], ...] = (
    (".tar.gz", "<TAR_PATH>"),
    (".tar.bz2", "<TAR_PATH>"),
    (".tar.xz", "<TAR_PATH>"),
    (".tgz", "<TAR_PATH>"),
    (".tar", "<TAR_PATH>"),
    (".csv", "<CSV_PATH>"),
    (".png", "<PNG_PATH>"),
    (".pdf", "<PDF_PATH>"),
    (".py", "<PY_PATH>"),
    (".md", "<MD_PATH>"),
)

_PLACEHOLDER_TO_CONCEPT: Dict[str, str] = {
    "<CSV_PATH>": "spreadsheet",
    "<PNG_PATH>": "image",
    "<PDF_PATH>": "document",
    "<PY_PATH>": "code",
    "<MD_PATH>": "note",
    "<TAR_PATH>": "archive",
    "<EMAIL>": "email",
    "<URL>": "web",
}

_EXT_TO_CONCEPT: Dict[str, str] = {
    ".csv": "spreadsheet",
    ".tsv": "spreadsheet",
    ".xlsx": "spreadsheet",
    ".xls": "spreadsheet",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".gif": "image",
    ".pdf": "document",
    ".docx": "document",
    ".md": "note",
    ".py": "code",
    ".tar": "archive",
    ".tgz": "archive",
    ".tar.gz": "archive",
    ".zip": "archive",
}

# ---------------------------------------------------------------------------
# Bilingual EN/ES Stopwords & Canonical Token Normalization
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    # English
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "i", "in", "into", "is", "it", "its", "me", "my", "of", "on",
    "or", "our", "please", "put", "saying", "that", "the", "their", "them",
    "then", "there", "these", "this", "to", "up", "us", "with", "you", "your",
    # Spanish
    "al", "con", "de", "del", "diciendo", "el", "ella", "ellas", "ellos",
    "en", "es", "esa", "ese", "eso", "esta", "este", "esto", "favor", "la",
    "las", "le", "les", "lo", "los", "me", "mi", "mis", "o", "para", "por",
    "que", "se", "sin", "su", "sus", "te", "tu", "tus", "un", "una", "unas",
    "uno", "unos", "y",
    # Generic placeholder noise
    "text", "value", "list", "dict", "none", "path", "redacted",
})

_BILINGUAL_CANONICAL: Dict[str, str] = {
    # Email & messaging
    "correo": "email",
    "correos": "email",
    "mail": "email",
    "mails": "email",
    "emails": "email",
    "email": "email",
    "borrador": "draft",
    "borradores": "draft",
    "draft": "draft",
    "drafts": "draft",
    "drafting": "draft",
    "drafted": "draft",
    "redactar": "draft",
    "redacta": "draft",
    "compose": "draft",
    "composing": "draft",
    "guardar": "save",
    "guarda": "save",
    "guardado": "save",
    "save": "save",
    "saving": "save",
    "saved": "save",
    "almacenar": "save",
    "enviar": "send",
    "envia": "send",
    "mandar": "send",
    "manda": "send",
    "send": "send",
    "sending": "send",
    "sent": "send",
    "responder": "reply",
    "responde": "reply",
    "respuesta": "reply",
    "reply": "reply",
    "replying": "reply",
    "replied": "reply",
    "asunto": "subject",
    "subject": "subject",
    "mensaje": "message",
    "mensajes": "message",
    "message": "message",
    "messages": "message",
    "bandeja": "inbox",
    "inbox": "inbox",
    "unread": "unread",
    "revisar": "check",
    "revisa": "check",
    "leer": "read",
    "lee": "read",
    "read": "read",
    "resumir": "summary",
    "resume": "summary",
    "resumen": "summary",
    "summarize": "summary",
    "summarizing": "summary",
    "summary": "summary",
    # Spreadsheets & tables
    "spreadsheet": "spreadsheet",
    "spreadsheets": "spreadsheet",
    "hoja": "spreadsheet",
    "calculo": "spreadsheet",
    "csv": "spreadsheet",
    "excel": "spreadsheet",
    "tabla": "spreadsheet",
    "agregar": "append",
    "agrega": "append",
    "anadir": "append",
    "anade": "append",
    "add": "append",
    "adding": "append",
    "added": "append",
    "append": "append",
    "appending": "append",
    "appended": "append",
    "insertar": "append",
    "inserta": "append",
    "fila": "row",
    "filas": "row",
    "row": "row",
    "rows": "row",
    "gasto": "expense",
    "gastos": "expense",
    "expense": "expense",
    "expenses": "expense",
    "presupuesto": "budget",
    "budget": "budget",
    "sumar": "sum",
    "suma": "sum",
    "sum": "sum",
    "summing": "sum",
    "summed": "sum",
    "total": "sum",
    "calcular": "sum",
    "calcula": "sum",
    "columna": "column",
    "columnas": "column",
    "column": "column",
    "columns": "column",
    "col": "column",
    "actualizar": "update",
    "actualiza": "update",
    "update": "update",
    "updating": "update",
    "updated": "update",
    "editar": "update",
    "edita": "update",
    "edit": "update",
    "modificar": "update",
    # Files, folders & archives
    "archivo": "file",
    "archivos": "file",
    "fichero": "file",
    "ficheros": "file",
    "file": "file",
    "files": "file",
    "carpeta": "folder",
    "carpetas": "folder",
    "directorio": "folder",
    "folder": "folder",
    "folders": "folder",
    "directory": "folder",
    "crear": "create",
    "crea": "create",
    "create": "create",
    "creating": "create",
    "created": "create",
    "mkdir": "create",
    "mover": "move",
    "mueve": "move",
    "move": "move",
    "moving": "move",
    "moved": "move",
    "renombrar": "rename",
    "renombra": "rename",
    "renombrandolo": "rename",
    "rename": "rename",
    "renaming": "rename",
    "renamed": "rename",
    "copiar": "copy",
    "copia": "copy",
    "copy": "copy",
    "copying": "copy",
    "copied": "copy",
    "borrar": "delete",
    "borra": "delete",
    "eliminar": "delete",
    "elimina": "delete",
    "delete": "delete",
    "deleting": "delete",
    "remove": "delete",
    "comprimir": "archive",
    "comprime": "archive",
    "empaquetar": "archive",
    "empaqueta": "archive",
    "pack": "archive",
    "archive": "archive",
    "tar": "archive",
    "zip": "archive",
    "descargas": "downloads",
    "downloads": "downloads",
    "documento": "document",
    "documentos": "document",
    "document": "document",
    "documents": "document",
    "pdf": "document",
    "nota": "note",
    "notas": "note",
    "note": "note",
    "notes": "note",
    "markdown": "note",
    # Media & images
    "reproducir": "play",
    "reproduce": "play",
    "pon": "play",
    "poner": "play",
    "tocar": "play",
    "play": "play",
    "playing": "play",
    "played": "play",
    "musica": "music",
    "cancion": "music",
    "canciones": "music",
    "song": "music",
    "songs": "music",
    "track": "music",
    "music": "music",
    "pausar": "pause",
    "pausa": "pause",
    "pause": "pause",
    "volumen": "volume",
    "volume": "volume",
    "imagen": "image",
    "imagenes": "image",
    "foto": "image",
    "fotos": "image",
    "image": "image",
    "images": "image",
    "photo": "image",
    "photos": "image",
    "picture": "image",
    "png": "image",
    "jpg": "image",
    "redimensionar": "resize",
    "redimensiona": "resize",
    "resize": "resize",
    "resizing": "resize",
    "resized": "resize",
    "thumbnail": "resize",
    "thumb": "resize",
    # Web & search
    "buscar": "search",
    "busca": "search",
    "busqueda": "search",
    "search": "search",
    "searching": "search",
    "searched": "search",
    "investigar": "search",
    "find": "search",
    "lookup": "search",
    "web": "web",
    "internet": "web",
    "pagina": "web",
    "sitio": "web",
    "website": "web",
    "browser": "web",
    "navegador": "web",
    "abrir": "open",
    "abre": "open",
    "open": "open",
    "opening": "open",
    "opened": "open",
    "launch": "open",
    # Calendar & tasks
    "calendario": "calendar",
    "calendar": "calendar",
    "evento": "calendar",
    "eventos": "calendar",
    "event": "calendar",
    "events": "calendar",
    "reunion": "calendar",
    "meeting": "calendar",
    "cita": "calendar",
    "recordatorio": "task",
    "recordatorios": "task",
    "reminder": "task",
    "reminders": "task",
    "tarea": "task",
    "tareas": "task",
    "todo": "task",
    "task": "task",
    "tasks": "task",
    "agendar": "schedule",
    "agenda": "schedule",
    "programar": "schedule",
    "schedule": "schedule",
    "scheduling": "schedule",
    # GUI & system
    "clic": "click",
    "click": "click",
    "pulsar": "click",
    "presionar": "click",
    "press": "click",
    "boton": "click",
    "button": "click",
    "captura": "screenshot",
    "pantalla": "screenshot",
    "screenshot": "screenshot",
    "portapapeles": "clipboard",
    "clipboard": "clipboard",
    "ventana": "window",
    "window": "window",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_accents(text: str) -> str:
    """Strips diacritics via Unicode NFD normalization."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _normalize_tool_name(raw: Any) -> str:
    """Normalizes a tool name (strips leading 'computer.' and call parens)."""
    name = str(raw or "").strip()
    if not name:
        return ""
    if "(" in name:
        name = name.split("(", 1)[0].strip()
    if name.lower().startswith("computer."):
        name = name.split(".", 1)[1].strip()
    return name


def _path_placeholder(path_str: str) -> str:
    """Maps a path or filename string to an extension-typed placeholder."""
    lowered = path_str.strip().rstrip("/").lower()
    for ext, placeholder in _EXT_TO_PLACEHOLDER:
        if lowered.endswith(ext):
            return placeholder
    return "<PATH>"


def _parameterize_text(text: str) -> str:
    """Redacts secrets, strips emojis, and parameterizes PII/instance literals."""
    if not text:
        return ""
    cleaned = str(redact_secrets(str(text)))
    cleaned = ActionParser.strip_emojis(cleaned)
    cleaned = _REDACTED_MARKER_RE.sub("<REDACTED>", cleaned)
    cleaned = _EMAIL_RE.sub("<EMAIL>", cleaned)
    cleaned = _URL_RE.sub("<URL>", cleaned)
    cleaned = _DIR_PATH_RE.sub(lambda m: _path_placeholder(m.group(0)), cleaned)
    cleaned = _STANDALONE_FILE_RE.sub(lambda m: _path_placeholder(m.group(0)), cleaned)

    # Collapse bracketed lists (including nested lists) into <LIST>.
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _BRACKET_LIST_RE.sub("<LIST>", cleaned)

    def _replace_quoted(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if _PLACEHOLDER_ONLY_RE.match(inner):
            return inner
        return "<TEXT>"

    cleaned = _DOUBLE_QUOTED_RE.sub(_replace_quoted, cleaned)
    cleaned = _SINGLE_QUOTED_RE.sub(_replace_quoted, cleaned)
    cleaned = _ISO_DATETIME_RE.sub("<VALUE>", cleaned)
    cleaned = _TIME_RE.sub("<VALUE>", cleaned)
    cleaned = _NUMBER_RE.sub("<VALUE>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _parameterize_arg_value(key: str, value: Any) -> str:
    """Converts a tool argument value into a safe, PII-free placeholder."""
    redacted = redact_secrets({key: value})[key]
    if redacted is None:
        return "<VALUE>"
    if isinstance(redacted, bool):
        return "true" if redacted else "false"
    if isinstance(redacted, (int, float)):
        return "<VALUE>"
    if isinstance(redacted, (list, tuple)):
        return "<LIST>"
    if isinstance(redacted, dict):
        return "<DICT>"

    text = ActionParser.strip_emojis(str(redacted)).strip()
    if not text:
        return "<TEXT>"
    if _REDACTED_MARKER_RE.search(text):
        return "<REDACTED>"
    if _EMAIL_RE.search(text):
        return "<EMAIL>"
    if _URL_RE.search(text):
        return "<URL>"

    key_norm = str(key).strip().lower()
    if (
        key_norm in _PATH_ARG_KEYS
        or text.startswith(("/", "~/", "./", "../"))
        or bool(_STANDALONE_FILE_RE.fullmatch(text))
    ):
        return _path_placeholder(text)

    if (
        _ISO_DATETIME_RE.fullmatch(text)
        or _TIME_RE.fullmatch(text)
        or _NUMBER_RE.fullmatch(text)
    ):
        return "<VALUE>"

    return "<TEXT>"


def _extract_tokens(text: str, *, include_ext_concepts: bool = True) -> List[str]:
    """Extracts lowercased, NFD-accent-stripped, bilingual-canonicalized content tokens."""
    if not text:
        return []

    tokens: List[str] = []
    seen: Set[str] = set()

    def _add(tok: str) -> None:
        if not tok or len(tok) < 2 or tok in _STOPWORDS:
            return
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    # Extract concept hints from placeholders like <CSV_PATH> or <EMAIL>.
    for placeholder, concept in _PLACEHOLDER_TO_CONCEPT.items():
        if placeholder in text:
            _add(concept)

    # Extract concept hints from raw file extensions in queries (e.g. "expenses.csv").
    if include_ext_concepts:
        lowered = text.lower()
        for ext, concept in _EXT_TO_CONCEPT.items():
            if re.search(rf"[a-z0-9_\-]{re.escape(ext)}(?:$|[^a-z0-9_])", lowered):
                _add(concept)

    # Remove placeholders before tokenizing words.
    stripped = re.sub(r"<[A-Z0-9_]+>", " ", text)
    stripped = _strip_accents(stripped).lower()

    for raw_tok in re.findall(r"[a-z0-9]+", stripped):
        if raw_tok.isdigit():
            continue
        if raw_tok in _STOPWORDS:
            continue
        canonical = _BILINGUAL_CANONICAL.get(raw_tok, raw_tok)
        _add(canonical)

    return tokens


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------

@dataclass
class EpisodicRecipe:
    """Compact, PII-scrubbed record of a verified successful tool trajectory."""

    recipe_id: str
    intent_template: str
    capability: str
    tool_sequence: List[str]
    keywords: List[str]
    success_count: int = 1
    last_used_at: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "intent_template": self.intent_template,
            "capability": self.capability,
            "tool_sequence": list(self.tool_sequence),
            "keywords": list(self.keywords),
            "success_count": int(self.success_count),
            "last_used_at": float(self.last_used_at),
        }


# ---------------------------------------------------------------------------
# Episodic Memory Store
# ---------------------------------------------------------------------------

class EpisodicMemory:
    """Thread-safe local SQLite store for verified episodic tool recipes."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        max_recipes: int = 500,
    ) -> None:
        if db_path is None:
            self._db_path: Union[str, Path] = _DEFAULT_DB_PATH
        else:
            self._db_path = db_path

        self._is_memory = str(self._db_path) == ":memory:"
        if not self._is_memory:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        self._max_recipes = max(1, int(max_recipes))
        self._lock = threading.Lock()
        self._last_ts: float = 0.0
        self._closed = False

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _next_timestamp(self) -> float:
        """Returns a monotonically increasing wall-clock timestamp (call under lock)."""
        now = time.time()
        if now <= self._last_ts:
            now = self._last_ts + 1e-6
        self._last_ts = now
        return now

    def _init_schema(self) -> None:
        with self._lock:
            if not self._is_memory:
                try:
                    self._conn.execute("PRAGMA journal_mode=WAL;")
                except sqlite3.DatabaseError:
                    pass
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS recipes (
                    recipe_id TEXT PRIMARY KEY,
                    intent_template TEXT NOT NULL,
                    capability TEXT NOT NULL,
                    tool_sequence_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    success_count INTEGER NOT NULL DEFAULT 1,
                    last_used_at REAL NOT NULL,
                    UNIQUE(capability, tool_sequence_json)
                );
                CREATE INDEX IF NOT EXISTS idx_recipes_capability
                    ON recipes(capability);
                CREATE INDEX IF NOT EXISTS idx_recipes_last_used
                    ON recipes(last_used_at);
                """
            )
            self._conn.commit()

    def abstract_trajectory(
        self,
        objective: str,
        capability: str,
        tool_history: Sequence[Dict[str, Any]],
    ) -> Optional[EpisodicRecipe]:
        """Scrubs secrets/PII and abstracts a verified trajectory into an EpisodicRecipe."""
        if not tool_history:
            return None

        cap_norm = ActionParser.strip_emojis(str(capability or "")).strip().lower()
        if cap_norm in SENSITIVE_CAPABILITIES:
            return None

        # First pass: strict sensitive-domain / sensitive-tool check across ALL entries.
        tool_sequence: List[str] = []
        tool_names_for_keywords: List[str] = []

        for entry in tool_history:
            if not isinstance(entry, dict):
                continue

            entry_cap = str(
                entry.get("capability") or entry.get("subagent_role") or ""
            ).strip().lower()
            if entry_cap in SENSITIVE_CAPABILITIES:
                return None

            raw_tool = entry.get("tool") or entry.get("name") or ""
            tool_name = _normalize_tool_name(raw_tool)
            if tool_name.lower() in SENSITIVE_TOOLS:
                return None

            # Also inspect actions_executed for any sensitive tool invocations.
            actions_exec = entry.get("actions_executed")
            if isinstance(actions_exec, (list, tuple)):
                for act in actions_exec:
                    act_tool = _normalize_tool_name(act)
                    if act_tool.lower() in SENSITIVE_TOOLS:
                        return None

            # Only keep succeeded tool calls in the compact recipe sequence.
            if entry.get("success") is False:
                continue

            if not tool_name:
                continue

            clean_tool_name = ActionParser.strip_emojis(str(redact_secrets(tool_name))).strip()
            if not clean_tool_name or clean_tool_name.lower() in SENSITIVE_TOOLS:
                return None

            args_raw = entry.get("args")
            arg_parts: List[str] = []
            if isinstance(args_raw, dict):
                for k, v in args_raw.items():
                    if v is None:
                        continue
                    k_clean = ActionParser.strip_emojis(str(k)).strip()
                    if not k_clean:
                        continue
                    v_placeholder = _parameterize_arg_value(k_clean, v)
                    arg_parts.append(f"{k_clean}={v_placeholder}")

            tool_sequence.append(f"{clean_tool_name}({', '.join(arg_parts)})")
            tool_names_for_keywords.append(clean_tool_name)

        if not tool_sequence:
            return None

        intent_template = _parameterize_text(objective or "")
        if not intent_template:
            intent_template = " ; ".join(tool_names_for_keywords)

        # Build bilingual-normalized keywords from parameterized intent + tool names.
        keyword_source = f"{intent_template} " + " ".join(
            name.replace("_", " ") for name in tool_names_for_keywords
        )
        keywords = _extract_tokens(keyword_source, include_ext_concepts=False)

        tool_seq_json = json.dumps(tool_sequence, ensure_ascii=True)
        recipe_id = hashlib.sha256(
            f"{cap_norm}:{tool_seq_json}".encode("utf-8")
        ).hexdigest()[:16]

        return EpisodicRecipe(
            recipe_id=recipe_id,
            intent_template=intent_template,
            capability=cap_norm,
            tool_sequence=tool_sequence,
            keywords=keywords,
            success_count=1,
            last_used_at=0.0,
        )

    def record_success(
        self,
        objective: str,
        capability: str,
        tool_history: Sequence[Dict[str, Any]],
    ) -> Optional[EpisodicRecipe]:
        """Abstracts and persists a verified trajectory, deduplicating and enforcing LRU cap."""
        recipe = self.abstract_trajectory(objective, capability, tool_history)
        if recipe is None:
            return None

        tool_seq_json = json.dumps(recipe.tool_sequence, ensure_ascii=True)

        with self._lock:
            now = self._next_timestamp()
            row = self._conn.execute(
                """
                SELECT recipe_id, intent_template, keywords_json, success_count
                FROM recipes
                WHERE capability = ? AND tool_sequence_json = ?
                """,
                (recipe.capability, tool_seq_json),
            ).fetchone()

            if row is not None:
                existing_keywords: List[str] = json.loads(row["keywords_json"])
                merged_keywords = list(dict.fromkeys(existing_keywords + recipe.keywords))[:48]
                new_count = int(row["success_count"]) + 1
                self._conn.execute(
                    """
                    UPDATE recipes
                    SET success_count = ?, last_used_at = ?, keywords_json = ?
                    WHERE recipe_id = ?
                    """,
                    (
                        new_count,
                        now,
                        json.dumps(merged_keywords, ensure_ascii=True),
                        row["recipe_id"],
                    ),
                )
                self._conn.commit()
                return EpisodicRecipe(
                    recipe_id=str(row["recipe_id"]),
                    intent_template=str(row["intent_template"]),
                    capability=recipe.capability,
                    tool_sequence=list(recipe.tool_sequence),
                    keywords=merged_keywords,
                    success_count=new_count,
                    last_used_at=now,
                )

            recipe.last_used_at = now
            self._conn.execute(
                """
                INSERT INTO recipes (
                    recipe_id,
                    intent_template,
                    capability,
                    tool_sequence_json,
                    keywords_json,
                    success_count,
                    last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    recipe.recipe_id,
                    recipe.intent_template,
                    recipe.capability,
                    tool_seq_json,
                    json.dumps(recipe.keywords, ensure_ascii=True),
                    recipe.success_count,
                    recipe.last_used_at,
                ),
            )

            # Enforce max_recipes via LRU eviction.
            total = int(
                self._conn.execute("SELECT COUNT(*) FROM recipes").fetchone()[0]
            )
            excess = total - self._max_recipes
            if excess > 0:
                self._conn.execute(
                    """
                    DELETE FROM recipes
                    WHERE recipe_id IN (
                        SELECT recipe_id FROM recipes
                        ORDER BY last_used_at ASC, recipe_id ASC
                        LIMIT ?
                    )
                    """,
                    (excess,),
                )

            self._conn.commit()
            return recipe

    def retrieve(
        self,
        query: str,
        capability: Optional[str] = None,
        *,
        top_k: int = 2,
        min_score: float = 0.35,
    ) -> List[EpisodicRecipe]:
        """Retrieves top-k matching recipes using fast bilingual token overlap + IDF."""
        if not query or top_k <= 0:
            return []

        query_tokens = set(_extract_tokens(query, include_ext_concepts=True))
        if not query_tokens:
            return []

        cap_norm = (
            ActionParser.strip_emojis(str(capability)).strip().lower()
            if capability
            else ""
        )

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT recipe_id, intent_template, capability, tool_sequence_json,
                       keywords_json, success_count, last_used_at
                FROM recipes
                """
            ).fetchall()

            if not rows:
                return []

            parsed_rows: List[Tuple[sqlite3.Row, Set[str]]] = []
            doc_freq: Dict[str, int] = {}
            for row in rows:
                kws = set(json.loads(row["keywords_json"]))
                parsed_rows.append((row, kws))
                for tok in kws:
                    doc_freq[tok] = doc_freq.get(tok, 0) + 1

            n_docs = len(parsed_rows)
            idf_cache: Dict[str, float] = {
                tok: math.log((n_docs + 1.0) / (doc_freq.get(tok, 0) + 1.0)) + 1.0
                for tok in query_tokens
            }
            query_idf_sum = sum(idf_cache.values()) or 1.0

            scored: List[Tuple[float, int, float, EpisodicRecipe]] = []
            for row, recipe_tokens in parsed_rows:
                if not recipe_tokens:
                    continue
                overlap = query_tokens & recipe_tokens
                if not overlap:
                    continue

                union_len = len(query_tokens | recipe_tokens)
                jaccard = len(overlap) / union_len if union_len else 0.0
                idf_recall = sum(idf_cache[tok] for tok in overlap) / query_idf_sum

                base_score = 0.40 * jaccard + 0.60 * idf_recall
                cap_bonus = 0.08 if (cap_norm and row["capability"] == cap_norm) else 0.0
                success_count = int(row["success_count"])
                freq_bonus = min(0.05, 0.015 * math.log1p(success_count))
                score = min(1.0, base_score + cap_bonus + freq_bonus)

                if score < min_score:
                    continue

                recipe = EpisodicRecipe(
                    recipe_id=str(row["recipe_id"]),
                    intent_template=str(row["intent_template"]),
                    capability=str(row["capability"]),
                    tool_sequence=list(json.loads(row["tool_sequence_json"])),
                    keywords=list(json.loads(row["keywords_json"])),
                    success_count=success_count,
                    last_used_at=float(row["last_used_at"]),
                )
                scored.append((score, success_count, recipe.last_used_at, recipe))

            scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
            top_recipes = [item[3] for item in scored[:top_k]]

            if top_recipes:
                for recipe in top_recipes:
                    ts = self._next_timestamp()
                    recipe.last_used_at = ts
                    self._conn.execute(
                        "UPDATE recipes SET last_used_at = ? WHERE recipe_id = ?",
                        (ts, recipe.recipe_id),
                    )
                self._conn.commit()

            return top_recipes

    def format_for_prompt(
        self,
        recipes: Sequence[EpisodicRecipe],
        max_chars: int = 450,
    ) -> str:
        """Formats retrieved recipes into a compact, zero-emoji prompt block."""
        if not recipes or max_chars <= 0:
            return ""

        lines: List[str] = [_HEADER_LINE]
        total_len = len(_HEADER_LINE)

        for recipe in recipes:
            intent = ActionParser.strip_emojis(recipe.intent_template).strip()
            seq = ActionParser.strip_emojis(" ; ".join(recipe.tool_sequence)).strip()
            line = f"- {intent} -> {seq}"

            if total_len + 1 + len(line) <= max_chars:
                lines.append(line)
                total_len += 1 + len(line)
            else:
                if len(lines) == 1:
                    remaining = max_chars - total_len - 1
                    if remaining > 4:
                        lines.append(line[: remaining - 3].rstrip() + "...")
                break

        result = ActionParser.strip_emojis("\n".join(lines))
        if len(result) > max_chars:
            if max_chars > 3:
                return result[: max_chars - 3].rstrip() + "..."
            return result[:max_chars]
        return result

    def count(self) -> int:
        """Returns the number of stored recipes."""
        with self._lock:
            return int(
                self._conn.execute("SELECT COUNT(*) FROM recipes").fetchone()[0]
            )

    def close(self) -> None:
        """Closes the underlying SQLite connection safely."""
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

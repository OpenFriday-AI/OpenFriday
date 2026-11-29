"""
Friday Harness - Dynamic Top-K Tool Retriever (Section 2.1)
===========================================================
Zero-dependency, deterministic, <2ms BM25+ tool retriever with bilingual EN/ES
coverage, file-extension boosts, explicit tool-name boosts, mandatory HITL
safety preservation, and alphabetical output ordering for KV-cache stability.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class ToolCatalogEntry:
    """Canonical metadata for a single Friday tool used during top-K retrieval."""

    name: str
    capability: str  # "workspace" | "web" | "personal" | "media" | "gui"
    description: str
    keywords: Tuple[str, ...]
    extensions: Tuple[str, ...] = ()
    is_hitl: bool = False


_TOOL_ALIASES: Dict[str, str] = {
    "screenshot": "take_screenshot",
    "capture_screen": "take_screenshot",
    "capture_desktop": "take_screenshot",
    "tick_todo": "complete_todo",
    "verify_audio": "verify_audio_playback",
    "run_command": "bash",
    "str_replace": "edit_file",
    "mkdir": "create_folder",
    "browser_search": "search",
    "system_update": "run_system_update",
    "type": "type_text",
    "press": "press_key",
    "list_dir": "list_files",
}


def canonicalize_tool_name(name: str) -> str:
    """Normalizes a raw tool name or alias to its canonical Friday tool name."""
    raw = str(name or "").strip()
    if raw.startswith("computer."):
        raw = raw[len("computer."):]
    elif raw.startswith("agent."):
        raw = raw[len("agent."):]
    low = raw.lower().replace("-", "_")
    return _TOOL_ALIASES.get(low, low)


TOOL_CATALOG: Dict[str, ToolCatalogEntry] = {
    # ------------------------------------------------------------------
    # 1. Email (personal)
    # ------------------------------------------------------------------
    "check_email": ToolCatalogEntry(
        name="check_email",
        capability="personal",
        description="Check inbox or mail folder for new or unread email messages.",
        keywords=(
            "email", "mail", "inbox", "unread", "check email", "check inbox",
            "list emails", "messages", "correo", "correos", "abrir correo",
            "revisar correo", "bandeja", "bandeja de entrada", "mensajes",
            "no leidos", "sin leer",
        ),
    ),
    "read_email": ToolCatalogEntry(
        name="read_email",
        capability="personal",
        description="Read the full body of a specific email message by ID, sender, or subject.",
        keywords=(
            "email", "mail", "read email", "open email", "sender", "subject",
            "message", "inbox", "correo", "leer correo", "abrir correo",
            "remitente", "asunto", "mensaje",
        ),
    ),
    "draft_email": ToolCatalogEntry(
        name="draft_email",
        capability="personal",
        description="Compose and save an email draft or reply without sending it.",
        keywords=(
            "email", "mail", "draft", "draft email", "compose", "reply",
            "respond", "write email", "subject", "body", "correo", "borrador",
            "responder", "contestar", "escribir correo", "redactar",
            "responder correo", "guardar borrador",
        ),
    ),
    "sort_email": ToolCatalogEntry(
        name="sort_email",
        capability="personal",
        description="Sort or move matching emails into a target mail folder such as Archive.",
        keywords=(
            "email", "mail", "sort", "archive", "folder", "organize email",
            "move email", "correo", "ordenar correo", "archivar", "clasificar",
            "carpeta", "mover correo",
        ),
    ),
    "delete_spam": ToolCatalogEntry(
        name="delete_spam",
        capability="personal",
        description="Clean and remove spam or junk messages from the mail inbox.",
        keywords=(
            "email", "mail", "spam", "junk", "delete spam", "clean spam",
            "purge spam", "correo", "basura", "eliminar spam", "limpiar spam",
            "correo no deseado",
        ),
    ),
    "send_email": ToolCatalogEntry(
        name="send_email",
        capability="personal",
        description="Send an email directly to a recipient (HITL safety-gated).",
        keywords=(
            "email", "mail", "send", "send email", "deliver", "dispatch",
            "recipient", "correo", "enviar", "enviar correo", "mandar correo",
            "destinatario",
        ),
        is_hitl=True,
    ),
    # ------------------------------------------------------------------
    # 2. Web & Search (web)
    # ------------------------------------------------------------------
    "search": ToolCatalogEntry(
        name="search",
        capability="web",
        description="Search the web for information, weather, facts, or web pages.",
        keywords=(
            "search", "web", "google", "internet", "browser", "lookup",
            "query", "weather", "find online", "buscar", "busqueda",
            "navegador", "clima", "tiempo", "investigar",
        ),
    ),
    "lookup_tutorial": ToolCatalogEntry(
        name="lookup_tutorial",
        capability="web",
        description="Find step-by-step tutorials and guides on a technical or general topic.",
        keywords=(
            "tutorial", "guide", "how to", "learn", "walkthrough", "course",
            "web", "guia", "aprender", "como hacer", "curso",
        ),
    ),
    "read_news": ToolCatalogEntry(
        name="read_news",
        capability="web",
        description="Retrieve recent news headlines and articles on a topic.",
        keywords=(
            "news", "headlines", "articles", "current events", "press",
            "noticias", "titulares", "actualidad", "articulos",
        ),
    ),
    "quick_answer": ToolCatalogEntry(
        name="quick_answer",
        capability="web",
        description="Get a concise factual answer or quick calculation.",
        keywords=(
            "quick answer", "question", "fact", "calculate", "what is",
            "how much", "definition", "convert", "pregunta", "respuesta rapida",
            "calcular", "que es", "cuanto es", "definicion",
        ),
    ),
    "check_documentation": ToolCatalogEntry(
        name="check_documentation",
        capability="web",
        description="Look up official technical documentation and API references.",
        keywords=(
            "documentation", "docs", "api", "reference", "manual", "library",
            "spec", "documentacion", "referencia", "libreria",
        ),
    ),
    "open_url": ToolCatalogEntry(
        name="open_url",
        capability="web",
        description="Open a specific URL or website in the browser.",
        keywords=(
            "url", "link", "website", "webpage", "browse", "open url",
            "http", "https", "enlace", "sitio web", "pagina web", "abrir enlace",
        ),
    ),
    "get_web_content": ToolCatalogEntry(
        name="get_web_content",
        capability="web",
        description="Fetch and extract readable text content from a web page URL.",
        keywords=(
            "web content", "fetch", "scrape", "extract", "read page",
            "webpage", "url", "contenido web", "leer pagina", "extraer texto",
        ),
    ),
    # ------------------------------------------------------------------
    # 3. Documents & Spreadsheets (workspace)
    # ------------------------------------------------------------------
    "find_documents": ToolCatalogEntry(
        name="find_documents",
        capability="workspace",
        description="Search for local documents, PDFs, reports, or presentations by query.",
        keywords=(
            "document", "documents", "find document", "locate", "pdf",
            "report", "presentation", "documento", "documentos",
            "buscar documento", "encontrar documento",
        ),
        extensions=(".pdf", ".docx", ".odt", ".doc", ".md", ".txt"),
    ),
    "take_note": ToolCatalogEntry(
        name="take_note",
        capability="workspace",
        description="Create and save a personal or meeting note with title and content.",
        keywords=(
            "note", "notes", "take note", "jot", "memo", "save note",
            "nota", "notas", "tomar nota", "apunte", "apuntes", "anotar",
        ),
        extensions=(".md", ".txt"),
    ),
    "list_notes": ToolCatalogEntry(
        name="list_notes",
        capability="workspace",
        description="List or search previously saved notes.",
        keywords=(
            "note", "notes", "list notes", "read notes", "view notes",
            "notas", "listar notas", "ver notas", "mis notas", "apuntes",
        ),
    ),
    "draft_report": ToolCatalogEntry(
        name="draft_report",
        capability="workspace",
        description="Draft and save a structured summary or formal report document.",
        keywords=(
            "report", "draft report", "summary", "write report", "document",
            "informe", "reporte", "resumen", "redactar informe", "borrador",
        ),
        extensions=(".md", ".txt", ".html", ".docx"),
    ),
    "create_spreadsheet": ToolCatalogEntry(
        name="create_spreadsheet",
        capability="workspace",
        description="Create a brand-new CSV or spreadsheet file with headers and initial rows.",
        keywords=(
            "spreadsheet", "create spreadsheet", "new spreadsheet", "csv",
            "excel", "calc", "table", "headers", "budget", "hoja",
            "hoja de calculo", "crear hoja", "tabla", "presupuesto",
        ),
        extensions=(".csv", ".tsv", ".xlsx", ".ods"),
    ),
    "update_spreadsheet": ToolCatalogEntry(
        name="update_spreadsheet",
        capability="workspace",
        description="Append rows to an existing CSV or spreadsheet and compute column sums or totals.",
        keywords=(
            "spreadsheet", "update spreadsheet", "append", "append row",
            "add row", "sum", "sum column", "total", "totals", "column",
            "row", "rows", "csv", "excel", "budget", "cost", "expense",
            "hoja", "hoja de calculo", "actualizar hoja", "agregar fila",
            "anadir fila", "sumar", "suma", "columna", "presupuesto", "gasto",
        ),
        extensions=(".csv", ".tsv", ".xlsx", ".ods"),
    ),
    "read_spreadsheet": ToolCatalogEntry(
        name="read_spreadsheet",
        capability="workspace",
        description="Read and inspect rows and columns of a CSV or spreadsheet file.",
        keywords=(
            "spreadsheet", "read spreadsheet", "view spreadsheet", "inspect",
            "csv", "excel", "table", "budget", "hoja", "hoja de calculo",
            "leer hoja", "ver tabla", "presupuesto",
        ),
        extensions=(".csv", ".tsv", ".xlsx", ".ods"),
    ),
    "create_presentation": ToolCatalogEntry(
        name="create_presentation",
        capability="workspace",
        description="Create a slide deck or presentation file with titled slides.",
        keywords=(
            "presentation", "slides", "slide", "deck", "slide deck",
            "powerpoint", "pptx", "impress", "presentacion", "diapositiva",
            "diapositivas", "crear presentacion",
        ),
        extensions=(".pptx", ".odp", ".html"),
    ),
    "review_document": ToolCatalogEntry(
        name="review_document",
        capability="workspace",
        description="Inspect and review the contents and structure of a local document.",
        keywords=(
            "review", "review document", "inspect document", "proofread",
            "document", "revisar documento", "inspeccionar", "documento",
        ),
        extensions=(".md", ".txt", ".docx", ".odt", ".pdf", ".html"),
    ),
    # ------------------------------------------------------------------
    # 4. Calls & Messaging (personal)
    # ------------------------------------------------------------------
    "join_video_call": ToolCatalogEntry(
        name="join_video_call",
        capability="personal",
        description="Join a live video call or online meeting on Zoom, Meet, Webex, or Jitsi (HITL).",
        keywords=(
            "video call", "join call", "join meeting", "zoom", "google meet",
            "meet", "webex", "jitsi", "conference", "videollamada",
            "unirse a llamada", "reunion", "llamada",
        ),
        is_hitl=True,
    ),
    "send_chat_message": ToolCatalogEntry(
        name="send_chat_message",
        capability="personal",
        description="Draft or send a chat message on Slack, Discord, Teams, or WhatsApp (HITL for live send).",
        keywords=(
            "chat", "message", "send message", "draft message", "slack",
            "discord", "teams", "whatsapp", "dm", "channel", "reply",
            "mensaje", "enviar mensaje", "chat", "escribir mensaje",
            "mandar mensaje", "canal",
        ),
        is_hitl=True,
    ),
    "open_slack": ToolCatalogEntry(
        name="open_slack",
        capability="personal",
        description="Open the Slack workspace chat application.",
        keywords=("slack", "open slack", "chat", "workspace", "abrir slack"),
    ),
    "open_discord": ToolCatalogEntry(
        name="open_discord",
        capability="personal",
        description="Open the Discord chat and voice application.",
        keywords=("discord", "open discord", "chat", "server", "abrir discord"),
    ),
    "open_teams": ToolCatalogEntry(
        name="open_teams",
        capability="personal",
        description="Open Microsoft Teams for chat and meetings.",
        keywords=("teams", "microsoft teams", "open teams", "chat", "abrir teams"),
    ),
    "open_whatsapp": ToolCatalogEntry(
        name="open_whatsapp",
        capability="personal",
        description="Open WhatsApp messaging client or WhatsApp Web.",
        keywords=("whatsapp", "open whatsapp", "chat", "abrir whatsapp"),
    ),
    "open_communication_channel": ToolCatalogEntry(
        name="open_communication_channel",
        capability="personal",
        description="Open a specific communication platform and channel.",
        keywords=(
            "communication", "channel", "chat", "open channel", "platform",
            "comunicacion", "canal", "abrir canal",
        ),
    ),
    # ------------------------------------------------------------------
    # 5. Files & Shell (workspace)
    # ------------------------------------------------------------------
    "read_file": ToolCatalogEntry(
        name="read_file",
        capability="workspace",
        description="Read the text contents of a local file on disk.",
        keywords=(
            "read", "read file", "view", "cat", "inspect", "file", "code",
            "source", "leer", "leer archivo", "archivo", "ver archivo",
            "fichero", "codigo",
        ),
        extensions=(".py", ".txt", ".md", ".json", ".yaml", ".yml", ".toml", ".js", ".ts", ".sh", ".html", ".css", ".log"),
    ),
    "create_file": ToolCatalogEntry(
        name="create_file",
        capability="workspace",
        description="Create a new file on disk with specified text content.",
        keywords=(
            "create", "create file", "new file", "save file", "write",
            "file", "script", "crear archivo", "nuevo archivo", "guardar archivo",
            "archivo", "fichero",
        ),
        extensions=(".py", ".txt", ".md", ".json", ".yaml", ".yml", ".js", ".ts", ".sh", ".html"),
    ),
    "write_file": ToolCatalogEntry(
        name="write_file",
        capability="workspace",
        description="Write or overwrite content into a local file.",
        keywords=(
            "write", "write file", "save", "overwrite", "file",
            "escribir", "escribir archivo", "guardar", "archivo",
        ),
        extensions=(".py", ".txt", ".md", ".json", ".yaml", ".yml", ".js", ".ts", ".sh", ".html"),
    ),
    "edit_file": ToolCatalogEntry(
        name="edit_file",
        capability="workspace",
        description="Edit an existing file by replacing a target string with new text.",
        keywords=(
            "edit", "edit file", "modify", "replace", "fix", "patch",
            "update file", "code", "bug", "editar", "editar archivo",
            "modificar", "reemplazar", "corregir", "arreglar", "archivo", "codigo",
        ),
        extensions=(".py", ".txt", ".md", ".json", ".yaml", ".yml", ".js", ".ts", ".sh", ".html", ".css"),
    ),
    "append_file": ToolCatalogEntry(
        name="append_file",
        capability="workspace",
        description="Append text content to the end of an existing file.",
        keywords=(
            "append", "append file", "add line", "add text", "file",
            "agregar", "anadir", "anexar", "archivo",
        ),
        extensions=(".txt", ".md", ".log"),
    ),
    "list_files": ToolCatalogEntry(
        name="list_files",
        capability="workspace",
        description="List files and subdirectories inside a directory.",
        keywords=(
            "list", "list files", "ls", "dir", "directory", "folder",
            "contents", "listar", "listar archivos", "carpeta", "directorio",
            "archivos",
        ),
    ),
    "find_files": ToolCatalogEntry(
        name="find_files",
        capability="workspace",
        description="Find files matching a glob pattern across directories.",
        keywords=(
            "find", "find files", "locate", "search files", "glob", "pattern",
            "buscar", "buscar archivos", "encontrar archivo", "localizar",
            "archivo", "carpeta",
        ),
    ),
    "create_folder": ToolCatalogEntry(
        name="create_folder",
        capability="workspace",
        description="Create a new folder or directory at the specified path.",
        keywords=(
            "create folder", "mkdir", "new folder", "directory", "folder",
            "carpeta", "crear carpeta", "nueva carpeta", "directorio",
        ),
    ),
    "rename_file": ToolCatalogEntry(
        name="rename_file",
        capability="workspace",
        description="Rename a local file or directory to a new name.",
        keywords=(
            "rename", "rename file", "change name", "file",
            "renombrar", "cambiar nombre", "archivo",
        ),
    ),
    "move_file": ToolCatalogEntry(
        name="move_file",
        capability="workspace",
        description="Move a file from a source path into a destination directory.",
        keywords=(
            "move", "move file", "relocate", "transfer file", "directory",
            "folder", "mover", "mover archivo", "carpeta", "archivo",
        ),
    ),
    "organize_downloads": ToolCatalogEntry(
        name="organize_downloads",
        capability="workspace",
        description="Automatically organize files in the Downloads folder by category.",
        keywords=(
            "organize", "downloads", "clean downloads", "sort downloads",
            "tidy", "organizar", "descargas", "ordenar descargas", "limpiar descargas",
        ),
    ),
    "organize_files": ToolCatalogEntry(
        name="organize_files",
        capability="workspace",
        description="Organize files matching a pattern from a source directory into a destination.",
        keywords=(
            "organize", "organize files", "sort files", "group files", "folder",
            "organizar", "organizar archivos", "ordenar archivos", "carpeta",
        ),
    ),
    "move_to_trash": ToolCatalogEntry(
        name="move_to_trash",
        capability="workspace",
        description="Safely move a file or folder to the system Trash.",
        keywords=(
            "trash", "delete", "remove", "recycle", "move to trash", "bin",
            "papelera", "borrar", "eliminar", "basura", "mover a papelera",
        ),
    ),
    "empty_trash": ToolCatalogEntry(
        name="empty_trash",
        capability="workspace",
        description="Permanently empty the system Trash directory (HITL safety-gated).",
        keywords=(
            "empty trash", "clear trash", "purge trash", "trash", "bin",
            "vaciar papelera", "limpiar papelera", "papelera", "basura",
        ),
        is_hitl=True,
    ),
    "open_folder": ToolCatalogEntry(
        name="open_folder",
        capability="workspace",
        description="Open a folder in the desktop file manager.",
        keywords=(
            "open folder", "folder", "directory", "explorer", "file manager",
            "abrir carpeta", "carpeta", "directorio",
        ),
    ),
    "open_file": ToolCatalogEntry(
        name="open_file",
        capability="workspace",
        description="Open a file using its default desktop application.",
        keywords=(
            "open file", "launch file", "file", "abrir archivo", "archivo",
        ),
    ),
    "bash": ToolCatalogEntry(
        name="bash",
        capability="workspace",
        description="Execute a shell command in bash such as pytest, python scripts, or CLI utilities.",
        keywords=(
            "bash", "shell", "terminal", "command", "run", "exec", "pytest",
            "test", "tests", "python", "script", "cli", "ejecutar", "comando",
            "consola", "pruebas",
        ),
        extensions=(".py", ".sh"),
    ),
    # ------------------------------------------------------------------
    # 6. Calendar, Tasks & Timers (personal)
    # ------------------------------------------------------------------
    "check_schedule": ToolCatalogEntry(
        name="check_schedule",
        capability="personal",
        description="Check calendar schedule and upcoming events for a date.",
        keywords=(
            "calendar", "schedule", "events", "agenda", "check schedule",
            "today", "tomorrow", "calendario", "horario", "eventos",
            "revisar calendario", "citas",
        ),
    ),
    "add_meeting": ToolCatalogEntry(
        name="add_meeting",
        capability="personal",
        description="Add or schedule a new meeting or event on the calendar.",
        keywords=(
            "meeting", "add meeting", "schedule meeting", "book", "event",
            "calendar", "appointment", "reunion", "agendar", "programar reunion",
            "calendario", "cita", "evento",
        ),
    ),
    "set_reminder": ToolCatalogEntry(
        name="set_reminder",
        capability="personal",
        description="Set a timed reminder for a specific time or task.",
        keywords=(
            "reminder", "remind", "remind me", "alert", "notification",
            "recordatorio", "recordar", "avisar", "alarma",
        ),
    ),
    "set_timer": ToolCatalogEntry(
        name="set_timer",
        capability="personal",
        description="Start a countdown timer or Pomodoro session for a given duration.",
        keywords=(
            "timer", "countdown", "pomodoro", "alarm", "minutes", "clock",
            "temporizador", "cronometro", "alarma", "minutos",
        ),
    ),
    "add_todo": ToolCatalogEntry(
        name="add_todo",
        capability="personal",
        description="Add a new task item to the to-do list.",
        keywords=(
            "todo", "to-do", "task", "add todo", "add task", "checklist",
            "tarea", "pendiente", "agregar tarea", "anadir tarea", "lista de tareas",
        ),
    ),
    "list_todos": ToolCatalogEntry(
        name="list_todos",
        capability="personal",
        description="List current pending or completed to-do items.",
        keywords=(
            "todo", "to-do", "list todos", "tasks", "pending", "checklist",
            "tareas", "pendientes", "listar tareas", "ver tareas",
        ),
    ),
    "complete_todo": ToolCatalogEntry(
        name="complete_todo",
        capability="personal",
        description="Mark a to-do task as completed or checked off.",
        keywords=(
            "todo", "to-do", "complete", "finish", "done", "check off", "tick",
            "task", "completar tarea", "terminar tarea", "marcar hecha", "tarea",
        ),
    ),
    # ------------------------------------------------------------------
    # 7. Media & Images (media / workspace)
    # ------------------------------------------------------------------
    "open_spotify": ToolCatalogEntry(
        name="open_spotify",
        capability="media",
        description="Open Spotify and search or play a song, album, artist, or playlist.",
        keywords=(
            "spotify", "music", "song", "track", "album", "artist", "playlist",
            "play", "listen", "musica", "cancion", "reproducir", "escuchar",
            "abrir spotify",
        ),
    ),
    "open_youtube": ToolCatalogEntry(
        name="open_youtube",
        capability="media",
        description="Open YouTube and search or play a video.",
        keywords=(
            "youtube", "video", "watch", "play", "stream", "channel",
            "ver video", "reproducir", "abrir youtube",
        ),
    ),
    "play_podcast": ToolCatalogEntry(
        name="play_podcast",
        capability="media",
        description="Play a podcast episode or show on Spotify or YouTube.",
        keywords=(
            "podcast", "episode", "show", "audio", "listen", "play podcast",
            "episodio", "reproducir podcast", "escuchar podcast",
        ),
    ),
    "play_ambient_sound": ToolCatalogEntry(
        name="play_ambient_sound",
        capability="media",
        description="Play ambient background sounds such as rain, white noise, lofi, or ocean.",
        keywords=(
            "ambient", "rain", "white noise", "ocean", "forest", "fireplace",
            "lofi", "relax", "sound", "sonido ambiental", "lluvia", "ruido blanco",
            "relajante", "reproducir",
        ),
    ),
    "play_local_media": ToolCatalogEntry(
        name="play_local_media",
        capability="media",
        description="Play a local audio or video media file from disk.",
        keywords=(
            "local media", "local music", "play local", "audio", "track",
            "video", "player", "reproducir", "musica local", "archivo de audio",
        ),
        extensions=(".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4", ".mkv", ".webm"),
    ),
    "verify_audio_playback": ToolCatalogEntry(
        name="verify_audio_playback",
        capability="media",
        description="Verify whether audio is currently playing via system audio/MPRIS.",
        keywords=(
            "verify audio", "check audio", "audio playback", "is playing",
            "sound", "mpris", "verificar audio", "comprobar sonido", "reproduccion",
        ),
    ),
    "play_media": ToolCatalogEntry(
        name="play_media",
        capability="media",
        description="Resume or play the active media player via MPRIS.",
        keywords=(
            "play", "resume", "unpause", "media", "audio", "music",
            "reproducir", "reanudar", "musica",
        ),
    ),
    "pause_media": ToolCatalogEntry(
        name="pause_media",
        capability="media",
        description="Pause the currently playing media player via MPRIS.",
        keywords=(
            "pause", "stop", "mute", "media", "audio", "music",
            "pausar", "detener", "musica",
        ),
    ),
    "edit_image": ToolCatalogEntry(
        name="edit_image",
        capability="workspace",
        description="Edit an image file: resize, crop, convert to grayscale, or annotate.",
        keywords=(
            "edit image", "image", "photo", "picture", "resize", "crop",
            "grayscale", "greyscale", "annotate", "thumbnail", "dimensions",
            "imagen", "foto", "fotografia", "editar imagen", "redimensionar",
            "recortar", "escala de grises",
        ),
        extensions=(".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"),
    ),
    # ------------------------------------------------------------------
    # 8. Git, Packages & Backups (workspace)
    # ------------------------------------------------------------------
    "git_status": ToolCatalogEntry(
        name="git_status",
        capability="workspace",
        description="Inspect the status of a local git repository.",
        keywords=(
            "git", "git status", "status", "repo", "repository", "branch",
            "diff", "changes", "repositorio", "estado", "cambios", "rama",
        ),
    ),
    "git_commit": ToolCatalogEntry(
        name="git_commit",
        capability="workspace",
        description="Stage and commit local changes to a git repository with a message.",
        keywords=(
            "git", "git commit", "commit", "stage", "repo", "repository",
            "message", "repositorio", "guardar cambios", "confirmar cambios",
        ),
    ),
    "git_push": ToolCatalogEntry(
        name="git_push",
        capability="workspace",
        description="Push committed git changes to a remote repository (HITL safety-gated).",
        keywords=(
            "git", "git push", "push", "remote", "origin", "repo", "repository",
            "subir cambios", "subir commits", "remoto", "repositorio",
        ),
        is_hitl=True,
    ),
    "search_package": ToolCatalogEntry(
        name="search_package",
        capability="workspace",
        description="Search for software package metadata in pip, apt, npm, or cargo.",
        keywords=(
            "package", "search package", "pip", "apt", "npm", "cargo",
            "library", "dependency", "paquete", "buscar paquete", "libreria",
        ),
    ),
    "download_package": ToolCatalogEntry(
        name="download_package",
        capability="workspace",
        description="Download a package wheel or archive to a local directory without installing.",
        keywords=(
            "package", "download package", "download", "wheel", "pip", "archive",
            "paquete", "descargar paquete", "descargar",
        ),
    ),
    "install_package": ToolCatalogEntry(
        name="install_package",
        capability="workspace",
        description="Install a software package via pip, apt, npm, or cargo (HITL safety-gated).",
        keywords=(
            "package", "install", "install package", "pip install", "apt",
            "npm", "cargo", "dependency", "paquete", "instalar", "instalar paquete",
        ),
        is_hitl=True,
    ),
    "backup_files": ToolCatalogEntry(
        name="backup_files",
        capability="workspace",
        description="Create a compressed verified backup archive (.tar.gz or .zip) from a directory.",
        keywords=(
            "backup", "archive", "compress", "tar", "zip", "snapshot",
            "create backup", "make backup", "respaldo", "hacer respaldo",
            "crear respaldo", "copia de seguridad", "respaldar", "comprimir",
            "archivo",
        ),
        extensions=(".tar.gz", ".tgz", ".zip", ".tar"),
    ),
    "run_system_update": ToolCatalogEntry(
        name="run_system_update",
        capability="workspace",
        description="Run a system-wide OS or package manager update/upgrade (HITL safety-gated).",
        keywords=(
            "system update", "os update", "software update", "upgrade",
            "apt upgrade", "update system", "actualizar sistema",
            "actualizacion del sistema", "actualizar",
        ),
        is_hitl=True,
    ),
    # ------------------------------------------------------------------
    # 9. Auth, Shopping, Banking & Games (personal / media)
    # ------------------------------------------------------------------
    "lookup_password_entry": ToolCatalogEntry(
        name="lookup_password_entry",
        capability="personal",
        description="Look up masked credential metadata in the password vault.",
        keywords=(
            "password", "vault", "1password", "bitwarden", "keepass",
            "credentials", "lookup", "secret", "contrasena", "clave",
            "boveda", "credenciales", "buscar contrasena",
        ),
    ),
    "login_account": ToolCatalogEntry(
        name="login_account",
        capability="personal",
        description="Log into an online service or account (HITL safety-gated).",
        keywords=(
            "login", "log in", "sign in", "authenticate", "account", "password",
            "iniciar sesion", "entrar", "cuenta", "contrasena", "acceder",
        ),
        is_hitl=True,
    ),
    "compare_prices": ToolCatalogEntry(
        name="compare_prices",
        capability="personal",
        description="Compare product prices across stores and merchants.",
        keywords=(
            "price", "prices", "compare", "compare prices", "shopping", "deal",
            "store", "amazon", "precio", "precios", "comparar precios",
            "tienda", "oferta", "compras",
        ),
    ),
    "checkout_order": ToolCatalogEntry(
        name="checkout_order",
        capability="personal",
        description="Complete checkout and place a purchase order (HITL safety-gated).",
        keywords=(
            "checkout", "order", "place order", "buy", "purchase", "cart",
            "shopping", "comprar", "pedido", "finalizar compra", "carrito",
        ),
        is_hitl=True,
    ),
    "check_bank_balance": ToolCatalogEntry(
        name="check_bank_balance",
        capability="personal",
        description="Check the balance of a checking or savings bank account.",
        keywords=(
            "bank", "balance", "bank balance", "checking", "savings",
            "account", "finance", "banco", "saldo", "cuenta bancaria",
            "revisar saldo", "finanzas",
        ),
    ),
    "pay_bill": ToolCatalogEntry(
        name="pay_bill",
        capability="personal",
        description="Pay a utility or merchant bill or submit a payment (HITL safety-gated).",
        keywords=(
            "pay", "bill", "pay bill", "payment", "invoice", "utility",
            "electric", "water", "gas", "rent", "transfer", "bank",
            "pagar", "pago", "factura", "recibo", "luz", "agua", "banco",
            "transferir", "cuenta",
        ),
        is_hitl=True,
    ),
    "launch_game": ToolCatalogEntry(
        name="launch_game",
        capability="media",
        description="Launch an installed desktop game or game launcher such as Steam.",
        keywords=(
            "game", "launch game", "play game", "steam", "minecraft",
            "retroarch", "chess", "puzzle", "juego", "jugar", "abrir juego",
            "videojuego",
        ),
    ),
    # ------------------------------------------------------------------
    # 10. GUI & OS Primitives (gui)
    # ------------------------------------------------------------------
    "open_app": ToolCatalogEntry(
        name="open_app",
        capability="gui",
        description="Launch a desktop application by name.",
        keywords=(
            "open app", "launch", "start app", "application", "program",
            "abrir aplicacion", "iniciar", "programa",
        ),
    ),
    "focus_window": ToolCatalogEntry(
        name="focus_window",
        capability="gui",
        description="Focus or switch to an open desktop window.",
        keywords=(
            "focus", "focus window", "switch window", "activate", "window",
            "enfocar ventana", "cambiar ventana", "ventana",
        ),
    ),
    "take_screenshot": ToolCatalogEntry(
        name="take_screenshot",
        capability="gui",
        description="Capture a screenshot of the current desktop screen.",
        keywords=(
            "screenshot", "capture", "screen", "inspect ui", "snap",
            "captura", "captura de pantalla", "pantalla",
        ),
    ),
    "move": ToolCatalogEntry(
        name="move",
        capability="gui",
        description="Move the mouse cursor to target screen coordinates.",
        keywords=(
            "move", "move cursor", "move mouse", "hover", "pointer",
            "mover cursor", "mover raton", "mouse",
        ),
    ),
    "click": ToolCatalogEntry(
        name="click",
        capability="gui",
        description="Click the mouse at screen coordinates.",
        keywords=(
            "click", "press button", "tap", "select", "mouse",
            "clic", "hacer clic", "pulsar", "boton",
        ),
    ),
    "double_click": ToolCatalogEntry(
        name="double_click",
        capability="gui",
        description="Double-click the mouse at screen coordinates.",
        keywords=(
            "double click", "double-click", "open icon", "doble clic",
        ),
    ),
    "right_click": ToolCatalogEntry(
        name="right_click",
        capability="gui",
        description="Right-click to open a context menu at screen coordinates.",
        keywords=(
            "right click", "right-click", "context menu", "clic derecho",
            "menu contextual",
        ),
    ),
    "click_element": ToolCatalogEntry(
        name="click_element",
        capability="gui",
        description="Click a Set-of-Marks (SoM) UI element by integer element_id.",
        keywords=(
            "click element", "click", "button", "ui element", "som",
            "hacer clic", "boton", "elemento",
        ),
    ),
    "double_click_element": ToolCatalogEntry(
        name="double_click_element",
        capability="gui",
        description="Double-click a Set-of-Marks (SoM) UI element by integer element_id.",
        keywords=(
            "double click element", "double click", "ui element", "doble clic",
        ),
    ),
    "type_into_element": ToolCatalogEntry(
        name="type_into_element",
        capability="gui",
        description="Type text into a Set-of-Marks (SoM) input element and optionally press Enter.",
        keywords=(
            "type into element", "type", "input", "search bar", "field",
            "text box", "escribir", "campo", "barra de busqueda",
        ),
    ),
    "scroll": ToolCatalogEntry(
        name="scroll",
        capability="gui",
        description="Scroll the mouse wheel up or down on the active window.",
        keywords=(
            "scroll", "scroll down", "scroll up", "wheel", "page",
            "desplazar", "bajar", "subir",
        ),
    ),
    "drag": ToolCatalogEntry(
        name="drag",
        capability="gui",
        description="Drag the mouse from the current cursor position to target coordinates.",
        keywords=(
            "drag", "drag and drop", "slider", "arrastrar", "soltar",
        ),
    ),
    "type_text": ToolCatalogEntry(
        name="type_text",
        capability="gui",
        description="Type a string of text at the current keyboard focus.",
        keywords=(
            "type", "type text", "enter text", "keyboard", "input",
            "escribir", "teclear", "texto",
        ),
    ),
    "press_key": ToolCatalogEntry(
        name="press_key",
        capability="gui",
        description="Press a single keyboard key such as enter, tab, or escape.",
        keywords=(
            "press key", "key", "enter", "return", "tab", "escape",
            "presionar tecla", "tecla",
        ),
    ),
    "hotkey": ToolCatalogEntry(
        name="hotkey",
        capability="gui",
        description="Press a keyboard shortcut combination such as ctrl+s or alt+f4.",
        keywords=(
            "hotkey", "shortcut", "key combo", "ctrl", "alt",
            "atajo", "combinacion de teclas",
        ),
    ),
    "wait": ToolCatalogEntry(
        name="wait",
        capability="gui",
        description="Wait for a specified number of seconds for UI or media to load.",
        keywords=(
            "wait", "sleep", "delay", "pause", "esperar", "segundos",
        ),
    ),
    "handoff_to_gui": ToolCatalogEntry(
        name="handoff_to_gui",
        capability="gui",
        description="Hand off control to the visual GUI agent when on-screen UI interaction is needed.",
        keywords=(
            "handoff", "gui", "visual", "ui", "screen", "window", "play button",
            "interfaz", "pantalla", "visual",
        ),
    ),
}


HITL_TOOL_TRIGGERS: Dict[str, Tuple[str, ...]] = {
    "send_email": (
        "send email",
        "send an email",
        "send that email",
        "send the email",
        "deliver email",
        "dispatch email",
        "enviar correo",
        "enviar el correo",
        "mandar correo",
    ),
    "git_push": (
        "git push",
        "push to remote",
        "push commits",
        "push branch",
        "subir commits",
        "subir cambios al remoto",
    ),
    "install_package": (
        "install package",
        "pip install",
        "pip3 install",
        "apt install",
        "npm install",
        "cargo install",
        "instalar paquete",
    ),
    "run_system_update": (
        "system update",
        "os update",
        "upgrade system",
        "apt upgrade",
        "software update",
        "actualizar sistema",
        "actualizar el sistema",
    ),
    "join_video_call": (
        "join call",
        "join meeting",
        "video call",
        "join video call",
        "unirse a la llamada",
        "unirse a la reunion",
        "videollamada",
    ),
    "send_chat_message": (
        "send chat",
        "send message",
        "message on slack",
        "message on discord",
        "message on teams",
        "message on whatsapp",
        "enviar mensaje",
        "mandar mensaje",
    ),
    "login_account": (
        "login",
        "log in",
        "sign in",
        "iniciar sesion",
        "entrar a mi cuenta",
    ),
    "checkout_order": (
        "checkout",
        "place order",
        "buy now",
        "purchase",
        "finalizar compra",
        "hacer pedido",
        "comprar ahora",
    ),
    "pay_bill": (
        "pay bill",
        "pay the bill",
        "submit payment",
        "transfer money",
        "pagar factura",
        "pagar la factura",
        "pagar recibo",
        "pagar cuenta",
        "transferir dinero",
    ),
    "empty_trash": (
        "empty trash",
        "clear trash",
        "purge trash",
        "vaciar papelera",
        "limpiar papelera",
    ),
}

# Compiled flexible patterns for natural EN/ES phrasing of HITL-gated actions.
_HITL_TRIGGER_PATTERNS: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "send_email": (
        re.compile(r"\bsend\b.{0,30}\b(?:email|mail)\b"),
        re.compile(r"\b(?:enviar|mandar)\b.{0,30}\b(?:correo|email|mail)\b"),
    ),
    "git_push": (
        re.compile(r"\bgit\s+push\b"),
        re.compile(r"\bpush\b.{0,25}\b(?:remote|origin|branch|commits?|repo)\b"),
        re.compile(r"\bsubir\b.{0,25}\b(?:commits?|cambios|repositorio|remoto)\b"),
    ),
    "install_package": (
        re.compile(r"\b(?:pip3?|apt(?:-get)?|npm|yarn|cargo|brew)\s+install\b"),
        re.compile(r"\binstall\b.{0,25}\b(?:package|library|dependency|module)\b"),
        re.compile(r"\binstalar\b.{0,25}\b(?:paquete|libreria|dependencia|modulo)\b"),
    ),
    "run_system_update": (
        re.compile(r"\b(?:system|os|software)\s+(?:update|upgrade)\b"),
        re.compile(r"\b(?:apt(?:-get)?|dnf|pacman)\s+(?:update|upgrade)\b"),
        re.compile(r"\bactualizar\s+(?:el\s+)?sistema\b"),
    ),
    "join_video_call": (
        re.compile(r"\b(?:join|enter)\b.{0,25}\b(?:video\s*call|call|meeting|zoom|meet|webex|jitsi)\b"),
        re.compile(r"\b(?:video\s*call|videollamada)\b"),
        re.compile(r"\bunirse\b.{0,25}\b(?:llamada|reunion|videollamada)\b"),
    ),
    "send_chat_message": (
        re.compile(r"\b(?:send|post|draft)\b.{0,25}\b(?:chat|message|dm)\b"),
        re.compile(r"\b(?:message|dm)\s+(?:on|in)\s+(?:slack|discord|teams|whatsapp)\b"),
        re.compile(r"\b(?:enviar|mandar|escribir)\b.{0,25}\b(?:mensaje|chat)\b"),
    ),
    "login_account": (
        re.compile(r"\b(?:log\s*in|sign\s*in|login|authenticate)\b"),
        re.compile(r"\b(?:iniciar\s+sesion|entrar\s+a\s+(?:mi\s+|la\s+)?cuenta)\b"),
    ),
    "checkout_order": (
        re.compile(r"\b(?:checkout|check\s+out|place\s+(?:an?\s+)?order|buy\s+now|purchase)\b"),
        re.compile(r"\b(?:finalizar\s+compra|hacer\s+(?:el\s+)?pedido|comprar\s+ahora)\b"),
    ),
    "pay_bill": (
        re.compile(r"\bpay\b.{0,30}\b(?:bill|invoice|utility|electric|water|gas|rent|internet|phone)\b"),
        re.compile(r"\bpagar\b.{0,30}\b(?:factura|recibo|cuenta|luz|agua|gas|renta|alquiler|telefono)\b"),
        re.compile(r"\b(?:submit\s+payment|transfer\s+money|wire\s+transfer|transferir\s+dinero)\b"),
    ),
    "empty_trash": (
        re.compile(r"\b(?:empty|clear|purge)\b.{0,20}\b(?:trash|recycle\s*bin|bin)\b"),
        re.compile(r"\b(?:vaciar|limpiar)\b.{0,20}\b(?:papelera|basura)\b"),
    ),
}

_STOPWORDS: Set[str] = frozenset({
    # English
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "my", "of", "on", "or", "our", "that", "the", "their",
    "this", "to", "using", "with", "your",
    # Spanish
    "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los",
    "mi", "mis", "o", "para", "por", "que", "su", "sus", "un", "una", "unos",
    "unas", "y",
})

_NO_STEM: Set[str] = frozenset({
    "news", "teams", "downloads", "windows", "settings", "status", "focus",
    "press", "address", "process", "alias", "macos", "linux", "https",
    "less", "pass", "css", "rss", "gas", "bus", "plus", "this", "is",
})

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EXT_RE = re.compile(
    r"(?:^|[\s/\\'\"(\[])[a-z0-9_.\-]+\.(tar\.gz|[a-z0-9]{2,5})(?=$|[\s\\'\"\),;:!?.])"
)


def _normalize_text(text: str) -> str:
    """Lowercases text and strips Latin diacritics (e.g., reunión -> reunion, contraseña -> contrasena)."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _stem_token(token: str) -> str:
    """Lightweight deterministic EN/ES plural/inflection normalizer."""
    if len(token) < 4 or token in _NO_STEM:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ciones") and len(token) > 6:
        return token[:-2]
    if token.endswith("ones") and len(token) > 5:
        return token[:-2]
    if token.endswith("enes") and len(token) > 5:
        return token[:-2]
    if token.endswith("es") and len(token) > 4 and token[-3] in ("s", "x", "z", "h"):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize(text: str) -> List[str]:
    """Extracts normalized, stemmed, stopword-filtered tokens."""
    norm = _normalize_text(text)
    tokens: List[str] = []
    for raw in _TOKEN_RE.findall(norm):
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        stemmed = _stem_token(raw)
        if stemmed not in _STOPWORDS:
            tokens.append(stemmed)
    return tokens


def _extract_extensions(norm_query: str) -> Set[str]:
    """Extracts normalized file extensions (e.g., '.csv', '.tar.gz', '.png') from normalized query."""
    exts: Set[str] = set()
    for match in _EXT_RE.finditer(norm_query):
        ext = "." + match.group(1)
        exts.add(ext)
        if ext == ".tar.gz":
            exts.add(".gz")
    return exts


@dataclass(frozen=True)
class _IndexedTool:
    name: str
    term_freqs: Dict[str, float]
    doc_len: float
    phrases: Tuple[str, ...]
    extensions: FrozenSet[str]
    name_re: re.Pattern[str]
    spaced_name_re: Optional[re.Pattern[str]]
    is_hitl: bool


# Compatibility alias for typing on Python 3.9+
FrozenSet = frozenset


class ToolRetriever:
    """
    Deterministic, zero-dependency BM25+ tool retriever for Friday Harness.

    Guarantees:
    - < 2ms latency per call via precomputed inverted statistics.
    - Bilingual EN/ES matching with accent normalization.
    - Strong boosts for explicit tool mentions and file extensions.
    - Mandatory HITL tool preservation when safety-gated triggers match.
    - Alphabetical output ordering for byte-deterministic KV-cache prefixes.
    """

    # BM25 parameters
    _K1: float = 1.5
    _B: float = 0.75

    # Field weights for indexed tool documents
    _W_NAME: float = 3.0
    _W_KEYWORD: float = 2.2
    _W_DESC: float = 1.0

    # Boost constants
    _BOOST_EXPLICIT_NAME: float = 25.0
    _BOOST_SPACED_NAME: float = 12.0
    _BOOST_EXTENSION: float = 8.0
    _BOOST_PHRASE: float = 4.5
    _BOOST_HITL: float = 30.0

    def __init__(
        self,
        catalog: Optional[Dict[str, ToolCatalogEntry]] = None,
        hitl_triggers: Optional[Dict[str, Tuple[str, ...]]] = None,
    ) -> None:
        self.catalog: Dict[str, ToolCatalogEntry] = dict(TOOL_CATALOG if catalog is None else catalog)
        self.hitl_triggers: Dict[str, Tuple[str, ...]] = dict(
            HITL_TOOL_TRIGGERS if hitl_triggers is None else hitl_triggers
        )
        self._norm_hitl_triggers: Dict[str, Tuple[str, ...]] = {
            canonicalize_tool_name(tool): tuple(_normalize_text(p) for p in phrases if p)
            for tool, phrases in self.hitl_triggers.items()
        }
        self._hitl_name_res: Dict[str, re.Pattern[str]] = {
            tool: re.compile(rf"\b{re.escape(tool)}\b")
            for tool in self._norm_hitl_triggers
        }
        self._indexed: Dict[str, _IndexedTool] = {}
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 1.0
        self._default_idf: float = 1.5
        self._build_index()

    def _build_index(self) -> None:
        doc_freq: Dict[str, int] = {}
        total_len = 0.0

        for raw_name, entry in self.catalog.items():
            name = canonicalize_tool_name(raw_name)
            tf: Dict[str, float] = {}

            # Name tokens (split underscores/hyphens)
            for tok in _tokenize(name.replace("_", " ")):
                tf[tok] = tf.get(tok, 0.0) + self._W_NAME

            # Keyword tokens + multi-word phrases
            phrases: List[str] = []
            for kw in entry.keywords:
                norm_kw = _normalize_text(kw).strip()
                if not norm_kw:
                    continue
                if " " in norm_kw:
                    phrases.append(norm_kw)
                for tok in _tokenize(norm_kw):
                    tf[tok] = tf.get(tok, 0.0) + self._W_KEYWORD

            # Description tokens
            for tok in _tokenize(entry.description):
                tf[tok] = tf.get(tok, 0.0) + self._W_DESC

            doc_len = sum(tf.values()) or 1.0
            total_len += doc_len
            for tok in tf:
                doc_freq[tok] = doc_freq.get(tok, 0) + 1

            exts = frozenset(_normalize_text(e) for e in entry.extensions if e)
            spaced = name.replace("_", " ") if "_" in name else ""

            self._indexed[name] = _IndexedTool(
                name=name,
                term_freqs=tf,
                doc_len=doc_len,
                phrases=tuple(dict.fromkeys(phrases)),
                extensions=exts,
                name_re=re.compile(rf"\b{re.escape(name)}\b"),
                spaced_name_re=re.compile(rf"\b{re.escape(spaced)}\b") if spaced else None,
                is_hitl=entry.is_hitl,
            )

        n_docs = max(len(self._indexed), 1)
        self._avgdl = total_len / n_docs if total_len > 0.0 else 1.0
        self._idf = {
            tok: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for tok, df in doc_freq.items()
        }
        self._default_idf = math.log(1.0 + (n_docs + 0.5) / 1.5)

    def _index_unknown(self, tool_name: str) -> _IndexedTool:
        tf: Dict[str, float] = {}
        for tok in _tokenize(tool_name.replace("_", " ")):
            tf[tok] = tf.get(tok, 0.0) + self._W_NAME
        doc_len = sum(tf.values()) or 1.0
        spaced = tool_name.replace("_", " ") if "_" in tool_name else ""
        return _IndexedTool(
            name=tool_name,
            term_freqs=tf,
            doc_len=doc_len,
            phrases=(),
            extensions=frozenset(),
            name_re=re.compile(rf"\b{re.escape(tool_name)}\b"),
            spaced_name_re=re.compile(rf"\b{re.escape(spaced)}\b") if spaced else None,
            is_hitl=False,
        )

    @staticmethod
    def _canonical_unique(tools: Sequence[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for raw in tools:
            c = canonicalize_tool_name(raw)
            if c and c not in seen:
                seen.add(c)
                out.append(c)
        return out

    def detect_hitl_triggers(self, query: str) -> Set[str]:
        """Returns canonical names of all HITL-gated tools triggered by `query`."""
        norm_q = _normalize_text(query)
        if not norm_q:
            return set()
        triggered: Set[str] = set()

        for tool, phrases in self._norm_hitl_triggers.items():
            if any(p in norm_q for p in phrases):
                triggered.add(tool)
                continue
            if self._hitl_name_res[tool].search(norm_q):
                triggered.add(tool)
                continue
            patterns = _HITL_TRIGGER_PATTERNS.get(tool, ())
            if any(pat.search(norm_q) for pat in patterns):
                triggered.add(tool)

        return triggered

    def score_tools(
        self,
        query: str,
        candidate_tools: Sequence[str],
    ) -> List[Tuple[str, float]]:
        """
        Scores each unique canonical candidate tool against `query`.
        Returns `(tool_name, score)` pairs sorted by `(-score, tool_name)`.
        """
        unique_candidates = self._canonical_unique(candidate_tools)
        if not unique_candidates:
            return []

        norm_q = _normalize_text(query)
        if not norm_q.strip():
            return [(name, 0.0) for name in sorted(unique_candidates)]

        q_tokens = list(dict.fromkeys(_tokenize(norm_q)))
        q_exts = _extract_extensions(norm_q)
        hitl_hits = self.detect_hitl_triggers(norm_q)

        k1 = self._K1
        b = self._B
        avgdl = self._avgdl
        idf_map = self._idf
        default_idf = self._default_idf

        scored: List[Tuple[str, float]] = []
        for name in unique_candidates:
            idx = self._indexed.get(name)
            if idx is None:
                idx = self._index_unknown(name)

            score = 0.0

            # 1. BM25 field-weighted token overlap
            tf_map = idx.term_freqs
            dl_norm = 1.0 - b + b * (idx.doc_len / avgdl)
            for tok in q_tokens:
                freq = tf_map.get(tok)
                if freq:
                    idf = idf_map.get(tok, default_idf)
                    score += idf * (freq * (k1 + 1.0)) / (freq + k1 * dl_norm)

            # 2. Multi-word keyword phrase boost
            for phrase in idx.phrases:
                if phrase in norm_q:
                    score += self._BOOST_PHRASE

            # 3. Explicit tool name mention boost
            if idx.name_re.search(norm_q):
                score += self._BOOST_EXPLICIT_NAME
            elif idx.spaced_name_re is not None and idx.spaced_name_re.search(norm_q):
                score += self._BOOST_SPACED_NAME

            # 4. File extension match boost
            if q_exts and idx.extensions:
                ext_matches = q_exts.intersection(idx.extensions)
                if ext_matches:
                    score += self._BOOST_EXTENSION * len(ext_matches)

            # 5. Mandatory HITL trigger boost
            if name in hitl_hits:
                score += self._BOOST_HITL

            scored.append((name, round(score, 6)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def select_tools(
        self,
        query: str,
        candidate_tools: Sequence[str],
        *,
        top_k: int = 6,
        always_include: Sequence[str] = (),
    ) -> List[str]:
        """
        Selects the top-K most relevant tools from `candidate_tools` for `query`.

        Invariants:
        - Deduplicates and canonicalizes `candidate_tools`.
        - Fast path: if `len(unique_candidates) <= top_k`, returns all sorted alphabetically.
        - Mandatory HITL preservation: triggered safety-gated tools in `candidate_tools`
          are NEVER pruned away.
        - Preserves `always_include` tools if present in `candidate_tools`
          (up to `top_k + len(always_include)`).
        - KV-Cache Invariant: ALWAYS returns tools sorted alphabetically.
        """
        unique_candidates = self._canonical_unique(candidate_tools)
        if not unique_candidates:
            return []

        effective_k = max(0, int(top_k))
        if len(unique_candidates) <= effective_k:
            return sorted(unique_candidates)

        candidate_set = set(unique_candidates)
        pinned_always = [
            t for t in self._canonical_unique(always_include) if t in candidate_set
        ]
        pinned_hitl = [
            t for t in sorted(self.detect_hitl_triggers(query)) if t in candidate_set
        ]

        selected: Set[str] = set(pinned_hitl)

        if effective_k > 0:
            scored = self.score_tools(query, unique_candidates)
            for name, _ in scored:
                if len(selected) >= effective_k:
                    break
                selected.add(name)

        # Preserve always_include tools if present in candidate_tools
        for name in pinned_always:
            selected.add(name)

        return sorted(selected)

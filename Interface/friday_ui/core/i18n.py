"""
Internationalization (i18n) helpers and clean text catalogs for Friday UI.
Supports English ("en") and Spanish ("es") with automatic cue and locale detection.
"""

from __future__ import annotations

import re
from typing import Dict

try:
    from PyQt6.QtCore import QLocale
except ImportError:
    try:
        from PySide6.QtCore import QLocale
    except ImportError:
        QLocale = None  # type: ignore[assignment]

_SPANISH_CUES = (
    "abre",
    "abrir",
    "hola",
    "por favor",
    "qué",
    "cómo",
    "organiza",
    "busca",
    "escuchando",
    "tarea",
)

_SPANISH_CUE_PATTERN = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(cue) for cue in _SPANISH_CUES) + r")(?!\w)",
    re.IGNORECASE,
)

_STRINGS: Dict[str, Dict[str, str]] = {
    "en": {
        "brand": "FRIDAY.AI",
        "status_online": "Online",
        "status_listening": "Listening",
        "status_thinking": "Thinking",
        "status_working": "Working",
        "status_speaking": "Responding",
        "status_offline": "Offline",
        "idle_greeting": "How can I help you?",
        "current_task": "Current Task",
        "no_active_task": "Ready for your next command",
        "tab_subtasks": "Sub-tasks",
        "tab_tools": "Tools",
        "tab_context": "Context",
        "tab_history": "History",
        "new_task": "+ New",
        "input_placeholder": "Type a command...",
        "settings_title": "Interface Settings",
        "settings_wave": "Visualizer Modality",
        "settings_language": "Language",
        "settings_dock": "Window Docking",
        "settings_dock_right": "Right Sidebar",
        "settings_dock_floating": "Floating",
        "settings_snap_right": "Snap to Right",
        "settings_opacity": "Glass Opacity",
        "settings_hud": "Floating Action HUD",
        "hud_processing": "Friday processing...",
        "pin_task": "Pin task",
        "unpin_task": "Unpin task",
        "copy_response": "Copy",
        "copied": "Copied",
        "target_prefix": "Target",
        "empty_subtasks": "No subtasks yet",
        "empty_tools": "No tool calls recorded",
        "empty_history": "No previous tasks in session",
        "phase_planning": "Planning",
        "phase_executing": "Executing",
        "phase_tool_running": "Running tool",
        "phase_auditing": "Auditing",
        "phase_awaiting_approval": "Approval required",
        "phase_completed": "Completed",
        "phase_failed": "Failed",
        "phase_blocked": "Blocked",
        "phase_cancelled": "Cancelled",
        "approval_title": "Confirmation Required",
        "approval_approve": "Approve",
        "approval_deny": "Deny",
        "approval_subagent": "Subagent",
        "approval_action": "Action",
        "approval_reason": "Reason",
        "approval_args": "Arguments",
        "approval_esc_hint": "Esc to deny",
        "risk_destructive": "DESTRUCTIVE",
        "risk_high": "HIGH RISK",
        "risk_local": "LOCAL",
        "stop_task": "Stop",
        "status_blocked": "Blocked",
        "status_approval": "Approval",
        "status_cancelled": "Cancelled",
        "subagent_prefix": "SUBAGENT",
        "audit_verified": "Verified",
        "audit_failed": "Audit failed",
        "step_blocked": "Blocked",
        "step_skipped": "Skipped",
    },
    "es": {
        "brand": "FRIDAY.AI",
        "status_online": "En línea",
        "status_listening": "Escuchando",
        "status_thinking": "Pensando",
        "status_working": "Trabajando",
        "status_speaking": "Respondiendo",
        "status_offline": "Desconectado",
        "idle_greeting": "¿En qué te puedo ayudar?",
        "current_task": "Tarea actual",
        "no_active_task": "Listo para tu siguiente comando",
        "tab_subtasks": "Subtareas",
        "tab_tools": "Herramientas",
        "tab_context": "Contexto",
        "tab_history": "Historial",
        "new_task": "+ Nueva",
        "input_placeholder": "Escribe un comando...",
        "settings_title": "Configuración",
        "settings_wave": "Modalidad visual",
        "settings_language": "Idioma",
        "settings_dock": "Anclaje",
        "settings_dock_right": "Barra derecha",
        "settings_dock_floating": "Flotante",
        "settings_snap_right": "Acoplar a la derecha",
        "settings_opacity": "Opacidad cristal",
        "settings_hud": "HUD flotante de acción",
        "hud_processing": "Friday procesando...",
        "pin_task": "Fijar tarea",
        "unpin_task": "Desfijar tarea",
        "copy_response": "Copiar",
        "copied": "Copiado",
        "target_prefix": "Objetivo",
        "empty_subtasks": "Sin subtareas aún",
        "empty_tools": "Sin ejecuciones aún",
        "empty_history": "Sin tareas previas en sesión",
        "phase_planning": "Planificando",
        "phase_executing": "Ejecutando",
        "phase_tool_running": "Ejecutando herramienta",
        "phase_auditing": "Auditando",
        "phase_awaiting_approval": "Aprobación requerida",
        "phase_completed": "Completado",
        "phase_failed": "Fallido",
        "phase_blocked": "Bloqueado",
        "phase_cancelled": "Cancelado",
        "approval_title": "Confirmación requerida",
        "approval_approve": "Aprobar",
        "approval_deny": "Denegar",
        "approval_subagent": "Subagente",
        "approval_action": "Acción",
        "approval_reason": "Motivo",
        "approval_args": "Argumentos",
        "approval_esc_hint": "Esc para denegar",
        "risk_destructive": "DESTRUCTIVO",
        "risk_high": "ALTO RIESGO",
        "risk_local": "LOCAL",
        "stop_task": "Detener",
        "status_blocked": "Bloqueado",
        "status_approval": "Aprobación",
        "status_cancelled": "Cancelado",
        "subagent_prefix": "SUBAGENTE",
        "audit_verified": "Verificado",
        "audit_failed": "Auditoría fallida",
        "step_blocked": "Bloqueado",
        "step_skipped": "Omitido",
    },
}


def resolve_language(setting: str = "auto", query_hint: str = "") -> str:
    """Resolve UI language ('en' or 'es') from explicit setting, query cues, or system locale."""
    normalized = (setting or "auto").strip().lower()
    if normalized in ("en", "es"):
        return normalized

    if normalized == "auto":
        hint = (query_hint or "").strip()
        if hint and _SPANISH_CUE_PATTERN.search(hint):
            return "es"

        if QLocale is not None:
            try:
                locale_name = QLocale.system().name()
                if locale_name and locale_name.lower().startswith("es"):
                    return "es"
            except Exception:
                pass

    return "en"


def get_strings(lang: str = "en") -> Dict[str, str]:
    """Return a clean, zero-emoji localization dictionary for the requested language."""
    code = (lang or "en").strip().lower()
    catalog = _STRINGS.get(code, _STRINGS["en"])
    return dict(catalog)

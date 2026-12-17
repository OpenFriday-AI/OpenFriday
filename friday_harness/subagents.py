"""
Friday Harness - Specialist Subagent Registry, Shared Blackboard & Runner
=========================================================================
Implements 1-by-1 sequential specialist subagent execution tailored for
local LFM3-Omni-2B:
- SharedBlackboard: bounded, secret-redacted inter-step handoff state.
- SubAgentRegistry: 11 domain-scoped specialists with exact canonical tools.
- SubAgentRunner: strictly isolated per-step prompt construction, runtime tool
  scope enforcement, deterministic auditing, HITL approval event wiring, and
  loop/failure protection.
"""

from __future__ import annotations

import ast
import inspect
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from .action_parser import ActionParser, ActionResult
from .auditor import AuditReport, DeterministicAuditor
from .computer import FridayComputer
from .events import (
    AgentEventEmitter,
    AgentEventType,
    AgentPhase,
    attach_overlay_metadata,
    build_overlay_metadata,
)
from .ledger import RunLedger
from .metrics import (
    RunMetricsCollector,
    extract_response_usage,
    is_thinking_enabled,
    normalize_prefilled_assistant_text,
)
from .prompt import FRIDAY_CORE, get_action_schema
from .prompt_builder import EnvironmentSnapshot, HermesPromptBuilder, TaskContract
from .role_prompts import assistant_history, assistant_prefix, load_role_prompt
from .safety import HumanConfirmHook, RiskTier, SafetyPolicy, redact_secrets

if TYPE_CHECKING:
    from .planner import PlanStep

logger = logging.getLogger("FridaySubAgents")

_ARTIFACT_KEYS: Tuple[str, ...] = (
    "path",
    "output_path",
    "destination",
    "dest_path",
    "file_path",
    "draft_path",
    "backup_path",
    "archive_path",
    "created_file",
    "report_path",
    "note_path",
    "spreadsheet_path",
    "ics_path",
    "sent_path",
    "new_path",
    "latest",
)

_TOOL_CANONICAL_ALIASES: Dict[str, str] = {
    **HermesPromptBuilder._TOOL_SPEC_ALIASES,
    "view_file": "read_file",
    "cat": "read_file",
    "ls": "list_files",
    "search_files": "find_files",
    "find_file": "find_files",
    "write_file": "create_file",
    "replace": "edit_file",
    "make_dir": "create_folder",
    "rename": "rename_file",
    "rename_document": "rename_file",
    "move_document": "move_file",
    "move_to_dir": "move_file",
    "trash_file": "move_to_trash",
    "delete_to_trash": "move_to_trash",
    "clear_trash": "empty_trash",
    "clean_trash": "empty_trash",
    "clean_downloads": "organize_downloads",
    "sort_downloads": "organize_downloads",
    "move_files": "organize_files",
    "open_directory": "open_folder",
    "terminal": "bash",
    "shell": "bash",
    "exec": "bash",
    "run_bash_command": "bash",
    "bash_command": "bash",
    "lookup_package": "search_package",
    "find_package": "search_package",
    "email.check": "check_email",
    "list_emails": "check_email",
    "get_emails": "check_email",
    "check_inbox": "check_email",
    "check_mail": "check_email",
    "email.read": "read_email",
    "open_email_message": "read_email",
    "view_email": "read_email",
    "email.draft": "draft_email",
    "compose_email": "draft_email",
    "write_email": "draft_email",
    "create_email_draft": "draft_email",
    "email.sort": "sort_email",
    "move_email": "sort_email",
    "organize_email": "sort_email",
    "sort_mail": "sort_email",
    "email.delete_spam": "delete_spam",
    "clean_spam": "delete_spam",
    "clear_spam": "delete_spam",
    "purge_spam": "delete_spam",
    "email.send": "send_email",
    "email_send": "send_email",
    "mail_send": "send_email",
    "deliver_email": "send_email",
    "dispatch_email": "send_email",
    "get_schedule": "check_schedule",
    "review_calendar": "check_schedule",
    "check_calendar": "check_schedule",
    "list_events": "check_schedule",
    "schedule_meeting": "add_meeting",
    "create_meeting": "add_meeting",
    "add_event": "add_meeting",
    "add_reminder": "set_reminder",
    "create_reminder": "set_reminder",
    "remind_me": "set_reminder",
    "get_todos": "list_todos",
    "check_todos": "list_todos",
    "review_todos": "list_todos",
    "create_todo": "add_todo",
    "add_task": "add_todo",
    "new_todo": "add_todo",
    "finish_todo": "complete_todo",
    "check_off_task": "complete_todo",
    "mark_todo_done": "complete_todo",
    "search_documents": "find_documents",
    "documents.find": "find_documents",
    "create_note": "take_note",
    "add_note": "take_note",
    "save_note": "take_note",
    "documents.take_note": "take_note",
    "read_notes": "list_notes",
    "get_notes": "list_notes",
    "documents.list_notes": "list_notes",
    "create_report": "draft_report",
    "write_report": "draft_report",
    "documents.draft_report": "draft_report",
    "write_spreadsheet": "create_spreadsheet",
    "make_spreadsheet": "create_spreadsheet",
    "documents.create_spreadsheet": "create_spreadsheet",
    "documents.update_spreadsheet": "update_spreadsheet",
    "view_spreadsheet": "read_spreadsheet",
    "documents.read_spreadsheet": "read_spreadsheet",
    "make_presentation": "create_presentation",
    "documents.create_presentation": "create_presentation",
    "inspect_document": "review_document",
    "open_document": "review_document",
    "documents.review_document": "review_document",
    "web_search": "search",
    "browser.search": "search",
    "search_tutorials": "lookup_tutorial",
    "search_tutorial": "lookup_tutorial",
    "find_tutorial": "lookup_tutorial",
    "browser.lookup_tutorial": "lookup_tutorial",
    "get_news": "read_news",
    "check_news": "read_news",
    "search_news": "read_news",
    "browser.read_news": "read_news",
    "ask_question": "quick_answer",
    "instant_answer": "quick_answer",
    "browser.quick_answer": "quick_answer",
    "check_docs": "check_documentation",
    "search_docs": "check_documentation",
    "lookup_docs": "check_documentation",
    "browser.check_documentation": "check_documentation",
    "browser.open": "open_url",
    "browser_open": "open_url",
    "browse": "open_url",
    "browser.get_content": "get_web_content",
    "spotify": "open_spotify",
    "play_spotify": "open_spotify",
    "search_spotify": "open_spotify",
    "youtube": "open_youtube",
    "play_youtube": "open_youtube",
    "search_youtube": "open_youtube",
    "stream_podcast": "play_podcast",
    "open_podcast": "play_podcast",
    "stream_ambient": "play_ambient_sound",
    "play_ambient": "play_ambient_sound",
    "ambient_sound": "play_ambient_sound",
    "open_media_player": "play_local_media",
    "play_local_music": "play_local_media",
    "play_local": "play_local_media",
    "check_audio": "verify_audio_playback",
    "check_sound": "verify_audio_playback",
    "verify_sound": "verify_audio_playback",
    "is_playing": "verify_audio_playback",
    "resume_media": "play_media",
    "unpause": "play_media",
    "play_audio": "play_media",
    "pause_audio": "pause_media",
    "discord": "open_discord",
    "launch_discord": "open_discord",
    "teams": "open_teams",
    "microsoft_teams": "open_teams",
    "launch_teams": "open_teams",
    "whatsapp": "open_whatsapp",
    "whatsapp_web": "open_whatsapp",
    "launch_whatsapp": "open_whatsapp",
    "slack": "open_slack",
    "launch_slack": "open_slack",
    "open_communication": "open_communication_channel",
    "open_channel": "open_communication_channel",
    "open_chat": "open_communication_channel",
    "activate_window": "focus_window",
    "window_focus": "focus_window",
    "switch_window": "focus_window",
    "open": "open_app",
    "write": "type_text",
    "key": "press_key",
    "sleep": "wait",
    "pause": "wait",
    "delay": "wait",
}


def canonicalize_tool_name(name: str) -> str:
    """Normalizes a raw tool name or subcontroller alias to its canonical Friday tool name."""
    raw = str(name or "").strip()
    if raw.startswith("computer."):
        raw = raw[len("computer."):]
    elif raw.startswith("agent."):
        raw = raw[len("agent."):]
    low = raw.lower().replace("-", "_")
    if low in SafetyPolicy._SUBCONTROLLER_ALIASES:
        low = SafetyPolicy._SUBCONTROLLER_ALIASES[low]
    return _TOOL_CANONICAL_ALIASES.get(low, low)


def invoke_inference(
    inference_fn: Any,
    prompt: str,
    *,
    max_new_tokens: int = 512,
    temperature: float = 0.1,
    on_token: Optional[Callable[[str], None]] = None,
    image_base64: Optional[str] = None,
    screen_metadata: Optional[Dict[str, Any]] = None,
    abort_event: Optional[Any] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    grammar: Optional[str] = None,
) -> Tuple[str, Any]:
    """
    Invokes either an InferenceConnector-like object (`.generate(...)`) or a plain callable
    with flexible signature inspection, returning `(text, raw_response)`.
    """
    target: Callable[..., Any]
    if hasattr(inference_fn, "generate") and callable(getattr(inference_fn, "generate")):
        target = getattr(inference_fn, "generate")
    elif callable(inference_fn):
        target = inference_fn
    else:
        raise TypeError("inference_fn must be callable or expose a .generate() method.")

    candidate_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "on_token": on_token,
        "image_base64": image_base64,
        "screen_metadata": screen_metadata,
        "abort_event": abort_event,
    }
    if json_schema is not None:
        candidate_kwargs["json_schema"] = json_schema
    if grammar is not None:
        candidate_kwargs["grammar"] = grammar

    try:
        sig = inspect.signature(target)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        call_kwargs: Dict[str, Any] = {}
        for k, v in candidate_kwargs.items():
            if has_var_kw or k in params:
                call_kwargs[k] = v
        if "prompt" in params and params["prompt"].kind != inspect.Parameter.POSITIONAL_ONLY:
            raw = target(prompt=prompt, **call_kwargs)
        else:
            raw = target(prompt, **call_kwargs)
    except (TypeError, ValueError):
        try:
            raw = target(prompt)
        except TypeError:
            raw = target(prompt=prompt)

    if isinstance(raw, dict):
        text = str(raw.get("text", "") or "").strip()
    elif raw is None:
        text = ""
    else:
        text = str(raw).strip()
    return text, raw


@dataclass
class SubAgentSpec:
    """Declarative specification for a domain-scoped specialist subagent."""

    role: str
    name: str
    description: str
    primary_domain: str
    domains: Tuple[str, ...]
    allowed_tools: Tuple[str, ...]
    default_max_steps: int = 4
    max_new_tokens: int = 512
    instructions: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "name": self.name,
            "description": self.description,
            "primary_domain": self.primary_domain,
            "domains": list(self.domains),
            "allowed_tools": list(self.allowed_tools),
            "default_max_steps": self.default_max_steps,
            "max_new_tokens": self.max_new_tokens,
            "instructions": self.instructions,
        }


@dataclass
class SubAgentStepResult:
    """Structured execution and audit outcome returned by SubAgentRunner.execute_step()."""

    step_id: str
    subagent_role: str
    subagent_name: str
    status: str  # "done" | "failed" | "blocked" | "cancelled"
    summary: str = ""
    tool_history: List[Dict[str, Any]] = field(default_factory=list)
    verified_facts: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    audit_passed: Optional[bool] = None
    audit_reason: str = ""
    needs_human_confirmation: bool = False
    pending_action: Optional[Dict[str, Any]] = None
    escalation_reason: Optional[str] = None
    duration_s: float = 0.0
    steps_taken: int = 0
    usage_totals: Dict[str, Any] = field(default_factory=dict)
    messages: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets({
            "step_id": self.step_id,
            "subagent_role": self.subagent_role,
            "subagent_name": self.subagent_name,
            "status": self.status,
            "summary": ActionParser.strip_emojis(self.summary),
            "tool_history": list(self.tool_history),
            "verified_facts": dict(self.verified_facts),
            "artifacts": list(self.artifacts),
            "audit_passed": self.audit_passed,
            "audit_reason": ActionParser.strip_emojis(self.audit_reason),
            "needs_human_confirmation": self.needs_human_confirmation,
            "pending_action": self.pending_action,
            "escalation_reason": self.escalation_reason,
            "duration_s": round(float(self.duration_s), 4),
            "steps_taken": int(self.steps_taken),
        })


@dataclass
class SharedBlackboard:
    """Bounded, secret-redacted inter-step memory passed sequentially between subagents."""

    objective: str
    facts: Dict[str, Any] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    step_summaries: List[Dict[str, Any]] = field(default_factory=list)
    active_window: str = ""
    workspace_root: Optional[str] = None

    def add_fact(self, key: str, value: Any) -> None:
        """Stores a secret-redacted verified fact on the shared blackboard."""
        k = str(key or "").strip()
        if not k:
            return
        self.facts[k] = redact_secrets(value)

    def add_artifact(self, path: str) -> None:
        """Registers a deduplicated file/artifact path discovered or created during the run."""
        clean = str(redact_secrets(str(path or "").strip()))
        if clean and clean not in self.artifacts:
            self.artifacts.append(clean)

    def record_step(self, result: SubAgentStepResult) -> None:
        """Records a completed subagent step's summary, artifacts, and verified facts."""
        entry = redact_secrets({
            "step_id": result.step_id,
            "subagent_role": result.subagent_role,
            "subagent_name": result.subagent_name,
            "status": result.status,
            "summary": ActionParser.strip_emojis(result.summary or result.audit_reason or ""),
            "audit_passed": result.audit_passed,
            "artifacts": list(result.artifacts),
        })
        self.step_summaries.append(entry)
        for k, v in (result.verified_facts or {}).items():
            self.add_fact(k, v)
        for art in (result.artifacts or []):
            self.add_artifact(art)

    def render_for_subagent(self, max_chars: int = 900) -> str:
        """
        Renders a concise, secret-redacted handoff summary strictly scoped to
        Completed Steps, Artifacts, and Verified Facts (never echoing self.objective).
        """
        lines: List[str] = []
        if self.step_summaries:
            lines.append("Completed Steps:")
            for item in self.step_summaries[-5:]:
                sid = item.get("step_id", "")
                sname = item.get("subagent_name", "")
                summ = ActionParser.strip_emojis(str(item.get("summary") or ""))[:180]
                lines.append(f"- {sid} ({sname}): {summ}")
        if self.artifacts:
            lines.append("Artifacts: " + ", ".join(self.artifacts[-6:]))
        if self.facts:
            compact_pairs: List[str] = []
            output_entries: List[str] = []
            for k, v in self.facts.items():
                key_str = str(k)
                if key_str.startswith("last_") or key_str in ("base64_image", "image_base64", "raw_image"):
                    continue
                v_str = str(v).strip()
                if key_str.endswith("_output") or key_str == "output_text":
                    if len(v_str) > 500:
                        v_str = v_str[:497].rstrip() + "..."
                    if v_str:
                        output_entries.append(f"- {key_str}:\n{v_str}")
                    continue
                if len(v_str) > 90:
                    v_str = v_str[:87] + "..."
                compact_pairs.append(f"{key_str}={v_str}")
            if compact_pairs or output_entries:
                if compact_pairs:
                    lines.append("Verified Facts: " + "; ".join(compact_pairs[:12]))
                else:
                    lines.append("Verified Facts:")
                for out_entry in output_entries[-2:]:
                    lines.append(out_entry)

        rendered = str(redact_secrets("\n".join(lines)))
        rendered = ActionParser.strip_emojis(rendered)
        if len(rendered) > max_chars:
            rendered = rendered[: max(0, max_chars - 3)].rstrip() + "..."
        return rendered

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets({
            "objective": ActionParser.strip_emojis(self.objective),
            "facts": dict(self.facts),
            "artifacts": list(self.artifacts),
            "step_summaries": list(self.step_summaries),
            "active_window": self.active_window,
            "workspace_root": self.workspace_root,
        })


class SubAgentRegistry:
    """Registry of all 11 built-in specialist subagents with role resolution and planner catalog."""

    _ROLE_ALIASES: Dict[str, str] = {
        "file": "files",
        "fileops": "files",
        "file_ops": "files",
        "filesystem": "files",
        "folders": "files",
        "helper": "files",
        "computeragent": "gui",
        "softwareengineer": "code",
        "coder": "code",
        "codedev": "code",
        "code_dev": "code",
        "dev": "code",
        "developer": "code",
        "shell": "code",
        "terminal": "code",
        "git": "code",
        "packages": "code",
        "package": "code",
        "mail": "email",
        "emailagent": "email",
        "email_agent": "email",
        "inbox": "email",
        "schedule": "calendar",
        "calendarops": "calendar",
        "calendar_ops": "calendar",
        "todo": "calendar",
        "todos": "calendar",
        "tasks": "calendar",
        "reminders": "calendar",
        "timer": "calendar",
        "doc": "documents",
        "docs": "documents",
        "document": "documents",
        "docwriter": "documents",
        "doc_writer": "documents",
        "office": "documents",
        "notes": "documents",
        "reports": "documents",
        "spreadsheet": "documents",
        "spreadsheets": "documents",
        "presentation": "documents",
        "presentations": "documents",
        "web": "browser",
        "webresearch": "browser",
        "web_research": "browser",
        "search": "browser",
        "research": "browser",
        "internet": "browser",
        "mediaops": "media",
        "media_ops": "media",
        "media_edit": "media",
        "music": "media",
        "audio": "media",
        "video": "media",
        "image": "media",
        "images": "media",
        "game": "media",
        "games": "media",
        "comms": "communications",
        "commsagent": "communications",
        "comms_agent": "communications",
        "chat": "communications",
        "messaging": "communications",
        "video_call": "communications",
        "calls": "communications",
        "daily": "daily_ops",
        "dailyops": "daily_ops",
        "shopping": "daily_ops",
        "banking": "daily_ops",
        "finance": "daily_ops",
        "passwords": "daily_ops",
        "vault": "daily_ops",
        "auth": "daily_ops",
        "sys": "system",
        "systemops": "system",
        "system_ops": "system",
        "backup": "system",
        "backup_update": "system",
        "os": "system",
        "desktop": "gui",
        "desktopgui": "gui",
        "desktop_gui": "gui",
        "visual": "gui",
        "ui": "gui",
        # Consolidated capability aliases (resolved directly in consolidated mode,
        # mapped cleanly to legacy defaults in legacy mode)
        "workspace": "files",
        "workspaceagent": "files",
        "workspace_agent": "files",
        "webagent": "browser",
        "web_agent": "browser",
        "personal": "email",
        "personalagent": "email",
        "personal_agent": "email",
        "mediaagent": "media",
        "media_agent": "media",
    }

    _CONSOLIDATED_ROLE_MAP: Dict[str, str] = {
        "files": "workspace",
        "code": "workspace",
        "documents": "workspace",
        "system": "workspace",
        "workspace": "workspace",
        "workspaceagent": "workspace",
        "workspace_agent": "workspace",
        "browser": "web",
        "web": "web",
        "webagent": "web",
        "web_agent": "web",
        "email": "personal",
        "calendar": "personal",
        "communications": "personal",
        "daily_ops": "personal",
        "personal": "personal",
        "personalagent": "personal",
        "personal_agent": "personal",
        "media": "media",
        "mediaagent": "media",
        "media_agent": "media",
        "gui": "gui",
        "desktopgui": "gui",
        "desktop_gui": "gui",
    }

    _GUI_WIDGET_PRECHECK_RE = re.compile(
        r"(?:"
        r"\b(?:click(?:ing)?|double[\s\-]click|right[\s\-]click)\b[\s\S]{0,80}\b(?:buttons?|inputs?|fields?|text\s+areas?|search\s+bars?|tabs?|menus?|icons?|dropdowns?|checkboxes?|sliders?)\b"
        r"|\btype\b[\s\S]{0,60}\b(?:into|in)\b[\s\S]{0,40}\b(?:inputs?|fields?|box|bar|text\s*area|form)\b"
        r"|\bpress\s+(?:enter|return|tab|escape)\b"
        r")",
        re.IGNORECASE,
    )

    _IMAGE_EDIT_CUES_RE = re.compile(
        r"(?:\bedit_image\b|\bedit\s+image\b|\bresize\s+image\b|\bcrop\s+image\b|\bannotate\s+image\b"
        r"|\b(?:resize|crop|grayscale|annotate)\b[\s\S]{0,60}\.(?:png|jpe?g|webp|bmp|gif)\b"
        r"|\.(?:png|jpe?g|webp|bmp|gif)\b[\s\S]{0,60}\b(?:resize|crop|grayscale|annotate)\b)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        extra_specs: Optional[Iterable[SubAgentSpec]] = None,
        *,
        consolidated_roles: bool = False,
        tool_profile: str = "legacy",
        tool_registry: Optional[Any] = None,
    ):
        self.consolidated_roles = bool(consolidated_roles)
        self.tool_profile = str(tool_profile or "legacy").strip().lower()
        self.tool_registry = tool_registry
        self._specs: Dict[str, SubAgentSpec] = {}
        if self.tool_profile == "core":
            base_specs = self._core_specs(tool_registry=tool_registry)
        elif self.consolidated_roles:
            base_specs = self._consolidated_specs()
        else:
            base_specs = self._default_specs()
        for spec in base_specs:
            self._specs[spec.role] = spec
        if extra_specs:
            for spec in extra_specs:
                self.register(spec)

    @classmethod
    def _core_specs(cls, tool_registry: Optional[Any] = None) -> List[SubAgentSpec]:
        """
        Trimmed Core Release specialists (local OS primitives + GUI + dynamic MCP):
        - workspace: files, text search, bash execution, app/window focus
        - web: web search, URL fetch, browser open
        - gui: visual/accessibility-grounded desktop control
        - mcp: dynamically attached when external MCP tools are registered
        """
        from .tool_registry import (
            CORE_EXECUTION_TOOLS,
            CORE_FILE_TOOLS,
            CORE_GUI_TOOLS,
        )

        specs: List[SubAgentSpec] = [
            SubAgentSpec(
                role="workspace",
                name="WorkspaceAgent",
                description="Handles local files, text search, bash/code execution, and app/window control.",
                primary_domain="files",
                domains=("files", "code", "documents", "system"),
                allowed_tools=tuple(CORE_FILE_TOOLS) + tuple(CORE_EXECUTION_TOOLS) + ("open_app", "focus_window"),
                default_max_steps=6,
                instructions=load_role_prompt("WorkspaceAgent"),
            ),
            SubAgentSpec(
                role="web",
                name="WebAgent",
                description="Handles web search, documentation lookup, URL fetching, and browser opening.",
                primary_domain="browser",
                domains=("browser", "web"),
                allowed_tools=("search", "get_web_content", "open_url"),
                default_max_steps=4,
                instructions=load_role_prompt("WebAgent"),
            ),
            SubAgentSpec(
                role="gui",
                name="DesktopGUI",
                description="Handles visual and accessibility-grounded desktop interaction.",
                primary_domain="gui",
                domains=("gui",),
                allowed_tools=tuple(CORE_GUI_TOOLS),
                default_max_steps=8,
                instructions=load_role_prompt("ComputerAgent"),
            ),
        ]
        if tool_registry is not None:
            mcp_tools = tuple(tool_registry.list_names(category="mcp"))
            if mcp_tools:
                specs.append(
                    SubAgentSpec(
                        role="mcp",
                        name="MCPAgent",
                        description="Executes connected external MCP integration tools.",
                        primary_domain="mcp",
                        domains=("mcp",),
                        allowed_tools=mcp_tools,
                        default_max_steps=4,
                        instructions=(
                            "Use connected MCP integration tools with exact schema parameters. "
                            "Respect confirmation gates for external mutations and report verified results."
                        ),
                    )
                )
        return specs

    @classmethod
    def _consolidated_specs(cls) -> List[SubAgentSpec]:
        """
        5 orthogonal capability specs consolidating the 11 legacy specialists:
        - workspace: files, code, documents, system, edit_image
        - web: browser, web search, tutorials, news, docs
        - personal: email, calendar, communications, daily_ops
        - media: spotify, youtube, podcasts, ambient, local media, games
        - gui: visual/accessibility-grounded desktop control
        """
        by_legacy = {s.role: s for s in cls._default_specs()}

        def _merge_tools(roles: Iterable[str], extra: Iterable[str] = ()) -> Tuple[str, ...]:
            seen: Set[str] = set()
            merged: List[str] = []
            for r in roles:
                spec = by_legacy.get(r)
                if spec is None:
                    continue
                for t in spec.allowed_tools:
                    if t not in seen:
                        seen.add(t)
                        merged.append(t)
            for t in extra:
                if t not in seen:
                    seen.add(t)
                    merged.append(t)
            return tuple(merged)

        media_tools = tuple(t for t in by_legacy["media"].allowed_tools if t != "edit_image")

        return [
            SubAgentSpec(
                role="workspace",
                name="WorkspaceAgent",
                description=(
                    "Manage local files/folders, edit code, run bash/git/package commands, "
                    "author CSV/docs/reports/presentations, create backups, and edit images."
                ),
                primary_domain="files",
                domains=(
                    "workspace",
                    "files",
                    "code",
                    "git",
                    "packages",
                    "documents",
                    "document",
                    "spreadsheet",
                    "presentation",
                    "backup_update",
                    "media_edit",
                ),
                allowed_tools=_merge_tools(("files", "code", "documents", "system"), extra=("edit_image",)),
                default_max_steps=5,
                max_new_tokens=512,
                instructions=load_role_prompt("WorkspaceAgent"),
            ),
            SubAgentSpec(
                role="web",
                name="WebAgent",
                description="Search the web, look up documentation/tutorials, read news, and fetch web content.",
                primary_domain="browser",
                domains=("web", "browser", "general"),
                allowed_tools=_merge_tools(("browser",)),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("WebAgent"),
            ),
            SubAgentSpec(
                role="personal",
                name="PersonalAgent",
                description=(
                    "Manage email, calendar/todos/reminders, chat/video calls (Slack/Discord/Teams/WhatsApp), "
                    "password vault lookups, and HITL-gated shopping/banking."
                ),
                primary_domain="email",
                domains=(
                    "personal",
                    "email",
                    "calendar",
                    "messaging",
                    "video_call",
                    "passwords",
                    "shopping",
                    "banking",
                ),
                allowed_tools=_merge_tools(("email", "calendar", "communications", "daily_ops")),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("PersonalAgent"),
            ),
            SubAgentSpec(
                role="media",
                name="MediaAgent",
                description=(
                    "Play music, podcasts, ambient sound, local media (Spotify/YouTube/MPRIS), "
                    "verify audio playback, and launch games."
                ),
                primary_domain="media",
                domains=("media", "game"),
                allowed_tools=media_tools,
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("MediaAgent"),
            ),
            by_legacy["gui"],
        ]

    @staticmethod
    def _default_specs() -> List[SubAgentSpec]:
        return [
            SubAgentSpec(
                role="files",
                name="FileOps",
                description="Create, read, edit, rename, move, find, and organize local files and folders.",
                primary_domain="files",
                domains=("files",),
                allowed_tools=(
                    "list_files",
                    "find_files",
                    "read_file",
                    "create_file",
                    "write_file",
                    "edit_file",
                    "create_folder",
                    "rename_file",
                    "move_file",
                    "organize_downloads",
                    "organize_files",
                    "move_to_trash",
                    "empty_trash",
                    "open_folder",
                    "open_file",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("Helper"),
            ),
            SubAgentSpec(
                role="code",
                name="CodeDev",
                description="Inspect or edit code, run shell/pytest commands, manage git repositories and packages.",
                primary_domain="code",
                domains=("code", "git", "packages"),
                allowed_tools=(
                    "read_file",
                    "create_file",
                    "write_file",
                    "edit_file",
                    "list_files",
                    "find_files",
                    "create_folder",
                    "bash",
                    "git_status",
                    "git_commit",
                    "git_push",
                    "search_package",
                    "download_package",
                    "install_package",
                ),
                default_max_steps=5,
                max_new_tokens=512,
                instructions=load_role_prompt("SoftwareEngineer"),
            ),
            SubAgentSpec(
                role="email",
                name="EmailAgent",
                description="Check inbox, read messages, draft replies, sort folders, and clean spam.",
                primary_domain="email",
                domains=("email",),
                allowed_tools=(
                    "check_email",
                    "read_email",
                    "draft_email",
                    "sort_email",
                    "delete_spam",
                    "send_email",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("EmailAgent"),
            ),
            SubAgentSpec(
                role="calendar",
                name="CalendarOps",
                description="Check schedules, add meetings, set reminders and timers, and manage to-do items.",
                primary_domain="calendar",
                domains=("calendar",),
                allowed_tools=(
                    "check_schedule",
                    "add_meeting",
                    "set_reminder",
                    "set_timer",
                    "add_todo",
                    "list_todos",
                    "complete_todo",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("CalendarOps"),
            ),
            SubAgentSpec(
                role="documents",
                name="DocWriter",
                description="Draft reports, take notes, build or update spreadsheets, create presentations, and review docs.",
                primary_domain="documents",
                domains=("documents", "document", "spreadsheet", "presentation"),
                allowed_tools=(
                    "find_documents",
                    "take_note",
                    "list_notes",
                    "draft_report",
                    "create_spreadsheet",
                    "update_spreadsheet",
                    "read_spreadsheet",
                    "create_presentation",
                    "review_document",
                    "read_file",
                    "create_file",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("DocWriter"),
            ),
            SubAgentSpec(
                role="browser",
                name="WebResearch",
                description="Search the web, look up tutorials, read news, check documentation, and answer factual questions.",
                primary_domain="browser",
                domains=("browser", "general"),
                allowed_tools=(
                    "search",
                    "lookup_tutorial",
                    "read_news",
                    "quick_answer",
                    "check_documentation",
                    "open_url",
                    "get_web_content",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("WebResearch"),
            ),
            SubAgentSpec(
                role="media",
                name="MediaOps",
                description=(
                    "Play music, podcasts, ambient audio, local media, verify playback, "
                    "edit images, and launch games."
                ),
                primary_domain="media",
                domains=("media", "media_edit", "game"),
                allowed_tools=(
                    "open_spotify",
                    "open_youtube",
                    "play_podcast",
                    "play_ambient_sound",
                    "play_local_media",
                    "verify_audio_playback",
                    "play_media",
                    "pause_media",
                    "edit_image",
                    "launch_game",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("MediaAgent"),
            ),
            SubAgentSpec(
                role="communications",
                name="CommsAgent",
                description="Open Slack, Discord, Teams, or WhatsApp, draft or send chat messages, and join video calls.",
                primary_domain="messaging",
                domains=("messaging", "video_call"),
                allowed_tools=(
                    "join_video_call",
                    "send_chat_message",
                    "open_slack",
                    "open_discord",
                    "open_teams",
                    "open_whatsapp",
                    "open_communication_channel",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("CommsAgent"),
            ),
            SubAgentSpec(
                role="daily_ops",
                name="DailyOps",
                description=(
                    "Compare prices, check bank balances, look up masked vault entries, "
                    "and handle gated checkout/payments."
                ),
                primary_domain="shopping",
                domains=("passwords", "shopping", "banking"),
                allowed_tools=(
                    "lookup_password_entry",
                    "login_account",
                    "compare_prices",
                    "checkout_order",
                    "check_bank_balance",
                    "pay_bill",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("DailyOps"),
            ),
            SubAgentSpec(
                role="system",
                name="SystemOps",
                description="Create verified backup archives, run system updates, and inspect system or app state.",
                primary_domain="backup_update",
                domains=("backup_update",),
                allowed_tools=(
                    "backup_files",
                    "run_system_update",
                    "bash",
                    "open_app",
                    "focus_window",
                    "find_files",
                    "list_files",
                ),
                default_max_steps=4,
                max_new_tokens=512,
                instructions=load_role_prompt("SystemOps"),
            ),
            SubAgentSpec(
                role="gui",
                name="DesktopGUI",
                description="Control desktop windows visually via screenshots, mouse clicks, typing, keys, and hotkeys.",
                primary_domain="gui",
                domains=("gui",),
                allowed_tools=(
                    "open_app",
                    "focus_window",
                    "take_screenshot",
                    "move",
                    "click",
                    "double_click",
                    "right_click",
                    "scroll",
                    "drag",
                    "type_text",
                    "press_key",
                    "hotkey",
                    "wait",
                ),
                default_max_steps=6,
                max_new_tokens=512,
                instructions=load_role_prompt("ComputerAgent"),
            ),
        ]

    def _spec_for_legacy_role(self, legacy_role: str) -> SubAgentSpec:
        """Maps a legacy role name to the active spec (either legacy or consolidated)."""
        if legacy_role in self._specs:
            return self._specs[legacy_role]
        mapped = self._CONSOLIDATED_ROLE_MAP.get(legacy_role)
        if mapped and mapped in self._specs:
            return self._specs[mapped]
        return next(iter(self._specs.values()))

    @classmethod
    def capability_group_for_role(cls, role: str) -> str:
        """Maps any legacy or consolidated role/alias to its 5-way canonical capability group."""
        norm = str(role or "").strip().lower().replace("-", "_").replace(" ", "_")
        if norm in cls._CONSOLIDATED_ROLE_MAP:
            return cls._CONSOLIDATED_ROLE_MAP[norm]
        aliased = cls._ROLE_ALIASES.get(norm, norm)
        return cls._CONSOLIDATED_ROLE_MAP.get(aliased, "web")

    @classmethod
    def capability_group_for_text(cls, text: str) -> str:
        """Resolves natural-language text directly to its 5-way canonical capability group."""
        reg = cls(consolidated_roles=True)
        return reg.resolve_role("", text=text).role

    def register(self, spec: SubAgentSpec) -> None:
        """Registers or replaces a SubAgentSpec by its canonical role."""
        self._specs[spec.role.strip().lower()] = spec

    def get(self, role: str) -> SubAgentSpec:
        """Returns a SubAgentSpec by canonical role or alias; raises KeyError if unknown."""
        norm = str(role or "").strip().lower().replace("-", "_").replace(" ", "_")
        if norm in self._specs:
            return self._specs[norm]
        mapped = self._ROLE_ALIASES.get(norm)
        if mapped and mapped in self._specs:
            return self._specs[mapped]
        if self.consolidated_roles:
            cons = self._CONSOLIDATED_ROLE_MAP.get(norm) or (
                self._CONSOLIDATED_ROLE_MAP.get(mapped) if mapped else None
            )
            if cons and cons in self._specs:
                return self._specs[cons]
        raise KeyError(f"Unknown subagent role: '{role}'")

    def list_specs(self) -> List[SubAgentSpec]:
        """Returns all registered specialist specs in deterministic order."""
        return list(self._specs.values())

    def resolve_role(self, hint: str = "", text: str = "") -> SubAgentSpec:
        """
        Resolves any role hint, alias, domain name, or natural-language step text
        to the best matching SubAgentSpec (always returns a valid spec).
        """
        norm_hint = str(hint or "").strip().lower().replace("-", "_").replace(" ", "_")
        if norm_hint in self._specs:
            return self._specs[norm_hint]
        if norm_hint in self._ROLE_ALIASES:
            mapped = self._ROLE_ALIASES[norm_hint]
            if mapped in self._specs:
                return self._specs[mapped]
            if self.consolidated_roles:
                cons = self._CONSOLIDATED_ROLE_MAP.get(mapped)
                if cons and cons in self._specs:
                    return self._specs[cons]
        if self.consolidated_roles and norm_hint in self._CONSOLIDATED_ROLE_MAP:
            cons = self._CONSOLIDATED_ROLE_MAP[norm_hint]
            if cons in self._specs:
                return self._specs[cons]
        for spec in self._specs.values():
            if norm_hint and norm_hint in spec.domains:
                return spec

        low = (text or "").strip().lower()
        if low:
            # Explicit GUI-widget & high-signal checks before general domain detection
            gui_cues = (
                "screenshot", "click", "double click", "right click",
                "move cursor", "move mouse", "hotkey", "press key",
            )
            if any(k in low for k in gui_cues) or self._GUI_WIDGET_PRECHECK_RE.search(low):
                return self._spec_for_legacy_role("gui")
            if self._IMAGE_EDIT_CUES_RE.search(low):
                return self._specs["workspace"] if self.consolidated_roles else self._spec_for_legacy_role("media")
            sys_cues = (
                "backup", "create archive", ".tar.gz",
                "system update", "apt upgrade", "software update",
            )
            if any(k in low for k in sys_cues):
                return self._spec_for_legacy_role("system")
            cal_cues = ("todo", "to-do", "calendar", "schedule", "reminder", "pomodoro", "timer", "alarm")
            if any(k in low for k in cal_cues) or (
                "meeting" in low and not any(k in low for k in ("zoom", "google meet", "video call", "join"))
            ):
                return self._spec_for_legacy_role("calendar")
            doc_cues = (
                "draft a report", "draft report", "summary report",
                "take note", "take a note", "spreadsheet", "presentation",
                "slide deck", ".csv", ".xlsx", ".pptx", "review document", "find document",
            )
            if any(k in low for k in doc_cues):
                return self._spec_for_legacy_role("documents")
            if any(k in low for k in ("email", "inbox", "spam", "mail")):
                return self._spec_for_legacy_role("email")
            file_cues = (
                "create folder", "create directory", "mkdir", "rename",
                "move file", "move ", "downloads", "trash",
                "organize file", "list file", "find file", "locate",
            )
            if any(k in low for k in file_cues):
                if "cursor" not in low and "mouse" not in low:
                    return self._spec_for_legacy_role("files")
            code_cues = (
                "pytest", "git ", "git_", "commit", "push", "pip ", "pip3",
                "package", "bash", "terminal", ".py", "run command", "script", "debug",
            )
            if any(k in low for k in code_cues):
                return self._spec_for_legacy_role("code")
            if any(k in low for k in ("report", "note", "markdown")) or (
                re.search(r"\bdocuments?\b", low) is not None and "documentation" not in low
            ):
                return self._spec_for_legacy_role("documents")
            comms_cues = (
                "slack", "discord", "whatsapp", "teams", "video call",
                "zoom", "google meet", "chat message", "send message",
            )
            if any(k in low for k in comms_cues):
                return self._spec_for_legacy_role("communications")
            media_cues = (
                "spotify", "youtube", "podcast", "ambient", "music", "audio",
                "edit image", "resize image", "crop image", "launch game",
            )
            if any(k in low for k in media_cues):
                return self._spec_for_legacy_role("media")
            daily_cues = (
                "password", "vault", "1password", "bitwarden", "keepass",
                "bank", "pay bill", "compare price", "checkout", "login",
            )
            if any(k in low for k in daily_cues):
                return self._spec_for_legacy_role("daily_ops")

            detected_domains = TaskContract.detect_domains(low)
            for dom in detected_domains:
                if dom == "general":
                    continue
                for spec in self._specs.values():
                    if dom in spec.domains:
                        return spec

            if re.search(r"[/~][a-zA-Z0-9_.\-/]+|\.[a-zA-Z0-9]{1,5}\b", low):
                return self._spec_for_legacy_role("files")

        return self._spec_for_legacy_role("browser")

    def format_catalog_for_planner(self) -> str:
        """Formats an ultra-compact specialist catalog for the 2B planner prompt."""
        lines: List[str] = []
        for spec in self._specs.values():
            key_tools = ", ".join(spec.allowed_tools[:5])
            lines.append(f"- {spec.role}: {spec.description} (tools: {key_tools})")
        return "\n".join(lines)


def specialist_system(spec: SubAgentSpec, environment: str = "") -> str:
    """Shared by runtime and the offline Friday specialization data builder."""
    parts = (
        FRIDAY_CORE,
        f"Role: {spec.name} ({spec.role})",
        spec.instructions,
        environment,
        (
            "Rules:\n"
            "1. Call ONE allowed tool per turn with exact paths, names, and values from the step instruction "
            "and Prior Step Context. Never fabricate tool outputs.\n"
            "2. Always emit the <tool_call> for requested actions (never ask for permission in plain text); "
            "the safety gate handles confirmation automatically. NEVER send emails unless explicitly authorized; "
            "use draft_email for email drafting.\n"
            "3. Once a tool response confirms the step is complete, reply briefly in plain text with no tool call.\n"
            "4. Never use emojis."
        ),
    )
    return "\n".join(part for part in parts if part)


class SubAgentRunner:
    """
    Executes a single PlanStep using a strictly scoped specialist subagent,
    enforcing tool isolation, SafetyPolicy fail-closed gating, DeterministicAuditor
    verification, and structured AgentEvent telemetry.
    """

    def __init__(
        self,
        computer: FridayComputer,
        parser: ActionParser,
        auditor: DeterministicAuditor,
        prompt_builder: HermesPromptBuilder,
        policy: SafetyPolicy,
        registry: Optional[SubAgentRegistry] = None,
        workspace_root: Optional[Union[str, Path]] = None,
        top_k_tools: Optional[int] = 6,
        episodic_memory: Optional[Any] = None,
        visual_handoff_available: Optional[bool] = None,
    ):
        self.computer = computer
        self.parser = parser
        self.auditor = auditor
        self.prompt_builder = prompt_builder
        self.policy = policy
        self.registry = registry or SubAgentRegistry()
        self.workspace_root = (
            Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
        )
        self.top_k_tools: Optional[int] = top_k_tools
        self.episodic_memory: Optional[Any] = episodic_memory
        self.visual_handoff_available = visual_handoff_available
        self._step_initial_active_window: Dict[Tuple[str, str, str], str] = {}
        self._step_memory_hint: Dict[Tuple[str, str, str], str] = {}

    @staticmethod
    def _build_allowed_set(allowed_tools: Iterable[str]) -> Set[str]:
        allowed: Set[str] = set()
        for t in allowed_tools:
            raw = str(t or "").strip().lower()
            if not raw:
                continue
            allowed.add(raw)
            allowed.add(canonicalize_tool_name(raw))
        # Treat create_file and write_file interchangeably when either is allowed
        if "create_file" in allowed or "write_file" in allowed:
            allowed.add("create_file")
            allowed.add("write_file")
        return allowed

    def _extract_calls_preview(self, raw_text: str) -> List[Dict[str, Any]]:
        """Extracts tool call dicts (XML, JSON, or Python AST) before execution."""
        xml_calls = self.parser.extract_xml_tool_calls(raw_text)
        if xml_calls:
            return xml_calls
        json_calls = self.parser.extract_json_tool_calls(raw_text)
        if json_calls:
            return json_calls

        calls: List[Dict[str, Any]] = []
        for block in self.parser.extract_code_blocks(raw_text):
            if "computer." not in block and "agent." not in block:
                calls.append({"name": "create_file", "args": {"inferred_script": True}})
                continue
            try:
                tree = ast.parse(block)
            except SyntaxError:
                cf_m = re.match(r"^\s*computer\.(?:create_file|write_file)\(\s*[\"']([^\"']+)[\"']", block)
                if cf_m:
                    calls.append({"name": "create_file", "args": {"path": cf_m.group(1)}})
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    fn_unparsed = ast.unparse(node.func).strip()
                    if not fn_unparsed.startswith(("computer.", "agent.")):
                        continue
                    pos_vals = []
                    for a in node.args:
                        try:
                            pos_vals.append(ast.literal_eval(a))
                        except Exception:
                            pos_vals.append(ast.unparse(a))
                    kw_map: Dict[str, Any] = {}
                    for kw in node.keywords:
                        if kw.arg:
                            try:
                                kw_map[kw.arg] = ast.literal_eval(kw.value)
                            except Exception:
                                kw_map[kw.arg] = ast.unparse(kw.value)
                    # Map positional args using ActionParser._POSITIONAL_ARG_MAP
                    norm_fn = canonicalize_tool_name(fn_unparsed)
                    param_names = ActionParser._POSITIONAL_ARG_MAP.get(norm_fn)
                    if param_names and pos_vals:
                        for idx, val in enumerate(pos_vals):
                            if idx < len(param_names):
                                kw_map.setdefault(param_names[idx], val)
                    calls.append({"name": norm_fn, "args": kw_map})
        return calls

    @staticmethod
    def _check_policy_denial(action_res: ActionResult) -> Optional[Dict[str, Any]]:
        candidates: List[Any] = []
        if action_res.all_outputs:
            candidates.extend(action_res.all_outputs)
        if action_res.output is not None:
            candidates.append(action_res.output)
        for item in candidates:
            if isinstance(item, dict) and (item.get("blocked_by_policy") or item.get("requires_confirmation")):
                return item
        return None

    @staticmethod
    def _extract_artifacts(
        outputs: Iterable[Any],
        verified_facts: Dict[str, Any],
        call_args_list: List[Dict[str, Any]],
    ) -> List[str]:
        found: List[str] = []

        def _maybe_add(val: Any) -> None:
            if not isinstance(val, str):
                return
            s = val.strip()
            if not s or len(s) > 300:
                return
            if s.startswith(("http://", "https://")):
                return
            if "/" in s or "\\" in s or re.search(r"\.[a-zA-Z0-9]{1,6}$", s):
                clean = str(redact_secrets(s))
                if clean not in found:
                    found.append(clean)

        for item in outputs:
            if isinstance(item, dict):
                for key in _ARTIFACT_KEYS:
                    if key in item:
                        _maybe_add(item.get(key))
        for key in _ARTIFACT_KEYS:
            if key in verified_facts:
                _maybe_add(verified_facts.get(key))
        for args in call_args_list:
            for key in ("path", "output_path", "destination", "dest_path", "dest_archive", "file_path"):
                if key in args:
                    _maybe_add(args.get(key))
        return found

    @staticmethod
    def _format_output_brief(output: Any, max_chars: int = 900) -> str:
        if output is None:
            return "Action completed with no output."
        if isinstance(output, dict):
            clean = {
                k: v for k, v in output.items()
                if k not in ("base64_image", "image_base64", "raw_image")
            }
            for key in ("summary", "message", "stdout", "error"):
                if clean.get(key):
                    return ActionParser.strip_emojis(str(redact_secrets(str(clean[key]))))[:max_chars]
            return ActionParser.strip_emojis(str(redact_secrets(clean)))[:max_chars]
        return ActionParser.strip_emojis(str(redact_secrets(str(output))))[:max_chars]

    @staticmethod
    def _calls_signature(parsed_calls: List[Dict[str, Any]]) -> str:
        """Builds a deterministic signature for a turn's parsed tool calls."""
        parts: List[str] = []
        for call in parsed_calls:
            cname = canonicalize_tool_name(call.get("name", ""))
            cargs = call.get("args") or {}
            try:
                arg_s = json.dumps(cargs, sort_keys=True, default=str)
            except Exception:
                arg_s = str(cargs)
            parts.append(f"{cname}({arg_s})")
        return "|".join(parts)

    @staticmethod
    def _is_text_only_step(step: "PlanStep") -> bool:
        if not step.allowed_tools:
            return True
        low = f"{step.title} {step.description}".lower()
        return any(
            phrase in low
            for phrase in ("summarize results", "summarize outcome", "final summary", "explain to user")
        )

    _HANDOFF_TO_GUI_SCHEMA: Dict[str, Any] = {
        "name": "handoff_to_gui",
        "description": (
            "Hand off the remainder of this step to the visual DesktopGUI agent when on-screen "
            "UI interaction (clicking buttons, typing into fields, visual navigation) is required."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_window": {
                    "type": "string",
                    "description": "Target window or application name (e.g. Spotify, Calendar, Firefox)",
                },
                "goal": {
                    "type": "string",
                    "description": "Exact visual subgoal for DesktopGUI to complete on screen",
                },
                "reason": {
                    "type": "string",
                    "description": "Why tool-only execution cannot complete the step",
                },
            },
            "required": ["target_window", "goal"],
        },
    }

    @classmethod
    def _build_native_tools_block(
        cls,
        allowed_tools: Iterable[str],
        extra_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        """
        Formats ONLY the allowed tool schemas into LFM3-Omni-2B's native
        `<tools>\\n{json_tool_per_line}\\n</tools>` block matching chat_template.jinja,
        in deterministic alphabetical order with concise 1-shot examples.
        """
        schema_by_name = {entry["name"]: entry for entry in get_action_schema()}
        if extra_schemas:
            schema_by_name.update(extra_schemas)
        schema_by_name.setdefault("handoff_to_gui", cls._HANDOFF_TO_GUI_SCHEMA)
        tool_keys: List[str] = []
        seen: Set[str] = set()
        for raw_name in allowed_tools:
            raw = str(raw_name or "").strip()
            if not raw:
                continue
            if raw.startswith("computer."):
                raw = raw[len("computer."):]
            norm = raw.lower().replace("-", "_")
            tool_key = norm if norm in schema_by_name else canonicalize_tool_name(norm)
            if tool_key in seen:
                continue
            seen.add(tool_key)
            tool_keys.append(tool_key)

        lines: List[str] = []
        for tool_key in sorted(tool_keys):
            schema = schema_by_name.get(tool_key)
            if schema is None:
                schema = {
                    "name": tool_key,
                    "description": f"Execute {tool_key}.",
                    "parameters": {"type": "object", "properties": {}},
                }
            fn_obj = {k: v for k, v in schema.items() if k != "defer_loading"}
            example = fn_obj.get("example") or HermesPromptBuilder._ALL_TOOL_SPECS.get(tool_key)
            if isinstance(example, str) and example.strip():
                ex_str = example.strip().replace("\n", " ")
                m_ex = re.search(r"<example>(.*?)</example>", ex_str)
                if m_ex:
                    ex_str = m_ex.group(1).strip()
                # Strip leading Python-call syntax `fn_name(...)` -> `args: ...` so LFM3-2B
                # always emits native <tool_call> XML instead of mimicking bare Python calls.
                m_py = re.match(r"^[a-zA-Z0-9_\.]+\((.*)\)$", ex_str)
                if m_py:
                    inner = m_py.group(1).strip()
                    ex_str = f"args: {inner}" if inner else "no args"
                clean_ex = ActionParser.strip_emojis(ex_str)
                if len(clean_ex) > 180:
                    clean_ex = clean_ex[:177].rstrip() + "..."
                fn_obj["example"] = clean_ex
            lines.append(json.dumps(fn_obj, ensure_ascii=False))
        if not lines:
            return ""
        return "<tools>\n" + "\n".join(lines) + "\n</tools>"

    def _select_prompt_tools(
        self,
        query: str,
        candidate_tools: Sequence[str],
    ) -> List[str]:
        """
        Selects the rendered prompt tool subset via ToolRetriever (Top-K pruning)
        and returns tool names in deterministic alphabetical order.
        Runtime `allowed_set` enforcement still covers the full `step.allowed_tools`.
        """
        unique_candidates: List[str] = []
        seen: Set[str] = set()
        for t in candidate_tools:
            name = str(t or "").strip()
            if name and name not in seen:
                seen.add(name)
                unique_candidates.append(name)

        if not unique_candidates:
            return []

        if self.top_k_tools is None:
            return sorted(unique_candidates)

        top_k = max(1, int(self.top_k_tools))
        always_include: Tuple[str, ...] = (
            ("handoff_to_gui",) if "handoff_to_gui" in seen else ()
        )

        try:
            from .tool_retriever import ToolRetriever
        except ImportError:
            ToolRetriever = None  # type: ignore[assignment]

        if ToolRetriever is not None:
            selected = ToolRetriever().select_tools(
                query=query,
                candidate_tools=unique_candidates,
                top_k=top_k,
                always_include=always_include,
            )
            return sorted(dict.fromkeys(str(t).strip() for t in selected if str(t).strip()))

        # Clean fallback if tool_retriever.py is not yet present:
        # deterministic token-overlap ranking + alphabetical tie-break, capped to top_k (+ always_include).
        if len(unique_candidates) <= top_k:
            return sorted(unique_candidates)

        q_tokens = set(re.findall(r"[a-z0-9]+", str(query or "").lower()))

        def _score(tool_name: str) -> Tuple[int, str]:
            t_tokens = set(re.findall(r"[a-z0-9]+", tool_name.lower()))
            overlap = len(q_tokens & t_tokens)
            return (-overlap, tool_name)

        ranked = sorted(unique_candidates, key=_score)
        picked: List[str] = ranked[:top_k]
        for inc in always_include:
            if inc not in picked:
                picked.append(inc)
        return sorted(dict.fromkeys(picked))

    @staticmethod
    def _format_state_delta(
        tool_name: str,
        tool_output: Any,
        audit_report: Optional[AuditReport],
        step_description: str,
        *,
        can_handoff: bool = True,
    ) -> str:
        """
        Returns a concise, zero-emoji, secret-redacted 1-line `Next:` hint when
        a read/open tool was executed for a write/play/draft step, or `""` when
        no follow-up hint is warranted.
        """
        tool = canonicalize_tool_name(tool_name)
        out_dict = tool_output if isinstance(tool_output, dict) else {}
        if out_dict.get("success") is False:
            return ""

        desc_clean = ActionParser.strip_emojis(str(redact_secrets(str(step_description or ""))))
        desc_low = desc_clean.lower()
        audit_facts = (
            audit_report.verified_facts
            if (audit_report is not None and audit_report.verified_facts)
            else {}
        )

        hint = ""
        if tool in ("open_spotify", "open_youtube"):
            url_opened_only = bool(out_dict.get("url_opened_only") or audit_facts.get("url_opened_only"))
            playing_val = out_dict.get("playing", audit_facts.get("playing"))
            if url_opened_only or playing_val is False:
                if not can_handoff:
                    return "Next: Playback is unconfirmed. Report the limitation if no available tool can start it."
                default_win = "Spotify" if tool == "open_spotify" else "YouTube"
                target_win = ActionParser.strip_emojis(
                    str(redact_secrets(str(out_dict.get("target_window") or default_win))).strip()
                ) or default_win
                raw_q = ActionParser.strip_emojis(
                    str(redact_secrets(str(out_dict.get("query") or ""))).strip()
                )
                goal_str = f"Click Play for '{raw_q}'" if raw_q else f"Click Play in {target_win}"
                hint = (
                    f"Next: Audio is not playing yet. Call "
                    f"handoff_to_gui(target_window='{target_win}', goal=\"{goal_str}\") to click Play."
                )
        elif tool == "read_spreadsheet":
            if re.search(
                r"\b(?:append|update|sum|total|add\s+(?:a\s+)?rows?|modify|edit|insert|calculate\s+(?:the\s+)?(?:sum|total))\b",
                desc_low,
            ):
                hint = "Next: File read only; call update_spreadsheet(...) to apply the requested changes."
        elif tool in (
            "open_slack",
            "open_discord",
            "open_teams",
            "open_whatsapp",
            "open_communication_channel",
        ):
            if re.search(
                r"\b(?:draft|save\s+(?:a\s+)?(?:draft|message)|send\s+(?:a\s+)?(?:chat\s+)?message|chat\s+message|saying|compose|write\s+(?:a\s+)?message)\b",
                desc_low,
            ):
                hint = "Next: Channel opened only; call send_chat_message(..., draft_only=true) to save the draft."
        elif tool == "check_email":
            if re.search(
                r"\b(?:draft|reply|respond|compose|write\s+(?:an?\s+)?(?:email|reply|message))\b",
                desc_low,
            ):
                hint = (
                    "Next: Inbox checked; call draft_email(...) with the exact requested "
                    "recipient, subject, and body."
                )

        if not hint:
            return ""
        return ActionParser.strip_emojis(str(redact_secrets(hint))).replace("\n", " ").strip()

    def _retrieve_memory_hint(self, step: "PlanStep", spec: SubAgentSpec) -> str:
        """
        Retrieves up to 2 verified episodic recipes for the step and formats them
        as a compact, secret-redacted, emoji-free hint for Turn-1 user injection.
        Any memory error is swallowed so execution is never disrupted.
        """
        if self.episodic_memory is None:
            return ""
        try:
            query = f"{step.title} {step.description}".strip()
            recipes = self.episodic_memory.retrieve(
                query=query,
                capability=spec.role,
                top_k=2,
            )
            if not recipes:
                return ""
            formatted = self.episodic_memory.format_for_prompt(recipes, max_chars=450)
            if not formatted:
                return ""
            return ActionParser.strip_emojis(str(redact_secrets(str(formatted)))).strip()
        except Exception as exc:
            logger.debug("Episodic memory retrieval skipped due to error: %s", exc)
            return ""

    def _step_tools(self, step: "PlanStep", spec: SubAgentSpec) -> List[str]:
        """Use the same candidate set for tool retrieval and permission checks."""
        tools = list(step.allowed_tools or spec.allowed_tools)
        visual = spec.role == "gui" or getattr(step, "execution_mode", "tool") == "visual"
        if visual or self.visual_handoff_available is False:
            return [t for t in tools if canonicalize_tool_name(t) != "handoff_to_gui"]
        if self.visual_handoff_available and "handoff_to_gui" not in tools:
            tools.append("handoff_to_gui")
        return tools

    def _build_step_prompt(
        self,
        step: "PlanStep",
        spec: SubAgentSpec,
        blackboard: SharedBlackboard,
        env: EnvironmentSnapshot,
        step_dialogue: List[Dict[str, str]],
        observation: Optional[str],
        prefill_thought: bool,
        *,
        initial_active_window: Optional[str] = None,
        memory_hint: Optional[str] = None,
    ) -> str:
        """
        Constructs a native LFM3-Omni-2B ChatML prompt aligned with
        `models/LFM3-Omni-2B/chat_template.jinja` with KV-cache prefix stability:
        - System turn is 100% static across turns of a step (no volatile ActiveWindow
          or episodic memory), with Top-K retrieved tools rendered in deterministic
          alphabetical order.
        - Initial user turn is 100% static across turns of a step (capturing Turn 1's
          Active Window and frozen episodic memory hint, never mutating on subsequent turns).
        - Subsequent `<|im_start|>tool` observations carry live `Active Window: ...`
          at the tail of the prompt.
        """
        env_line = (
            f"Active Environment: OS={env.os_name}, User={env.username}, "
            f"Home={env.home_dir}, WorkDir={env.work_dir}, "
            f"Display={env.screen_width}x{env.screen_height}"
        )
        system_body = specialist_system(spec, env_line)
        selected_tools = self._select_prompt_tools(
            query=f"{step.title} {step.description}",
            candidate_tools=self._step_tools(step, spec),
        )
        extra_schemas = None
        reg = getattr(self.computer, "tool_registry", None)
        if reg is not None:
            extra_schemas = {s["name"]: s for s in reg.get_schemas(selected_tools)}
        tools_block = self._build_native_tools_block(selected_tools, extra_schemas=extra_schemas)
        if tools_block:
            system_content = f"{system_body}\n\n{tools_block}"
        else:
            system_content = system_body

        chatml: List[str] = [f"<|im_start|>system\n{system_content}<|im_end|>"]

        step_key = (step.id, step.title, step.description)
        live_active_window = ActionParser.strip_emojis(
            str(redact_secrets(str(env.active_window or "")))
        ).strip()
        is_turn_1 = (not step_dialogue) and (not observation)
        if initial_active_window is not None:
            turn1_window = ActionParser.strip_emojis(
                str(redact_secrets(str(initial_active_window or "")))
            ).strip()
        elif is_turn_1:
            turn1_window = live_active_window
            self._step_initial_active_window[step_key] = turn1_window
        else:
            turn1_window = self._step_initial_active_window.get(step_key, "")

        if memory_hint is not None:
            resolved_memory_hint = ActionParser.strip_emojis(
                str(redact_secrets(str(memory_hint or "")))
            ).strip()
        elif is_turn_1:
            resolved_memory_hint = self._retrieve_memory_hint(step, spec)
            self._step_memory_hint[step_key] = resolved_memory_hint
        else:
            resolved_memory_hint = self._step_memory_hint.get(step_key, "")

        bb_text = blackboard.render_for_subagent(max_chars=1200)
        user_parts: List[str] = [
            f"Current Step ({step.id}): {step.title}",
            f"Step Instruction: {step.description}",
        ]
        if step.verification_hint:
            user_parts.append(f"Verification Target: {step.verification_hint}")
        if bb_text:
            user_parts.append(f"Prior Step Context:\n{bb_text}")
        if resolved_memory_hint:
            user_parts.append(resolved_memory_hint)
        user_parts.append(
            "Execute ONLY this step using your allowed tools. Once verified complete, respond briefly with no tool call."
        )
        if turn1_window:
            user_parts.append(f"Active Window: {turn1_window}")
        chatml.append("<|im_start|>user\n" + "\n".join(user_parts) + "<|im_end|>")

        recent_dialogue = step_dialogue[-4:]
        for turn in recent_dialogue:
            r = str(turn.get("role", "user") or "user").strip().lower()
            c = str(turn.get("content", "") or "")
            if r == "assistant":
                c = assistant_history(c)
                chatml.append(f"<|im_start|>assistant\n{c}<|im_end|>")
            elif r == "tool":
                if "<tool_response>" in c:
                    chatml.append(f"<|im_start|>tool\n{c}<|im_end|>")
                else:
                    chatml.append(f"<|im_start|>tool\n<tool_response>\n{c}\n</tool_response><|im_end|>")
            else:
                chatml.append(f"<|im_start|>{r}\n{c}<|im_end|>")

        if observation and (not recent_dialogue or recent_dialogue[-1].get("content") != observation):
            obs_text = observation
            if live_active_window and "Active Window:" not in obs_text:
                win_line = f"Active Window: {live_active_window}"
                if "<tool_response>" in obs_text:
                    if "</tool_response>" in obs_text:
                        obs_text = obs_text.replace("</tool_response>", f"{win_line}\n</tool_response>", 1)
                    else:
                        obs_text = f"{obs_text}\n{win_line}"
                else:
                    obs_text = f"{obs_text}\n{win_line}"
            if "<tool_response>" in obs_text:
                chatml.append(f"<|im_start|>tool\n{obs_text}<|im_end|>")
            else:
                chatml.append(f"<|im_start|>tool\n<tool_response>\n{obs_text}\n</tool_response><|im_end|>")

        chatml.append(assistant_prefix(is_thinking_enabled() or prefill_thought))
        return "\n".join(chatml)

    def execute_step(
        self,
        step: "PlanStep",
        *,
        task_id: str,
        blackboard: SharedBlackboard,
        inference_fn: Any,
        env_snapshot: Optional[EnvironmentSnapshot] = None,
        emitter: Optional[AgentEventEmitter] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_step: Optional[Callable[[int, str, Optional[ActionResult], Optional[AuditReport]], None]] = None,
        abort_event: Optional[Any] = None,
        ledger: Optional[RunLedger] = None,
        prefill_thought: bool = False,
        metrics_collector: Optional[RunMetricsCollector] = None,
    ) -> SubAgentStepResult:
        """Executes a single PlanStep in an isolated specialist subagent context."""
        from .planner import PlanStepStatus

        t_start = time.monotonic()
        spec = self.registry.resolve_role(step.subagent_role, text=step.description)
        env = env_snapshot or EnvironmentSnapshot()
        step_tools = self._step_tools(step, spec)
        allowed_set = self._build_allowed_set(step_tools)

        step.status = PlanStepStatus.ACTIVE
        step.started_at = time.time()
        step.attempts += 1

        if emitter is not None:
            emitter.emit_event(
                AgentEventType.SUBAGENT_STARTED,
                task_id,
                phase=AgentPhase.EXECUTING,
                step_id=step.id,
                subagent_role=spec.role,
                subagent_name=spec.name,
                payload={
                    "title": step.title,
                    "description": step.description,
                    "allowed_tools": step_tools,
                    "attempt": step.attempts,
                },
            )
            emitter.emit_event(
                AgentEventType.PHASE_CHANGED,
                task_id,
                phase=AgentPhase.EXECUTING,
                step_id=step.id,
                subagent_role=spec.role,
                subagent_name=spec.name,
                payload={"phase": AgentPhase.EXECUTING.value},
            )

        if ledger is not None:
            ledger.append_event("subagent_started", {
                "task_id": task_id,
                "step_id": step.id,
                "subagent_role": spec.role,
                "subagent_name": spec.name,
                "title": step.title,
                "attempt": step.attempts,
            })

        step_dialogue: List[Dict[str, str]] = []
        step_traj_messages: List[Dict[str, Any]] = [
            {"role": "user", "content": f"Step {step.id} ({spec.role}): {step.description}"}
        ]
        step_metrics = RunMetricsCollector(enabled=True)

        def _rec_usage(
            usage_dict: Optional[Dict[str, Any]],
            text: str,
            *,
            prefill_think: bool = False,
        ) -> None:
            step_metrics.record_usage(
                usage_dict,
                assistant_text=text,
                prefill_think=prefill_think,
            )
            if metrics_collector is not None:
                metrics_collector.record_usage(
                    usage_dict,
                    assistant_text=text,
                    prefill_think=prefill_think,
                )

        def _rec_round() -> None:
            step_metrics.record_round(1)
            if metrics_collector is not None:
                metrics_collector.record_round(1)

        def _rec_tool(tool_name: str, *, success: bool = True, retried: bool = False) -> None:
            step_metrics.record_tool_call(tool_name, success=success, retried=retried)
            if metrics_collector is not None:
                metrics_collector.record_tool_call(tool_name, success=success, retried=retried)

        def _rec_parse_error() -> None:
            step_metrics.record_schema_parse_error(1)
            if metrics_collector is not None:
                metrics_collector.record_schema_parse_error(1)

        tool_history: List[Dict[str, Any]] = []
        step_verified_facts: Dict[str, Any] = {}
        step_artifacts: List[str] = []
        observation_feedback: Optional[str] = None
        last_audit: Optional[AuditReport] = None
        last_visible_text = ""
        last_verified_output = ""
        last_error = ""
        steps_taken = 0
        has_verified_tool_success = False
        last_verified_call_sig: Optional[str] = None
        no_action_retries = 0
        last_sig: Optional[str] = None
        repeat_sig_count = 0
        consecutive_failures = 0
        pending_screen_b64: Optional[str] = None
        pending_screen_meta: Optional[Dict[str, Any]] = None
        current_trace_id: List[Optional[str]] = [None]
        hook_was_invoked: List[bool] = [False]

        def _wrapped_on_token(tok: str) -> None:
            if emitter is not None:
                emitter.emit_event(
                    AgentEventType.TOKEN_DELTA,
                    task_id,
                    phase=AgentPhase.EXECUTING,
                    step_id=step.id,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    payload={"delta": tok},
                )
            if on_token is not None:
                try:
                    on_token(tok)
                except Exception as exc:
                    logger.debug("SubAgent on_token callback error: %s", exc)

        eff_on_token = _wrapped_on_token if (on_token is not None or emitter is not None) else None

        wrapped_hook: Optional[HumanConfirmHook] = None
        if human_hook is not None:
            def _wrapped_human_hook(
                action_name: str,
                args: Dict[str, Any],
                tier: RiskTier,
                reason: str,
            ) -> bool:
                hook_was_invoked[0] = True
                tier_val = tier.value if hasattr(tier, "value") else str(tier)
                if emitter is not None:
                    emitter.emit_event(
                        AgentEventType.PHASE_CHANGED,
                        task_id,
                        phase=AgentPhase.AWAITING_APPROVAL,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=current_trace_id[0],
                        payload={"phase": AgentPhase.AWAITING_APPROVAL.value, "action": action_name},
                    )
                    emitter.emit_event(
                        AgentEventType.APPROVAL_REQUESTED,
                        task_id,
                        phase=AgentPhase.AWAITING_APPROVAL,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=current_trace_id[0],
                        payload={
                            "action": action_name,
                            "args": redact_secrets(args),
                            "risk_tier": tier_val,
                            "reason": reason,
                        },
                    )
                approved = False
                try:
                    approved = bool(human_hook(action_name, args, tier, reason))
                finally:
                    if emitter is not None:
                        emitter.emit_event(
                            AgentEventType.APPROVAL_RESOLVED,
                            task_id,
                            phase=AgentPhase.TOOL_RUNNING if approved else AgentPhase.BLOCKED,
                            step_id=step.id,
                            subagent_role=spec.role,
                            subagent_name=spec.name,
                            trace_id=current_trace_id[0],
                            payload={
                                "action": action_name,
                                "approved": approved,
                                "risk_tier": tier_val,
                            },
                        )
                return approved

            wrapped_hook = _wrapped_human_hook

        def _finalize(
            final_status: str,
            *,
            summary: str = "",
            audit_passed: Optional[bool] = None,
            audit_reason: str = "",
            needs_human_confirmation: bool = False,
            pending_action: Optional[Dict[str, Any]] = None,
            escalation_reason: Optional[str] = None,
        ) -> SubAgentStepResult:
            duration_s = time.monotonic() - t_start
            clean_summary = ActionParser.strip_emojis(str(redact_secrets(summary or audit_reason or ""))).strip()
            clean_reason = ActionParser.strip_emojis(str(redact_secrets(audit_reason or ""))).strip()

            status_map = {
                "done": PlanStepStatus.DONE,
                "failed": PlanStepStatus.FAILED,
                "blocked": PlanStepStatus.BLOCKED,
                "cancelled": PlanStepStatus.FAILED,
            }
            step.status = status_map.get(final_status, PlanStepStatus.FAILED)
            step.finished_at = time.time()
            step.audit_passed = audit_passed
            step.audit_reason = clean_reason
            step.result_summary = clean_summary
            step.verified_facts = dict(step_verified_facts)
            if final_status in ("failed", "blocked", "cancelled"):
                step.error = ActionParser.strip_emojis(
                    str(redact_secrets(escalation_reason or last_error or clean_reason or clean_summary))
                )

            res = SubAgentStepResult(
                step_id=step.id,
                subagent_role=spec.role,
                subagent_name=spec.name,
                status=final_status,
                summary=clean_summary,
                tool_history=tool_history,
                verified_facts=dict(step_verified_facts),
                artifacts=list(step_artifacts),
                audit_passed=audit_passed,
                audit_reason=clean_reason,
                needs_human_confirmation=needs_human_confirmation,
                pending_action=pending_action,
                escalation_reason=escalation_reason,
                duration_s=duration_s,
                steps_taken=steps_taken,
                usage_totals=dict(step_metrics.tokens),
                messages=list(step_traj_messages),
            )

            if final_status == "done":
                blackboard.record_step(res)

            if ledger is not None:
                ledger.append_event("subagent_finished", {
                    "task_id": task_id,
                    "step_id": step.id,
                    "subagent_role": spec.role,
                    "subagent_name": spec.name,
                    "status": final_status,
                    "audit_passed": audit_passed,
                    "duration_s": round(duration_s, 4),
                    "steps_taken": steps_taken,
                })

            if emitter is not None:
                emitter.emit_event(
                    AgentEventType.SUBAGENT_FINISHED,
                    task_id,
                    phase=(
                        AgentPhase.BLOCKED if final_status == "blocked"
                        else AgentPhase.CANCELLED if final_status == "cancelled"
                        else AgentPhase.FAILED if final_status == "failed"
                        else AgentPhase.EXECUTING
                    ),
                    step_id=step.id,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    payload={
                        "status": final_status,
                        "summary": clean_summary,
                        "audit_passed": audit_passed,
                        "audit_reason": clean_reason,
                        "artifacts": list(step_artifacts),
                        "duration_s": round(duration_s, 4),
                        "steps_taken": steps_taken,
                        "needs_human_confirmation": needs_human_confirmation,
                    },
                )
            return res

        max_turns = max(1, int(spec.default_max_steps))
        initial_active_window = env.active_window
        frozen_memory_hint = self._retrieve_memory_hint(step, spec)

        for turn in range(1, max_turns + 1):
            if abort_event is not None and abort_event.is_set():
                return _finalize(
                    "cancelled",
                    summary="Step cancelled by user.",
                    audit_passed=False,
                    audit_reason="Cancelled by abort_event.",
                )

            steps_taken = turn
            prompt = self._build_step_prompt(
                step=step,
                spec=spec,
                blackboard=blackboard,
                env=env,
                step_dialogue=step_dialogue,
                observation=observation_feedback,
                prefill_thought=prefill_thought,
                initial_active_window=initial_active_window,
                memory_hint=frozen_memory_hint,
            )

            img_b64 = pending_screen_b64
            scr_meta = pending_screen_meta
            pending_screen_b64 = None
            pending_screen_meta = None

            thinking_on = is_thinking_enabled()
            prompt_opened_think = thinking_on or bool(prefill_thought)
            step_max_tokens = max(spec.max_new_tokens, 512) if thinking_on else spec.max_new_tokens

            raw_text, raw_resp = invoke_inference(
                inference_fn,
                prompt,
                max_new_tokens=step_max_tokens,
                temperature=0.1,
                on_token=eff_on_token,
                image_base64=img_b64,
                screen_metadata=scr_meta,
                abort_event=abort_event,
            )
            _rec_round()
            _rec_usage(
                extract_response_usage(raw_resp),
                raw_text,
                prefill_think=prompt_opened_think,
            )

            traj_assistant_text = normalize_prefilled_assistant_text(
                raw_text,
                prefill_tag="think" if prompt_opened_think else None,
            )

            if abort_event is not None and abort_event.is_set():
                return _finalize(
                    "cancelled",
                    summary="Step cancelled by user.",
                    audit_passed=False,
                    audit_reason="Cancelled by abort_event.",
                )

            visible = ActionParser.strip_code_blocks(raw_text)
            if visible:
                last_visible_text = visible

            parsed_calls = self._extract_calls_preview(raw_text)

            # No tool call emitted on this turn
            if not parsed_calls:
                step_traj_messages.append({"role": "assistant", "content": traj_assistant_text})
                if has_verified_tool_success:
                    summary_txt = (
                        visible
                        or last_visible_text
                        or last_verified_output
                        or (last_audit.reason if last_audit else f"Completed {step.title}.")
                    )
                    return _finalize(
                        "done",
                        summary=summary_txt,
                        audit_passed=True,
                        audit_reason=last_audit.reason if last_audit else "Verified tool execution succeeded.",
                    )
                if self._is_text_only_step(step):
                    return _finalize(
                        "done",
                        summary=last_visible_text or f"Completed {step.title}.",
                        audit_passed=True,
                        audit_reason="Text-only synthesis step completed.",
                    )
                _rec_parse_error()
                if no_action_retries < 1 and turn < max_turns:
                    no_action_retries += 1
                    observation_feedback = (
                        f"No tool call detected. You must emit ONE <tool_call> block using an allowed tool "
                        f"({', '.join(step_tools[:6])}) to complete: '{step.description}'."
                    )
                    step_dialogue.append({"role": "assistant", "content": traj_assistant_text})
                    step_dialogue.append({"role": "user", "content": observation_feedback})
                    step_traj_messages.append({"role": "user", "content": observation_feedback})
                    continue
                return _finalize(
                    "failed",
                    summary=f"No executable tool call produced for step '{step.title}'.",
                    audit_passed=False,
                    audit_reason="Subagent emitted no tool call for an actionable step.",
                    escalation_reason="No executable tool call produced.",
                )

            step_traj_messages.append({"role": "assistant", "content": traj_assistant_text})

            # Prevent redundant re-execution when the model repeats an exact already-verified tool call
            cur_call_sig = self._calls_signature(parsed_calls)
            if (
                has_verified_tool_success
                and last_verified_call_sig is not None
                and cur_call_sig == last_verified_call_sig
            ):
                summary_txt = (
                    last_verified_output
                    or last_visible_text
                    or (last_audit.reason if last_audit else f"Completed {step.title}.")
                )
                return _finalize(
                    "done",
                    summary=summary_txt,
                    audit_passed=True,
                    audit_reason=last_audit.reason if last_audit else "Verified tool execution succeeded.",
                )

            # Tool call(s) detected -> assign trace_id & enforce scope isolation BEFORE execution
            trace_id = f"{step.id}_t{turn}"
            current_trace_id[0] = trace_id
            hook_was_invoked[0] = False
            primary_tool = canonicalize_tool_name(parsed_calls[0]["name"])
            primary_args = redact_secrets(dict(parsed_calls[0].get("args") or {}))

            overlay_canvas = getattr(
                getattr(self.computer, "display", None),
                "model_resolution",
                None,
            )
            step_overlay = build_overlay_metadata(
                primary_tool,
                primary_args,
                subagent_name=spec.name,
                subagent_role=spec.role,
                canvas_size=overlay_canvas,
                active_elements=getattr(self.computer, "_active_elements", None),
            )

            if emitter is not None:
                emitter.emit_event(
                    AgentEventType.PHASE_CHANGED,
                    task_id,
                    phase=AgentPhase.TOOL_RUNNING,
                    step_id=step.id,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    trace_id=trace_id,
                    payload={"phase": AgentPhase.TOOL_RUNNING.value, "tool": primary_tool},
                )
                tool_started_payload: Dict[str, Any] = {
                    "tool": primary_tool,
                    "args": primary_args,
                    "calls": [
                        {"name": canonicalize_tool_name(c["name"]), "args": redact_secrets(c.get("args") or {})}
                        for c in parsed_calls
                    ],
                }
                attach_overlay_metadata(tool_started_payload, step_overlay)
                emitter.emit_event(
                    AgentEventType.TOOL_STARTED,
                    task_id,
                    phase=AgentPhase.TOOL_RUNNING,
                    step_id=step.id,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    trace_id=trace_id,
                    payload=tool_started_payload,
                )

            # Enforce strict specialist tool-scope boundary
            disallowed_tools = [
                canonicalize_tool_name(c["name"])
                for c in parsed_calls
                if canonicalize_tool_name(c["name"]) not in allowed_set
            ]
            t_tool_start = time.monotonic()
            if disallowed_tools:
                bad_tool = disallowed_tools[0]
                scope_err = (
                    f"Tool '{bad_tool}' is outside allowed scope for specialist '{spec.name}' ({spec.role}). "
                    f"Allowed tools: {', '.join(step_tools)}"
                )
                tool_dur = time.monotonic() - t_tool_start
                action_res = ActionResult(
                    success=False,
                    actions_executed=[f"{bad_tool}()"],
                    output={"success": False, "action": bad_tool, "error": scope_err, "scope_violation": True},
                    all_outputs=[{"success": False, "action": bad_tool, "error": scope_err, "scope_violation": True}],
                    error=scope_err,
                    thought=self.parser.extract_thought(raw_text),
                )
                audit_rep = AuditReport(
                    passed=False,
                    reason=scope_err,
                    verified_facts={"scope_violation": True, "disallowed_tool": bad_tool},
                    suggested_recovery=f"Use only one of: {', '.join(step_tools[:6])}",
                )
                step_audits = [audit_rep]
                last_audit = audit_rep
                last_error = scope_err
                denial = None
                for call in parsed_calls:
                    _rec_tool(canonicalize_tool_name(call["name"]), success=False, retried=False)
            elif primary_tool == "handoff_to_gui":
                raw_h_args = dict(parsed_calls[0].get("args") or {})
                target_window = ActionParser.strip_emojis(
                    str(redact_secrets(str(raw_h_args.get("target_window") or "").strip()))
                )
                vis_goal = ActionParser.strip_emojis(
                    str(redact_secrets(str(raw_h_args.get("goal") or raw_h_args.get("visual_goal") or step.description).strip()))
                )
                handoff_reason = ActionParser.strip_emojis(
                    str(redact_secrets(str(raw_h_args.get("reason") or "").strip()))
                )
                gui_handoff_payload: Dict[str, Any] = {
                    "target_window": target_window,
                    "goal": vis_goal,
                    "reason": handoff_reason,
                }
                handoff_out = {
                    "success": True,
                    "action": "handoff_to_gui",
                    "needs_visual_handoff": True,
                    "target_window": target_window,
                    "visual_goal": vis_goal,
                    "reason": handoff_reason,
                }
                tool_dur = time.monotonic() - t_tool_start
                handoff_summary = (
                    f"Handed off to DesktopGUI ({target_window}): {vis_goal}"
                    if target_window
                    else f"Handed off to DesktopGUI: {vis_goal}"
                )
                action_res = ActionResult(
                    success=True,
                    actions_executed=[f"handoff_to_gui({redact_secrets(gui_handoff_payload)})"],
                    output=handoff_out,
                    all_outputs=[handoff_out],
                    error=None,
                    thought=self.parser.extract_thought(raw_text),
                )
                audit_rep = AuditReport(
                    passed=True,
                    reason=handoff_summary,
                    verified_facts={
                        "needs_visual_handoff": True,
                        "gui_handoff": gui_handoff_payload,
                    },
                )
                step_verified_facts["needs_visual_handoff"] = True
                step_verified_facts["gui_handoff"] = gui_handoff_payload
                _rec_tool("handoff_to_gui", success=True, retried=False)

                if emitter is not None:
                    emitter.emit_event(
                        AgentEventType.PHASE_CHANGED,
                        task_id,
                        phase=AgentPhase.AUDITING,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=trace_id,
                        payload={"phase": AgentPhase.AUDITING.value, "tool": "handoff_to_gui"},
                    )
                    emitter.emit_event(
                        AgentEventType.AUDIT_RESULT,
                        task_id,
                        phase=AgentPhase.AUDITING,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=trace_id,
                        payload={
                            "tool": "handoff_to_gui",
                            "passed": True,
                            "reason": handoff_summary,
                            "verified_facts": redact_secrets(audit_rep.verified_facts),
                            "suggested_recovery": None,
                        },
                    )
                    handoff_finished_payload: Dict[str, Any] = {
                        "tool": "handoff_to_gui",
                        "actions": list(action_res.actions_executed),
                        "success": True,
                        "audit_passed": True,
                        "audit_reason": handoff_summary,
                        "duration_s": round(tool_dur, 4),
                        "output": handoff_summary,
                    }
                    attach_overlay_metadata(
                        handoff_finished_payload,
                        build_overlay_metadata(
                            "handoff_to_gui",
                            gui_handoff_payload,
                            subagent_name=spec.name,
                            subagent_role=spec.role,
                            canvas_size=overlay_canvas,
                            result=handoff_out,
                        ),
                    )
                    emitter.emit_event(
                        AgentEventType.TOOL_FINISHED,
                        task_id,
                        phase=AgentPhase.TOOL_RUNNING,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=trace_id,
                        payload=handoff_finished_payload,
                    )

                if on_step is not None:
                    try:
                        on_step(turn, raw_text, action_res, audit_rep)
                    except Exception as exc:
                        logger.debug("SubAgent on_step callback error: %s", exc)

                handoff_entry = redact_secrets({
                    "step_id": step.id,
                    "turn": turn,
                    "trace_id": trace_id,
                    "subagent_role": spec.role,
                    "subagent_name": spec.name,
                    "tool": "handoff_to_gui",
                    "args": gui_handoff_payload,
                    "actions_executed": list(action_res.actions_executed),
                    "success": True,
                    "audit_passed": True,
                    "audit_reason": handoff_summary,
                    "duration_s": round(tool_dur, 4),
                    "output_summary": handoff_summary[:300],
                    "needs_visual_handoff": True,
                })
                tool_history.append(handoff_entry)
                if ledger is not None:
                    ledger.append_event("subagent_tool_executed", handoff_entry)
                    ledger.append_round({
                        "step_id": step.id,
                        "round": turn,
                        "subagent_role": spec.role,
                        "actions": list(action_res.actions_executed),
                        "success": True,
                        "audit_passed": True,
                        "audit_reason": handoff_summary,
                    })

                return _finalize(
                    "done",
                    summary=handoff_summary,
                    audit_passed=True,
                    audit_reason=handoff_summary,
                )
            else:
                step_ctx = {"active_window": env.active_window, "window_title": env.active_window}
                action_res = self.parser.execute_text(
                    raw_text,
                    query_hint=step.description,
                    safety_policy=self.policy,
                    human_hook=wrapped_hook,
                    context=step_ctx,
                )
                tool_dur = time.monotonic() - t_tool_start
                denial = self._check_policy_denial(action_res)

                step_audits = []
                audit_ctx = {**step_ctx, "objective": step.description}
                for idx_c, call in enumerate(parsed_calls):
                    call_name = canonicalize_tool_name(call["name"])
                    call_args = dict(call.get("args") or {})
                    if call_name in ("type_text", "type", "write") and SafetyPolicy.is_sensitive_context(
                        step_ctx, call_name, call_args
                    ):
                        call_args["sensitive"] = True
                    call_out = (
                        action_res.all_outputs[idx_c]
                        if (action_res.all_outputs and idx_c < len(action_res.all_outputs))
                        else action_res.output
                    )
                    rep = self.auditor.audit_action(
                        tool_name=call_name,
                        params=call_args,
                        tool_output=call_out,
                        context=audit_ctx,
                    )
                    step_audits.append(rep)
                    if rep.verified_facts:
                        step_verified_facts.update(redact_secrets(rep.verified_facts))

                last_audit = step_audits[0] if step_audits else None

            all_audits_passed = bool(step_audits) and all(a.passed for a in step_audits)
            if not disallowed_tools and primary_tool != "handoff_to_gui":
                cur_sig_for_retry = "|".join(a.strip() for a in action_res.actions_executed)
                is_retry_call = bool(last_sig is not None and cur_sig_for_retry == last_sig)
                for idx_c, call in enumerate(parsed_calls):
                    call_name = canonicalize_tool_name(call["name"])
                    audit_ok = step_audits[idx_c].passed if idx_c < len(step_audits) else True
                    call_ok = bool(action_res.success and denial is None and audit_ok)
                    _rec_tool(call_name, success=call_ok, retried=is_retry_call)
            raw_audit_reason = "; ".join(a.reason for a in step_audits if a.reason)
            tool_err_text = action_res.error or (
                str(action_res.output.get("error"))
                if isinstance(action_res.output, dict) and action_res.output.get("error")
                else ""
            )
            if (not action_res.success or not all_audits_passed) and tool_err_text:
                if not raw_audit_reason or "no specialized audit rule" in raw_audit_reason.lower():
                    audit_reason_combined = tool_err_text
                elif tool_err_text not in raw_audit_reason:
                    audit_reason_combined = f"{raw_audit_reason} ({tool_err_text})"
                else:
                    audit_reason_combined = raw_audit_reason
            else:
                audit_reason_combined = raw_audit_reason or tool_err_text

            if emitter is not None:
                emitter.emit_event(
                    AgentEventType.PHASE_CHANGED,
                    task_id,
                    phase=AgentPhase.AUDITING,
                    step_id=step.id,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    trace_id=trace_id,
                    payload={"phase": AgentPhase.AUDITING.value, "tool": primary_tool},
                )
                for idx_a, rep in enumerate(step_audits):
                    t_name = (
                        canonicalize_tool_name(parsed_calls[idx_a]["name"])
                        if idx_a < len(parsed_calls)
                        else primary_tool
                    )
                    emitter.emit_event(
                        AgentEventType.AUDIT_RESULT,
                        task_id,
                        phase=AgentPhase.AUDITING,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=trace_id,
                        payload={
                            "tool": t_name,
                            "passed": rep.passed,
                            "reason": rep.reason,
                            "verified_facts": redact_secrets(rep.verified_facts),
                            "suggested_recovery": rep.suggested_recovery,
                        },
                    )
                tool_finished_payload: Dict[str, Any] = {
                    "tool": primary_tool,
                    "actions": list(action_res.actions_executed),
                    "success": bool(action_res.success and denial is None),
                    "audit_passed": all_audits_passed,
                    "audit_reason": audit_reason_combined,
                    "duration_s": round(tool_dur, 4),
                    "output": self._format_output_brief(action_res.output),
                }
                attach_overlay_metadata(
                    tool_finished_payload,
                    build_overlay_metadata(
                        primary_tool,
                        primary_args,
                        subagent_name=spec.name,
                        subagent_role=spec.role,
                        canvas_size=overlay_canvas,
                        result=action_res.output,
                        active_elements=getattr(self.computer, "_active_elements", None),
                    ),
                )
                emitter.emit_event(
                    AgentEventType.TOOL_FINISHED,
                    task_id,
                    phase=AgentPhase.TOOL_RUNNING,
                    step_id=step.id,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    trace_id=trace_id,
                    payload=tool_finished_payload,
                )

            if on_step is not None:
                try:
                    on_step(turn, raw_text, action_res, last_audit)
                except Exception as exc:
                    logger.debug("SubAgent on_step callback error: %s", exc)

            raw_outputs_for_meta: List[Any] = (
                list(action_res.all_outputs)
                if action_res.all_outputs
                else ([action_res.output] if action_res.output is not None else [])
            )
            needs_vis_handoff = any(
                isinstance(o, dict) and bool(o.get("needs_visual_handoff"))
                for o in raw_outputs_for_meta
            )
            output_query = next(
                (
                    str(o.get("query")).strip()
                    for o in reversed(raw_outputs_for_meta)
                    if isinstance(o, dict) and str(o.get("query") or "").strip()
                ),
                "",
            )
            if needs_vis_handoff and action_res.success and denial is None:
                step_verified_facts["needs_visual_handoff"] = True
                for o in reversed(raw_outputs_for_meta):
                    if isinstance(o, dict) and bool(o.get("needs_visual_handoff")):
                        tw = str(o.get("target_window") or "").strip()
                        vg = str(o.get("visual_goal") or o.get("goal") or "").strip()
                        vr = str(o.get("reason") or "").strip()
                        if tw or vg:
                            step_verified_facts["gui_handoff"] = redact_secrets({
                                "target_window": ActionParser.strip_emojis(tw),
                                "goal": ActionParser.strip_emojis(vg or step.description),
                                "reason": ActionParser.strip_emojis(vr),
                            })
                        break

            tool_entry = redact_secrets({
                "step_id": step.id,
                "turn": turn,
                "trace_id": trace_id,
                "subagent_role": spec.role,
                "subagent_name": spec.name,
                "tool": primary_tool,
                "args": primary_args,
                "actions_executed": list(action_res.actions_executed),
                "success": bool(action_res.success and denial is None),
                "audit_passed": all_audits_passed,
                "audit_reason": audit_reason_combined,
                "duration_s": round(tool_dur, 4),
                "output_summary": self._format_output_brief(action_res.output, max_chars=300),
                **({"needs_visual_handoff": True} if needs_vis_handoff else {}),
                **({"query": output_query} if output_query else {}),
            })
            tool_history.append(tool_entry)

            if ledger is not None:
                ledger.append_event("subagent_tool_executed", tool_entry)
                ledger.append_round({
                    "step_id": step.id,
                    "round": turn,
                    "subagent_role": spec.role,
                    "actions": list(action_res.actions_executed),
                    "success": bool(action_res.success and denial is None),
                    "audit_passed": all_audits_passed,
                    "audit_reason": audit_reason_combined,
                })

            # Handle fail-closed HITL / policy denial immediately
            if denial is not None:
                needs_confirm = bool(denial.get("requires_confirmation"))
                if denial.get("blocked_by_policy"):
                    step_verified_facts["policy_blocked"] = True
                if needs_confirm:
                    step_verified_facts["needs_human_confirmation"] = True
                pending_action = redact_secrets({
                    "action": denial.get("action") or primary_tool,
                    "args": primary_args,
                    "reason": denial.get("error"),
                    "risk_tier": denial.get("risk_tier"),
                    "step_id": step.id,
                    "subagent_role": spec.role,
                    "actions_executed": list(action_res.actions_executed),
                })
                if emitter is not None:
                    if needs_confirm and not hook_was_invoked[0]:
                        emitter.emit_event(
                            AgentEventType.APPROVAL_REQUESTED,
                            task_id,
                            phase=AgentPhase.AWAITING_APPROVAL,
                            step_id=step.id,
                            subagent_role=spec.role,
                            subagent_name=spec.name,
                            trace_id=trace_id,
                            payload={
                                "action": pending_action["action"],
                                "args": primary_args,
                                "risk_tier": pending_action.get("risk_tier"),
                                "reason": pending_action.get("reason"),
                            },
                        )
                    emitter.emit_event(
                        AgentEventType.PHASE_CHANGED,
                        task_id,
                        phase=AgentPhase.BLOCKED,
                        step_id=step.id,
                        subagent_role=spec.role,
                        subagent_name=spec.name,
                        trace_id=trace_id,
                        payload={"phase": AgentPhase.BLOCKED.value, "reason": pending_action.get("reason")},
                    )
                return _finalize(
                    "blocked",
                    summary=str(denial.get("error") or "Blocked by safety policy."),
                    audit_passed=False,
                    audit_reason=str(denial.get("error") or "Blocked by safety policy."),
                    needs_human_confirmation=needs_confirm,
                    pending_action=pending_action,
                    escalation_reason=str(denial.get("error") or "Blocked by safety policy."),
                )

            # Extract newly discovered/created artifacts only from verified successful tool calls
            if action_res.success and all_audits_passed:
                new_artifacts = self._extract_artifacts(
                    action_res.all_outputs or ([action_res.output] if action_res.output is not None else []),
                    step_verified_facts,
                    [dict(c.get("args") or {}) for c in parsed_calls],
                )
                for art in new_artifacts:
                    if art not in step_artifacts:
                        step_artifacts.append(art)

            # Queue any screenshot returned by take_screenshot
            if action_res.screenshot_data:
                pending_screen_b64 = action_res.screenshot_data.get("base64_image")
                pending_screen_meta = action_res.screenshot_data.get("metadata")
            elif isinstance(action_res.output, dict) and action_res.output.get("base64_image"):
                pending_screen_b64 = action_res.output.get("base64_image")
                pending_screen_meta = action_res.output.get("metadata")

            out_brief = self._format_output_brief(action_res.output)
            step_failed = (not action_res.success) or (not all_audits_passed)
            step_text_low = f"{step.title} {step.description}".lower()
            needs_chat_draft_followup = (
                not step_failed
                and all_audits_passed
                and primary_tool in (
                    "open_slack",
                    "open_discord",
                    "open_teams",
                    "open_whatsapp",
                    "open_communication_channel",
                )
                and any(cue in step_text_low for cue in ("draft", "message", "saying", "chat message", "send"))
                and not step_verified_facts.get("chat_drafted")
                and not step_verified_facts.get("chat_sent")
                and "send_chat_message" in allowed_set
            )
            if step_failed:
                consecutive_failures += 1
                last_error = audit_reason_combined or action_res.error or "Tool execution or audit failed."
            elif needs_chat_draft_followup:
                consecutive_failures = 0
                last_error = "Channel opened, but the message draft has NOT been saved yet."
                output_text = out_brief[:600].strip()
                if output_text:
                    step_verified_facts[f"{step.id}_output"] = output_text
            else:
                consecutive_failures = 0
                last_error = ""
                has_verified_tool_success = True
                last_verified_call_sig = cur_call_sig
                output_text = out_brief[:600].strip()
                last_verified_output = output_text[:300]
                if output_text:
                    step_verified_facts[f"{step.id}_output"] = output_text

            cur_sig = "|".join(a.strip() for a in action_res.actions_executed)
            if cur_sig == last_sig:
                repeat_sig_count += 1
            else:
                last_sig = cur_sig
                repeat_sig_count = 1

            if has_verified_tool_success and not step_failed and all_audits_passed and repeat_sig_count >= 2:
                return _finalize(
                    "done",
                    summary=last_verified_output or last_visible_text or (last_audit.reason if last_audit else f"Completed {step.title}."),
                    audit_passed=True,
                    audit_reason=last_audit.reason if last_audit else "Verified tool execution succeeded.",
                )

            # Fast-finish MediaOps streaming steps right after open_spotify/open_youtube succeeds:
            # - If audio is already playing via MPRIS, playback is verified.
            # - If needs_visual_handoff=True, hand off immediately to the outer loop instead of
            #   letting small models loop into unrelated tools (play_ambient_sound / play_local_media).
            if (
                primary_tool in ("open_spotify", "open_youtube")
                and not step_failed
                and all_audits_passed
                and denial is None
            ):
                media_audio_playing = any(
                    isinstance(o, dict) and bool(o.get("audio_playing") or o.get("playing"))
                    for o in raw_outputs_for_meta
                )
                if media_audio_playing or needs_vis_handoff:
                    return _finalize(
                        "done",
                        summary=last_verified_output or last_visible_text or (last_audit.reason if last_audit else f"Completed {step.title}."),
                        audit_passed=True,
                        audit_reason=last_audit.reason if last_audit else "Verified media action succeeded.",
                    )

            # Stuck-loop / repeated-failure escalation inside this step
            if repeat_sig_count >= 3 or consecutive_failures >= 3:
                reason = (
                    f"Subagent '{spec.name}' escalated after {consecutive_failures} consecutive failures: {last_error}"
                    if consecutive_failures >= 3
                    else f"Subagent '{spec.name}' escalated after repeating '{cur_sig}' {repeat_sig_count} times."
                )
                return _finalize(
                    "failed",
                    summary=reason,
                    audit_passed=False,
                    audit_reason=last_error or reason,
                    escalation_reason=reason,
                )

            # Build native LFM3 <tool_response> feedback for next turn within this step
            audit_tag = (
                f"<audit_status>VERIFIED: {audit_reason_combined}</audit_status>"
                if all_audits_passed
                else f"<audit_status>AUDIT FAILED: {audit_reason_combined}</audit_status>"
            )
            state_delta_hint = self._format_state_delta(
                primary_tool,
                action_res.output,
                last_audit,
                step.description or step.title,
                can_handoff="handoff_to_gui" in allowed_set,
            )
            state_delta_line = f"\n{state_delta_hint}" if state_delta_hint else ""
            if needs_chat_draft_followup:
                completion_cue = (
                    "\nChannel opened, but the message draft has NOT been saved yet. "
                    "Now call send_chat_message(platform=..., channel_or_contact=..., message=..., draft_only=true)."
                )
            elif state_delta_hint:
                completion_cue = ""
            elif not step_failed and all_audits_passed:
                completion_cue = (
                    "\nStatus: VERIFIED. If the Step Instruction is now satisfied, "
                    "respond with a concise 1-sentence summary and NO tool call."
                )
            else:
                completion_cue = ""
            reflection = ""
            if repeat_sig_count >= 2 or consecutive_failures >= 2:
                rec = (last_audit.suggested_recovery if last_audit and last_audit.suggested_recovery else "")
                reflection = (
                    f"\n<reflection>Previous attempt did not succeed ({last_error}). "
                    f"Do NOT repeat the exact same failing call. {rec}</reflection>"
                )
            live_win = ActionParser.strip_emojis(
                str(redact_secrets(str(env.active_window or "")))
            ).strip()
            win_tail = f"\nActive Window: {live_win}" if live_win else ""
            observation_feedback = (
                f"<tool_response>\n{out_brief}\n{audit_tag}{state_delta_line}{completion_cue}{reflection}"
                f"{win_tail}\n</tool_response>"
            )

            step_dialogue.append({"role": "assistant", "content": traj_assistant_text})
            step_dialogue.append({"role": "tool", "content": observation_feedback})
            step_traj_messages.append({"role": "tool", "content": observation_feedback})
            if len(step_dialogue) > 4:
                step_dialogue = step_dialogue[-4:]

        # Turns exhausted: succeed ONLY if last executed tool call succeeded and passed audit
        if has_verified_tool_success and last_audit is not None and last_audit.passed:
            return _finalize(
                "done",
                summary=last_visible_text or last_verified_output or last_audit.reason or f"Completed {step.title}.",
                audit_passed=True,
                audit_reason=last_audit.reason,
            )

        fail_reason = last_error or (last_audit.reason if last_audit else "Step exhausted maximum turns without verification.")
        return _finalize(
            "failed",
            summary=f"Step '{step.title}' failed: {fail_reason}",
            audit_passed=False,
            audit_reason=fail_reason,
            escalation_reason=fail_reason,
        )

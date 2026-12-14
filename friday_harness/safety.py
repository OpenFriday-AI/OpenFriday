"""
Friday Harness - Safety Policy, Risk Classification & Secret Redaction
======================================================================
Provides deterministic risk classification across 4 risk tiers, fail-closed
human confirmation gating, catastrophic-action hard blocks, and secret redaction
for logs, confirmation prompts, and run ledgers.
"""

import os
import re
import shlex
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


class RiskTier(str, Enum):
    """Risk classification tiers for Friday Harness actions and shell commands."""
    READ_ONLY = "read_only"
    LOCAL_MUTATION = "local_mutation"
    DESTRUCTIVE_LOCAL = "destructive_local"
    EXTERNAL_OR_HIGH_RISK = "external_or_high_risk"


_TIER_RANK: Dict[RiskTier, int] = {
    RiskTier.READ_ONLY: 0,
    RiskTier.LOCAL_MUTATION: 1,
    RiskTier.DESTRUCTIVE_LOCAL: 2,
    RiskTier.EXTERNAL_OR_HIGH_RISK: 3,
}


@dataclass
class SafetyDecision:
    """Authorization outcome returned by SafetyPolicy.authorize()."""
    allowed: bool
    tier: RiskTier
    reason: str
    requires_confirmation: bool = False
    blocked_by_policy: bool = False
    action: str = ""


HumanConfirmHook = Callable[[str, Dict[str, Any], RiskTier, str], bool]

_SECRET_FIELD_KEYS = {
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "token",
    "access_token",
    "refresh_token",
    "id_token",
    "secret",
    "client_secret",
    "secret_key",
    "api_key",
    "apikey",
    "access_key",
    "private_key",
    "pin",
    "cvv",
    "cvc",
    "card_number",
    "credit_card",
    "authorization",
    "auth_header",
    "bearer",
}

_BEARER_RE = re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-+/=]{6,}")
_AUTH_HEADER_RE = re.compile(
    r"(?i)(\bauthorization\b\s*[:=]\s*)(?:(?:bearer|basic|token)\s+)?([^\s,;\"'\n\r]+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(['\"]?\b(?:password|passwd|pwd|passphrase|token|access_token|refresh_token|secret|"
    r"secret_key|api_key|apikey|pin|cvv|cvc|card_number)\b['\"]?\s*[:=]\s*)"
    r"(?:(['\"])(.+?)\2|()([^\s,'\";}\]\n\r]+))"
)
_API_KEY_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{12,}|gh[pousr]_[A-Za-z0-9]{16,}|"
    r"github_pat_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16}|"
    r"xox[baprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z\-_]{20,}|"
    r"hf_[A-Za-z0-9]{16,}|glpat-[A-Za-z0-9_\-]{16,}|pypi-[A-Za-z0-9_\-]{16,})\b"
)
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)([^/\s:@]+:[^/\s@]+)@")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{6,}(?:\.[A-Za-z0-9_\-]*)?\b")
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|$)"
)
_CARD_SEP_RE = re.compile(r"\b(?:\d{4}[ -]){3}\d{1,4}\b")
_CARD_CONTIG_RE = re.compile(r"(?<!\d)\d{13,19}(?!\d)")


def _redact_string(text: str) -> str:
    """Masks tokens, headers, API keys, URL creds, JWTs, PEM keys, and card numbers in text."""
    masked = _PEM_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    masked = _URL_CREDS_RE.sub(r"\1[REDACTED]@", masked)
    masked = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", masked)
    masked = _BEARER_RE.sub(r"\1 [REDACTED]", masked)
    masked = _JWT_RE.sub("[REDACTED_JWT]", masked)
    masked = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''}[REDACTED]{m.group(2) or ''}", masked)
    masked = _API_KEY_TOKEN_RE.sub("[REDACTED_KEY]", masked)
    masked = _CARD_SEP_RE.sub("[REDACTED_CARD]", masked)
    masked = _CARD_CONTIG_RE.sub("[REDACTED_CARD]", masked)
    return masked


_NON_SECRET_TOKEN_KEYS = frozenset({
    "token_usage", "total_tokens", "prompt_tokens", "completion_tokens", "max_tokens", "max_new_tokens",
})


def _is_secret_key(key: str) -> bool:
    norm = str(key).strip().lower().replace("-", "_")
    if norm in _NON_SECRET_TOKEN_KEYS:
        return False
    if norm in _SECRET_FIELD_KEYS:
        return True
    return any(
        tok in norm
        for tok in ("password", "passwd", "passphrase", "secret", "api_key", "apikey", "token", "card_number", "cvv", "private_key")
    )


_NUMERIC_SECRET_KEYS = frozenset({
    "pin",
    "cvv",
    "cvc",
    "card_number",
    "credit_card",
    "passcode",
    "otp",
})


def _parse_bool(val: Any, default: bool = False) -> bool:
    """Parses boolean values strictly so strings like 'false'/'0'/'no' evaluate False."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("true", "1", "yes", "y", "on"):
            return True
        if norm in ("false", "0", "no", "n", "off", ""):
            return False
        return default
    return bool(val)


def redact_secrets(value: Any) -> Any:
    """Recursively masks passwords, API keys, tokens, URL credentials, JWTs, PEM keys, and card numbers."""
    if is_dataclass(value) and not isinstance(value, type):
        return redact_secrets(asdict(value))
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, dict):
        out: Dict[Any, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            k_norm = k_str.strip().lower().replace("-", "_")
            if _is_secret_key(k_str):
                if isinstance(v, bool):
                    out[k] = v
                elif isinstance(v, (dict, list, tuple)) or (is_dataclass(v) and not isinstance(v, type)):
                    out[k] = redact_secrets(v)
                elif isinstance(v, str) and v != "":
                    out[k] = "[REDACTED]"
                elif isinstance(v, (int, float)) and k_norm in _NUMERIC_SECRET_KEYS:
                    out[k] = "[REDACTED]"
                else:
                    out[k] = v
            else:
                out[k] = redact_secrets(v)
        return out
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value


class SafetyPolicy:
    """Classifies tool calls and bash commands by risk tier and enforces confirmation/block rules."""

    DEFAULT_PROTECTED_PATH_PARTS = (".ssh", ".gnupg", ".env")
    DEFAULT_PROTECTED_PREFIXES = ("/etc", "/usr", "/bin", "/sbin", "/boot", "/sys", "/proc")

    _CATASTROPHIC_RM_TARGETS = frozenset({
        "/", "/*", "~", "~/", "~/*", "$HOME", "$HOME/", "$HOME/*",
        "${HOME}", "${HOME}/", "${HOME}/*", ".", "./", "..", "../",
    })

    _CATASTROPHIC_PATTERNS = (
        (
            re.compile(r"\brm\b[^\n]*--no-preserve-root"),
            "Catastrophic rm --no-preserve-root",
        ),
        (
            re.compile(r"\bmkfs(?:\.[a-zA-Z0-9_]+)?\b"),
            "Filesystem format command (mkfs) is unconditionally blocked",
        ),
        (
            re.compile(r"\bdd\b[^\n]*\bif="),
            "Raw disk/stream write command (dd if=) is unconditionally blocked",
        ),
        (
            re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
            "Fork bomb pattern is unconditionally blocked",
        ),
        (
            re.compile(r"(?:^|[;&|\s])(?:shutdown|reboot|poweroff|halt)\b"),
            "System power-state command is unconditionally blocked",
        ),
        (
            re.compile(r"(?:^|[;&|\s])init\s+[06]\b"),
            "System runlevel halt/reboot command is unconditionally blocked",
        ),
    )

    _EXTERNAL_BASH_PATTERNS = (
        (re.compile(r"\b(?:sudo(?:edit)?|doas|pkexec)\b"), "Escalates privileges with sudo/doas/pkexec"),
        (
            re.compile(
                r"\b(?:pip|pip3|pipx|conda|mamba)\s+install\b|"
                r"\buv\s+(?:pip|tool)\s+install\b|\bcargo\s+install\b|\bpoetry\s+add\b"
            ),
            "Installs software packages",
        ),
        (re.compile(r"\b(?:npm|pnpm)\s+(?:install|i|add)\b|\byarn\s+add\b"), "Installs Node packages"),
        (
            re.compile(
                r"\b(?:apt|apt-get|pacman|dnf|yum|zypper|brew|snap|flatpak|yay|paru|fwupdmgr)\s+"
                r"(?:install|upgrade|dup|dist-upgrade|update|refresh|remove|uninstall|purge|autoremove)\b|"
                r"\b(?:apt|apt-get|pacman|dnf|snap|flatpak|yay|paru|fwupdmgr)\s+"
            ),
            "Runs system package or firmware manager",
        ),
        (
            re.compile(r"\b(?:curl|wget)\b[^\n|]*\|\s*(?:sh|bash|zsh|dash|python|python3)\b"),
            "Pipes remote download directly into an interpreter",
        ),
        (
            re.compile(r"\bbase64\b[^\n|]*\|[^\n]*\b(?:sh|bash|zsh|dash|python|python3)\b"),
            "Decodes base64 payload directly into an interpreter",
        ),
        (re.compile(r"\b(?:sendmail|msmtp|mailx)\b|\bmail\s+-s\b"), "Sends external mail via CLI"),
        (re.compile(r"\b(?:ssh|scp|sftp)\s+"), "Opens remote SSH/SCP/SFTP connection"),
        (re.compile(r"\brsync\b[^\n]*--delete\b"), "Runs rsync with --delete"),
        (
            re.compile(
                r"\bcurl\b[^\n]*(?:-X\s*(?:POST|PUT|PATCH|DELETE)|--request(?:=|\s+)(?:POST|PUT|PATCH|DELETE)|"
                r"--data(?:-[a-z]+)?(?:=|\s+)|(?:^|\s)-d(?:\s*\S+|\b)|--upload-file(?:=|\s+)|(?:^|\s)-F(?:\s*\S+|\b))"
            ),
            "Performs outbound HTTP mutation/upload via curl",
        ),
        (
            re.compile(r"\bwget\b[^\n]*(?:--post-data|--post-file)"),
            "Performs outbound HTTP POST via wget",
        ),
    )

    _DESTRUCTIVE_BASH_PATTERNS = (
        (re.compile(r"(?:^|[;&|\s])rm\s+"), "Deletes files via rm"),
        (re.compile(r"(?:^|[;&|\s])unlink\s+"), "Deletes file via unlink"),
        (re.compile(r"(?:^|[;&|\s])rmdir\s+"), "Removes directory via rmdir"),
        (re.compile(r"(?:^|[;&|\s])shred\s+"), "Destructively shreds file"),
        (re.compile(r"\bchmod\b[^\n]*\s-[a-zA-Z]*R"), "Recursively modifies permissions (chmod -R)"),
        (re.compile(r"\bchown\b[^\n]*\s-[a-zA-Z]*R"), "Recursively modifies ownership (chown -R)"),
    )

    _LOCAL_MUTATION_BASH_PATTERNS = (
        (re.compile(r"(?:^|[;&|\s])(?:mkdir|cp|mv|touch|ln|tee)\b"), "Creates or modifies local files/directories"),
        (re.compile(r"(?:^|[;&|\s])(?:python|python3|pytest)\b"), "Executes local Python or test runner"),
        (re.compile(r"(?:^|[;&|\s])sed\s+-i\b"), "Edits files in place with sed -i"),
        (re.compile(r"(?<!\d)>{1,2}\s*[^\s&]"), "Redirects output to local file"),
    )

    _READ_ONLY_BASH_PREFIXES = (
        "ls", "cat", "head", "tail", "grep", "rg", "find", "wc", "sort", "uniq",
        "stat", "file", "pwd", "echo", "which", "whoami", "uname", "date", "env",
        "printenv", "ps", "df", "du", "free", "uptime", "id", "realpath",
        "dirname", "basename", "true", "false",
    )
    _READ_ONLY_GIT_SUBCOMMANDS = ("status", "diff", "log", "show", "branch", "rev-parse", "ls-files")
    _GIT_VALUE_FLAGS = frozenset({"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--exec-path"})

    _SEND_EMAIL_ALIASES = frozenset({
        "send_email", "email.send", "email_send", "mail_send", "deliver_email", "dispatch_email"
    })
    _EXTERNAL_TOOL_REASONS: Dict[str, str] = {
        "send_email": "Sending emails externally is high risk and disabled by default",
        "git_push": "Pushing commits to a remote repository affects external state",
        "install_package": "Installing software packages modifies the system environment",
        "system_update": "System update modifies installed packages/OS state",
        "run_system_update": "System update modifies installed packages/OS state",
        "join_video_call": "Joining a live video call connects external audio/video streams",
        "submit_payment": "Submitting a payment is an irreversible financial action",
        "pay_bill": "Paying a bill is an irreversible financial transaction",
        "checkout_order": "Completing checkout places an external order",
        "login_account": "Logging into an external account involves credentials",
        "enter_credentials": "Entering credentials handles sensitive authentication secrets",
    }
    _RISKY_CLICK_TARGETS = (
        "delete account",
        "confirm payment",
        "confirm order",
        "place order",
        "buy now",
        "purchase",
        "checkout",
        "transfer",
        "authorize",
        "join call",
        "join meeting",
        "sign in",
        "log in",
        "wipe",
        "format",
        "push",
        "confirm",
        "submit",
        "install",
        "send",
        "pay",
    )
    _HIGH_RISK_CONTEXT_KEYWORDS = (
        "mail", "gmail", "outlook", "thunderbird", "proton", "webmail",
        "bank", "checkout", "payment", "billing", "paypal", "stripe", "amazon", "ebay", "cart",
        "settings/update", "software update", "system update",
        "1password", "bitwarden", "keepass", "login", "sign in", "signin", "auth",
    )
    _SENSITIVE_WINDOW_KEYWORDS = _HIGH_RISK_CONTEXT_KEYWORDS + (
        "slack", "discord", "teams", "whatsapp", "telegram", "messages", "github", "terminal",
    )
    _SENSITIVE_CREDENTIAL_KEYWORDS = (
        "login", "sign in", "signin", "password", "passwd", "passphrase",
        "1password", "bitwarden", "keepass", "lastpass", "vault",
        "bank", "credit card", "card number", "cvv", "cvc", "pin",
        "2fa", "otp", "secret", "auth",
    )
    _READ_ONLY_TOOLS = frozenset({
        "take_screenshot", "screenshot", "capture_screen", "capture_desktop",
        "read_file", "view_file", "cat",
        "check_email", "email.check", "list_emails", "get_emails", "check_inbox", "check_mail",
        "read_email", "email.read", "open_email_message", "view_email",
        "list_files", "list_dir", "ls", "find_files", "search_files", "find_file",
        "search_text", "grep", "web_search",
        "find_documents", "search_documents", "documents.find",
        "list_notes", "read_notes", "get_notes", "documents.list_notes",
        "read_spreadsheet", "view_spreadsheet", "documents.read_spreadsheet",
        "verify_file", "verify_audio", "verify_audio_playback", "check_audio",
        "check_schedule", "get_schedule", "review_calendar", "check_calendar", "list_events",
        "list_todos", "get_todos",
        "browser_search", "search", "read_news", "lookup_tutorial", "quick_answer", "check_documentation",
        "browser.get_content", "get_web_content",
        "git_status", "search_package", "lookup_package", "find_package", "lookup_password_entry", "compare_prices",
        "check_bank_balance", "is_app_running", "get_info", "wait", "sleep", "pause", "delay",
        "clipboard_view", "done", "fail",
    })
    _LOCAL_MUTATION_TOOLS = frozenset({
        "create_file", "write_file", "edit_file", "str_replace", "replace", "append_file",
        "draft_email", "email.draft", "compose_email", "write_email", "create_email_draft",
        "sort_email", "delete_spam",
        "create_folder", "mkdir", "move_file", "move_document", "move_to_dir",
        "rename_file", "rename_document", "rename", "move_to_trash", "trash_file", "delete_to_trash",
        "organize_downloads", "clean_downloads", "sort_downloads", "organize_files", "move_files",
        "add_meeting", "schedule_meeting", "create_meeting", "add_event",
        "set_reminder", "set_timer", "add_todo", "complete_todo", "tick_todo",
        "take_note", "create_note", "add_note", "save_note", "documents.take_note",
        "draft_report", "create_report", "write_report", "documents.draft_report",
        "create_presentation", "documents.create_presentation",
        "create_spreadsheet", "write_spreadsheet", "make_spreadsheet", "documents.create_spreadsheet",
        "update_spreadsheet", "documents.update_spreadsheet",
        "review_document", "inspect_document", "open_document", "documents.review_document",
        "git_commit", "download_package", "backup_files", "edit_image", "launch_game",
        "type_text", "type", "write", "press_key", "press", "key", "hotkey",
        "click", "double_click", "right_click", "drag", "drag_and_drop", "scroll", "move",
        "open_app", "open", "open_url", "browser.open", "browser_open", "browse",
        "open_folder", "open_directory", "open_file", "focus_window", "activate_window",
        "play_media", "pause_media", "play_podcast", "play_ambient_sound", "play_local_media",
        "open_spotify", "open_youtube", "open_discord", "open_teams", "open_whatsapp", "open_slack",
        "open_communication_channel", "clipboard_copy",
    })
    _SUBCONTROLLER_ALIASES: Dict[str, str] = {
        "terminal.run": "bash",
        "terminal.run_command": "bash",
        "terminal.exec": "bash",
        "email.send_email": "send_email",
        "email.send": "send_email",
        "email.draft_email": "draft_email",
        "email.draft": "draft_email",
        "email.check_email": "check_email",
        "email.check": "check_email",
        "email.read_email": "read_email",
        "email.read": "read_email",
        "email.sort_email": "sort_email",
        "email.sort": "sort_email",
        "email.delete_spam": "delete_spam",
        "files.write": "write_file",
        "files.create": "create_file",
        "files.append": "append_file",
        "files.edit": "edit_file",
        "files.read": "read_file",
        "files.list_dir": "list_files",
        "files.rename": "rename_file",
        "files.move": "move_file",
        "files.move_to_trash": "move_to_trash",
        "files.empty_trash": "empty_trash",
        "files.create_folder": "create_folder",
        "files.organize_downloads": "organize_downloads",
        "mouse.click": "click",
        "mouse.double_click": "double_click",
        "mouse.right_click": "right_click",
        "mouse.move": "move",
        "mouse.scroll": "scroll",
        "mouse.drag": "drag",
        "keyboard.write": "type_text",
        "keyboard.press": "press_key",
        "keyboard.hotkey": "hotkey",
        "clipboard.copy": "clipboard_copy",
        "clipboard.view": "clipboard_view",
        "os.open_app": "open_app",
        "os.open_file": "open_file",
        "os.open_folder": "open_folder",
        "os.focus_window": "focus_window",
        "os.is_app_running": "is_app_running",
        "os.play_media": "play_media",
        "os.pause_media": "pause_media",
        "os.notify": "set_reminder",
        "planner.check_schedule": "check_schedule",
        "planner.add_meeting": "add_meeting",
        "planner.set_reminder": "set_reminder",
        "planner.list_todos": "list_todos",
        "planner.add_todo": "add_todo",
        "planner.complete_todo": "complete_todo",
        "media.play_podcast": "play_podcast",
        "media.play_ambient_sound": "play_ambient_sound",
        "media.play_local_media": "play_local_media",
        "communications.open_channel": "open_communication_channel",
        "communications.open_discord": "open_discord",
        "communications.open_teams": "open_teams",
        "communications.open_whatsapp": "open_whatsapp",
        "communications.open_slack": "open_slack",
    }

    def __init__(
        self,
        allow_send_email: bool = False,
        protected_paths: Optional[Iterable[str]] = None,
    ):
        self.allow_send_email = allow_send_email
        self.protected_paths = tuple(protected_paths) if protected_paths is not None else ()

    @classmethod
    def is_sensitive_context(
        cls,
        context: Optional[Dict[str, Any]] = None,
        tool_name: str = "",
        args: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Returns True if UI/tool context involves passwords, vaults, logins, or payment fields."""
        tool_args = args or {}
        if tool_args.get("sensitive") is True:
            return True

        norm = cls._normalize_tool_name(tool_name)
        if norm in ("enter_credentials", "login_account", "lookup_password_entry", "pay_bill", "submit_payment"):
            return True

        ctx = context or {}
        ctx_parts = [
            ctx.get("active_window"),
            ctx.get("window_title"),
            ctx.get("app"),
            ctx.get("url"),
            ctx.get("focused_field"),
            ctx.get("field_type"),
            ctx.get("target"),
            tool_args.get("target"),
            tool_args.get("field"),
            tool_args.get("label"),
        ]
        haystack = " ".join(str(p) for p in ctx_parts if p).lower()
        if any(kw in haystack for kw in cls._SENSITIVE_CREDENTIAL_KEYWORDS):
            return True

        text_val = str(tool_args.get("text") or "")
        if text_val and redact_secrets(text_val) != text_val:
            return True

        return False

    @staticmethod
    def _split_shell_segments(cmd: str) -> List[str]:
        """Splits shell command on ;, &&, ||, |, and newlines outside single/double quotes."""
        segments: List[str] = []
        buf: List[str] = []
        quote: Optional[str] = None
        i = 0
        n = len(cmd)
        paren_depth = 0
        while i < n:
            ch = cmd[i]
            if quote is None:
                if ch == "\\" and i + 1 < n:
                    buf.append(ch)
                    buf.append(cmd[i + 1])
                    i += 2
                    continue
                if ch in ("'", '"'):
                    quote = ch
                    buf.append(ch)
                elif ch == "(" and i > 0 and cmd[i - 1] == "$":
                    paren_depth += 1
                    buf.append(ch)
                elif ch == ")" and paren_depth > 0:
                    paren_depth -= 1
                    buf.append(ch)
                elif paren_depth == 0 and ch in (";", "\n"):
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append(seg)
                    buf = []
                elif paren_depth == 0 and cmd[i : i + 2] in ("&&", "||"):
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append(seg)
                    buf = []
                    i += 2
                    continue
                elif paren_depth == 0 and ch == "|":
                    seg = "".join(buf).strip()
                    if seg:
                        segments.append(seg)
                    buf = []
                else:
                    buf.append(ch)
            else:
                if ch == "\\" and quote == '"' and i + 1 < n:
                    buf.append(ch)
                    buf.append(cmd[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                buf.append(ch)
            i += 1
        tail = "".join(buf).strip()
        if tail:
            segments.append(tail)
        return segments

    @classmethod
    def _extract_subshells(cls, cmd: str) -> List[str]:
        """Extracts commands inside $(...) and backticks `...` recursively."""
        extracted: List[str] = []
        i = 0
        n = len(cmd)
        in_single = False
        while i < n:
            ch = cmd[i]
            if ch == "'" and (i == 0 or cmd[i - 1] != "\\"):
                in_single = not in_single
                i += 1
                continue
            if not in_single:
                if cmd[i : i + 2] == "$(":
                    depth = 1
                    j = i + 2
                    q: Optional[str] = None
                    while j < n and depth > 0:
                        c = cmd[j]
                        if q is None:
                            if c in ("'", '"'):
                                q = c
                            elif c == "(":
                                depth += 1
                            elif c == ")":
                                depth -= 1
                        else:
                            if c == "\\" and q == '"':
                                j += 2
                                continue
                            if c == q:
                                q = None
                        j += 1
                    inner = cmd[i + 2 : j - 1] if depth == 0 else cmd[i + 2 :]
                    if inner.strip():
                        extracted.append(inner.strip())
                        extracted.extend(cls._extract_subshells(inner))
                    i = j
                    continue
                if ch == "`" and (i == 0 or cmd[i - 1] != "\\"):
                    j = i + 1
                    while j < n and cmd[j] != "`":
                        if cmd[j] == "\\":
                            j += 2
                            continue
                        j += 1
                    inner = cmd[i + 1 : j]
                    if inner.strip():
                        extracted.append(inner.strip())
                        extracted.extend(cls._extract_subshells(inner))
                    i = j + 1
                    continue
            i += 1
        return extracted

    @staticmethod
    def _normalize_cmd_token(tok: str) -> str:
        cleaned = (tok or "").replace("\\", "").strip("'\"")
        return cleaned.split("/")[-1]

    @classmethod
    def _safe_tokenize(cls, segment: str) -> List[str]:
        try:
            return shlex.split(segment, posix=True)
        except ValueError:
            return [t.replace("\\", "").strip("'\"") for t in segment.split() if t]

    @staticmethod
    def _extract_find_exec_commands(tokens: List[str]) -> List[str]:
        cmds: List[str] = []
        i = 0
        n = len(tokens)
        while i < n:
            if tokens[i] in ("-exec", "-execdir", "-ok", "-okdir"):
                j = i + 1
                sub: List[str] = []
                while j < n and tokens[j] not in (";", "+"):
                    if tokens[j] != "{}":
                        sub.append(tokens[j])
                    j += 1
                if sub:
                    cmds.append(" ".join(shlex.quote(s) for s in sub))
                i = j + 1
                continue
            i += 1
        return cmds

    @classmethod
    def _unwrap_shell_segment(cls, segment: str) -> Tuple[List[str], List[str], List[str]]:
        """
        Unwraps prefix wrappers (env, command, nohup, nice, time, sudo, doas, pkexec,
        eval, xargs, bash -c, python -c, find -exec).
        Returns (effective_tokens, nested_shell_commands, python_inline_snippets).
        """
        tokens = cls._safe_tokenize(segment)
        nested_shells: List[str] = []
        python_snippets: List[str] = []
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            base = cls._normalize_cmd_token(tok)
            if base == "env":
                idx += 1
                while idx < len(tokens):
                    t = tokens[idx]
                    if t in ("-u", "-C", "-S"):
                        idx += 2
                    elif t.startswith("-") or ("=" in t and not t.startswith("=")):
                        idx += 1
                    else:
                        break
                continue
            if base in ("command", "nohup", "time"):
                idx += 1
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    idx += 1
                continue
            if base == "nice":
                idx += 1
                if idx < len(tokens) and tokens[idx] == "-n":
                    idx += 2
                elif idx < len(tokens) and tokens[idx].startswith("-"):
                    idx += 1
                continue
            if base in ("sudo", "doas", "pkexec"):
                idx += 1
                val_flags = ("-u", "-g", "-h", "-p", "-C", "--user")
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    if tokens[idx] in val_flags:
                        idx += 2
                    else:
                        idx += 1
                continue
            if base == "xargs":
                idx += 1
                xargs_val_flags = (
                    "-a", "--arg-file", "-d", "--delimiter", "-E", "-e",
                    "-I", "-i", "-L", "-l", "-n", "--max-args",
                    "-P", "--max-procs", "-s", "--max-chars", "--process-slot-var",
                )
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    if tokens[idx] in xargs_val_flags:
                        idx += 2
                    else:
                        idx += 1
                continue
            if base == "eval":
                rest = tokens[idx + 1 :]
                if rest:
                    nested_shells.append(" ".join(rest))
                break
            if base == "find":
                nested_shells.extend(cls._extract_find_exec_commands(tokens[idx + 1 :]))
                break
            if base in ("bash", "sh", "zsh", "dash"):
                c_idx = idx + 1
                while c_idx < len(tokens):
                    flag = tokens[c_idx]
                    if flag == "-c" or (flag.startswith("-") and not flag.startswith("--") and "c" in flag[1:]):
                        if c_idx + 1 < len(tokens):
                            nested_shells.append(tokens[c_idx + 1])
                        break
                    if not flag.startswith("-"):
                        break
                    c_idx += 1
                break
            if base in ("python", "python3") or base.startswith("python3."):
                c_idx = idx + 1
                while c_idx < len(tokens):
                    flag = tokens[c_idx]
                    if flag == "-c" and c_idx + 1 < len(tokens):
                        python_snippets.append(tokens[c_idx + 1])
                        break
                    if not flag.startswith("-"):
                        break
                    c_idx += 1
                break
            break

        return tokens[idx:], nested_shells, python_snippets

    @classmethod
    def _collect_all_bash_units(cls, command: str) -> Tuple[List[str], List[str]]:
        """Collects all segments, subshells, and unwrapped shell commands plus python -c snippets."""
        queue = [command]
        seen = set()
        units: List[str] = []
        py_snippets: List[str] = []

        while queue:
            cur = queue.pop(0).strip()
            if not cur or cur in seen:
                continue
            seen.add(cur)

            for sub in cls._extract_subshells(cur):
                if sub not in seen:
                    queue.append(sub)

            for seg in cls._split_shell_segments(cur):
                units.append(seg)
                eff_tokens, nested_shells, py_code = cls._unwrap_shell_segment(seg)
                py_snippets.extend(py_code)
                if eff_tokens:
                    rebuilt = " ".join(shlex.quote(t) for t in eff_tokens)
                    if rebuilt != seg:
                        units.append(rebuilt)
                for ns in nested_shells:
                    if ns not in seen:
                        queue.append(ns)

        return units, py_snippets

    @classmethod
    def _is_catastrophic_rm_tokens(cls, tokens: List[str]) -> bool:
        if not tokens:
            return False
        cmd_base = cls._normalize_cmd_token(tokens[0])
        if cmd_base != "rm":
            return False

        has_r = False
        has_f = False
        has_no_preserve = False
        targets: List[str] = []
        end_of_flags = False

        for tok in tokens[1:]:
            if not end_of_flags and tok == "--":
                end_of_flags = True
                continue
            if not end_of_flags and tok.startswith("--"):
                if tok == "--recursive":
                    has_r = True
                elif tok == "--force":
                    has_f = True
                elif tok == "--no-preserve-root":
                    has_no_preserve = True
                continue
            if not end_of_flags and tok.startswith("-") and len(tok) > 1:
                flags = tok[1:]
                if "r" in flags or "R" in flags:
                    has_r = True
                if "f" in flags:
                    has_f = True
                continue
            targets.append(tok)

        if has_no_preserve:
            return True
        if not (has_r and has_f):
            return False

        home_str = str(Path.home()).rstrip("/")
        for t in targets:
            stripped = t.strip()
            if stripped in cls._CATASTROPHIC_RM_TARGETS:
                return True
            if stripped and all(ch == "/" for ch in stripped):
                return True
            if stripped.rstrip("/") == home_str or stripped == f"{home_str}/*":
                return True
        return False

    @classmethod
    def _is_catastrophic_python(cls, code: str) -> Tuple[bool, str]:
        if re.search(
            r"\bshutil\.rmtree\s*\(\s*['\"](?:/|/\*|~|~/|\$HOME|\$\{HOME\}|\.)['\"]",
            code,
        ):
            return True, "Catastrophic python shutil.rmtree targeting root or home directory"
        m_sys = re.search(r"(?:os\.system|subprocess\.(?:run|Popen|call|check_call|check_output))\s*\(\s*['\"]([^'\"]+)['\"]", code)
        if m_sys:
            is_cat, reason = cls.is_catastrophic_bash(m_sys.group(1))
            if is_cat:
                return True, reason
        return False, ""

    @classmethod
    def is_catastrophic_bash(cls, command: str) -> Tuple[bool, str]:
        """Returns (True, reason) if command matches an unconditionally blocked catastrophic pattern."""
        cmd = (command or "").strip()
        if not cmd:
            return False, ""
        for pattern, reason in cls._CATASTROPHIC_PATTERNS:
            if pattern.search(cmd):
                return True, reason

        units, py_snippets = cls._collect_all_bash_units(cmd)
        for unit in units:
            for pattern, reason in cls._CATASTROPHIC_PATTERNS:
                if pattern.search(unit):
                    return True, reason
            tokens = cls._safe_tokenize(unit)
            if cls._is_catastrophic_rm_tokens(tokens):
                return True, "Catastrophic recursive delete targeting root or home directory"
            eff_tokens, _, _ = cls._unwrap_shell_segment(unit)
            if cls._is_catastrophic_rm_tokens(eff_tokens):
                return True, "Catastrophic recursive delete targeting root or home directory"

        for py_code in py_snippets:
            is_cat, reason = cls._is_catastrophic_python(py_code)
            if is_cat:
                return True, reason

        return False, ""

    @classmethod
    def _classify_git_tokens(cls, tokens: List[str]) -> Tuple[RiskTier, str]:
        idx = 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok in cls._GIT_VALUE_FLAGS:
                idx += 2
                continue
            if any(tok.startswith(f + "=") for f in cls._GIT_VALUE_FLAGS if f.startswith("--")) or (
                len(tok) > 2 and tok[:2] in ("-C", "-c")
            ):
                idx += 1
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            sub = tok
            rest = tokens[idx + 1 :]
            if sub == "push":
                return RiskTier.EXTERNAL_OR_HIGH_RISK, "Pushes commits to a remote repository (git push)"
            if sub == "reset" and "--hard" in rest:
                return RiskTier.DESTRUCTIVE_LOCAL, "Discards uncommitted git changes (git reset --hard)"
            if sub == "clean" and any(
                (t.startswith("-") and not t.startswith("--") and "f" in t[1:]) or t == "--force"
                for t in rest
            ):
                return RiskTier.DESTRUCTIVE_LOCAL, "Deletes untracked files (git clean -f)"
            if sub in cls._READ_ONLY_GIT_SUBCOMMANDS:
                return RiskTier.READ_ONLY, f"Read-only git command (git {sub})"
            if sub in ("add", "commit", "checkout", "switch", "branch", "merge", "rebase", "stash", "tag", "init"):
                return RiskTier.LOCAL_MUTATION, f"Modifies local git state (git {sub})"
            if sub in ("clone", "pull", "fetch"):
                return RiskTier.EXTERNAL_OR_HIGH_RISK, f"Accesses remote git repository (git {sub})"
            return RiskTier.LOCAL_MUTATION, f"Git subcommand ({sub})"
        return RiskTier.READ_ONLY, "Git invocation without mutating subcommand"

    @classmethod
    def _classify_python_inline(cls, code: str) -> Tuple[RiskTier, str]:
        if re.search(r"\b(?:smtplib|requests|urllib\.request|http\.client|socket)\b", code):
            return RiskTier.EXTERNAL_OR_HIGH_RISK, "Inline Python performs network/external communication"
        m_sub = re.search(
            r"(?:os\.system|subprocess\.(?:run|Popen|call|check_call|check_output))\s*\(\s*['\"]([^'\"]+)['\"]",
            code,
        )
        if m_sub:
            sub_tier, sub_reason = cls().classify_bash(m_sub.group(1))
            if _TIER_RANK[sub_tier] >= _TIER_RANK[RiskTier.DESTRUCTIVE_LOCAL]:
                return sub_tier, sub_reason
        if re.search(r"\b(?:shutil|subprocess|os\.(?:remove|unlink|rmdir|removedirs|system|popen))\b", code):
            return RiskTier.DESTRUCTIVE_LOCAL, "Inline Python uses destructive filesystem or subprocess primitives"
        return RiskTier.LOCAL_MUTATION, "Executes inline Python code"

    @staticmethod
    def _extract_bash_path_candidates(segment: str, tokens: List[str]) -> List[str]:
        candidates: List[str] = []
        for tok in tokens[1:]:
            t = tok.strip()
            if not t or t.startswith("-") and "=" not in t and "@" not in t:
                continue
            cleaned = re.sub(r"^(?:\d*>>?|\d*<|&>)", "", t)
            for piece in (cleaned,):
                if "=" in piece and not piece.startswith("="):
                    _, val = piece.split("=", 1)
                    candidates.append(val)
                if "@" in piece and piece.startswith("-"):
                    _, val = piece.split("@", 1)
                    candidates.append(val)
                candidates.append(piece)
        for m in re.finditer(r"(?:>>?|<|&>)\s*([^\s;&|]+)", segment):
            candidates.append(m.group(1).strip("'\""))
        normalized: List[str] = []
        for c in candidates:
            if not c:
                continue
            norm = c.replace("${HOME}", "~").replace("$HOME", "~")
            normalized.append(norm)
        return normalized

    def _classify_bash_segment(self, segment: str) -> Tuple[RiskTier, str]:
        seg = segment.strip()
        if not seg:
            return RiskTier.READ_ONLY, "Empty command segment"

        tokens = self._safe_tokenize(seg)
        if tokens:
            first_base = self._normalize_cmd_token(tokens[0])
            if first_base in ("sudo", "sudoedit", "doas", "pkexec"):
                return RiskTier.EXTERNAL_OR_HIGH_RISK, f"Escalates privileges with {first_base}"

        eff_tokens, _, py_snippets = self._unwrap_shell_segment(seg)
        if py_snippets:
            highest_py_tier = RiskTier.LOCAL_MUTATION
            highest_py_reason = "Executes inline Python code"
            for snippet in py_snippets:
                t, r = self._classify_python_inline(snippet)
                if _TIER_RANK[t] > _TIER_RANK[highest_py_tier]:
                    highest_py_tier = t
                    highest_py_reason = r
            return highest_py_tier, highest_py_reason

        eff_base = self._normalize_cmd_token(eff_tokens[0]) if eff_tokens else ""
        if eff_base == "git":
            return self._classify_git_tokens(eff_tokens)

        norm_seg = seg
        if eff_tokens and eff_base:
            norm_seg = " ".join([eff_base] + eff_tokens[1:])

        for candidate in (seg, norm_seg):
            for pattern, reason in self._EXTERNAL_BASH_PATTERNS:
                if pattern.search(candidate):
                    return RiskTier.EXTERNAL_OR_HIGH_RISK, reason

        if eff_base in ("snap", "flatpak", "yay", "paru", "fwupdmgr"):
            return RiskTier.EXTERNAL_OR_HIGH_RISK, f"Runs system package/firmware manager ({eff_base})"

        if eff_base == "find":
            if "-delete" in eff_tokens:
                return RiskTier.DESTRUCTIVE_LOCAL, "Deletes files via find -delete"
            exec_cmds = self._extract_find_exec_commands(eff_tokens[1:])
            if exec_cmds:
                highest_tier = RiskTier.LOCAL_MUTATION
                highest_reason = "Executes subcommand via find -exec"
                for sub_cmd in exec_cmds:
                    t, r = self.classify_bash(sub_cmd)
                    if _TIER_RANK[t] > _TIER_RANK[highest_tier]:
                        highest_tier = t
                        highest_reason = r
                return highest_tier, highest_reason

        if eff_base in ("rm", "unlink", "rmdir", "shred"):
            return RiskTier.DESTRUCTIVE_LOCAL, f"Destructive shell command ({eff_base})"

        for candidate in (seg, norm_seg):
            for pattern, reason in self._DESTRUCTIVE_BASH_PATTERNS:
                if pattern.search(candidate):
                    return RiskTier.DESTRUCTIVE_LOCAL, reason

        path_tokens = eff_tokens if eff_tokens else tokens
        for path_cand in self._extract_bash_path_candidates(seg, path_tokens):
            if self._is_protected_path(path_cand):
                return RiskTier.DESTRUCTIVE_LOCAL, f"Shell command accesses protected path '{path_cand}'"

        for candidate in (seg, norm_seg):
            for pattern, reason in self._LOCAL_MUTATION_BASH_PATTERNS:
                if pattern.search(candidate):
                    return RiskTier.LOCAL_MUTATION, reason

        first_tok = eff_base or self._normalize_cmd_token(seg.split()[0])
        if first_tok in self._READ_ONLY_BASH_PREFIXES:
            return RiskTier.READ_ONLY, f"Read-only shell command ({first_tok})"

        if first_tok == "git":
            return self._classify_git_tokens(eff_tokens or tokens)

        return RiskTier.LOCAL_MUTATION, f"Unclassified shell command treated as local mutation ({first_tok})"

    def classify_bash(self, command: str) -> Tuple[RiskTier, str]:
        """Classifies a shell command into the highest RiskTier across all segments, subshells, and wrappers."""
        cmd = (command or "").strip()
        if not cmd:
            return RiskTier.READ_ONLY, "Empty shell command"

        is_cat, cat_reason = self.is_catastrophic_bash(cmd)
        if is_cat:
            return RiskTier.EXTERNAL_OR_HIGH_RISK, cat_reason

        for pattern, reason in self._EXTERNAL_BASH_PATTERNS:
            if pattern.search(cmd):
                return RiskTier.EXTERNAL_OR_HIGH_RISK, reason

        units, py_snippets = self._collect_all_bash_units(cmd)
        highest_tier = RiskTier.READ_ONLY
        highest_reason = "Read-only shell command"

        for unit in units:
            tier, reason = self._classify_bash_segment(unit)
            if _TIER_RANK[tier] > _TIER_RANK[highest_tier]:
                highest_tier = tier
                highest_reason = reason

        for snippet in py_snippets:
            tier, reason = self._classify_python_inline(snippet)
            if _TIER_RANK[tier] > _TIER_RANK[highest_tier]:
                highest_tier = tier
                highest_reason = reason

        return highest_tier, highest_reason

    @classmethod
    def _normalize_tool_name(cls, tool_name: str) -> str:
        raw = (tool_name or "").strip()
        for prefix in ("computer.", "agent.", "daily.", "documents."):
            if raw.startswith(prefix):
                raw = raw[len(prefix):]
        norm = raw.lower().replace("-", "_")
        if norm in cls._SUBCONTROLLER_ALIASES:
            return cls._SUBCONTROLLER_ALIASES[norm]
        return norm

    def _is_protected_path(self, raw_path: str) -> bool:
        if not raw_path:
            return False
        expanded_raw = os.path.expanduser(str(raw_path).strip())
        normalized = os.path.normpath(expanded_raw)
        try:
            resolved = str(Path(expanded_raw).resolve(strict=False))
        except Exception:
            resolved = normalized

        candidates = (expanded_raw, normalized, resolved)
        for cand in candidates:
            norm_lower = cand.lower().replace("\\", "/").rstrip("/") or "/"
            parts = [p for p in Path(cand).parts if p]
            if any(part in self.DEFAULT_PROTECTED_PATH_PARTS for part in parts):
                return True
            for prefix in self.DEFAULT_PROTECTED_PREFIXES:
                if norm_lower == prefix or norm_lower.startswith(prefix + "/"):
                    return True
            for custom in self.protected_paths:
                c_exp = str(Path(custom).expanduser().resolve(strict=False)).lower().replace("\\", "/").rstrip("/") or "/"
                if norm_lower == c_exp or norm_lower.startswith(c_exp + "/"):
                    return True
        return False

    @staticmethod
    def _extract_hotkey_list(args: Dict[str, Any]) -> Tuple[str, ...]:
        keys = args.get("keys")
        if isinstance(keys, (list, tuple)):
            return tuple(str(k).strip().lower() for k in keys if k)
        if isinstance(keys, str):
            return tuple(p.strip().lower() for p in re.split(r"[+\s,]+", keys) if p.strip())
        combo = [args.get("key1"), args.get("key2"), args.get("key3")]
        return tuple(str(k).strip().lower() for k in combo if k)

    @staticmethod
    def _context_window_text(ctx: Dict[str, Any]) -> str:
        return " ".join(
            str(v)
            for v in (
                ctx.get("active_window"),
                ctx.get("window_title"),
                ctx.get("app"),
                ctx.get("url"),
            )
            if v
        ).lower()

    _PATH_ARG_KEYS = (
        "path",
        "file_path",
        "filename",
        "src_path",
        "dest_path",
        "dest_dir",
        "dest_dir_or_path",
        "destination",
        "target",
        "source",
        "source_path",
        "output_path",
        "repo_path",
    )

    @staticmethod
    def _extract_bash_command(tool_args: Dict[str, Any]) -> str:
        for k in ("command", "cmd", "script", "arg0"):
            v = tool_args.get(k)
            if isinstance(v, str) and v.strip():
                return v
        for v in tool_args.values():
            if isinstance(v, str) and v.strip():
                return v
        return ""

    @classmethod
    def _extract_path_candidates(cls, tool_args: Dict[str, Any]) -> List[str]:
        paths: List[str] = []
        for k in cls._PATH_ARG_KEYS:
            v = tool_args.get(k)
            if isinstance(v, str) and v.strip():
                paths.append(v.strip())
        return paths

    def classify_tool(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[RiskTier, str]:
        """Classifies a structured tool call or GUI action into a RiskTier."""
        norm = self._normalize_tool_name(tool_name)
        tool_args = args or {}
        ctx = context or {}

        if norm in ("bash", "run_command", "terminal", "shell", "exec", "run_bash_command", "bash_command"):
            cmd = self._extract_bash_command(tool_args)
            return self.classify_bash(cmd)

        if norm in self._SEND_EMAIL_ALIASES:
            return RiskTier.EXTERNAL_OR_HIGH_RISK, self._EXTERNAL_TOOL_REASONS["send_email"]

        if norm == "send_chat_message":
            if _parse_bool(tool_args.get("draft_only"), default=False):
                return RiskTier.LOCAL_MUTATION, "Saves chat message as local draft (draft_only=True)"
            return RiskTier.EXTERNAL_OR_HIGH_RISK, "Sending an external chat message requires confirmation"

        if norm in self._EXTERNAL_TOOL_REASONS:
            return RiskTier.EXTERNAL_OR_HIGH_RISK, self._EXTERNAL_TOOL_REASONS[norm]

        if norm.startswith("mcp__"):
            declared_tier = ctx.get("tool_risk_tier")
            if isinstance(declared_tier, RiskTier):
                return declared_tier, f"MCP tool '{norm}' classified as {declared_tier.value}"
            return (
                RiskTier.EXTERNAL_OR_HIGH_RISK,
                f"External MCP tool '{norm}' requires explicit confirmation",
            )

        if norm in ("click", "double_click"):
            target_text = " ".join(
                str(v)
                for v in (
                    tool_args.get("target"),
                    tool_args.get("element_description"),
                    tool_args.get("label"),
                    tool_args.get("text"),
                    ctx.get("target_label"),
                    ctx.get("target_text"),
                    ctx.get("element_text"),
                )
                if v
            ).lower().strip()
            for kw in self._RISKY_CLICK_TARGETS:
                if re.search(rf"\b{re.escape(kw)}\b", target_text):
                    return (
                        RiskTier.EXTERNAL_OR_HIGH_RISK,
                        f"Click targets high-risk UI control ('{kw}')",
                    )
            if not target_text:
                win_info = self._context_window_text(ctx)
                safe_area = bool(ctx.get("safe_coordinate_area") or ctx.get("safe_click") or tool_args.get("safe_click"))
                if not safe_area and any(kw in win_info for kw in self._HIGH_RISK_CONTEXT_KEYWORDS):
                    return (
                        RiskTier.EXTERNAL_OR_HIGH_RISK,
                        f"Coordinate click in high-risk interactive context ('{win_info.strip()}')",
                    )
            return RiskTier.LOCAL_MUTATION, f"GUI {norm}"

        if norm == "hotkey":
            keys = self._extract_hotkey_list(tool_args)
            has_enter = "enter" in keys or "return" in keys
            is_submit_combo = has_enter and any(
                mod in keys for mod in ("ctrl", "control", "cmd", "command", "super")
            )
            is_bare_return = keys in (("return",), ("enter",))
            win_info = self._context_window_text(ctx)
            if is_submit_combo and any(w in win_info for w in self._SENSITIVE_WINDOW_KEYWORDS):
                return (
                    RiskTier.EXTERNAL_OR_HIGH_RISK,
                    f"Submit shortcut ({'+'.join(keys)}) in sensitive messaging/mail/checkout window",
                )
            if is_bare_return and any(w in win_info for w in self._HIGH_RISK_CONTEXT_KEYWORDS):
                return (
                    RiskTier.EXTERNAL_OR_HIGH_RISK,
                    f"Return/Enter shortcut in high-risk auth/checkout/mail context ('{win_info.strip()}')",
                )
            return RiskTier.LOCAL_MUTATION, "Keyboard shortcut"

        if norm in ("empty_trash", "clear_trash", "clean_trash", "delete_file"):
            return RiskTier.DESTRUCTIVE_LOCAL, f"Destructive local file operation ({norm})"

        if norm == "backup_files":
            dest_arch = str(
                tool_args.get("dest_archive")
                or tool_args.get("dest_path")
                or tool_args.get("destination")
                or tool_args.get("target")
                or ""
            )
            for p_cand in [dest_arch] + self._extract_path_candidates(tool_args):
                if self._is_protected_path(p_cand):
                    return RiskTier.DESTRUCTIVE_LOCAL, f"Backup targets protected path '{p_cand}'"
            if bool(tool_args.get("overwrite")) and dest_arch:
                try:
                    if Path(dest_arch).expanduser().resolve().exists():
                        return RiskTier.DESTRUCTIVE_LOCAL, f"Overwrites existing backup archive '{dest_arch}'"
                except OSError:
                    pass
            return RiskTier.LOCAL_MUTATION, "Creates local backup archive"

        if norm in ("read_file", "view_file", "cat"):
            for p_cand in self._extract_path_candidates(tool_args):
                if self._is_protected_path(p_cand):
                    return RiskTier.DESTRUCTIVE_LOCAL, f"Reads protected path '{p_cand}'"
            return RiskTier.READ_ONLY, f"Read-only tool ({norm})"

        if norm == "email" and not any(tool_args.get(k) for k in ("to", "subject", "body")) and any(
            k in tool_args for k in ("folder", "filter", "query", "unread_only", "limit")
        ):
            return RiskTier.READ_ONLY, "Read-only email folder check (email)"

        is_file_move = norm == "move" and any(
            k in tool_args for k in ("path", "src_path", "source", "dest_dir", "dest_dir_or_path", "dest_path", "destination")
        ) and not ("x" in tool_args and "y" in tool_args)

        if is_file_move or norm in (
            "create_file", "write_file", "edit_file", "str_replace", "replace",
            "append_file", "rename_file", "move_file", "move_document", "move_to_dir",
            "rename_document", "rename", "create_folder", "mkdir", "make_dir",
            "move_to_trash", "trash_file", "delete_to_trash", "edit_image", "download_package",
        ):
            path_candidates = self._extract_path_candidates(tool_args)
            for p_cand in path_candidates:
                if self._is_protected_path(p_cand):
                    return RiskTier.DESTRUCTIVE_LOCAL, f"Targets protected path '{p_cand}'"

            target_path = str(
                tool_args.get("path")
                or tool_args.get("file_path")
                or tool_args.get("filename")
                or tool_args.get("dest_path")
                or tool_args.get("destination")
                or tool_args.get("target")
                or tool_args.get("output_path")
                or ""
            )
            if norm in ("create_file", "write_file"):
                overwrite = bool(tool_args.get("overwrite", True))
                if overwrite and target_path:
                    try:
                        p = Path(target_path).expanduser().resolve()
                        if p.exists() and p.is_file() and p.stat().st_size > 0:
                            return (
                                RiskTier.DESTRUCTIVE_LOCAL,
                                f"Overwrites existing non-empty file '{p}'",
                            )
                    except OSError:
                        pass

            return RiskTier.LOCAL_MUTATION, f"Local file mutation ({norm})"

        if norm == "launch_game":
            extra_args = tool_args.get("args")
            target = str(tool_args.get("game_name_or_path") or tool_args.get("game") or "").strip()
            t_name = Path(target).name.lower() if target else ""
            blocked_execs = {
                "sh", "bash", "zsh", "dash", "fish", "csh", "tcsh", "ksh",
                "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh",
                "python", "python3", "perl", "ruby", "node", "env",
                "sudo", "su", "pkexec", "doas", "xargs", "curl", "wget",
                "nc", "ncat", "ssh", "dd", "rm", "mkfs",
            }
            if extra_args or t_name in blocked_execs or t_name.rstrip("0123456789.") in ("python", "python3"):
                return (
                    RiskTier.EXTERNAL_OR_HIGH_RISK,
                    f"Launches arbitrary executable or extra arguments via launch_game ('{target or norm}')",
                )
            return RiskTier.LOCAL_MUTATION, "Launches local game"

        if norm in self._READ_ONLY_TOOLS:
            return RiskTier.READ_ONLY, f"Read-only tool ({norm})"

        if norm in self._LOCAL_MUTATION_TOOLS:
            return RiskTier.LOCAL_MUTATION, f"Local mutation tool ({norm})"

        if "." in norm:
            return RiskTier.DESTRUCTIVE_LOCAL, f"Unclassified sub-controller method requires confirmation ({norm})"

        return RiskTier.LOCAL_MUTATION, f"Default local mutation classification ({norm})"

    def authorize(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        human_hook: Optional[HumanConfirmHook] = None,
        context: Optional[Dict[str, Any]] = None,
        auto_allow_local: bool = True,
    ) -> SafetyDecision:
        """
        Evaluates whether a tool call is permitted.
        Fails closed for DESTRUCTIVE_LOCAL and EXTERNAL_OR_HIGH_RISK when human_hook is absent or denies.
        Unconditionally hard-blocks catastrophic bash commands and default-disabled send_email.
        """
        norm = self._normalize_tool_name(tool_name)
        raw_args = args or {}

        if norm in ("bash", "run_command", "terminal", "shell", "exec", "run_bash_command", "bash_command"):
            cmd = self._extract_bash_command(raw_args)
            is_cat, cat_reason = self.is_catastrophic_bash(cmd)
            if is_cat:
                return SafetyDecision(
                    allowed=False,
                    tier=RiskTier.EXTERNAL_OR_HIGH_RISK,
                    reason=cat_reason,
                    requires_confirmation=False,
                    blocked_by_policy=True,
                    action=norm,
                )

        if norm in self._SEND_EMAIL_ALIASES and not self.allow_send_email:
            return SafetyDecision(
                allowed=False,
                tier=RiskTier.EXTERNAL_OR_HIGH_RISK,
                reason="Sending emails is strictly blocked by safety policy (draft-only mode).",
                requires_confirmation=False,
                blocked_by_policy=True,
                action=norm,
            )

        tier, reason = self.classify_tool(tool_name, raw_args, context=context)

        if tier == RiskTier.READ_ONLY:
            return SafetyDecision(
                allowed=True,
                tier=tier,
                reason=reason,
                requires_confirmation=False,
                blocked_by_policy=False,
                action=norm,
            )

        if tier == RiskTier.LOCAL_MUTATION and auto_allow_local:
            return SafetyDecision(
                allowed=True,
                tier=tier,
                reason=reason,
                requires_confirmation=False,
                blocked_by_policy=False,
                action=norm,
            )

        if human_hook is None:
            return SafetyDecision(
                allowed=False,
                tier=tier,
                reason=f"Confirmation required for {tier.value}: {reason}",
                requires_confirmation=True,
                blocked_by_policy=False,
                action=norm,
            )

        redacted_args = redact_secrets(raw_args)
        try:
            approved = bool(human_hook(tool_name, redacted_args, tier, reason))
        except Exception as exc:
            return SafetyDecision(
                allowed=False,
                tier=tier,
                reason=f"Confirmation hook error ({exc}); failing closed for {reason}",
                requires_confirmation=True,
                blocked_by_policy=False,
                action=norm,
            )

        if not approved:
            return SafetyDecision(
                allowed=False,
                tier=tier,
                reason=f"Action denied by confirmation hook: {reason}",
                requires_confirmation=True,
                blocked_by_policy=False,
                action=norm,
            )

        return SafetyDecision(
            allowed=True,
            tier=tier,
            reason=f"Approved by confirmation hook: {reason}",
            requires_confirmation=True,
            blocked_by_policy=False,
            action=norm,
        )

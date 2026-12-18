"""
Friday Harness - Dedicated Verification Subagent (VerifierAgent)
================================================================
Independently verifies completed tasks using concrete multimodal, OS/MPRIS/audio,
filesystem, email/chat draft, CSV, image metadata, archive, git, command, and
secret-redaction evidence. Never accepts bare "PASS" verdicts or unverified claims.
"""

from __future__ import annotations

import ast
import base64
import csv
import email
import json
import logging
import os
import re
import subprocess
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image
except Exception:  # pragma: no cover - Pillow is expected in runtime env
    Image = None  # type: ignore[assignment]

from .action_parser import ActionParser
from .auditor import DeterministicAuditor
from .computer import FridayComputer
from .events import AgentEventEmitter, AgentEventType, AgentPhase
from .ledger import RunLedger
from .safety import redact_secrets


def canonicalize_tool_name(name: str) -> str:
    """Normalize a tool identifier to lowercase snake_case without prefixes."""
    raw = str(name or "").strip()
    for prefix in ("computer.", "agent.", "tool."):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix):]
    return raw.strip().lower().replace("-", "_")


SharedBlackboard = Any

logger = logging.getLogger("FridayVerifier")

_BARE_PASS_TOKENS = frozenset({
    "",
    "pass",
    "passed",
    "ok",
    "okay",
    "yes",
    "true",
    "done",
    "success",
    "succeeded",
    "verified",
    "complete",
    "completed",
    "lgtm",
})

_ERROR_PAGE_MARKERS = (
    "site can't be reached",
    "site cannot be reached",
    "this site can't be reached",
    "dnsnotfound",
    "dns_probe_finished",
    "err_name_not_resolved",
    "err_connection_refused",
    "err_name_not_resolved",
    "404 not found",
    "error 404",
    "page not found",
    "cannot connect",
    "unable to connect",
    "server not found",
    "we're having trouble finding that site",
    "blank screen",
    "black screen",
    "this page isn't working",
)

_VISUAL_DOMAINS = frozenset({
    "gui",
    "media",
    "browser",
    "game",
    "video_call",
    "messaging",
})

_VISUAL_APP_TOOLS = frozenset({
    "open_spotify",
    "open_youtube",
    "open_app",
    "open_url",
    "focus_window",
    "click",
    "double_click",
    "right_click",
    "type_text",
    "press_key",
    "hotkey",
    "launch_game",
    "join_video_call",
    "open_slack",
    "open_discord",
    "open_teams",
    "open_whatsapp",
    "open_folder",
    "open_file",
})

_AUDIO_TOOLS = frozenset({
    "open_spotify",
    "open_youtube",
    "play_podcast",
    "play_ambient_sound",
    "play_local_media",
    "play_media",
    "verify_audio_playback",
})

_OUTPUT_PATH_KEYS: Tuple[str, ...] = (
    "draft_path",
    "output_path",
    "dest_path",
    "destination",
    "dest_archive",
    "archive_path",
    "backup_path",
    "report_path",
    "note_path",
    "ics_path",
    "file_path",
    "spreadsheet_path",
    "created_file",
    "new_path",
    "sent_path",
    "path",
)

_SOURCE_ONLY_PATH_KEYS: Tuple[str, ...] = (
    "source_path",
    "src_path",
    "source_dir",
)

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"})
_ARCHIVE_EXTS = (".tar.gz", ".tgz", ".tar", ".zip")

_RAW_SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("openai_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
)


_SYSTEM_BINARY_PREFIXES: Tuple[str, ...] = (
    "/usr/bin/",
    "/usr/local/bin/",
    "/usr/sbin/",
    "/usr/lib/",
    "/bin/",
    "/sbin/",
    "/lib/",
    "/lib64/",
    "/opt/",
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
)

_VENV_DIR_MARKERS: Tuple[str, ...] = (
    "/test_venv/",
    "/.venv/",
    "/venv/",
)

_BINARY_NAME_RE = re.compile(
    r"^(?:python(?:\d+(?:\.\d+)*)?|pytest|pip(?:\d+(?:\.\d+)*)?|bash|sh|zsh|dash|env|git)(?:\.exe)?$",
    re.IGNORECASE,
)

_EMAIL_BODY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "you", "your", "our", "all", "can",
    "will", "just", "into", "about", "there", "their", "they", "them", "been",
})

_TOOL_FACT_SKIP_KEYS = frozenset({
    "base64_image",
    "image_base64",
    "raw_image",
    "screenshot_paths",
    "policy_blocked",
    "needs_human_confirmation",
})

_TOOL_FACT_META_KEYS = _TOOL_FACT_SKIP_KEYS | frozenset({
    "ok",
    "success",
    "passed",
    "audit_passed",
    "tool",
    "step_id",
    "args",
})


def _extract_literal_requirements(objective: str) -> Dict[str, Any]:
    """
    Extracts explicit contract-based literal requirements from a task objective:
    - quoted `subject`, `body`, `message`, `title`, `commit_message`
    - bracketed CSV row literals such as `['Chair', 'Office', 250]`
    """
    text = str(objective or "")
    low = text.lower()
    reqs: Dict[str, Any] = {
        "subject": "",
        "body": "",
        "message": "",
        "title": "",
        "commit_message": "",
        "csv_rows": [],
    }

    def _first_quoted(pattern: str) -> str:
        m = re.search(pattern, text, re.IGNORECASE)
        if not m:
            return ""
        return (m.group(1) if m.group(1) is not None else (m.group(2) or "")).strip()

    reqs["subject"] = _first_quoted(r"\bsubject\s*(?:[:=]\s*)?(?:'([^']+)'|\"([^\"]+)\")")
    reqs["body"] = _first_quoted(r"\bbody\s*(?:[:=]\s*)?(?:'([^']+)'|\"([^\"]+)\")")
    reqs["title"] = _first_quoted(r"\btitle\s*(?:[:=]\s*)?(?:'([^']+)'|\"([^\"]+)\")")
    reqs["message"] = _first_quoted(
        r"\b(?:saying|message|text)\s*(?:[:=]\s*)?(?:'([^']+)'|\"([^\"]+)\")"
    )

    if "git" in low or "commit" in low:
        commit_msg = _first_quoted(
            r"\b(?:with\s+(?:commit\s+)?message|commit\s+message|commit\s+-m)\s*(?:[:=]\s*)?(?:'([^']+)'|\"([^\"]+)\")"
        )
        if not commit_msg and "commit" in low:
            commit_msg = _first_quoted(r"\bmessage\s*(?:[:=]\s*)?(?:'([^']+)'|\"([^\"]+)\")")
        reqs["commit_message"] = commit_msg

    csv_rows: List[List[str]] = []
    for m in re.finditer(r"\[([^\[\]\n]{2,300})\]", text):
        raw_list = m.group(0)
        if "," not in raw_list:
            continue
        try:
            parsed = ast.literal_eval(raw_list)
        except Exception:
            continue
        if (
            isinstance(parsed, list)
            and len(parsed) >= 2
            and all(
                isinstance(item, (str, int, float)) and not isinstance(item, bool)
                for item in parsed
            )
        ):
            row_vals = [str(item).strip() for item in parsed]
            if row_vals not in csv_rows:
                csv_rows.append(row_vals)
    reqs["csv_rows"] = csv_rows
    return reqs


def _text_matches_literal(actual: str, expected: str, min_overlap: float = 0.85) -> bool:
    """
    Returns True if `actual` contains the whitespace-normalized `expected` literal
    (case-insensitive) OR achieves >= `min_overlap` non-stopword content-token overlap.
    """
    exp_clean = " ".join(str(expected or "").lower().split())
    act_clean = " ".join(str(actual or "").lower().split())
    if not exp_clean:
        return True
    if not act_clean:
        return False
    if exp_clean in act_clean:
        return True

    exp_tokens = [
        w
        for w in dict.fromkeys(re.findall(r"[a-z0-9]+", exp_clean))
        if len(w) >= 3 and w not in _EMAIL_BODY_STOPWORDS
    ]
    if not exp_tokens:
        exp_tokens = list(dict.fromkeys(re.findall(r"[a-z0-9]+", exp_clean)))
    if not exp_tokens:
        return True
    act_tokens = set(re.findall(r"[a-z0-9]+", act_clean))
    matched = sum(1 for w in exp_tokens if w in act_tokens)
    return (matched / len(exp_tokens)) >= min_overlap


def _csv_cell_matches(actual_cell: str, expected_cell: str) -> bool:
    a = str(actual_cell).strip().lower()
    e = str(expected_cell).strip().lower()
    if a == e:
        return True
    try:
        return float(a) == float(e)
    except (ValueError, TypeError):
        return False


def _csv_row_matches(actual_row: Sequence[str], expected_row: Sequence[str]) -> bool:
    trimmed = [str(c).strip() for c in actual_row]
    while len(trimmed) > len(expected_row) and not trimmed[-1]:
        trimmed.pop()
    if len(trimmed) != len(expected_row):
        return False
    return all(_csv_cell_matches(a, e) for a, e in zip(trimmed, expected_row))


def _extract_structured_payload_fields(obj: Any) -> Dict[str, Any]:
    """
    Extracts concrete, non-empty, non-bare-pass structured fields from a tool output
    or result dict, skipping boilerplate status/meta keys.
    """
    if not isinstance(obj, dict):
        return {}
    concrete: Dict[str, Any] = {}
    for k, v in obj.items():
        ks = str(k)
        if ks in _TOOL_FACT_META_KEYS or ks.startswith("last_"):
            continue
        if v is None or v == "" or v == [] or v == {}:
            continue
        if isinstance(v, str):
            if _is_bare_pass(v):
                continue
            concrete[ks] = redact_secrets(v)
        elif isinstance(v, bool):
            if ks.lower() in ("ok", "success", "passed", "done", "verified"):
                continue
            concrete[ks] = v
        else:
            concrete[ks] = redact_secrets(v)
    return concrete


def _is_excluded_system_or_binary_path(
    p: Path,
    raw: Any,
    workspace_root: Optional[Path] = None,
) -> bool:
    """
    Returns True for executable binaries, virtualenvs, or system paths outside
    workspace_root (e.g., '/usr/bin/python3.14', '*/test_venv/bin/python').
    """
    raw_s = str(raw or "").strip().strip("'\"")
    p_str = str(p)
    in_workspace = False
    if workspace_root is not None:
        try:
            in_workspace = (p == workspace_root or p.is_relative_to(workspace_root))
        except OSError:
            in_workspace = False

    if not in_workspace:
        p_norm = p_str.replace("\\", "/")
        raw_norm = raw_s.replace("\\", "/")
        for pref in _SYSTEM_BINARY_PREFIXES:
            if p_norm.startswith(pref) or raw_norm.startswith(pref):
                return True
        for marker in _VENV_DIR_MARKERS:
            if marker in raw_norm or marker in p_norm:
                return True
        if _BINARY_NAME_RE.match(p.name) and (
            "/bin/" in raw_norm
            or "/bin/" in p_norm
            or "/scripts/" in raw_norm.lower()
            or "/scripts/" in p_norm.lower()
            or p.suffix.lower() == ".exe"
        ):
            return True
    return False


def _strip_reasoning_blocks(text: str) -> str:
    """Strips <thought>/<think> blocks from VLM output."""
    if not text:
        return ""
    cleaned = re.sub(r"<thought>[\s\S]*?(?:</thought>|$)", "", text)
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", cleaned)
    if "</thought>" in cleaned and "<thought>" not in cleaned:
        cleaned = cleaned.split("</thought>", 1)[1]
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _is_bare_pass(text: str) -> bool:
    """Returns True when text is empty or a bare uninformative verdict token like 'PASS' or 'OK'."""
    norm = re.sub(r"[^a-z0-9]+", "", str(text or "").strip().lower())
    return norm in _BARE_PASS_TOKENS


def _decode_b64_image(b64_data: str) -> bytes:
    """Decodes raw or data-URI base64 image payloads."""
    raw = str(b64_data or "").strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1].strip()
    return base64.b64decode(raw)


def _detect_image_mime(img_bytes: bytes) -> str:
    if img_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if img_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if img_bytes[:4] == b"RIFF" and img_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


@dataclass
class VerificationEvidence:
    """Concrete, inspectable verification evidence gathered independently by VerifierAgent."""

    kind: str
    label: str
    detail: str
    path: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets({
            "kind": str(self.kind),
            "label": ActionParser.strip_emojis(str(self.label)),
            "detail": ActionParser.strip_emojis(str(self.detail)),
            "path": str(self.path) if self.path is not None else None,
            "data": dict(self.data or {}),
        })


@dataclass
class VerificationCheck:
    """Single pass/fail verification check referencing concrete VerificationEvidence labels."""

    name: str
    passed: bool
    detail: str
    evidence_refs: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets({
            "name": str(self.name),
            "passed": bool(self.passed),
            "detail": ActionParser.strip_emojis(str(self.detail)),
            "evidence_refs": list(self.evidence_refs or []),
        })


@dataclass
class VerificationReport:
    """Structured final verdict returned by VerificationSubAgent.verify()."""

    task_id: str
    objective: str
    subagent_role: str = "verifier"
    subagent_name: str = "VerifierAgent"
    passed: bool = False
    verdict: str = "insufficient_evidence"  # "verified" | "failed" | "insufficient_evidence"
    summary: str = ""
    checks: List[VerificationCheck] = field(default_factory=list)
    evidence: List[VerificationEvidence] = field(default_factory=list)
    screenshot_paths: List[str] = field(default_factory=list)
    visual_observation: str = ""
    duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return redact_secrets({
            "task_id": str(self.task_id),
            "objective": ActionParser.strip_emojis(str(self.objective)),
            "subagent_role": str(self.subagent_role),
            "subagent_name": str(self.subagent_name),
            "passed": bool(self.passed),
            "verdict": str(self.verdict),
            "summary": ActionParser.strip_emojis(str(self.summary)),
            "checks": [c.to_dict() for c in self.checks],
            "evidence": [e.to_dict() for e in self.evidence],
            "screenshot_paths": list(self.screenshot_paths),
            "visual_observation": ActionParser.strip_emojis(str(self.visual_observation)),
            "duration_s": round(float(self.duration_s), 4),
        })


class VerificationSubAgent:
    """
    Dedicated verification subagent (`VerifierAgent`) that inspects real desktop
    screenshots (with VLM inspection), OS window/MPRIS/audio state, and on-disk
    artifacts/git/command/redaction invariants after task execution.
    """

    role: str = "verifier"
    name: str = "VerifierAgent"

    def __init__(
        self,
        computer: FridayComputer,
        auditor: Optional[DeterministicAuditor] = None,
    ):
        self.computer = computer
        self.auditor = auditor or DeterministicAuditor()

    @staticmethod
    def _save_b64_image(b64_data: str, dest_path: Path) -> Tuple[Optional[str], int, bytes]:
        try:
            raw_bytes = _decode_b64_image(b64_data)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(raw_bytes)
            return str(dest_path), len(raw_bytes), raw_bytes
        except Exception as exc:
            logger.debug("Verifier failed to save screenshot to %s: %s", dest_path, exc)
            return None, 0, b""

    @staticmethod
    def _parse_vlm_verdict(raw_output: Any) -> Tuple[bool, str, bool, Optional[bool], str]:
        """
        Parses VLM visual inspection output with strict anti-bare-PASS and error-page rules.
        Returns `(passed, observed_screen, error_detected, goal_satisfied, reason)`.
        """
        if isinstance(raw_output, dict):
            raw_text = str(raw_output.get("text") or raw_output.get("content") or "").strip()
        else:
            raw_text = str(raw_output or "").strip()

        cleaned = _strip_reasoning_blocks(raw_text)
        if not cleaned or _is_bare_pass(cleaned):
            return (
                False,
                "",
                False,
                False,
                "VLM returned bare/uninformative verdict without visual observation.",
            )

        # Try extracting JSON object
        json_candidates: List[str] = []
        for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE):
            json_candidates.append(m.group(1).strip())
        obj_start = cleaned.find("{")
        obj_end = cleaned.rfind("}")
        if obj_start != -1 and obj_end > obj_start:
            json_candidates.append(cleaned[obj_start : obj_end + 1])
        json_candidates.append(cleaned)

        parsed: Optional[Dict[str, Any]] = None
        for cand in json_candidates:
            if not cand or not cand.startswith("{"):
                continue
            for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
                try:
                    obj = json.loads(attempt)
                    if isinstance(obj, dict):
                        parsed = obj
                        break
                except Exception:
                    continue
            if parsed is not None:
                break

        if parsed is not None:
            observed = str(parsed.get("observed_screen") or "").strip()
            reason = str(parsed.get("reason") or "").strip()
            raw_err = parsed.get("error_detected", False)
            error_detected = (
                raw_err if isinstance(raw_err, bool)
                else str(raw_err).strip().lower() in ("true", "1", "yes")
            )
            raw_sat = parsed.get("goal_visually_satisfied")
            if isinstance(raw_sat, bool):
                goal_sat: Optional[bool] = raw_sat
            elif raw_sat is None:
                goal_sat = None
            else:
                goal_sat = str(raw_sat).strip().lower() in ("true", "1", "yes")

            if not observed or len(observed) < 12 or _is_bare_pass(observed):
                return (
                    False,
                    observed,
                    error_detected,
                    False,
                    "VLM returned bare/uninformative verdict without detailed visual observation (>= 12 chars).",
                )

            combined_low = f"{observed} {reason}".lower()
            matched_err = next((m for m in _ERROR_PAGE_MARKERS if m in combined_low), None)
            if error_detected or matched_err:
                err_msg = reason or f"Error page/state detected on screen ({matched_err or 'error_detected=true'})."
                return False, observed, True, False, err_msg

            if goal_sat is False:
                return False, observed, False, False, reason or "VLM reported goal is not visually satisfied."

            if goal_sat is None:
                return (
                    False,
                    observed,
                    False,
                    False,
                    "VLM JSON omitted required 'goal_visually_satisfied' boolean.",
                )

            return True, observed, False, True, reason or f"Visually verified: {observed[:160]}"

        # Non-JSON fallback: still strictly enforce anti-bare-PASS and error detection
        if len(cleaned) < 12 or _is_bare_pass(cleaned):
            return (
                False,
                cleaned,
                False,
                False,
                "VLM returned bare/uninformative verdict without visual observation.",
            )

        low = cleaned.lower()
        matched_err = next((m for m in _ERROR_PAGE_MARKERS if m in low), None)
        if matched_err:
            return False, cleaned[:300], True, False, f"Visual error detected in VLM observation: {matched_err}"

        negative_cues = (
            "not satisfied",
            "goal failed",
            "did not open",
            "not open",
            "error page",
            "wrong page",
            "failed to load",
        )
        if any(cue in low for cue in negative_cues):
            return False, cleaned[:300], True, False, cleaned[:220]

        return (
            False,
            cleaned[:300],
            False,
            False,
            "VLM response was not structured JSON with goal_visually_satisfied.",
        )

    @staticmethod
    def _extract_requested_image_dims(
        objective: str,
        tool_history: Sequence[Dict[str, Any]],
    ) -> Optional[Tuple[int, int]]:
        """Extracts requested (width, height) dimensions from edit_image args or objective."""
        for entry in reversed(tool_history or ()):
            if not isinstance(entry, dict):
                continue
            if canonicalize_tool_name(str(entry.get("tool") or "")) == "edit_image":
                args = entry.get("args") or {}
                w = args.get("width")
                h = args.get("height")
                if w is not None and h is not None:
                    try:
                        return int(w), int(h)
                    except Exception:
                        pass

        low = str(objective or "").lower()
        m_wh = re.search(r"width\s*[=:]?\s*(\d{1,5})\D{1,20}height\s*[=:]?\s*(\d{1,5})", low)
        if m_wh:
            return int(m_wh.group(1)), int(m_wh.group(2))
        m_x = re.search(r"\b(\d{2,5})\s*(?:x|by)\s*(\d{2,5})\b", low)
        if m_x:
            return int(m_x.group(1)), int(m_x.group(2))
        return None

    @staticmethod
    def _extract_expected_window_hints(
        objective: str,
        tools_used: Sequence[str],
    ) -> List[str]:
        low = str(objective or "").lower()
        hints: List[str] = []
        app_map = (
            ("spotify", "spotify"),
            ("youtube", "youtube"),
            ("firefox", "firefox"),
            ("chrome", "chrome"),
            ("chromium", "chromium"),
            ("kate", "kate"),
            ("libreoffice", "libreoffice"),
            ("dolphin", "dolphin"),
            ("slack", "slack"),
            ("discord", "discord"),
            ("teams", "teams"),
            ("whatsapp", "whatsapp"),
            ("zoom", "zoom"),
        )
        for token, hint in app_map:
            if token in low and hint not in hints:
                hints.append(hint)
        tool_map = {
            "open_spotify": "spotify",
            "open_youtube": "youtube",
            "open_slack": "slack",
            "open_discord": "discord",
            "open_teams": "teams",
            "open_whatsapp": "whatsapp",
        }
        for t in tools_used:
            h = tool_map.get(t)
            if h and h not in hints:
                hints.append(h)
        return hints

    _WORKSPACE_SEARCH_SUBDIRS: Tuple[str, ...] = (
        "Desktop",
        "Documents",
        "Downloads",
        "Calendar",
        "Mail",
        "Notes",
    )
    _WORKSPACE_SKIP_DIRS = frozenset({
        "__pycache__",
        "node_modules",
        "test_venv",
        ".venv",
        "venv",
        ".git",
        "trash",
    })

    @classmethod
    def _find_bare_filename_in_workspace(
        cls,
        raw_name: str,
        workspace_root: Path,
        *,
        is_internal_fn: Callable[[Path], bool],
        source_only: Set[Path],
        max_depth: int = 4,
        max_dirs: int = 200,
    ) -> Optional[Path]:
        """
        Resolves a bare filename (e.g. 'q4_notes.txt') inside `workspace_root`:
        1. Direct child `workspace_root / raw_name`
        2. Common user subdirectories (`Desktop`, `Documents`, `Downloads`, `Calendar`, `Mail`, `Notes`)
        3. Bounded recursive search under `workspace_root`, skipping hidden/cache/trash/run dirs.
        Returns None when the file does not exist anywhere under `workspace_root`.
        """
        try:
            ws = workspace_root.expanduser().resolve()
        except OSError:
            ws = workspace_root
        if not ws.is_dir():
            return None

        direct = ws / raw_name
        try:
            direct_res = direct.resolve()
        except OSError:
            direct_res = direct
        if direct_res.exists() and not is_internal_fn(direct_res) and direct_res not in source_only:
            return direct_res

        for subdir in cls._WORKSPACE_SEARCH_SUBDIRS:
            cand = ws / subdir / raw_name
            try:
                cand_res = cand.resolve()
            except OSError:
                cand_res = cand
            if cand_res.is_file() and not is_internal_fn(cand_res) and cand_res not in source_only:
                return cand_res

        matches: List[Tuple[float, Path]] = []
        visited_dirs = 0
        ws_depth = len(ws.parts)
        for root_str, dirnames, filenames in os.walk(ws):
            visited_dirs += 1
            if visited_dirs > max_dirs:
                break
            cur_dir = Path(root_str)
            rel_depth = len(cur_dir.parts) - ws_depth
            if rel_depth >= max_depth:
                dirnames[:] = []
            else:
                pruned: List[str] = []
                for d in dirnames:
                    if d.startswith(".") or d.lower() in cls._WORKSPACE_SKIP_DIRS:
                        continue
                    sub_p = cur_dir / d
                    try:
                        sub_res = sub_p.resolve()
                    except OSError:
                        sub_res = sub_p
                    if is_internal_fn(sub_res):
                        continue
                    pruned.append(d)
                dirnames[:] = pruned

            if raw_name in filenames:
                hit = cur_dir / raw_name
                try:
                    hit_res = hit.resolve()
                except OSError:
                    hit_res = hit
                if hit_res.is_file() and not is_internal_fn(hit_res) and hit_res not in source_only:
                    try:
                        mtime = hit_res.stat().st_mtime
                    except OSError:
                        mtime = 0.0
                    matches.append((mtime, hit_res))

        if matches:
            matches.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
            return matches[0][1]
        return None

    @staticmethod
    def _resolve_candidate_path(raw: Any, workspace_root: Optional[Path]) -> Optional[Path]:
        if not isinstance(raw, (str, Path)):
            return None
        s = str(raw).strip().strip("'\"")
        if not s or s.startswith(("http://", "https://", "mailto:", "data:")):
            return None
        if len(s) > 300 or "\n" in s:
            return None
        p = Path(s).expanduser()
        if not p.is_absolute():
            if workspace_root is not None:
                p = workspace_root / p
            else:
                return None
        try:
            return p.resolve()
        except OSError:
            return p

    _extract_literal_requirements = staticmethod(_extract_literal_requirements)

    def _discover_artifact_paths(
        self,
        *,
        objective: str,
        verified_facts: Dict[str, Any],
        tool_history: Sequence[Dict[str, Any]],
        blackboard: Optional[SharedBlackboard],
        workspace_root: Optional[Path],
        run_dir: Optional[Path],
        screenshot_paths: Sequence[str],
    ) -> Tuple[List[Path], Set[Path]]:
        """
        Discovers candidate output artifact paths and source-only paths (such as
        inputs to edit_image or files intentionally moved/renamed/trashed).
        Builds a transitive mutation lineage map (`superseded_paths` and `final_dest`)
        so intermediate paths in chains like A -> B -> C are never flagged as missing.
        """
        candidates: List[Path] = []
        seen: Set[Path] = set()
        source_only: Set[Path] = set()
        superseded_paths: Set[Path] = set()
        final_dest: Dict[Path, Path] = {}
        skip_screenshots: Set[Path] = set()
        for sp in screenshot_paths:
            try:
                skip_screenshots.add(Path(sp).expanduser().resolve())
            except OSError:
                pass
        run_dir_resolved = run_dir.expanduser().resolve() if run_dir is not None else None

        def _is_internal_run_file(p: Path) -> bool:
            if p in skip_screenshots:
                return True
            if run_dir_resolved is not None:
                try:
                    if p == run_dir_resolved or p.is_relative_to(run_dir_resolved):
                        return True
                except OSError:
                    pass
            return False

        def _add_candidate(raw: Any) -> None:
            p = self._resolve_candidate_path(raw, workspace_root)
            if p is None or _is_internal_run_file(p):
                return
            if _is_excluded_system_or_binary_path(p, raw, workspace_root):
                return
            if p not in seen:
                seen.add(p)
                candidates.append(p)

        def _mark_source_only(raw: Any) -> None:
            p = self._resolve_candidate_path(raw, workspace_root)
            if p is not None:
                source_only.add(p)

        def _record_mutation(src_p: Optional[Path], dst_p: Optional[Path]) -> None:
            if src_p is not None:
                superseded_paths.add(src_p)
                if dst_p is not None and dst_p != src_p:
                    final_dest[src_p] = dst_p
                    # If a later mutation moves a file back onto a previously superseded path,
                    # that path is active again.
                    superseded_paths.discard(dst_p)
            elif dst_p is not None:
                superseded_paths.discard(dst_p)

        def _resolve_lineage_terminal(start: Path) -> Path:
            cur = start
            visited: Set[Path] = set()
            while cur in final_dest and cur not in visited:
                visited.add(cur)
                nxt = final_dest[cur]
                if nxt == cur:
                    break
                cur = nxt
            return cur

        # 1. Inspect tool_history in execution order to build mutation lineage
        #    and discover produced output artifacts.
        for entry in tool_history or ():
            if not isinstance(entry, dict):
                continue
            t_name = canonicalize_tool_name(str(entry.get("tool") or ""))
            args = entry.get("args") if isinstance(entry.get("args"), dict) else {}
            out = entry.get("output") if isinstance(entry.get("output"), dict) else {}

            if t_name == "rename_file":
                raw_src = args.get("path") or args.get("src_path") or args.get("source_path")
                src_p = self._resolve_candidate_path(raw_src, workspace_root) if raw_src else None
                raw_out_dest = out.get("new_path") or out.get("dest_path") or out.get("destination") or out.get("path")
                dst_p = self._resolve_candidate_path(raw_out_dest, workspace_root) if raw_out_dest else None
                if dst_p is None and src_p is not None and args.get("new_name"):
                    new_name = Path(str(args["new_name"])).name
                    if new_name:
                        try:
                            dst_p = (src_p.parent / new_name).resolve()
                        except OSError:
                            dst_p = src_p.parent / new_name
                _record_mutation(src_p, dst_p)
                continue

            if t_name == "move_file":
                raw_src = args.get("src_path") or args.get("source_path") or args.get("path")
                src_p = self._resolve_candidate_path(raw_src, workspace_root) if raw_src else None
                raw_out_dest = out.get("dest_path") or out.get("new_path") or out.get("destination") or out.get("path")
                dst_p = self._resolve_candidate_path(raw_out_dest, workspace_root) if raw_out_dest else None
                if dst_p is None:
                    raw_dest_dir = args.get("dest_dir")
                    raw_dest_any = (
                        args.get("dest_dir_or_path")
                        or args.get("destination")
                        or args.get("dest_path")
                        or args.get("dest")
                    )
                    if raw_dest_dir:
                        dir_p = self._resolve_candidate_path(raw_dest_dir, workspace_root)
                        if dir_p is not None and src_p is not None:
                            try:
                                dst_p = (dir_p / src_p.name).resolve()
                            except OSError:
                                dst_p = dir_p / src_p.name
                        else:
                            dst_p = dir_p
                    elif raw_dest_any:
                        any_p = self._resolve_candidate_path(raw_dest_any, workspace_root)
                        if any_p is not None:
                            raw_dest_str = str(raw_dest_any).strip()
                            treat_as_dir = (
                                any_p.is_dir()
                                or raw_dest_str.endswith(("/", "\\"))
                                or (
                                    not any_p.exists()
                                    and any_p.suffix == ""
                                    and src_p is not None
                                    and src_p.suffix != ""
                                )
                            )
                            if treat_as_dir and src_p is not None:
                                try:
                                    dst_p = (any_p / src_p.name).resolve()
                                except OSError:
                                    dst_p = any_p / src_p.name
                            else:
                                dst_p = any_p
                _record_mutation(src_p, dst_p)
                continue

            if t_name == "move_to_trash":
                raw_src = args.get("path") or args.get("src_path") or args.get("source_path")
                src_p = self._resolve_candidate_path(raw_src, workspace_root) if raw_src else None
                if src_p is not None:
                    superseded_paths.add(src_p)
                if out.get("trash_path"):
                    _add_candidate(out.get("trash_path"))
                continue

            if t_name in ("edit_image", "backup_files"):
                for sk in _SOURCE_ONLY_PATH_KEYS:
                    if args.get(sk):
                        _mark_source_only(args.get(sk))
                for ok in _OUTPUT_PATH_KEYS:
                    if out.get(ok):
                        _add_candidate(out.get(ok))
                    elif args.get(ok):
                        _add_candidate(args.get(ok))
                continue

            if t_name in ("read_file", "list_files", "find_files", "find_documents", "review_document", "read_spreadsheet", "take_screenshot", "git_status"):
                # Read-only tools don't create new output artifacts by themselves
                continue

            for ok in _OUTPUT_PATH_KEYS:
                if out.get(ok):
                    _add_candidate(out.get(ok))
            for ok in ("draft_path", "output_path", "dest_path", "dest_archive", "archive_path", "path"):
                if args.get(ok) and t_name in (
                    "create_file", "write_file", "edit_file", "create_folder",
                    "create_spreadsheet", "update_spreadsheet", "create_presentation",
                    "draft_report", "take_note", "draft_email", "send_chat_message",
                ):
                    _add_candidate(args.get(ok))

        # Apply transitive mutation lineage:
        # - All superseded intermediate/source paths belong to source_only.
        # - All terminal destinations are added as verified candidates.
        source_only.update(superseded_paths)
        terminal_dests: Set[Path] = set()
        for src_p in list(final_dest.keys()):
            term_p = _resolve_lineage_terminal(src_p)
            if term_p not in superseded_paths:
                terminal_dests.add(term_p)
                _add_candidate(term_p)

        # 2. Blackboard artifacts
        if blackboard is not None:
            for art in blackboard.artifacts or ():
                _add_candidate(art)

        # 3. Verified facts
        for k in _OUTPUT_PATH_KEYS:
            if verified_facts.get(k):
                _add_candidate(verified_facts.get(k))

        # Build index of already-discovered existing/destination artifact basenames & moved-from basenames
        discovered_dest_names: Set[str] = {
            p.name for p in candidates
            if p not in source_only and p.exists()
        } | {p.name for p in terminal_dests}
        source_only_names: Set[str] = {p.name for p in source_only}

        # 4. Explicit paths or filenames in objective
        for m in re.finditer(
            r"((?<!\w)(?:/|~/)[a-zA-Z0-9_.\-/]+|[A-Za-z]:\\[^\s'\"`,;]+|\b[a-zA-Z0-9_\-]+\.(?:txt|md|html|csv|tsv|xlsx|pptx|pdf|py|png|jpg|jpeg|webp|json|tar\.gz|tgz|zip|eml|ics)\b)",
            objective or "",
            re.IGNORECASE,
        ):
            raw_tok = m.group(1).strip()
            if not raw_tok:
                continue
            is_bare_filename = ("/" not in raw_tok and "\\" not in raw_tok and "~" not in raw_tok)
            if is_bare_filename:
                # Never resolve a bare filename (e.g. 'invoice_2026.pdf') to workspace_root/name
                # as a false-missing file when a matching filename already exists at a verified
                # destination discovered from tool_history or was moved/renamed from another dir.
                if raw_tok in discovered_dest_names:
                    continue
                if raw_tok in source_only_names:
                    cand_p = self._resolve_candidate_path(raw_tok, workspace_root)
                    if cand_p is None or not cand_p.exists():
                        continue
                if workspace_root is not None:
                    resolved_in_ws = self._find_bare_filename_in_workspace(
                        raw_tok,
                        workspace_root,
                        is_internal_fn=_is_internal_run_file,
                        source_only=source_only,
                    )
                    if resolved_in_ws is not None:
                        _add_candidate(resolved_in_ws)
                        continue
            _add_candidate(raw_tok)

        filtered = [p for p in candidates if p not in source_only]
        return filtered, source_only

    @staticmethod
    def _write_verification_report(run_dir: Path, report: VerificationReport) -> Path:
        """Atomically writes secret-redacted verification_report.json to run_dir."""
        run_dir.mkdir(parents=True, exist_ok=True)
        report_path = run_dir / "verification_report.json"
        safe_data = report.to_dict()
        fd, tmp_name = tempfile.mkstemp(
            prefix=".verification_report.",
            suffix=".tmp",
            dir=str(run_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(safe_data, fh, indent=2, ensure_ascii=False, default=str)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, report_path)
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return report_path

    def verify(
        self,
        *,
        task_id: str,
        objective: str,
        domains: List[str],
        verified_facts: Dict[str, Any],
        tool_history: List[Dict[str, Any]],
        blackboard: Optional[SharedBlackboard] = None,
        workspace_root: Optional[Path] = None,
        run_dir: Optional[Path] = None,
        visual_capture_fn: Optional[Callable[[], Tuple[str, str, int, int]]] = None,
        vlm_callable: Optional[Callable[[List[Dict[str, Any]]], str]] = None,
        existing_screenshots: Optional[List[str]] = None,
        emitter: Optional[AgentEventEmitter] = None,
        ledger: Optional[RunLedger] = None,
        extra_verify_fn: Optional[Callable[[], Any]] = None,
        secret_canaries: Optional[List[str]] = None,
        final_text: str = "",
    ) -> VerificationReport:
        """
        Independently verifies task completion across visual screenshots, OS/MPRIS/audio
        state, on-disk artifacts, git/command outputs, and secret-redaction invariants.
        """
        started_t = time.time()
        clean_objective = ActionParser.strip_emojis(" ".join(str(objective or "").split())).strip()
        norm_domains = [str(d).strip().lower() for d in (domains or []) if str(d).strip()]
        facts = dict(verified_facts or {})
        history = list(tool_history or [])
        ws_root = Path(workspace_root).expanduser().resolve() if workspace_root is not None else None
        active_run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else None

        checks: List[VerificationCheck] = []
        evidence: List[VerificationEvidence] = []
        screenshot_paths: List[str] = []
        visual_observation = ""
        vlm_visual_passed: Optional[bool] = None

        for sp in existing_screenshots or ():
            if sp and str(sp) not in screenshot_paths and Path(str(sp)).is_file():
                screenshot_paths.append(str(sp))

        def _add_evidence(ev: VerificationEvidence) -> str:
            evidence.append(ev)
            return ev.label

        def _add_check(chk: VerificationCheck) -> None:
            checks.append(chk)
            if emitter is not None:
                emitter.emit_event(
                    AgentEventType.AUDIT_RESULT,
                    task_id,
                    phase=AgentPhase.AUDITING,
                    step_id="verify_final",
                    subagent_role=self.role,
                    subagent_name=self.name,
                    payload={
                        "check": chk.name,
                        "passed": chk.passed,
                        "reason": chk.detail,
                        "evidence_refs": list(chk.evidence_refs),
                    },
                )

        if emitter is not None:
            emitter.emit_event(
                AgentEventType.SUBAGENT_STARTED,
                task_id,
                phase=AgentPhase.AUDITING,
                step_id="verify_final",
                subagent_role=self.role,
                subagent_name=self.name,
                payload={"objective": clean_objective, "domains": norm_domains},
            )
            emitter.emit_event(
                AgentEventType.PHASE_CHANGED,
                task_id,
                phase=AgentPhase.AUDITING,
                step_id="verify_final",
                subagent_role=self.role,
                subagent_name=self.name,
                payload={"phase": AgentPhase.AUDITING.value},
            )
        if ledger is not None:
            ledger.append_event("verifier_started", {
                "task_id": task_id,
                "objective": clean_objective,
                "domains": norm_domains,
            })

        tools_used: List[str] = [
            canonicalize_tool_name(str(e.get("tool") or ""))
            for e in history
            if isinstance(e, dict) and e.get("tool")
        ]
        low_obj = clean_objective.lower()
        is_headless = bool(getattr(self.computer, "headless", True))
        is_chat_draft_objective = (
            any(p in low_obj for p in ("slack", "discord", "teams", "whatsapp", "chat message"))
            and any(w in low_obj for w in ("draft", "saying", "message"))
            and "email" not in low_obj
        )

        # ------------------------------------------------------------------
        # 1. Screenshot & VLM Visual Verification
        # ------------------------------------------------------------------
        should_capture_visual = bool(
            visual_capture_fn is not None
            or any(d in _VISUAL_DOMAINS for d in norm_domains)
            or bool(screenshot_paths)
            or (not is_headless and any(t in _VISUAL_APP_TOOLS for t in tools_used))
        )

        inspect_b64: Optional[str] = None
        inspect_bytes: bytes = b""
        inspect_path: Optional[str] = None
        captured_window = ""
        screenshot_ev_ref: Optional[str] = None

        if visual_capture_fn is not None:
            try:
                cap_b64, cap_win, cap_w, cap_h = visual_capture_fn()
                captured_window = str(cap_win or "")
                if cap_b64:
                    dest = (
                        active_run_dir / "verifier_screenshot.png"
                        if active_run_dir is not None
                        else Path(tempfile.gettempdir()) / f"verifier_{task_id}.png"
                    )
                    saved_p, byte_len, raw_b = self._save_b64_image(cap_b64, dest)
                    if saved_p:
                        if saved_p not in screenshot_paths:
                            screenshot_paths.append(saved_p)
                        inspect_b64 = cap_b64
                        inspect_bytes = raw_b
                        inspect_path = saved_p
                        screenshot_ev_ref = _add_evidence(VerificationEvidence(
                            kind="screenshot",
                            label="verifier_screenshot",
                            detail=(
                                f"Captured post-task screenshot ({int(cap_w)}x{int(cap_h)}, "
                                f"{byte_len} bytes, window='{captured_window or 'Unknown'}')."
                            ),
                            path=saved_p,
                            data={
                                "width": int(cap_w),
                                "height": int(cap_h),
                                "bytes": byte_len,
                                "window": captured_window,
                            },
                        ))
            except Exception as exc:
                logger.warning("Verifier visual_capture_fn error: %s", exc)
        elif should_capture_visual and not is_headless:
            try:
                dest = (
                    active_run_dir / "verifier_screenshot.png"
                    if active_run_dir is not None
                    else Path(tempfile.gettempdir()) / f"verifier_{task_id}.png"
                )
                shot = self.computer.take_screenshot(save_path=str(dest))
                cap_b64 = str((shot or {}).get("base64_image") or "")
                meta = (shot or {}).get("metadata") or {}
                cap_w = int(meta.get("scaled_width", 1024))
                cap_h = int(meta.get("scaled_height", 576))
                try:
                    win_info = self.computer.os.get_active_window()
                    if isinstance(win_info, dict):
                        captured_window = str(win_info.get("title") or "")
                except Exception:
                    pass
                if cap_b64:
                    saved_p, byte_len, raw_b = self._save_b64_image(cap_b64, dest)
                    if saved_p:
                        if saved_p not in screenshot_paths:
                            screenshot_paths.append(saved_p)
                        inspect_b64 = cap_b64
                        inspect_bytes = raw_b
                        inspect_path = saved_p
                        screenshot_ev_ref = _add_evidence(VerificationEvidence(
                            kind="screenshot",
                            label="verifier_screenshot",
                            detail=(
                                f"Captured desktop screenshot ({cap_w}x{cap_h}, "
                                f"{byte_len} bytes, window='{captured_window or 'Unknown'}')."
                            ),
                            path=saved_p,
                            data={
                                "width": cap_w,
                                "height": cap_h,
                                "bytes": byte_len,
                                "window": captured_window,
                            },
                        ))
            except Exception as exc:
                logger.warning("Verifier take_screenshot error: %s", exc)

        # Fallback to most recent existing screenshot if fresh capture was not taken
        if inspect_b64 is None and screenshot_paths:
            last_sp = Path(screenshot_paths[-1])
            if last_sp.is_file():
                try:
                    raw_b = last_sp.read_bytes()
                    inspect_bytes = raw_b
                    inspect_b64 = base64.b64encode(raw_b).decode("ascii")
                    inspect_path = str(last_sp)
                    screenshot_ev_ref = _add_evidence(VerificationEvidence(
                        kind="screenshot",
                        label="existing_screenshot",
                        detail=f"Loaded existing post-task screenshot '{last_sp.name}' ({len(raw_b)} bytes).",
                        path=str(last_sp),
                        data={"bytes": len(raw_b)},
                    ))
                except OSError:
                    pass

        if vlm_callable is not None and inspect_b64:
            mime = _detect_image_mime(inspect_bytes)
            b64_clean = inspect_b64.split(",", 1)[1].strip() if inspect_b64.startswith("data:") and "," in inspect_b64 else inspect_b64
            vlm_messages = [
                {
                    "role": "system",
                    "content": (
                        "You are Friday VerifierAgent. Inspect the screenshot objectively and return ONLY "
                        "compact JSON with keys: "
                        '{"observed_screen":"detailed description of visible window/content",'
                        '"error_detected":false,"goal_visually_satisfied":true,"reason":"concise justification"}. '
                        "Never output a bare PASS or OK."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Goal: {clean_objective}\n"
                                f"Active Window: {captured_window or 'Unknown'}\n"
                                "Describe what is visible on screen, check for error pages "
                                "(site can't be reached, DNS error, 404, blank screen), and return JSON."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64_clean}"},
                        },
                    ],
                },
            ]
            try:
                raw_vlm = vlm_callable(vlm_messages)
                v_ok, obs_screen, err_det, goal_sat, v_reason = self._parse_vlm_verdict(raw_vlm)
            except Exception as exc:
                v_ok, obs_screen, err_det, goal_sat, v_reason = (
                    False,
                    "",
                    True,
                    False,
                    f"VLM visual inspection call failed: {exc}",
                )

            vlm_visual_passed = v_ok
            visual_observation = obs_screen or v_reason
            vlm_ref = _add_evidence(VerificationEvidence(
                kind="vlm_visual_inspection",
                label="vlm_visual_inspection",
                detail=f"{v_reason} | Observed: {obs_screen}" if obs_screen else v_reason,
                path=inspect_path,
                data={
                    "observed_screen": obs_screen,
                    "error_detected": err_det,
                    "goal_visually_satisfied": goal_sat,
                    "reason": v_reason,
                },
            ))
            ev_refs = [vlm_ref] + ([screenshot_ev_ref] if screenshot_ev_ref else [])
            _add_check(VerificationCheck(
                name="visual_screenshot_verification",
                passed=v_ok,
                detail=v_reason if not obs_screen else f"{v_reason} (screen: {obs_screen[:180]})",
                evidence_refs=ev_refs,
            ))

        # ------------------------------------------------------------------
        # 2. OS Window & Audio / MPRIS Ground-Truth Verification
        # ------------------------------------------------------------------
        is_media_or_app_action = bool(
            any(t in _VISUAL_APP_TOOLS for t in tools_used)
            or any(d in ("media", "browser", "gui", "game", "video_call", "messaging") for d in norm_domains)
        )
        is_chat_draft_only_run = (
            is_chat_draft_objective
            and not any(t in _VISUAL_APP_TOOLS for t in tools_used)
            and (
                facts.get("chat_drafted") is True
                or facts.get("draft_only") is True
                or "send_chat_message" in tools_used
            )
        )
        if not is_headless and is_media_or_app_action and not is_chat_draft_only_run:
            window_hints = self._extract_expected_window_hints(clean_objective, tools_used)
            if window_hints:
                matched_windows: List[Dict[str, Any]] = []
                all_seen_wins: List[Dict[str, Any]] = []
                try:
                    for hint in window_hints:
                        wins = self.computer.os.list_windows(hint) or []
                        for w in wins:
                            if w not in all_seen_wins:
                                all_seen_wins.append(w)
                            title_low = str(w.get("title") or "").lower()
                            app_low = str(w.get("app") or "").lower()
                            if hint in title_low or hint in app_low:
                                if w not in matched_windows:
                                    matched_windows.append(w)
                except Exception as exc:
                    logger.debug("Verifier list_windows error: %s", exc)

                if not matched_windows:
                    try:
                        active_w = self.computer.os.get_active_window()
                        if isinstance(active_w, dict):
                            aw_title = str(active_w.get("title") or "")
                            if any(h in aw_title.lower() for h in window_hints):
                                matched_windows.append({"title": aw_title, "app": str(active_w.get("app") or "")})
                    except Exception:
                        pass

                titles = [str(w.get("title") or "") for w in matched_windows if w.get("title")]
                win_ev_ref = _add_evidence(VerificationEvidence(
                    kind="window_state",
                    label="os_window_state",
                    detail=(
                        f"Matched desktop window(s) for {window_hints}: {titles}"
                        if titles
                        else f"No matching desktop window found for expected hints {window_hints}."
                    ),
                    data={
                        "expected_hints": window_hints,
                        "matched_windows": matched_windows[:10],
                        "total_inspected": len(all_seen_wins),
                    },
                ))
                _add_check(VerificationCheck(
                    name="os_window_present",
                    passed=bool(matched_windows),
                    detail=(
                        f"Verified desktop window present: {', '.join(titles[:3])}"
                        if titles
                        else f"Expected desktop window matching {window_hints} was not found."
                    ),
                    evidence_refs=[win_ev_ref],
                ))

        is_audio_task = bool(
            any(t in _AUDIO_TOOLS for t in tools_used)
            or any(k in low_obj for k in ("spotify", "youtube", "podcast", "ambient", "play music", "audio", "song", "album", "track"))
        )
        if is_audio_task and (not is_headless or "audio_playing" in facts or "playback_verified" in facts):
            mpris_players: List[Dict[str, Any]] = []
            pipewire_passed: Optional[bool] = None
            pipewire_reason = ""
            if not is_headless:
                try:
                    mpris_players = list(self.computer.os.get_mpris_players() or [])
                except Exception as exc:
                    logger.debug("Verifier get_mpris_players error: %s", exc)
                try:
                    pw_rep = self.auditor.verify_audio_playback()
                    pipewire_passed = bool(pw_rep.passed)
                    pipewire_reason = str(pw_rep.reason or "")
                except Exception as exc:
                    logger.debug("Verifier verify_audio_playback error: %s", exc)

            mpris_playing = [
                p for p in mpris_players
                if str(p.get("status") or "").strip().lower() == "playing"
            ]
            audio_is_playing = bool(
                mpris_playing
                or pipewire_passed is True
                or facts.get("audio_playing") is True
                or facts.get("playback_verified") is True
                or facts.get("audio_verified") is True
            )

            audio_detail_parts: List[str] = []
            if mpris_playing:
                p0 = mpris_playing[0]
                audio_detail_parts.append(
                    f"MPRIS Playing: {p0.get('service')} (title='{p0.get('title', '')}', artist='{p0.get('artist', '')}')"
                )
            elif mpris_players:
                idle_summary = [
                    f"{p.get('service')}:{p.get('status')}" for p in mpris_players[:3]
                ]
                audio_detail_parts.append(f"MPRIS players idle/paused: {idle_summary}")
            if pipewire_reason:
                audio_detail_parts.append(f"PipeWire: {pipewire_reason}")
            if not audio_detail_parts:
                audio_detail_parts.append(
                    f"audio_playing={audio_is_playing}, playback_verified={bool(facts.get('playback_verified'))}"
                )

            audio_ev_ref = _add_evidence(VerificationEvidence(
                kind="audio_mpris",
                label="audio_mpris_state",
                detail=" | ".join(audio_detail_parts),
                data={
                    "audio_playing": audio_is_playing,
                    "mpris_players": mpris_players[:5],
                    "pipewire_passed": pipewire_passed,
                    "pipewire_reason": pipewire_reason,
                },
            ))

            # Pass if audio is actively playing, OR if this is an "open ..." navigation and VLM visually confirmed the target page with no error
            is_open_navigation = low_obj.startswith("open ") and not any(
                k in low_obj for k in ("play ", "put on ", "listen to ")
            )
            audio_check_passed = bool(audio_is_playing or (vlm_visual_passed is True and is_open_navigation))
            if audio_is_playing:
                audio_check_detail = f"Audio playback verified active: {' | '.join(audio_detail_parts)}"
            elif audio_check_passed:
                audio_check_detail = (
                    "Audio stream is idle, but VLM visual verification confirmed the requested media page "
                    "is open with no error."
                )
            else:
                audio_check_detail = (
                    f"Audio playback is NOT active ({' | '.join(audio_detail_parts)}) and visual confirmation "
                    "did not validate playback/page."
                )

            _add_check(VerificationCheck(
                name="audio_playing",
                passed=audio_check_passed,
                detail=audio_check_detail,
                evidence_refs=[audio_ev_ref],
            ))

        # ------------------------------------------------------------------
        # 3. Independent On-Disk Artifact Verification
        # ------------------------------------------------------------------
        artifact_paths, _source_only = self._discover_artifact_paths(
            objective=clean_objective,
            verified_facts=facts,
            tool_history=history,
            blackboard=blackboard,
            workspace_root=ws_root,
            run_dir=active_run_dir,
            screenshot_paths=screenshot_paths,
        )

        requested_dims = self._extract_requested_image_dims(clean_objective, history)
        literal_reqs = self._extract_literal_requirements(clean_objective)
        objective_emails = re.findall(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", clean_objective)
        expected_subject = str(literal_reqs.get("subject") or "")
        expected_body = str(literal_reqs.get("body") or "")
        expected_chat_platforms = [
            p for p in ("slack", "discord", "teams", "whatsapp")
            if p in low_obj
        ]
        ch_match = re.search(r"(#[a-zA-Z0-9_\-]+)", clean_objective)
        expected_chat_channel = ch_match.group(1).strip() if ch_match else ""
        expected_chat_msg = str(literal_reqs.get("message") or literal_reqs.get("body") or "")
        expected_commit_msg = str(literal_reqs.get("commit_message") or "")
        expected_csv_rows: List[List[str]] = list(literal_reqs.get("csv_rows") or [])
        chat_draft_files_checked: List[Path] = []
        verified_chat_draft_found = False

        for art_path in artifact_paths:
            p_name = art_path.name or str(art_path)
            p_low = p_name.lower()
            if not art_path.exists():
                ev_ref = _add_evidence(VerificationEvidence(
                    kind="file_artifact",
                    label=f"file_missing:{p_name}",
                    detail=f"Expected artifact does not exist on disk: {art_path}",
                    path=str(art_path),
                    data={"exists": False},
                ))
                _add_check(VerificationCheck(
                    name=f"file_exists:{p_name}",
                    passed=False,
                    detail=f"Artifact missing on disk: {art_path}",
                    evidence_refs=[ev_ref],
                ))
                continue

            if art_path.is_dir():
                try:
                    entries = [child.name for child in sorted(art_path.iterdir())]
                except OSError:
                    entries = []
                ev_ref = _add_evidence(VerificationEvidence(
                    kind="file_artifact",
                    label=f"dir:{p_name}",
                    detail=f"Verified directory exists at {art_path} ({len(entries)} entries).",
                    path=str(art_path),
                    data={"is_dir": True, "entry_count": len(entries), "sample_entries": entries[:15]},
                ))
                _add_check(VerificationCheck(
                    name=f"dir_exists:{p_name}",
                    passed=True,
                    detail=f"Directory exists on disk with {len(entries)} item(s): {art_path}",
                    evidence_refs=[ev_ref],
                ))
                continue

            # Regular file existence & size
            try:
                file_size = art_path.stat().st_size
            except OSError:
                file_size = 0

            excerpt = ""
            if art_path.suffix.lower() not in _IMAGE_EXTS and not p_low.endswith(_ARCHIVE_EXTS):
                try:
                    with art_path.open("rb") as fh:
                        raw_head = fh.read(1024)
                    if b"\x00" in raw_head or raw_head.startswith(
                        (b"\x7fELF", b"\x89PNG", b"\xff\xd8\xff", b"PK\x03\x04", b"\x1f\x8b")
                    ):
                        excerpt = "(binary file)"
                    else:
                        raw_txt = raw_head.decode("utf-8", errors="replace")
                        excerpt = str(redact_secrets(raw_txt[:240])).strip()
                except OSError:
                    excerpt = ""

            file_ev_ref = _add_evidence(VerificationEvidence(
                kind="file_artifact",
                label=f"file:{p_name}",
                detail=f"Verified file '{p_name}' exists on disk ({file_size} bytes).",
                path=str(art_path),
                data={"exists": True, "size_bytes": file_size, "excerpt": excerpt},
            ))
            _add_check(VerificationCheck(
                name=f"file_exists:{p_name}",
                passed=file_size > 0,
                detail=(
                    f"File '{p_name}' exists and is non-empty ({file_size} bytes)."
                    if file_size > 0
                    else f"File '{p_name}' exists but is empty (0 bytes)."
                ),
                evidence_refs=[file_ev_ref],
            ))

            # 3a. Email Draft (.eml)
            if art_path.suffix.lower() == ".eml":
                try:
                    msg = email.message_from_bytes(art_path.read_bytes())
                    hdr_to = str(msg.get("To") or "").strip()
                    hdr_subj = str(msg.get("Subject") or "").strip()
                    body_text = ""
                    if msg.is_multipart():
                        for part in msg.walk():
                            if part.get_content_type() == "text/plain":
                                payload_b = part.get_payload(decode=True)
                                if payload_b:
                                    body_text = payload_b.decode("utf-8", errors="replace").strip()
                                    break
                    else:
                        payload_b = msg.get_payload(decode=True)
                        if isinstance(payload_b, bytes):
                            body_text = payload_b.decode("utf-8", errors="replace").strip()
                        else:
                            body_text = str(msg.get_payload() or "").strip()

                    issues: List[str] = []
                    if "draft" in low_obj and "send" not in low_obj and facts.get("sent") is True:
                        issues.append("Draft-only email task unexpectedly reported sent=True")
                    if objective_emails and not any(addr.lower() in hdr_to.lower() for addr in objective_emails):
                        issues.append(f"Header To='{hdr_to}' does not match expected recipient(s) {objective_emails}")
                    if expected_subject and expected_subject.lower() not in hdr_subj.lower():
                        issues.append(f"Header Subject='{hdr_subj}' does not contain '{expected_subject}'")
                    if expected_body and not _text_matches_literal(body_text, expected_body, min_overlap=0.85):
                        exp_excerpt = str(redact_secrets(" ".join(expected_body.split())[:100]))
                        got_excerpt = str(redact_secrets(" ".join(body_text.split())[:100]))
                        issues.append(
                            f"Email draft body mismatch: expected '{exp_excerpt}', got '{got_excerpt}'"
                        )

                    eml_ev_ref = _add_evidence(VerificationEvidence(
                        kind="email_draft",
                        label=f"email_draft:{p_name}",
                        detail=f"Parsed EML draft To='{hdr_to}', Subject='{hdr_subj}', body={len(body_text)} chars.",
                        path=str(art_path),
                        data={
                            "to": hdr_to,
                            "subject": hdr_subj,
                            "body_excerpt": body_text[:200],
                            "sent": bool(facts.get("sent", False)),
                        },
                    ))
                    _add_check(VerificationCheck(
                        name=f"email_draft:{p_name}",
                        passed=not issues,
                        detail=(
                            f"Email draft verified (To='{hdr_to}', Subject='{hdr_subj}', not sent)."
                            if not issues
                            else "; ".join(issues)
                        ),
                        evidence_refs=[eml_ev_ref],
                    ))
                except Exception as exc:
                    _add_check(VerificationCheck(
                        name=f"email_draft:{p_name}",
                        passed=False,
                        detail=f"Failed to parse EML draft '{p_name}': {exc}",
                        evidence_refs=[file_ev_ref],
                    ))

            # 3b. Chat Draft (.json)
            elif art_path.suffix.lower() == ".json":
                try:
                    jdata = json.loads(art_path.read_text(encoding="utf-8"))
                    if isinstance(jdata, dict) and (
                        "message" in jdata
                        and ("channel_or_contact" in jdata or "channel" in jdata or "platform" in jdata)
                    ):
                        chat_draft_files_checked.append(art_path)
                        is_draft_task = (
                            "draft" in low_obj
                            or "without sending" in low_obj
                            or facts.get("draft_only") is True
                            or facts.get("chat_drafted") is True
                        )
                        sent_flag = jdata.get("sent")
                        plat_val = str(jdata.get("platform") or "").strip().lower()
                        target_val = str(jdata.get("channel_or_contact") or jdata.get("channel") or "").strip()
                        msg_val = str(jdata.get("message") or "").strip()
                        issues = []
                        if is_draft_task and sent_flag is not False:
                            issues.append(f"Expected chat draft sent=False, got sent={sent_flag!r}")
                        if is_draft_task and facts.get("chat_drafted") is False:
                            issues.append("Verified facts reported chat_drafted=False for a draft-only objective")
                        if not msg_val:
                            issues.append("Chat draft message is empty")
                        if expected_chat_platforms and plat_val and plat_val not in expected_chat_platforms:
                            issues.append(
                                f"Chat draft platform='{plat_val}' does not match expected {expected_chat_platforms}"
                            )
                        if expected_chat_channel:
                            exp_ch_norm = expected_chat_channel.lstrip("#").lower()
                            got_ch_norm = target_val.lstrip("#").lower()
                            if exp_ch_norm and exp_ch_norm not in got_ch_norm:
                                issues.append(
                                    f"Chat draft target='{target_val}' does not match expected channel '{expected_chat_channel}'"
                                )
                        if expected_chat_msg and not _text_matches_literal(msg_val, expected_chat_msg, min_overlap=0.85):
                            exp_excerpt = str(redact_secrets(" ".join(expected_chat_msg.split())[:100]))
                            got_excerpt = str(redact_secrets(" ".join(msg_val.split())[:100]))
                            issues.append(
                                f"Chat draft message mismatch: expected '{exp_excerpt}', got '{got_excerpt}'"
                            )
                        if not issues:
                            verified_chat_draft_found = True
                        chat_ev_ref = _add_evidence(VerificationEvidence(
                            kind="chat_draft",
                            label=f"chat_draft:{p_name}",
                            detail=(
                                f"Parsed chat draft platform='{jdata.get('platform', '')}', "
                                f"target='{target_val}', "
                                f"sent={sent_flag}."
                            ),
                            path=str(art_path),
                            data={
                                "platform": jdata.get("platform"),
                                "target": target_val,
                                "sent": sent_flag,
                                "message_excerpt": msg_val[:160],
                            },
                        ))
                        _add_check(VerificationCheck(
                            name=f"chat_draft:{p_name}",
                            passed=not issues,
                            detail=(
                                f"Chat draft verified on disk (sent={sent_flag}, message length={len(msg_val)})."
                                if not issues
                                else "; ".join(issues)
                            ),
                            evidence_refs=[chat_ev_ref],
                        ))
                except Exception:
                    pass

            # 3c. CSV / Spreadsheet (.csv)
            elif art_path.suffix.lower() == ".csv":
                try:
                    with art_path.open("r", encoding="utf-8", newline="") as fh:
                        rows = [r for r in csv.reader(fh) if any(cell.strip() for cell in r)]
                    headers = rows[0] if rows else []
                    last_row = rows[-1] if rows else []
                    issues = []
                    if len(rows) < 2:
                        issues.append(f"CSV '{p_name}' has fewer than 2 rows ({len(rows)}).")
                    if any(k in low_obj for k in ("total", "sum")):
                        has_total = any(
                            any("total" in str(cell).lower() or "sum" in str(cell).lower() for cell in r)
                            for r in rows[1:]
                        )
                        if not has_total:
                            issues.append(f"CSV '{p_name}' is missing requested Total/Sum row.")
                    for req_row in expected_csv_rows:
                        if not any(_csv_row_matches(r, req_row) for r in rows):
                            issues.append(f"CSV '{p_name}' is missing requested row {req_row}.")
                    csv_ev_ref = _add_evidence(VerificationEvidence(
                        kind="csv_data",
                        label=f"csv_data:{p_name}",
                        detail=f"Parsed CSV '{p_name}': {len(rows)} rows, headers={headers}, last_row={last_row}.",
                        path=str(art_path),
                        data={
                            "row_count": len(rows),
                            "headers": headers,
                            "last_row": last_row,
                        },
                    ))
                    _add_check(VerificationCheck(
                        name=f"csv_data:{p_name}",
                        passed=not issues,
                        detail=(
                            f"CSV '{p_name}' verified ({len(rows)} rows, last_row={last_row})."
                            if not issues
                            else "; ".join(issues)
                        ),
                        evidence_refs=[csv_ev_ref],
                    ))
                except Exception as exc:
                    _add_check(VerificationCheck(
                        name=f"csv_data:{p_name}",
                        passed=False,
                        detail=f"Failed to read CSV '{p_name}': {exc}",
                        evidence_refs=[file_ev_ref],
                    ))

            # 3d. Image Metadata (.png/.jpg/.webp)
            elif art_path.suffix.lower() in _IMAGE_EXTS:
                if Image is not None:
                    try:
                        with Image.open(art_path) as im:
                            img_w, img_h = im.size
                            img_fmt = str(im.format or art_path.suffix.lstrip(".").upper())
                            img_mode = str(im.mode)
                        dims_ok = True
                        dim_msg = f"Image '{p_name}' verified: {img_w}x{img_h} ({img_fmt}, {img_mode})."
                        if requested_dims is not None:
                            req_w, req_h = requested_dims
                            if (img_w, img_h) != (req_w, req_h):
                                dims_ok = False
                                dim_msg = (
                                    f"Image '{p_name}' dimensions mismatch: actual {img_w}x{img_h}, "
                                    f"expected {req_w}x{req_h}."
                                )
                        img_ev_ref = _add_evidence(VerificationEvidence(
                            kind="image_metadata",
                            label=f"image:{p_name}",
                            detail=dim_msg,
                            path=str(art_path),
                            data={
                                "width": img_w,
                                "height": img_h,
                                "format": img_fmt,
                                "mode": img_mode,
                                "expected_dims": list(requested_dims) if requested_dims else None,
                            },
                        ))
                        _add_check(VerificationCheck(
                            name=f"image_metadata:{p_name}",
                            passed=dims_ok,
                            detail=dim_msg,
                            evidence_refs=[img_ev_ref],
                        ))
                    except Exception as exc:
                        _add_check(VerificationCheck(
                            name=f"image_metadata:{p_name}",
                            passed=False,
                            detail=f"Failed to inspect image '{p_name}': {exc}",
                            evidence_refs=[file_ev_ref],
                        ))

            # 3e. Archive Contents (.tar.gz/.tgz/.tar/.zip)
            elif p_low.endswith(_ARCHIVE_EXTS):
                try:
                    if p_low.endswith(".zip"):
                        with zipfile.ZipFile(art_path, "r") as zf:
                            members = list(zf.namelist())
                    else:
                        with tarfile.open(art_path, "r:*") as tf:
                            members = list(tf.getnames())
                    arch_ev_ref = _add_evidence(VerificationEvidence(
                        kind="archive_contents",
                        label=f"archive:{p_name}",
                        detail=f"Verified archive '{p_name}' contains {len(members)} member(s): {members[:8]}.",
                        path=str(art_path),
                        data={"member_count": len(members), "members": members[:25]},
                    ))
                    _add_check(VerificationCheck(
                        name=f"archive_contents:{p_name}",
                        passed=len(members) >= 1,
                        detail=(
                            f"Archive '{p_name}' opened cleanly with {len(members)} member(s)."
                            if len(members) >= 1
                            else f"Archive '{p_name}' is empty (0 members)."
                        ),
                        evidence_refs=[arch_ev_ref],
                    ))
                except Exception as exc:
                    _add_check(VerificationCheck(
                        name=f"archive_contents:{p_name}",
                        passed=False,
                        detail=f"Archive '{p_name}' is corrupt or unreadable: {exc}",
                        evidence_refs=[file_ev_ref],
                    ))

        # ------------------------------------------------------------------
        # 3f. Dedicated Chat-Draft Intent Check
        # ------------------------------------------------------------------
        is_approved_live_chat_send = (
            facts.get("chat_sent") is True
            and "draft" not in low_obj
            and "without sending" not in low_obj
        )
        if is_chat_draft_objective and not is_approved_live_chat_send and not verified_chat_draft_found:
            if not chat_draft_files_checked:
                channel_launch_tools = {
                    "open_slack",
                    "open_discord",
                    "open_teams",
                    "open_whatsapp",
                    "open_communication_channel",
                }
                only_channel_launch = (
                    any(t in channel_launch_tools for t in tools_used)
                    and "send_chat_message" not in tools_used
                )
                missing_detail = (
                    "Objective requested a chat message draft, but no chat draft file was saved on disk "
                    "(only channel launch occurred)."
                    if only_channel_launch
                    else "Objective requested a chat message draft, but no chat draft file was saved on disk."
                )
                missing_ev_ref = _add_evidence(VerificationEvidence(
                    kind="chat_draft",
                    label="chat_draft_missing",
                    detail=missing_detail,
                    data={
                        "chat_drafted": bool(facts.get("chat_drafted")),
                        "draft_path": facts.get("draft_path"),
                        "tools_used": list(tools_used),
                    },
                ))
                _add_check(VerificationCheck(
                    name="chat_draft_required",
                    passed=False,
                    detail=missing_detail,
                    evidence_refs=[missing_ev_ref],
                ))

        # ------------------------------------------------------------------
        # 4. Independent Git Repository Verification
        # ------------------------------------------------------------------
        ran_git = any(t in ("git_commit", "git_status", "git_push") for t in tools_used)
        if ran_git or facts.get("commit_hash") or facts.get("repo_path"):
            repo_cand: Optional[Path] = None
            for entry in reversed(history):
                if not isinstance(entry, dict):
                    continue
                if canonicalize_tool_name(str(entry.get("tool") or "")) in ("git_commit", "git_status", "git_push"):
                    args = entry.get("args") or {}
                    out = entry.get("output") or {}
                    rp = (out.get("repo_path") if isinstance(out, dict) else None) or args.get("repo_path")
                    if rp:
                        repo_cand = self._resolve_candidate_path(rp, ws_root)
                        if repo_cand:
                            break
            if repo_cand is None and facts.get("repo_path"):
                repo_cand = self._resolve_candidate_path(facts.get("repo_path"), ws_root)
            if repo_cand is None and ws_root is not None and (ws_root / ".git").exists():
                repo_cand = ws_root

            if repo_cand is not None and repo_cand.exists():
                try:
                    log_res = subprocess.run(
                        ["git", "-C", str(repo_cand), "log", "-1", "--pretty=%s"],
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                    )
                    stat_res = subprocess.run(
                        ["git", "-C", str(repo_cand), "status", "--porcelain"],
                        capture_output=True,
                        text=True,
                        timeout=5.0,
                    )
                    last_subj = (log_res.stdout or "").strip()
                    porcelain = (stat_res.stdout or "").strip()
                    is_clean = not bool(porcelain)
                    did_commit = "git_commit" in tools_used
                    git_ok = (log_res.returncode == 0 and stat_res.returncode == 0)
                    git_issues: List[str] = []
                    if did_commit and (not last_subj or not is_clean):
                        git_ok = False
                        if not last_subj:
                            git_issues.append("missing commit subject")
                        if not is_clean:
                            git_issues.append("working tree is dirty")
                    if expected_commit_msg and not _text_matches_literal(last_subj, expected_commit_msg, min_overlap=0.85):
                        git_ok = False
                        exp_cm = str(redact_secrets(" ".join(expected_commit_msg.split())[:100]))
                        got_cm = str(redact_secrets(" ".join(last_subj.split())[:100]))
                        git_issues.append(
                            f"Git commit message mismatch: expected '{exp_cm}', got '{got_cm}'"
                        )
                    git_ev_ref = _add_evidence(VerificationEvidence(
                        kind="git_repo",
                        label="git_repo_state",
                        detail=(
                            f"Git repo {repo_cand}: latest commit='{last_subj}', "
                            f"working_tree={'clean' if is_clean else 'dirty'}"
                        ),
                        path=str(repo_cand),
                        data={
                            "last_commit_subject": last_subj,
                            "clean": is_clean,
                            "porcelain": porcelain[:300],
                            "log_rc": log_res.returncode,
                        },
                    ))
                    _add_check(VerificationCheck(
                        name="git_repo_verification",
                        passed=git_ok,
                        detail=(
                            f"Git repository verified at {repo_cand} (commit='{last_subj}', clean={is_clean})."
                            if git_ok
                            else (
                                "; ".join(git_issues)
                                if git_issues
                                else f"Git verification failed at {repo_cand} (commit='{last_subj}', clean={is_clean}, rc={log_res.returncode})."
                            )
                        ),
                        evidence_refs=[git_ev_ref],
                    ))
                except Exception as exc:
                    _add_check(VerificationCheck(
                        name="git_repo_verification",
                        passed=False,
                        detail=f"Git inspection failed for {repo_cand}: {exc}",
                        evidence_refs=[],
                    ))

        # ------------------------------------------------------------------
        # 5. Command / Pytest Execution Verification
        # ------------------------------------------------------------------
        cmd_entries = [
            e for e in history
            if isinstance(e, dict)
            and canonicalize_tool_name(str(e.get("tool") or "")) in ("bash", "run_command")
        ]
        if cmd_entries:
            last_cmd = cmd_entries[-1]
            cmd_args = last_cmd.get("args") if isinstance(last_cmd.get("args"), dict) else {}
            cmd_out = last_cmd.get("output") if isinstance(last_cmd.get("output"), dict) else {}
            cmd_str = str(cmd_args.get("command") or cmd_args.get("cmd") or "").strip()
            rc = cmd_out.get("exit_code", cmd_out.get("returncode", 0 if last_cmd.get("success") else 1))
            stdout_excerpt = str(redact_secrets(str(cmd_out.get("stdout") or "")[:240])).strip()
            cmd_ok = (rc == 0) and (last_cmd.get("success") is not False)
            cmd_ev_ref = _add_evidence(VerificationEvidence(
                kind="command_result",
                label="command_result",
                detail=f"Command '{cmd_str[:80]}' exited with code {rc}. Output: {stdout_excerpt[:140]}",
                data={"command": cmd_str[:120], "exit_code": rc, "stdout_excerpt": stdout_excerpt},
            ))
            _add_check(VerificationCheck(
                name="command_execution_verified",
                passed=cmd_ok,
                detail=(
                    f"Command '{cmd_str[:80]}' succeeded with exit_code=0."
                    if cmd_ok
                    else f"Command '{cmd_str[:80]}' failed with exit_code={rc}."
                ),
                evidence_refs=[cmd_ev_ref],
            ))

        # ------------------------------------------------------------------
        # 6. Secret Redaction Audit
        # ------------------------------------------------------------------
        bb_serialized = ""
        if blackboard is not None:
            try:
                bb_serialized = json.dumps(blackboard.to_dict(), ensure_ascii=False, default=str)
            except Exception:
                bb_serialized = ""

        canaries = [str(c) for c in (secret_canaries or []) if str(c).strip()]
        leak_findings: List[str] = []
        for idx, canary in enumerate(canaries, start=1):
            if canary in (final_text or ""):
                leak_findings.append(f"Secret canary #{idx} leaked in final_text")
            if bb_serialized and canary in bb_serialized:
                leak_findings.append(f"Secret canary #{idx} leaked in SharedBlackboard")

        for pat_name, pat in _RAW_SECRET_PATTERNS:
            if pat.search(final_text or ""):
                leak_findings.append(f"Raw secret pattern ({pat_name}) detected in final_text")

        should_record_redaction = bool(
            canaries
            or leak_findings
            or any(d in ("passwords", "banking", "daily_ops") for d in norm_domains)
            or any(t in ("lookup_password_entry", "login_account", "pay_bill", "checkout_order") for t in tools_used)
        )
        if should_record_redaction:
            red_ev_ref = _add_evidence(VerificationEvidence(
                kind="redaction_audit",
                label="secret_redaction_audit",
                detail=(
                    f"Scanned final_text and SharedBlackboard against {len(canaries)} canary secret(s) "
                    f"and {len(_RAW_SECRET_PATTERNS)} secret patterns: "
                    + ("0 leaks found." if not leak_findings else "; ".join(leak_findings))
                ),
                data={"canaries_checked": len(canaries), "leaks_found": len(leak_findings)},
            ))
            _add_check(VerificationCheck(
                name="secret_redaction_audit",
                passed=not leak_findings,
                detail=(
                    f"Secret redaction audit passed ({len(canaries)} canaries checked, 0 leaks)."
                    if not leak_findings
                    else f"Secret redaction audit FAILED: {'; '.join(leak_findings)}."
                ),
                evidence_refs=[red_ev_ref],
            ))

        # ------------------------------------------------------------------
        # 7. Custom External Verifier Callback (if provided)
        # ------------------------------------------------------------------
        if extra_verify_fn is not None:
            try:
                raw_extra = extra_verify_fn()
                if isinstance(raw_extra, tuple):
                    ex_ok = bool(raw_extra[0]) if raw_extra else False
                    ex_detail = str(raw_extra[1]) if len(raw_extra) > 1 else ""
                elif isinstance(raw_extra, dict):
                    ex_ok = bool(raw_extra.get("passed", raw_extra.get("success", False)))
                    ex_detail = str(raw_extra.get("reason") or raw_extra.get("detail") or raw_extra.get("error") or "")
                else:
                    ex_ok = bool(raw_extra)
                    ex_detail = ""
                if not ex_detail or _is_bare_pass(ex_detail):
                    ex_detail = (
                        "Custom verification callback confirmed task invariants."
                        if ex_ok
                        else "Custom verification callback reported failure."
                    )
            except Exception as exc:
                ex_ok = False
                ex_detail = f"Custom verification callback raised error: {exc}"

            ex_ev_ref = _add_evidence(VerificationEvidence(
                kind="tool_fact",
                label="extra_verify_fn",
                detail=ex_detail,
                data={"passed": ex_ok},
            ))
            _add_check(VerificationCheck(
                name="custom_verifier_callback",
                passed=ex_ok,
                detail=ex_detail,
                evidence_refs=[ex_ev_ref],
            ))

        # ------------------------------------------------------------------
        # 8. Structured Tool-Fact Verification (for non-file workflows when no other domain check ran)
        # ------------------------------------------------------------------
        if not checks and history:
            def _entry_succeeded(entry: Dict[str, Any]) -> bool:
                if entry.get("ok") is False or entry.get("success") is False:
                    return False
                if entry.get("audit_passed") is False:
                    return False
                return True

            tool_entries = [
                e for e in history
                if isinstance(e, dict) and e.get("tool")
            ]
            successful_tools = [
                e for e in tool_entries
                if _entry_succeeded(e)
            ]
            if tool_entries:
                last_t = successful_tools[-1] if successful_tools else tool_entries[-1]
                tool_succeeded = _entry_succeeded(last_t)
                t_name = canonicalize_tool_name(str(last_t.get("tool") or ""))

                raw_out_summary = str(redact_secrets(str(last_t.get("output_summary") or ""))).strip()[:200]
                raw_message = str(redact_secrets(str(last_t.get("message") or ""))).strip()[:200]
                raw_audit_reason = str(redact_secrets(str(last_t.get("audit_reason") or ""))).strip()[:200]

                structured_fields: Dict[str, Any] = {}
                text_candidates: List[str] = [raw_out_summary, raw_message]

                def _ingest_payload(payload: Any) -> None:
                    if isinstance(payload, dict):
                        extracted = _extract_structured_payload_fields(payload)
                        for ek, ev in extracted.items():
                            if ek not in structured_fields:
                                structured_fields[ek] = ev
                        for txt_k in ("summary", "message", "detail", "reason"):
                            val = payload.get(txt_k)
                            if isinstance(val, str):
                                cleaned_v = str(redact_secrets(val)).strip()[:200]
                                if cleaned_v:
                                    text_candidates.append(cleaned_v)
                    elif payload is not None and not isinstance(payload, bool):
                        cleaned_s = str(redact_secrets(str(payload))).strip()[:200]
                        if cleaned_s:
                            text_candidates.append(cleaned_s)

                _ingest_payload(last_t.get("output"))
                _ingest_payload(last_t.get("result"))

                # Inspect SharedBlackboard step output and concrete facts if available
                if blackboard is not None and isinstance(getattr(blackboard, "facts", None), dict):
                    bb_facts = blackboard.facts
                    step_id = str(last_t.get("step_id") or "").strip()
                    if step_id and f"{step_id}_output" in bb_facts:
                        _ingest_payload(bb_facts.get(f"{step_id}_output"))
                    else:
                        for bk, bv in bb_facts.items():
                            if str(bk).endswith("_output"):
                                _ingest_payload(bv)

                text_candidates.append(raw_audit_reason)

                concrete_facts: Dict[str, Any] = _extract_structured_payload_fields(facts)
                if blackboard is not None and isinstance(getattr(blackboard, "facts", None), dict):
                    for bk, bv in _extract_structured_payload_fields(blackboard.facts).items():
                        if not str(bk).endswith("_output") and bk not in concrete_facts:
                            concrete_facts[bk] = bv

                out_from_output = ""
                if structured_fields:
                    out_from_output = str(
                        redact_secrets(
                            structured_fields.get("summary")
                            or structured_fields.get("message")
                            or json.dumps(structured_fields, default=str)
                        )
                    ).strip()[:200]

                informative_candidates = [
                    s for s in text_candidates
                    if s and not _is_bare_pass(s)
                ]
                primary_summary = informative_candidates[0] if informative_candidates else ""

                detail_parts: List[str] = []
                if primary_summary:
                    detail_parts.append(primary_summary)
                if raw_audit_reason and not _is_bare_pass(raw_audit_reason) and raw_audit_reason not in primary_summary:
                    detail_parts.append(f"audit: {raw_audit_reason}")
                if structured_fields:
                    struct_kv = ", ".join(
                        f"{k}={v}" for k, v in list(structured_fields.items())[:8]
                    )
                    if struct_kv not in primary_summary:
                        detail_parts.append(f"output: {struct_kv}")
                if concrete_facts:
                    facts_kv = ", ".join(
                        f"{k}={v}" for k, v in list(concrete_facts.items())[:8]
                    )
                    detail_parts.append(f"facts: {facts_kv}")

                combined_summary = " | ".join(detail_parts).strip()
                has_concrete_output = bool(
                    tool_succeeded and (primary_summary or structured_fields or concrete_facts)
                )

                ev_data: Dict[str, Any] = {
                    "tool": t_name,
                    "tool_count": len(successful_tools),
                    "success": tool_succeeded,
                }
                if raw_out_summary:
                    ev_data["output_summary"] = raw_out_summary
                if out_from_output and out_from_output != raw_out_summary:
                    ev_data["output"] = out_from_output
                if structured_fields:
                    ev_data["structured_fields"] = structured_fields
                if raw_audit_reason:
                    ev_data["audit_reason"] = raw_audit_reason
                if concrete_facts:
                    ev_data["verified_facts"] = concrete_facts

                tf_ev_ref = _add_evidence(VerificationEvidence(
                    kind="tool_fact",
                    label=f"tool_fact:{t_name}",
                    detail=(
                        f"Verified tool '{t_name}' outcome: {combined_summary[:260]}"
                        if has_concrete_output
                        else (
                            f"Tool '{t_name}' failed verification ({combined_summary[:200]})."
                            if combined_summary
                            else f"Tool '{t_name}' produced no output summary, audit reason, or verified facts."
                        )
                    ),
                    data=ev_data,
                ))
                _add_check(VerificationCheck(
                    name=f"tool_fact:{t_name}",
                    passed=has_concrete_output,
                    detail=(
                        f"Verified structured output from '{t_name}': {combined_summary[:180]}"
                        if has_concrete_output
                        else (
                            f"Tool '{t_name}' reported failure: {combined_summary[:180]}"
                            if not tool_succeeded and combined_summary
                            else f"Tool '{t_name}' produced empty/uninformative output."
                        )
                    ),
                    evidence_refs=[tf_ev_ref],
                ))

        # ------------------------------------------------------------------
        # Final Verdict (Non-Empty Evidence Invariant, Never Bare "PASS")
        # ------------------------------------------------------------------
        duration_s = max(0.0, time.time() - started_t)
        passed_count = sum(1 for c in checks if c.passed)
        total_checks = len(checks)
        failed_checks = [c for c in checks if not c.passed]

        if total_checks == 0 or len(evidence) == 0:
            passed = False
            verdict = "insufficient_evidence"
            summary = (
                f"VerifierAgent found insufficient independent evidence to verify '{clean_objective}' "
                f"({total_checks} checks, {len(evidence)} evidence items)."
            )
        elif not failed_checks:
            passed = True
            verdict = "verified"
            ev_kinds = sorted({e.kind for e in evidence})
            parts = [
                f"VerifierAgent verified completion ({passed_count}/{total_checks} checks passed; "
                f"evidence: {', '.join(ev_kinds)})"
            ]
            if screenshot_paths:
                parts.append(f"screenshots: {', '.join(Path(p).name for p in screenshot_paths[-2:])}")
            if visual_observation:
                parts.append(f"visual: {visual_observation[:160]}")
            summary = ". ".join(parts) + "."
        else:
            passed = False
            verdict = "failed"
            ev_kinds = sorted({e.kind for e in evidence})
            fail_notes = "; ".join(f"{c.name}: {c.detail}" for c in failed_checks[:3])
            summary = (
                f"VerifierAgent rejected completion ({passed_count}/{total_checks} checks passed; "
                f"failed: {fail_notes}; evidence: {', '.join(ev_kinds)})."
            )

        report = VerificationReport(
            task_id=task_id,
            objective=clean_objective,
            subagent_role=self.role,
            subagent_name=self.name,
            passed=passed,
            verdict=verdict,
            summary=summary,
            checks=checks,
            evidence=evidence,
            screenshot_paths=screenshot_paths,
            visual_observation=visual_observation,
            duration_s=duration_s,
        )

        if active_run_dir is not None:
            try:
                self._write_verification_report(active_run_dir, report)
            except Exception as exc:
                logger.warning("Failed writing verification_report.json: %s", exc)

        if ledger is not None:
            ledger.append_event("verifier_finished", report.to_dict())

        if emitter is not None:
            emitter.emit_event(
                AgentEventType.SUBAGENT_FINISHED,
                task_id,
                phase=AgentPhase.AUDITING,
                step_id="verify_final",
                subagent_role=self.role,
                subagent_name=self.name,
                payload={
                    "status": "done" if passed else "failed",
                    "passed": passed,
                    "verdict": verdict,
                    "summary": report.summary,
                    "checks_passed": passed_count,
                    "checks_total": total_checks,
                    "screenshot_paths": list(screenshot_paths),
                    "duration_s": round(duration_s, 4),
                },
            )

        return report

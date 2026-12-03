"""
Friday Harness - Task Planner & Bounded Recovery Replanner
==========================================================
Decomposes user goals into typed, ordered PlanSteps assigned to domain-scoped
specialist subagents (SubAgentRegistry). Supports:
- Compact low-token LLM JSON planning for LFM3-Omni-2B.
- Hybrid & deterministic multi-clause cross-domain decomposition (quote-safe).
- Bounded failure recovery replanning (at most once per failed root step).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .action_parser import ActionParser
from .playback import PlaybackTarget
from .prompt_builder import EnvironmentSnapshot, HermesPromptBuilder, TaskContract
from .role_prompts import load_role_prompt
from .safety import redact_secrets
from .subagents import SharedBlackboard, SubAgentRegistry, SubAgentSpec, canonicalize_tool_name, invoke_inference

try:
    from .grammars import PLANNER_JSON_SCHEMA as _GRAMMAR_PLANNER_JSON_SCHEMA  # type: ignore[import-not-found]
    from .grammars import build_planner_json_schema as _GRAMMAR_BUILD_PLANNER_JSON_SCHEMA  # type: ignore[import-not-found]
except Exception:
    _GRAMMAR_PLANNER_JSON_SCHEMA = None
    _GRAMMAR_BUILD_PLANNER_JSON_SCHEMA = None

logger = logging.getLogger("FridayPlanner")


def _build_fallback_planner_json_schema(
    roles: Sequence[str],
    *,
    min_items: int = 1,
    max_items: int = 6,
) -> Dict[str, Any]:
    """Builds a strict JSON Schema constraining planner output to valid role enums."""
    role_enum = list(dict.fromkeys(str(r).strip() for r in roles if str(r).strip())) or [
        "workspace",
        "web",
        "personal",
        "media",
        "gui",
    ]
    return {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "minItems": max(0, int(min_items)),
                "maxItems": max(1, int(max_items)),
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "description": {"type": "string"},
                        "role": {"type": "string", "enum": role_enum},
                        "verification": {"type": "string"},
                    },
                    "required": ["title", "description", "role"],
                },
            }
        },
        "required": ["steps"],
    }


PLANNER_JSON_SCHEMA: Dict[str, Any] = (
    _GRAMMAR_PLANNER_JSON_SCHEMA
    if isinstance(_GRAMMAR_PLANNER_JSON_SCHEMA, dict)
    else _build_fallback_planner_json_schema(("workspace", "web", "personal", "media", "gui"), min_items=1, max_items=6)
)

_ACTION_LEAD_VERBS = frozenset({
    "check",
    "read",
    "list",
    "find",
    "locate",
    "search",
    "lookup",
    "look",
    "create",
    "make",
    "write",
    "draft",
    "compose",
    "edit",
    "modify",
    "update",
    "upgrade",
    "append",
    "rename",
    "move",
    "copy",
    "delete",
    "remove",
    "trash",
    "empty",
    "clean",
    "clear",
    "organize",
    "sort",
    "add",
    "schedule",
    "book",
    "set",
    "start",
    "complete",
    "tick",
    "mark",
    "finish",
    "take",
    "save",
    "review",
    "inspect",
    "open",
    "launch",
    "play",
    "pause",
    "verify",
    "run",
    "execute",
    "test",
    "fix",
    "debug",
    "patch",
    "commit",
    "push",
    "install",
    "download",
    "backup",
    "resize",
    "crop",
    "annotate",
    "send",
    "join",
    "login",
    "log",
    "compare",
    "checkout",
    "pay",
    "summarize",
    "click",
    "type",
    "press",
    "wait",
})

_NON_SPLIT_ARG_LEADS = frozenset({
    "body",
    "subject",
    "cc",
    "bcc",
    "recipient",
    "recipients",
    "attachment",
    "attachments",
    "message",
    "content",
    "title",
    "date",
    "time",
    "duration",
    "width",
    "height",
    "format",
    "quality",
    "size",
    "color",
    "label",
    "priority",
    "notes",
    "description",
    "headers",
    "rows",
    "columns",
    "column",
    "summing",
    "sum",
    "total",
    "totaling",
    "totalling",
    "appending",
    "append",
    "calculating",
    "counting",
    "filtering",
    "sorting",
    "grouping",
    "merging",
    "averaging",
    "updating",
    "adding",
    "removing",
    "replacing",
    "setting",
    "saying",
    "including",
    "excluding",
    "containing",
    "matching",
    "having",
    "without",
    "with",
    "using",
    "where",
    "into",
    "onto",
    "from",
    "to",
    "for",
    "as",
    "by",
})

_MISSING_FILE_HINTS = (
    "no such file",
    "not found",
    "does not exist",
    "cannot find",
    "file not found",
    "missing file",
    "path does not exist",
)

_STEP_DEDUPE_STOPWORDS = frozenset({
    "a",
    "an",
    "and",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "please",
    "retry",
    "step",
    "the",
    "to",
    "using",
    "via",
    "with",
})


def _strip_reasoning_blocks(text: str) -> str:
    """Removes <thought>...</thought> and <think>...</think> blocks from LLM output."""
    if not text:
        return ""
    cleaned = re.sub(r"<thought>[\s\S]*?(?:</thought>|$)", "", text)
    cleaned = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", cleaned)
    if "</thought>" in cleaned and "<thought>" not in cleaned:
        cleaned = cleaned.split("</thought>", 1)[1]
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _clean_title(text: str, max_len: int = 96) -> str:
    """Normalizes a step/plan title to concise, zero-emoji single-line text."""
    clean = ActionParser.strip_emojis(" ".join(str(text or "").split())).strip()
    if not clean:
        return "Execute step"
    if len(clean) <= max_len:
        return clean
    return clean[: max(1, max_len - 3)].rstrip() + "..."


def _derive_plan_title(objective: str) -> str:
    """Generates a UI-friendly title matching TaskManager._derive_title conventions."""
    clean = ActionParser.strip_emojis(" ".join(str(objective or "").split())).strip()
    if not clean:
        return "Untitled Task"
    if len(clean) <= 48:
        return clean
    return clean[:45].rstrip() + "..."


class PlanStepStatus(str, Enum):
    """Lifecycle status for an individual step within a TaskPlan."""

    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


@dataclass
class PlanStep:
    """Typed single-step instruction assigned to a specialist subagent."""

    id: str
    index: int
    title: str
    description: str
    subagent_role: str
    subagent_name: str
    domain: str
    allowed_tools: List[str]
    expected_artifacts: List[str] = field(default_factory=list)
    verification_hint: str = ""
    depends_on: List[str] = field(default_factory=list)
    status: PlanStepStatus = PlanStepStatus.PENDING
    attempts: int = 0
    max_attempts: int = 2
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result_summary: str = ""
    verified_facts: Dict[str, Any] = field(default_factory=dict)
    audit_passed: Optional[bool] = None
    audit_reason: str = ""
    error: str = ""
    execution_mode: str = "tool"  # "tool" | "visual"
    playback_target: Optional[PlaybackTarget] = None

    def __post_init__(self) -> None:
        self.title = _clean_title(self.title, max_len=96)
        self.description = ActionParser.strip_emojis(" ".join(str(self.description or "").split())).strip()
        if not self.description:
            self.description = self.title
        self.verification_hint = ActionParser.strip_emojis(str(self.verification_hint or "")).strip()
        if not isinstance(self.status, PlanStepStatus):
            self.status = PlanStepStatus(str(self.status).strip().lower())
        norm_mode = str(self.execution_mode or "tool").strip().lower()
        self.execution_mode = "visual" if norm_mode == "visual" else "tool"

    def scope_playback_tools(self, target: PlaybackTarget) -> None:
        self.playback_target = target
        if self.execution_mode == "tool":
            self.allowed_tools = [
                name for name in self.allowed_tools if name == target.open_tool
            ] + ["handoff_to_gui"]

    def to_dict(self) -> Dict[str, Any]:
        """Serializes PlanStep to a JSON-safe, secret-redacted dictionary."""
        return redact_secrets({
            "id": self.id,
            "index": self.index,
            "title": self.title,
            "description": self.description,
            "subagent_role": self.subagent_role,
            "subagent_name": self.subagent_name,
            "domain": self.domain,
            "allowed_tools": list(self.allowed_tools),
            "expected_artifacts": list(self.expected_artifacts),
            "verification_hint": self.verification_hint,
            "depends_on": list(self.depends_on),
            "status": self.status.value,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result_summary": ActionParser.strip_emojis(self.result_summary),
            "verified_facts": dict(self.verified_facts),
            "audit_passed": self.audit_passed,
            "audit_reason": ActionParser.strip_emojis(self.audit_reason),
            "error": ActionParser.strip_emojis(self.error),
            "execution_mode": self.execution_mode,
        })

    def to_ui_subtask_dict(self) -> Dict[str, Any]:
        """Serializes PlanStep into the subtask shape consumed by Friday UI TaskManager."""
        detail = ActionParser.strip_emojis(
            self.result_summary or self.error or self.audit_reason or self.description
        )
        return redact_secrets({
            "id": self.id,
            "index": self.index,
            "title": self.title,
            "status": self.status.value,
            "subagent_role": self.subagent_role,
            "subagent_name": self.subagent_name,
            "execution_mode": self.execution_mode,
            "detail": detail,
            "audit_passed": self.audit_passed,
            "audit_reason": ActionParser.strip_emojis(self.audit_reason),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "attempts": self.attempts,
            "result_summary": ActionParser.strip_emojis(self.result_summary),
        })


@dataclass
class TaskPlan:
    """Ordered multi-step execution plan owned by the orchestrator/agent loop."""

    task_id: str
    objective: str
    steps: List[PlanStep]
    domains: List[str] = field(default_factory=list)
    version: int = 1
    planning_source: str = "deterministic"  # "llm" | "hybrid" | "deterministic"
    created_at: float = field(default_factory=time.time)
    acceptance_criteria: str = ""
    missing_inputs: List[str] = field(default_factory=list)
    replanned_step_ids: List[str] = field(default_factory=list)

    def get_step(self, step_id: str) -> Optional[PlanStep]:
        """Returns the PlanStep with matching id, or None."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None

    def next_pending_step(self) -> Optional[PlanStep]:
        """Returns the next PENDING step whose dependencies have completed (DONE or SKIPPED)."""
        by_id = {s.id: s for s in self.steps}
        for step in self.steps:
            if step.status != PlanStepStatus.PENDING:
                continue
            deps_satisfied = True
            for dep_id in step.depends_on:
                dep = by_id.get(dep_id)
                if dep is not None and dep.status not in (PlanStepStatus.DONE, PlanStepStatus.SKIPPED):
                    deps_satisfied = False
                    break
            if deps_satisfied:
                return step
        return None

    def is_complete(self) -> bool:
        """Returns True when at least one step exists and all steps are DONE or SKIPPED."""
        return bool(self.steps) and all(
            s.status in (PlanStepStatus.DONE, PlanStepStatus.SKIPPED)
            for s in self.steps
        )

    def has_blocked(self) -> bool:
        """Returns True if any step is currently BLOCKED."""
        return any(s.status == PlanStepStatus.BLOCKED for s in self.steps)

    def has_failed(self) -> bool:
        """Returns True if any step is currently in FAILED state."""
        return any(s.status == PlanStepStatus.FAILED for s in self.steps)

    def progress_pct(self) -> int:
        """Computes 0..100 integer progress across plan steps."""
        if not self.steps:
            return 0
        weights = {
            PlanStepStatus.DONE: 1.0,
            PlanStepStatus.SKIPPED: 1.0,
            PlanStepStatus.ACTIVE: 0.45,
            PlanStepStatus.PENDING: 0.0,
            PlanStepStatus.FAILED: 0.0,
            PlanStepStatus.BLOCKED: 0.0,
        }
        total = sum(weights.get(s.status, 0.0) for s in self.steps)
        pct = int(round((total / len(self.steps)) * 100))
        return max(0, min(100, pct))

    def to_dict(self) -> Dict[str, Any]:
        """Serializes TaskPlan to a JSON-safe, secret-redacted dictionary."""
        return redact_secrets({
            "task_id": self.task_id,
            "objective": ActionParser.strip_emojis(self.objective),
            "steps": [s.to_dict() for s in self.steps],
            "domains": list(self.domains),
            "version": self.version,
            "planning_source": self.planning_source,
            "created_at": self.created_at,
            "acceptance_criteria": ActionParser.strip_emojis(self.acceptance_criteria),
            "missing_inputs": list(self.missing_inputs),
            "progress_pct": self.progress_pct(),
        })

    def to_ui_payload(self) -> Dict[str, Any]:
        """Returns a TaskManager-compatible payload for PLAN_CREATED / PLAN_UPDATED events."""
        return redact_secrets({
            "task_id": self.task_id,
            "title": _derive_plan_title(self.objective),
            "user_query": ActionParser.strip_emojis(self.objective),
            "plan_version": self.version,
            "domains": list(self.domains),
            "planning_source": self.planning_source,
            "progress_pct": self.progress_pct(),
            "subtasks": [s.to_ui_subtask_dict() for s in self.steps],
        })


class TaskPlanner:
    """
    Plans user goals into sequential specialist subagent steps using low-token
    LLM JSON planning combined with deterministic multi-clause decomposition and
    bounded failure recovery replanning.
    """

    def __init__(
        self,
        registry: Optional[SubAgentRegistry] = None,
        max_plan_steps: int = 8,
    ):
        self.registry = registry or SubAgentRegistry()
        self.max_plan_steps = max(1, int(max_plan_steps))

    @staticmethod
    def _starts_with_action_or_domain(clause: str) -> bool:
        """Returns True if a candidate right-hand clause starts with an action verb or domain cue."""
        stripped = clause.strip().lstrip(",;: ")
        if not stripped:
            return False
        m = re.match(r"^(?:then\s+|also\s+|finally\s+|next\s+|please\s+)?([a-zA-Z_]+)\b", stripped, re.IGNORECASE)
        if m and m.group(1).lower() in _ACTION_LEAD_VERBS:
            return True
        domains = TaskContract.detect_domains(stripped)
        return bool(domains and domains[0] != "general")

    @classmethod
    def _has_explicit_sequence_separator(cls, text: str) -> bool:
        """
        Returns True when `text` contains an explicit multi-step sequencing cue
        (`;`, `then`, `after that`) outside quotes, parentheses, and brackets.
        """
        s = (text or "").strip()
        if not s:
            return False
        seq_re = re.compile(r"(?:;|,\s*(?:and\s+)?then\b|\band\s+then\b|\bthen\b|\bafter\s+that\b)", re.IGNORECASE)
        quote: Optional[str] = None
        paren_depth = 0
        bracket_depth = 0
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
                i += 1
                continue
            if ch == "(":
                paren_depth += 1
                i += 1
                continue
            if ch == ")":
                paren_depth = max(0, paren_depth - 1)
                i += 1
                continue
            if ch == "[":
                bracket_depth += 1
                i += 1
                continue
            if ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
                i += 1
                continue
            if paren_depth == 0 and bracket_depth == 0:
                if seq_re.match(s, i):
                    return True
            i += 1
        return False

    @classmethod
    def should_plan(cls, user_goal: str) -> bool:
        """
        Lightweight intent-complexity classifier for the Single-Pass ReAct Fast Path.
        Returns False (bypass multi-step LLM planner) when:
        - The goal is empty, a cohesive visual GUI workflow, or a single action clause, OR
        - All detected clauses map to a single consolidated capability group without
          explicit multi-step sequencing (`;`, `then`, `after that`).
        Returns True ONLY when the goal chains 2+ distinct capability domains or
        connects multiple clauses with explicit multi-step sequencing.
        """
        clean_goal = ActionParser.strip_emojis(" ".join(str(user_goal or "").split())).strip()
        if not clean_goal:
            return False
        if cls._is_cohesive_visual_gui_goal(clean_goal, prefer_visual_gui=False):
            return False
        clauses = cls._split_compound_clauses(clean_goal)
        if len(clauses) <= 1:
            return False
        if cls._has_explicit_sequence_separator(clean_goal):
            return True
        cap_groups = {SubAgentRegistry.capability_group_for_text(c) for c in clauses}
        return len(cap_groups) >= 2

    @classmethod
    def _split_compound_clauses(cls, text: str) -> List[str]:
        """
        Safely splits a compound user goal into sequential clauses outside quoted strings
        (`'...'`, `"..."`), parentheses `(...)`, and brackets `[...]`.
        Splits on `;`, `, then `, ` and then `, ` then `, ` after that `, `, and `,
        `, ` (when RHS starts with an action verb), and ` and ` (when RHS starts with an
        action verb or distinct domain), while NEVER severing prepositional/argument
        continuations (`with subject ... and body ...`, `by appending ... and summing ...`,
        `using resize (width=..., height=...)`, `key=value`).
        """
        s = (text or "").strip()
        if not s:
            return []

        # Collect candidate split spans (start, end, kind) outside quotes, parens, and brackets
        split_spans: List[Tuple[int, int, str]] = []
        quote: Optional[str] = None
        paren_depth = 0
        bracket_depth = 0
        i = 0
        n = len(s)

        # Ordered multi-char separator patterns matched at current index
        sep_patterns: Tuple[Tuple[re.Pattern, str], ...] = (
            (re.compile(r"\s*;\s*(?:(?:and\s+)?then\s+|after\s+that\s+)?", re.IGNORECASE), "hard"),
            (re.compile(r",\s*and\s+then\s+", re.IGNORECASE), "hard"),
            (re.compile(r",\s*then\s+", re.IGNORECASE), "hard"),
            (re.compile(r",\s*after\s+that\s+", re.IGNORECASE), "hard"),
            (re.compile(r"\s+and\s+then\s+", re.IGNORECASE), "hard"),
            (re.compile(r"\s+then\s+", re.IGNORECASE), "hard"),
            (re.compile(r"\s+after\s+that\s+", re.IGNORECASE), "hard"),
            (re.compile(r",\s*and\s+", re.IGNORECASE), "soft"),
            (re.compile(r",\s+"), "comma"),
            (re.compile(r"\s+and\s+", re.IGNORECASE), "soft"),
        )

        while i < n:
            ch = s[i]
            if quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
                i += 1
                continue
            if ch == "(":
                paren_depth += 1
                i += 1
                continue
            if ch == ")":
                paren_depth = max(0, paren_depth - 1)
                i += 1
                continue
            if ch == "[":
                bracket_depth += 1
                i += 1
                continue
            if ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
                i += 1
                continue

            if paren_depth > 0 or bracket_depth > 0:
                i += 1
                continue

            matched_sep = False
            for pat, kind in sep_patterns:
                m = pat.match(s, i)
                if m:
                    split_spans.append((m.start(), m.end(), kind))
                    i = m.end()
                    matched_sep = True
                    break
            if not matched_sep:
                i += 1

        if not split_spans:
            return [s]

        # Decide which candidate splits actually start a new action clause
        clauses: List[str] = []
        seg_start = 0
        for idx, (sp_start, sp_end, kind) in enumerate(split_spans):
            lhs = s[seg_start:sp_start].strip(" ,;")
            next_sp = split_spans[idx + 1][0] if idx + 1 < len(split_spans) else n
            rhs_next = s[sp_end:next_sp].strip(" ,;")

            should_split = False
            if lhs and rhs_next:
                if kind == "hard":
                    should_split = True
                else:
                    # Never split key=value argument continuations (e.g. "width=80 and height=40")
                    is_kv_arg = bool(re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*\s*=", rhs_next))
                    # Strip optional polite/article prefixes when checking lead word
                    m_lead = re.match(
                        r"^(?:please\s+|also\s+|finally\s+)?(?:(?:the|a|an|its|their|my)\s+)?([a-zA-Z_]+)\b",
                        rhs_next,
                        re.IGNORECASE,
                    )
                    lead_word = m_lead.group(1).lower() if m_lead else ""
                    m_raw_lead = re.match(r"^(?:please\s+|also\s+|finally\s+)?([a-zA-Z_]+)\b", rhs_next, re.IGNORECASE)
                    raw_lead_word = m_raw_lead.group(1).lower() if m_raw_lead else ""

                    # Never split prepositional gerund continuations like "by appending ... and summing ..."
                    is_gerund_continuation = bool(
                        raw_lead_word.endswith("ing")
                        and re.search(r"\b(?:by|using|with)\s+[a-z]+ing\b", lhs, re.IGNORECASE)
                    )
                    # Never split prepositional argument continuations like "with subject 'S' and body 'B'"
                    # or "using resize ... and crop ..." when RHS is not an independent action clause.
                    is_arg_continuation = bool(
                        is_kv_arg
                        or is_gerund_continuation
                        or lead_word in _NON_SPLIT_ARG_LEADS
                        or raw_lead_word in _NON_SPLIT_ARG_LEADS
                    )

                    if not is_arg_continuation:
                        if kind == "soft":
                            lhs_doms = set(TaskContract.detect_domains(lhs)) - {"general"}
                            rhs_doms = set(TaskContract.detect_domains(rhs_next)) - {"general"}
                            lead_is_verb = bool(raw_lead_word and raw_lead_word in _ACTION_LEAD_VERBS)
                            if lead_is_verb or (rhs_doms and rhs_doms != lhs_doms):
                                should_split = True
                        elif kind == "comma":
                            if raw_lead_word and raw_lead_word in _ACTION_LEAD_VERBS:
                                should_split = True

            if should_split:
                clauses.append(lhs)
                seg_start = sp_end

        tail = s[seg_start:].strip(" ,;")
        if tail:
            clauses.append(tail)

        return clauses or [s]

    @staticmethod
    def _extract_expected_artifacts(text: str) -> List[str]:
        found: List[str] = []
        for m in re.finditer(
            r"([/~][a-zA-Z0-9_.\-/]+|[a-zA-Z0-9_\-]+\.(?:txt|md|html|csv|tsv|xlsx|pptx|pdf|py|png|jpg|jpeg|tar\.gz|tgz|zip))",
            text or "",
            re.IGNORECASE,
        ):
            val = m.group(1).strip()
            if val and val not in found:
                found.append(val)
        return found

    def _step_domain_for_spec(self, text: str, spec: SubAgentSpec) -> str:
        detected = TaskContract.detect_domains(text)
        for dom in detected:
            if dom in spec.domains:
                return dom
        return spec.primary_domain

    def _build_plan_steps(
        self,
        raw_items: Sequence[Dict[str, Any]],
        *,
        id_prefix: str = "step",
        linear_deps: bool = True,
    ) -> List[PlanStep]:
        steps: List[PlanStep] = []
        capped = list(raw_items)[: self.max_plan_steps]
        prev_id: Optional[str] = None
        for idx, item in enumerate(capped):
            title = _clean_title(item.get("title") or item.get("description") or f"Step {idx + 1}")
            desc = ActionParser.strip_emojis(
                " ".join(str(item.get("description") or item.get("title") or "").split())
            ).strip()
            if not desc:
                desc = title
            role_hint = str(item.get("role") or item.get("subagent_role") or "")
            spec = self.registry.resolve_role(role_hint, text=f"{title} {desc}")
            step_domain = self._step_domain_for_spec(f"{title} {desc}", spec)
            step_id = f"{id_prefix}_{idx + 1}"
            deps = list(item.get("depends_on") or ([] if (not linear_deps or prev_id is None) else [prev_id]))
            verif = ActionParser.strip_emojis(str(item.get("verification") or item.get("verification_hint") or "")).strip()
            artifacts = list(item.get("expected_artifacts") or self._extract_expected_artifacts(desc))

            steps.append(
                PlanStep(
                    id=step_id,
                    index=idx,
                    title=title,
                    description=desc,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    domain=step_domain,
                    allowed_tools=list(spec.allowed_tools),
                    expected_artifacts=artifacts,
                    verification_hint=verif,
                    depends_on=deps,
                    execution_mode=str(item.get("execution_mode") or "tool"),
                )
            )
            prev_id = step_id
        return steps

    # Literal one-tool requests with a single absolute path need no LFM planning turn.
    # Follow-up clauses, ambiguous targets and quoted prose still go through the planner.
    _DIRECT_PATH_ACTION = re.compile(
        r"(?:(?P<files>read(?: file)?|create (?:folder|directory))|(?P<code>(?:show |check )?git status (?:for|in)))"
        r" +(?:/|~/)[\w./-]+", re.IGNORECASE,
    )

    def _build_llm_planner_prompt(
        self,
        user_goal: str,
        env_snapshot: Optional[EnvironmentSnapshot] = None,
    ) -> str:
        env = env_snapshot or EnvironmentSnapshot()
        catalog = self.registry.format_catalog_for_planner()
        system_msg = (
            f"{load_role_prompt('Orchestrator')}\n"
            f"Specialist roles:\n{catalog}\n"
            "Rules:\n"
            '- Output ONLY a compact JSON object with NO markdown fences and NO extra prose: '
            '{"steps":[{"title":"...","description":"...","role":"...","verification":"..."}]}\n'
            f"- Maximum {self.max_plan_steps} steps. Each step uses ONE specialist role from the list above.\n"
            "- Keep titles under 60 characters with zero emojis.\n"
            "- Preserve ALL exact file paths, folder paths, filenames, email addresses, subjects, quoted text, "
            "and literal content VERBATIM from the user request inside each relevant step's description "
            "(never write vague phrases like 'at the specified path' or 'with the requested content').\n"
            f"- Environment: OS={env.os_name}, User={env.username}, WorkDir={env.work_dir}, Window={env.active_window}."
        )
        return (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\nPlan this task:\n{user_goal}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>"
        )

    def _build_replan_prompt(
        self,
        plan: TaskPlan,
        failed_step: PlanStep,
        error_reason: str,
        blackboard: SharedBlackboard,
    ) -> str:
        catalog = self.registry.format_catalog_for_planner()
        bb_text = blackboard.render_for_subagent(max_chars=500)
        pending_after = [
            s for s in plan.steps
            if s.status == PlanStepStatus.PENDING and s.id != failed_step.id
        ]
        pending_note = (
            "Remaining Pending Downstream Steps (do NOT duplicate these): "
            + "; ".join(f"{s.id} [{s.subagent_role}]: {s.title}" for s in pending_after[:4])
            + "\n"
            if pending_after
            else ""
        )
        system_msg = (
            f"{load_role_prompt('Orchestrator')}\n"
            "Recover the failed step.\n"
            f"Specialist roles:\n{catalog}\n"
            "Rules:\n"
            '- Output ONLY a compact JSON object with NO markdown fences and NO extra prose: '
            '{"steps":[{"title":"...","description":"...","role":"...","verification":"..."}]}\n'
            "- Provide 1 to 2 recovery steps ONLY to fix the failed step. Do NOT repeat already pending downstream steps.\n"
            "- Preserve exact file paths, filenames, email addresses, subjects, and literal values verbatim. Zero emojis.\n"
            '- If recovery is impossible, output {"steps":[]}.'
        )
        user_msg = (
            f"Overall Objective: {plan.objective}\n"
            f"Failed Step ({failed_step.id}, role={failed_step.subagent_role}): {failed_step.description}\n"
            f"Error Reason: {ActionParser.strip_emojis(error_reason)}\n"
            + pending_note
            + (f"Shared Blackboard:\n{bb_text}\n" if bb_text else "")
            + "Provide 1-2 concrete recovery steps in JSON:"
        )
        return (
            f"<|im_start|>system\n{system_msg}<|im_end|>\n"
            f"<|im_start|>user\n{user_msg}<|im_end|>\n"
            f"<|im_start|>assistant\n<think></think>"
        )

    @staticmethod
    def _normalize_step_text(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))

    @staticmethod
    def _normalize_step_tokens(text: str) -> Set[str]:
        return {
            tok
            for tok in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if tok and tok not in _STEP_DEDUPE_STOPWORDS
        }

    @classmethod
    def _is_duplicate_step(
        cls,
        cand_role: str,
        cand_title: str,
        cand_desc: str,
        existing: PlanStep,
    ) -> bool:
        """
        Returns True when a candidate recovery step duplicates an existing step
        based on matching specialist role plus normalized title/description overlap.
        """
        if cand_role != existing.subagent_role:
            return False

        c_title_norm = cls._normalize_step_text(cand_title)
        e_title_norm = cls._normalize_step_text(existing.title)
        c_desc_norm = cls._normalize_step_text(cand_desc)
        e_desc_norm = cls._normalize_step_text(existing.description)

        if c_title_norm and c_title_norm == e_title_norm:
            return True
        if c_desc_norm and c_desc_norm == e_desc_norm:
            return True

        c_title_toks = cls._normalize_step_tokens(cand_title)
        e_title_toks = cls._normalize_step_tokens(existing.title)
        c_all_toks = cls._normalize_step_tokens(f"{cand_title} {cand_desc}")
        e_all_toks = cls._normalize_step_tokens(f"{existing.title} {existing.description}")

        if not c_all_toks or not e_all_toks:
            return False

        # Substring containment on substantial normalized descriptions
        if c_desc_norm and e_desc_norm:
            shorter, longer = (
                (c_desc_norm, e_desc_norm)
                if len(c_desc_norm) <= len(e_desc_norm)
                else (e_desc_norm, c_desc_norm)
            )
            if len(shorter.split()) >= 3 and shorter in longer:
                return True

        inter = c_all_toks & e_all_toks
        union = c_all_toks | e_all_toks
        jaccard = len(inter) / len(union)
        containment = len(inter) / min(len(c_all_toks), len(e_all_toks))

        if jaccard >= 0.60:
            return True
        if len(inter) >= 3 and containment >= 0.75:
            return True
        if c_title_toks and e_title_toks and min(len(c_title_toks), len(e_title_toks)) >= 2:
            t_overlap = len(c_title_toks & e_title_toks) / min(len(c_title_toks), len(e_title_toks))
            if t_overlap >= 0.80 and jaccard >= 0.45:
                return True
        return False

    @staticmethod
    def _parse_steps_json(raw_text: str) -> Optional[List[Dict[str, Any]]]:
        """Robustly parses planner JSON output (stripping reasoning tags & markdown fences)."""
        cleaned = _strip_reasoning_blocks(raw_text or "")
        if not cleaned:
            return None

        candidates: List[str] = []
        for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE):
            candidates.append(m.group(1).strip())

        # Outermost JSON object or array
        obj_start = cleaned.find("{")
        obj_end = cleaned.rfind("}")
        if obj_start != -1 and obj_end > obj_start:
            candidates.append(cleaned[obj_start : obj_end + 1])

        arr_start = cleaned.find("[")
        arr_end = cleaned.rfind("]")
        if arr_start != -1 and arr_end > arr_start:
            candidates.append(cleaned[arr_start : arr_end + 1])

        candidates.append(cleaned)

        for cand in candidates:
            if not cand:
                continue
            parsed: Any = None
            for attempt_str in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
                try:
                    parsed = json.loads(attempt_str)
                    break
                except Exception:
                    continue
            if parsed is None:
                continue

            raw_list: Optional[List[Any]] = None
            if isinstance(parsed, dict) and isinstance(parsed.get("steps"), list):
                raw_list = parsed["steps"]
            elif isinstance(parsed, list):
                raw_list = parsed

            if raw_list is None:
                continue

            valid_items: List[Dict[str, Any]] = []
            for item in raw_list:
                if isinstance(item, dict):
                    t = str(item.get("title") or "").strip()
                    d = str(item.get("description") or "").strip()
                    if t or d:
                        valid_items.append({
                            "title": t or d,
                            "description": d or t,
                            "role": str(item.get("role") or item.get("subagent_role") or ""),
                            "verification": str(item.get("verification") or item.get("verification_hint") or ""),
                        })
                elif isinstance(item, str) and item.strip():
                    valid_items.append({"title": item.strip(), "description": item.strip(), "role": ""})
            if valid_items:
                return valid_items
        return None

    _LITERAL_GUARD_STOPWORDS = frozenset({
        "a", "an", "the", "and", "or", "then", "also", "please", "to", "of",
        "in", "on", "at", "for", "from", "by", "with", "into", "using", "via",
        "is", "are", "be", "do", "can", "you", "my", "me", "it", "this", "that",
        "open", "play", "put", "launch", "run", "start", "check", "add", "create",
        "make", "draft", "write", "send", "find", "search", "look", "get", "set",
        "show", "list", "read", "review", "inspect", "update", "edit", "fix",
        "move", "rename", "delete", "remove", "organize", "sort", "clean", "clear",
        "schedule", "book", "take", "save", "verify", "step",
    })

    @staticmethod
    def _is_bare_tool_identifier(text: str) -> bool:
        """Returns True if text is just a bare snake_case tool identifier (e.g. 'open_spotify')."""
        s = str(text or "").strip()
        if not s:
            return True
        if " " not in s and re.fullmatch(r"[a-z][a-z0-9_]*", s):
            if "_" in s or canonicalize_tool_name(s) in HermesPromptBuilder._ALL_TOOL_SPECS:
                return True
        return False

    @classmethod
    def _extract_required_literals(cls, goal: str) -> Tuple[List[str], Set[str]]:
        """Extracts exact literals (quoted strings, emails, paths/filenames) and key content tokens."""
        clean = str(goal or "").strip()
        literals: List[str] = []

        for m in re.finditer(r"['\"]([^'\"]{2,})['\"]", clean):
            val = " ".join(m.group(1).split()).strip()
            if val and val not in literals:
                literals.append(val)

        for m in re.finditer(r"\[[^\]]{2,}\]", clean):
            val = " ".join(m.group(0).split()).strip()
            if val and val not in literals:
                literals.append(val)

        for m in re.finditer(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", clean):
            val = m.group(0).strip()
            if val and val not in literals:
                literals.append(val)

        for m in re.finditer(
            r"([/~][a-zA-Z0-9_.\-/]+|\b[a-zA-Z0-9_\-]+\.(?:txt|md|html|csv|tsv|xlsx|pptx|pdf|py|png|jpg|jpeg|json|yaml|yml|tar\.gz|tgz|zip|eml|ics)\b)",
            clean,
            re.IGNORECASE,
        ):
            val = m.group(1).strip()
            if val and val not in literals:
                literals.append(val)

        key_words = {
            tok
            for tok in re.findall(r"[a-z0-9]+", clean.lower())
            if len(tok) >= 2 and tok not in cls._LITERAL_GUARD_STOPWORDS
        }
        return literals, key_words

    _BROWSER_LIKE_ROLES = frozenset({
        "",
        "general",
        "browser",
        "web",
        "webresearch",
        "web_research",
        "search",
        "research",
        "internet",
    })

    _GENUINE_BROWSER_CUES = (
        "open browser",
        "search web",
        "search the web",
        "web search",
        "search online",
        "search google",
        "google ",
        "duckduckgo",
        "wikipedia",
        "documentation",
        "docs for",
        "tutorial",
        "read news",
        "latest news",
        "quick answer",
        "open url",
        "open website",
        "webpage",
        "web page",
        "http://",
        "https://",
    )

    _PLATFORM_BROWSER_OVERRIDE_CUES = (
        "spotify",
        "youtube",
        "podcast",
        "ambient sound",
        "zoom",
        "google meet",
        "video call",
        "slack",
        "discord",
        "teams",
        "whatsapp",
    )

    _SPECIALIZED_NON_BROWSER_ROLES = frozenset({
        "media",
        "email",
        "calendar",
        "files",
        "code",
        "documents",
        "communications",
        "daily_ops",
        "system",
        "gui",
        "workspace",
        "personal",
    })

    _GUI_LIKE_ROLES = frozenset({
        "gui",
        "desktop",
        "desktopgui",
        "desktop_gui",
        "visual",
        "ui",
    })

    _GENUINE_GUI_CUES_RE = re.compile(
        r"\b(?:"
        r"click(?:ing|ed)?|double[\s\-]click|right[\s\-]click|"
        r"screenshot|hotkey|press\s+key|press\s+(?:enter|return|tab|escape)|"
        r"move\s+cursor|move\s+mouse|"
        r"drag(?:ging)?|scroll(?:ing)?|buttons?|inputs?|tabs?"
        r")\b",
        re.IGNORECASE,
    )

    _VISUAL_WIDGET_CUES_RE = re.compile(
        r"\b(?:"
        r"buttons?|inputs?|fields?|text\s+areas?|search\s+bars?|"
        r"tabs?|menus?|icons?|dropdowns?|checkboxes?|sliders?"
        r")\b",
        re.IGNORECASE,
    )

    _TYPE_INTO_WIDGET_RE = re.compile(
        r"\btype\b[\s\S]{0,60}\b(?:into|in)\b[\s\S]{0,40}\b(?:inputs?|fields?|box|bar|text\s*area|form)\b",
        re.IGNORECASE,
    )

    _PRESS_KEY_UI_RE = re.compile(
        r"\bpress\s+(?:enter|return|tab|escape)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _is_cohesive_visual_gui_goal(cls, clean_goal: str, prefer_visual_gui: bool = False) -> bool:
        """
        GUI-intent pre-check: returns True when a task explicitly instructs UI widget
        manipulation (e.g. `click ... button`, `click ... input`, `type ... into ... field`,
        `press enter` with widget cues) and should resolve directly to DesktopGUI
        (`role="gui"`, `execution_mode="visual"`) rather than text-tool steps.
        """
        if prefer_visual_gui:
            return True
        s = str(clean_goal or "").strip()
        if not s:
            return False
        has_click = bool(
            re.search(r"\b(?:click(?:ing)?|double[\s\-]click|right[\s\-]click)\b", s, re.IGNORECASE)
        )
        has_widget = bool(cls._VISUAL_WIDGET_CUES_RE.search(s))
        if has_click:
            if has_widget:
                return True
            if re.search(r"\bopen\s+[a-z0-9][a-z0-9 _\-]{0,28},[\s\S]*\bclick\b", s, re.IGNORECASE):
                return True
        if cls._TYPE_INTO_WIDGET_RE.search(s):
            return True
        if cls._PRESS_KEY_UI_RE.search(s) and (has_widget or re.search(r"\btype\b", s, re.IGNORECASE)):
            return True
        return False

    _SYSTEM_BACKUP_UPDATE_RE = re.compile(
        r"(?:\bbackup\b|\bback\s+up\b|\.tar\.gz\b|\.tgz\b|\bsystem\s+updates?\b|\bapt\s+(?:update|upgrade)\b|\bsoftware\s+updates?\b|\bbackup_files\b|\brun_system_update\b)",
        re.IGNORECASE,
    )
    _STRONG_SYSTEM_BACKUP_UPDATE_RE = re.compile(
        r"(?:\.tar\.gz\b|\.tgz\b|\bsystem\s+updates?\b|\bapt\s+(?:update|upgrade)\b|\bsoftware\s+updates?\b|\bbackup_files\b|\brun_system_update\b)",
        re.IGNORECASE,
    )
    _NON_BACKUP_FILE_OP_RE = re.compile(
        r"^\s*(?:move|rename|delete|remove|trash|organize)\b",
        re.IGNORECASE,
    )

    def _sanitize_step_roles(
        self,
        items: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """
        Role Sanity Guard:
        Prevents small LLM planners from routing clearly specialized domain steps
        (e.g., Spotify/YouTube media, email, git/pytest, spreadsheets, calendar, chat,
        vault/banking, backups, image edits, GUI actions) to generic 'browser'/'general',
        misrouting non-GUI specialist steps (like edit_image/resize) to 'gui', or
        misrouting backup archive / system update steps to 'files'/'code'/'browser'.
        Preserves genuine browser/web-research and genuine GUI interaction steps.
        """
        sanitized: List[Dict[str, Any]] = []
        changed = False
        for raw_item in items:
            item = dict(raw_item)
            step_title = str(item.get("title") or "")
            step_desc = str(item.get("description") or "")
            step_text = f"{step_title} {step_desc}".strip()
            low_text = step_text.lower()
            raw_role = str(item.get("role") or item.get("subagent_role") or "").strip()
            norm_role = raw_role.lower().replace("-", "_").replace(" ", "_")
            resolved_role = self.registry._ROLE_ALIASES.get(norm_role, norm_role)

            is_pure_non_backup_file_op = bool(
                self._NON_BACKUP_FILE_OP_RE.match(low_text)
                and not self._STRONG_SYSTEM_BACKUP_UPDATE_RE.search(low_text)
            )
            system_target_role = self.registry.get("system").role
            if (
                step_text
                and resolved_role not in ("system", system_target_role)
                and self._SYSTEM_BACKUP_UPDATE_RE.search(low_text)
                and not is_pure_non_backup_file_op
            ):
                logger.info(
                    "Planner Role Sanity Guard overrode role '%s' -> '%s' for backup/update step '%s'.",
                    raw_role,
                    system_target_role,
                    step_title or step_desc[:60],
                )
                item["role"] = system_target_role
                changed = True
            elif norm_role in self._BROWSER_LIKE_ROLES and step_text:
                det_spec = self.registry.resolve_role("", text=step_text)
                if norm_role in ("", "general"):
                    if det_spec.role != norm_role:
                        item["role"] = det_spec.role
                        changed = True
                elif det_spec.role in self._SPECIALIZED_NON_BROWSER_ROLES:
                    is_genuine_browser = any(cue in low_text for cue in self._GENUINE_BROWSER_CUES)
                    has_platform_override = any(
                        cue in low_text for cue in self._PLATFORM_BROWSER_OVERRIDE_CUES
                    )
                    if (not is_genuine_browser) or has_platform_override:
                        logger.info(
                            "Planner Role Sanity Guard overrode role '%s' -> '%s' for step '%s'.",
                            raw_role,
                            det_spec.role,
                            step_title or step_desc[:60],
                        )
                        item["role"] = det_spec.role
                        changed = True
            elif norm_role in self._GUI_LIKE_ROLES and step_text:
                is_package_or_git_cli = bool(
                    re.search(
                        r"\b(?:download\s+package|install\s+package|search\s+package|pip3?\s+|git\s+(?:status|commit|push)|pytest)\b",
                        low_text,
                    )
                )
                if is_package_or_git_cli:
                    code_role = self.registry.get("code").role
                    logger.info(
                        "Planner Role Sanity Guard overrode GUI role '%s' -> '%s' for package/git step '%s'.",
                        raw_role,
                        code_role,
                        step_title or step_desc[:60],
                    )
                    item["role"] = code_role
                    changed = True
                elif not self._GENUINE_GUI_CUES_RE.search(low_text):
                    det_spec = self.registry.resolve_role("", text=step_text)
                    if det_spec.role in self._SPECIALIZED_NON_BROWSER_ROLES and det_spec.role != "gui":
                        logger.info(
                            "Planner Role Sanity Guard overrode GUI role '%s' -> '%s' for step '%s'.",
                            raw_role,
                            det_spec.role,
                            step_title or step_desc[:60],
                        )
                        item["role"] = det_spec.role
                        changed = True

            sanitized.append(item)
        return sanitized, changed

    def _guard_llm_plan_items(
        self,
        clean_goal: str,
        llm_items: List[Dict[str, Any]],
        det_items: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Literal, Query & Role Preservation Guard:
        Prevents small LLM planners (e.g., 2B models) from replacing step descriptions with bare
        tool names ('open_spotify'), dropping query words ('speak now' -> 'speak'), filenames,
        email addresses, or quoted strings, or misrouting specialized steps to 'browser'/'general'.
        """
        if not llm_items:
            return det_items, "deterministic"

        has_bare_tool_desc = any(
            self._is_bare_tool_identifier(str(item.get("description") or ""))
            for item in llm_items
        )
        joined_desc = " ".join(
            " ".join(str(item.get("description") or "").split())
            for item in llm_items
        )
        joined_desc_low = joined_desc.lower()
        desc_tokens = set(re.findall(r"[a-z0-9]+", joined_desc_low))

        literals, key_words = self._extract_required_literals(clean_goal)
        missing_literals = [
            lit for lit in literals
            if lit.lower() not in joined_desc_low
        ]
        missing_words = key_words - desc_tokens

        _, media_q = TaskContract._extract_media_platform_query(clean_goal)
        media_tokens = set(re.findall(r"[a-z0-9]+", media_q.lower())) if media_q else set()
        dropped_media_tokens = media_tokens - desc_tokens

        needs_repair = bool(
            has_bare_tool_desc
            or missing_literals
            or dropped_media_tokens
            or (len(llm_items) == 1 and bool(missing_words))
            or (
                len(llm_items) >= 2
                and len(missing_words) > 0
                and (len(missing_words) / max(1, len(key_words))) > 0.25
            )
        )
        if not needs_repair:
            sanitized_items, role_repaired = self._sanitize_step_roles(llm_items)
            # For single-clause backup_update goals where the LLM appended a redundant
            # verify-only step (VerifierAgent already verifies archive members independently),
            # collapse cleanly to step_1 with role='system'.
            if (
                len(det_items) == 1
                and det_items[0].get("role") == "system"
                and len(sanitized_items) == 2
                and sanitized_items[0].get("role") == "system"
            ):
                s1_desc_low = str(sanitized_items[0].get("description") or "").lower()
                s2_text = f"{sanitized_items[1].get('title', '')} {sanitized_items[1].get('description', '')}".strip()
                s2_is_update = bool(
                    re.search(
                        r"\b(?:system\s+updates?|apt\s+(?:update|upgrade)|software\s+updates?|run_system_update)\b",
                        s2_text,
                        re.IGNORECASE,
                    )
                )
                s2_is_verify_only = bool(
                    re.match(r"^(?:verify|check|confirm|inspect|validate)\b", s2_text, re.IGNORECASE)
                )
                s1_has_all_literals = all(lit.lower() in s1_desc_low for lit in literals)
                if s2_is_verify_only and not s2_is_update and s1_has_all_literals:
                    sanitized_items = [sanitized_items[0]]
                    role_repaired = True
            return sanitized_items, ("hybrid" if role_repaired else "llm")

        logger.info(
            "Planner Literal & Query Preservation Guard triggered "
            "(bare_tool=%s, missing_literals=%s, missing_words=%s); repairing plan.",
            has_bare_tool_desc,
            missing_literals,
            sorted(missing_words),
        )

        if len(llm_items) == 1 and len(det_items) == 1:
            repaired = dict(llm_items[0])
            repaired["description"] = clean_goal
            repaired["role"] = det_items[0]["role"]
            raw_title = str(repaired.get("title") or "").strip()
            if not raw_title or self._is_bare_tool_identifier(raw_title):
                repaired["title"] = _clean_title(clean_goal, max_len=72)
            # Repair truncated verification if it dropped media tokens
            verif_str = str(repaired.get("verification") or "")
            if dropped_media_tokens and media_q and media_q.lower() not in verif_str.lower():
                repaired["verification"] = str(det_items[0].get("verification") or "")
            sanitized_single, _ = self._sanitize_step_roles([repaired])
            return sanitized_single, "hybrid"

        sanitized_det, _ = self._sanitize_step_roles(det_items)
        return sanitized_det, "hybrid"

    def _decompose_deterministic(self, clean_goal: str, contract: TaskContract) -> List[Dict[str, Any]]:
        """Decomposes compound single- or cross-domain goals into structured step dicts."""
        clauses = self._split_compound_clauses(clean_goal)
        milestones = [m.strip() for m in (contract.milestones or []) if str(m).strip()]
        low_goal = clean_goal.lower()

        # Single-clause Spotify/YouTube media requests execute via 1 MediaOps step first;
        # run_planned dynamically splices a DesktopGUI visual handoff step if playback hasn't started.
        explicit_gui_steps = any(k in low_goal for k in ("take a screenshot", "click", "move cursor", "move mouse"))
        is_single_media_clause = (
            len(clauses) <= 1
            and contract.domain == "media"
            and any(k in low_goal for k in ("spotify", "youtube"))
            and not explicit_gui_steps
        )
        # Single-clause spreadsheet updates (e.g. append row + sum column) execute atomically
        # via a single DocWriter update_spreadsheet call without dropping row/column literals.
        is_single_spreadsheet_clause = (
            len(clauses) <= 1
            and contract.domain == "spreadsheet"
        )

        # Ensure generic TaskContract milestones never replace rich clauses if they drop literals.
        req_literals, _ = self._extract_required_literals(clean_goal)
        milestones_joined_low = " ".join(" ".join(m.split()) for m in milestones).lower()
        milestones_preserve_literals = all(
            lit.lower() in milestones_joined_low for lit in req_literals
        )

        # Prefer clause splitting when it reveals >= 2 distinct clauses across domains or actions
        if is_single_media_clause or is_single_spreadsheet_clause:
            chosen = [clean_goal]
        elif len(clauses) >= 2:
            clause_roles = [self.registry.resolve_role("", text=c).role for c in clauses]
            # If TaskContract.milestones is more structured for a single-domain workflow
            # (e.g., Spotify/YouTube GUI), prefer milestones when len(milestones) > len(clauses)
            # and no required literals are lost.
            if len(set(clause_roles)) == 1 and len(milestones) > len(clauses) and milestones_preserve_literals:
                chosen = milestones
            else:
                chosen = clauses
        elif len(milestones) >= 2 and milestones_preserve_literals:
            chosen = milestones
        else:
            chosen = [clean_goal]

        items: List[Dict[str, Any]] = []
        for text in chosen[: self.max_plan_steps]:
            spec = self.registry.resolve_role("", text=text)
            items.append({
                "title": _clean_title(text, max_len=72),
                "description": text,
                "role": spec.role,
                "verification": f"Verify {spec.name} action succeeds and passes deterministic audit.",
            })
        return items

    def _get_planner_json_schema(
        self,
        *,
        min_items: int = 1,
        max_items: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Returns a JSON Schema constraining planner LLM output to the active registry's roles."""
        active_roles = [s.role for s in self.registry.list_specs()]
        eff_max = max(1, int(max_items if max_items is not None else self.max_plan_steps))
        if callable(_GRAMMAR_BUILD_PLANNER_JSON_SCHEMA):
            try:
                return _GRAMMAR_BUILD_PLANNER_JSON_SCHEMA(
                    roles=active_roles,
                    min_items=min_items,
                    max_items=eff_max,
                )
            except TypeError:
                try:
                    return _GRAMMAR_BUILD_PLANNER_JSON_SCHEMA(active_roles)
                except Exception:
                    pass
            except Exception:
                pass
        if (
            isinstance(_GRAMMAR_PLANNER_JSON_SCHEMA, dict)
            and self.registry.consolidated_roles
            and min_items == 1
            and eff_max == 6
        ):
            return _GRAMMAR_PLANNER_JSON_SCHEMA
        return _build_fallback_planner_json_schema(active_roles, min_items=min_items, max_items=eff_max)

    def create_plan(
        self,
        user_goal: str,
        *,
        task_id: str,
        env_snapshot: Optional[EnvironmentSnapshot] = None,
        inference_fn: Optional[Callable[..., Any]] = None,
        use_llm: bool = True,
        abort_event: Optional[threading.Event] = None,
        prefer_visual_gui: bool = False,
        single_pass_fast_path: Optional[bool] = None,
    ) -> TaskPlan:
        """
        Builds a TaskPlan for `user_goal` using:
        - GUI-widget pre-check for explicit UI manipulation instructions (`role="gui"`, `execution_mode="visual"`).
        - Optional Single-Pass ReAct Fast Path (`planning_source="single_pass"`) bypassing LLM planning
          when `should_plan(user_goal)` is False (enabled automatically when `single_pass_fast_path=True`
          or by default for consolidated roles and literal single-path LLM requests).
        - Low-token JSON-schema-constrained LLM planning with hybrid/deterministic multi-clause fallback.
        """
        clean_goal = ActionParser.strip_emojis(" ".join(str(user_goal or "").split())).strip()
        contract = TaskContract(objective=clean_goal)
        clauses = self._split_compound_clauses(clean_goal)
        if len(clauses) == 2 and re.fullmatch(r"open\s+(?:spotify|youtube)", clauses[0], re.I):
            joined = PlaybackTarget.from_request(clean_goal)
            if joined is not None:
                clauses = [clean_goal]
        playback = PlaybackTarget.from_request(clean_goal) if len(clauses) == 1 else None

        targets = [PlaybackTarget.from_request(clause) for clause in clauses]

        if (len(clauses) <= 1 or not any(targets)) and self._is_cohesive_visual_gui_goal(
            clean_goal, prefer_visual_gui=prefer_visual_gui,
        ):
            gui_spec = self.registry.get("gui")
            visual_step = PlanStep(
                id="step_1",
                index=0,
                title=_clean_title(clean_goal, max_len=72),
                description=clean_goal,
                subagent_role=gui_spec.role,
                subagent_name=gui_spec.name,
                domain=gui_spec.primary_domain,
                allowed_tools=list(gui_spec.allowed_tools),
                expected_artifacts=self._extract_expected_artifacts(clean_goal),
                verification_hint="Complete all requested GUI interactions on screen and verify final visual state.",
                depends_on=[],
                execution_mode="visual",
            )
            if playback is not None:
                visual_step.scope_playback_tools(playback)
            merged_vis_domains: List[str] = []
            for dom in [gui_spec.primary_domain] + list(contract.domains):
                if dom and dom != "general" and dom not in merged_vis_domains:
                    merged_vis_domains.append(dom)
            return TaskPlan(
                task_id=task_id,
                objective=clean_goal,
                steps=[visual_step],
                domains=merged_vis_domains or ["gui"],
                version=1,
                planning_source="deterministic",
                acceptance_criteria=contract.acceptance_criteria,
                missing_inputs=list(contract.missing_inputs),
            )

        direct_action = self._DIRECT_PATH_ACTION.fullmatch(clean_goal)
        use_single_pass = (
            bool(single_pass_fast_path)
            if single_pass_fast_path is not None
            else self.registry.consolidated_roles or (use_llm and direct_action is not None)
        )
        if use_single_pass and not self.should_plan(clean_goal) and (len(clauses) <= 1 or not any(targets)):
            role_hint = direct_action.lastgroup if direct_action else ""
            spec = self.registry.resolve_role(role_hint, text=clean_goal)
            step_domain = self._step_domain_for_spec(clean_goal, spec)
            single_step = PlanStep(
                id="step_1",
                index=0,
                title=_clean_title(clean_goal, max_len=72),
                description=clean_goal,
                subagent_role=spec.role,
                subagent_name=spec.name,
                domain=step_domain,
                allowed_tools=list(spec.allowed_tools),
                expected_artifacts=self._extract_expected_artifacts(clean_goal),
                verification_hint=f"Verify {spec.name} action succeeds and passes deterministic audit.",
                depends_on=[],
                execution_mode="visual" if spec.role == "gui" else "tool",
            )
            if playback is not None:
                single_step.scope_playback_tools(playback)
            merged_sp_domains: List[str] = []
            for dom in list(contract.domains) + [step_domain]:
                if dom and dom != "general" and dom not in merged_sp_domains:
                    merged_sp_domains.append(dom)
            return TaskPlan(
                task_id=task_id,
                objective=clean_goal,
                steps=[single_step],
                domains=merged_sp_domains or ["general"],
                version=1,
                planning_source="single_pass",
                acceptance_criteria=contract.acceptance_criteria,
                missing_inputs=list(contract.missing_inputs),
            )

        if any(targets):
            # Use the original clauses and their ordering. A planner cannot add
            # capabilities or drop the requested media from these steps.
            items = [
                {"title": clause, "description": clause, "role": "media" if target else ""}
                for clause, target in zip(clauses, targets)
            ]
            steps = self._build_plan_steps(items)
            for step, target in zip(steps, targets):
                if target is not None:
                    step.scope_playback_tools(target)
            return TaskPlan(
                task_id=task_id, objective=clean_goal, steps=steps,
                domains=list(dict.fromkeys(step.domain for step in steps)),
                planning_source="deterministic",
                acceptance_criteria=contract.acceptance_criteria,
                missing_inputs=list(contract.missing_inputs),
            )

        det_items = self._decompose_deterministic(clean_goal, contract)
        chosen_items: List[Dict[str, Any]] = det_items
        planning_source = "deterministic"

        if use_llm and inference_fn is not None and not (abort_event is not None and abort_event.is_set()):
            try:
                planner_prompt = self._build_llm_planner_prompt(clean_goal, env_snapshot=env_snapshot)
                raw_out, _ = invoke_inference(
                    inference_fn,
                    planner_prompt,
                    max_new_tokens=384,
                    temperature=0.0,
                    abort_event=abort_event,
                    json_schema=self._get_planner_json_schema(min_items=1, max_items=self.max_plan_steps),
                )
                llm_items = self._parse_steps_json(raw_out)
                if llm_items:
                    if len(llm_items) >= 2:
                        chosen_items, planning_source = self._guard_llm_plan_items(clean_goal, llm_items, det_items)
                    elif len(det_items) >= 2:
                        # LLM collapsed a multi-clause/cross-domain goal into 1 step -> hybrid fallback
                        chosen_items = det_items
                        planning_source = "hybrid"
                    else:
                        chosen_items, planning_source = self._guard_llm_plan_items(clean_goal, llm_items, det_items)
            except Exception as exc:
                logger.warning("LLM task planning failed, falling back to deterministic planner: %s", exc)
                chosen_items = det_items
                planning_source = "deterministic"

        steps = self._build_plan_steps(chosen_items, id_prefix="step", linear_deps=True)

        merged_domains: List[str] = []
        for dom in list(contract.domains) + [s.domain for s in steps]:
            if dom and dom != "general" and dom not in merged_domains:
                merged_domains.append(dom)
        if not merged_domains:
            merged_domains = ["general"]

        return TaskPlan(
            task_id=task_id,
            objective=clean_goal,
            steps=steps,
            domains=merged_domains,
            version=1,
            planning_source=planning_source,
            acceptance_criteria=contract.acceptance_criteria,
            missing_inputs=list(contract.missing_inputs),
        )

    def replan_on_failure(
        self,
        plan: TaskPlan,
        failed_step: PlanStep,
        error_reason: str,
        blackboard: SharedBlackboard,
        *,
        inference_fn: Optional[Callable[..., Any]] = None,
        use_llm: bool = False,
    ) -> Optional[TaskPlan]:
        """
        Bounded failure recovery: attempts at most ONE replan per root step id.
        Splices 1-2 recovery steps right after `failed_step` and increments `plan.version`,
        or returns None when no safe recovery applies.
        """
        # Prevent infinite replanning loops: max once per original step, never replan recovery steps
        if failed_step.playback_target is not None or failed_step.id in plan.replanned_step_ids or "_r" in failed_step.id:
            return None

        recovery_items: Optional[List[Dict[str, Any]]] = None

        if use_llm and inference_fn is not None:
            try:
                prompt = self._build_replan_prompt(plan, failed_step, error_reason, blackboard)
                raw_out, _ = invoke_inference(
                    inference_fn,
                    prompt,
                    max_new_tokens=256,
                    temperature=0.0,
                    json_schema=self._get_planner_json_schema(min_items=0, max_items=2),
                )
                parsed = self._parse_steps_json(raw_out)
                if parsed:
                    recovery_items = parsed[:2]
                    # Preserve explicit filesystem paths from failed_step.description if the LLM replanner dropped them
                    src_paths = self._extract_expected_artifacts(failed_step.description)
                    if src_paths:
                        for r_item in recovery_items:
                            r_desc = str(r_item.get("description") or "")
                            missing_p = [p for p in src_paths if p not in r_desc and p.startswith(("/", "~"))]
                            if missing_p:
                                r_item["description"] = f"{r_desc} (Target path: {', '.join(missing_p)})".strip()
            except Exception as exc:
                logger.warning("LLM replan_on_failure error, trying deterministic fallback: %s", exc)

        # Deterministic heuristic fallback for missing file/path errors
        err_low = str(error_reason or "").lower()
        missing_file = (
            failed_step.subagent_role in ("files", "code", "documents", "workspace")
            and any(hint in err_low for hint in _MISSING_FILE_HINTS)
        )
        if not recovery_items:
            if missing_file:
                files_role = self.registry.get("files").role
                recovery_items = [
                    {
                        "title": "Locate missing file in workspace",
                        "description": (
                            f"Find the exact file path in the workspace using find_files or list_files "
                            f"for failed step: {failed_step.description}"
                        ),
                        "role": files_role,
                        "verification": "Confirm matching file path exists on disk.",
                    },
                    {
                        "title": _clean_title(f"Retry: {failed_step.title}", max_len=96),
                        "description": (
                            f"{failed_step.description} using the exact file path discovered in the previous step."
                        ),
                        "role": failed_step.subagent_role,
                        "verification": failed_step.verification_hint or "Verify retry action succeeds.",
                    },
                ]

        if not recovery_items:
            return None

        # Splice recovery steps directly after failed_step
        try:
            fail_idx = next(i for i, s in enumerate(plan.steps) if s.id == failed_step.id)
        except StopIteration:
            return None

        remaining_pending = [
            s for s in plan.steps[fail_idx + 1 :]
            if s.status == PlanStepStatus.PENDING
        ]

        recovery_steps: List[PlanStep] = []
        prev_rec_id: Optional[str] = None
        for item in recovery_items[:2]:
            role_hint = str(item.get("role") or failed_step.subagent_role)
            title = _clean_title(item.get("title") or f"Recovery {len(recovery_steps) + 1}")
            desc = ActionParser.strip_emojis(str(item.get("description") or title)).strip()
            spec = self.registry.resolve_role(role_hint, text=f"{title} {desc}")
            if spec.role == failed_step.subagent_role:
                recovery_tools = [tool for tool in spec.allowed_tools if tool in failed_step.allowed_tools]
            elif missing_file and spec.role == self.registry.get("files").role:
                recovery_tools = [tool for tool in spec.allowed_tools if tool in ("find_files", "list_files")]
            else:
                continue
            if not recovery_tools:
                continue

            # Skip any recovery step that duplicates an existing remaining PENDING step
            # or is an exact duplicate of an already-accepted recovery step in this batch.
            is_dup_pending = any(
                self._is_duplicate_step(spec.role, title, desc, existing)
                for existing in remaining_pending
            )
            is_exact_dup_batch = any(
                spec.role == existing.subagent_role
                and self._normalize_step_text(title) == self._normalize_step_text(existing.title)
                and self._normalize_step_text(desc) == self._normalize_step_text(existing.description)
                for existing in recovery_steps
            )
            if is_dup_pending or is_exact_dup_batch:
                logger.info(
                    "Skipping duplicate recovery step '%s' (role=%s) during replan of %s.",
                    title,
                    spec.role,
                    failed_step.id,
                )
                continue

            rec_id = f"{failed_step.id}_r{len(recovery_steps) + 1}"
            step_domain = self._step_domain_for_spec(f"{title} {desc}", spec)
            deps = [prev_rec_id] if prev_rec_id is not None else list(failed_step.depends_on)
            recovery_steps.append(
                PlanStep(
                    id=rec_id,
                    index=0,
                    title=title,
                    description=desc,
                    subagent_role=spec.role,
                    subagent_name=spec.name,
                    domain=step_domain,
                    allowed_tools=recovery_tools,
                    expected_artifacts=self._extract_expected_artifacts(desc),
                    verification_hint=ActionParser.strip_emojis(str(item.get("verification") or "")),
                    depends_on=deps,
                )
            )
            prev_rec_id = rec_id

        if not recovery_steps:
            return None

        # Mark original failed step as SKIPPED (replaced by recovery) while preserving its error
        failed_step.status = PlanStepStatus.SKIPPED
        if not failed_step.error:
            failed_step.error = ActionParser.strip_emojis(str(error_reason))

        last_rec_id = recovery_steps[-1].id
        # Rewire any remaining pending steps that depended on failed_step to depend on last_rec_id
        for remaining in plan.steps[fail_idx + 1 :]:
            if failed_step.id in remaining.depends_on:
                remaining.depends_on = [
                    last_rec_id if d == failed_step.id else d
                    for d in remaining.depends_on
                ]

        plan.steps[fail_idx + 1 : fail_idx + 1] = recovery_steps
        for idx, st in enumerate(plan.steps):
            st.index = idx

        plan.replanned_step_ids.append(failed_step.id)
        plan.version += 1
        for rec in recovery_steps:
            if rec.domain and rec.domain != "general" and rec.domain not in plan.domains:
                plan.domains.append(rec.domain)

        return plan

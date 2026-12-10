"""
Friday Harness - Run Metrics Collection & Trajectory Persistence
================================================================
Provides structured telemetry collection (schema v1.0), deterministic task/tool
classification, failure reason normalization, and sanitized trajectory recording.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .events import _BASE64_HINT_KEYS, _is_large_base64
from .ledger import RunLedger

SCHEMA_VERSION = "1.0"

CANONICAL_FAILURE_REASONS = frozenset({
    "none",
    "schema_parse_error",
    "tool_execution_error",
    "verifier_rejected",
    "max_rounds_or_token_cap",
    "loop_stuck",
    "other_error",
})

_COMPUTER_USE_TOOLS = frozenset({
    "click",
    "double_click",
    "right_click",
    "drag",
    "drag_and_drop",
    "scroll",
    "move",
    "type_text",
    "type",
    "press_key",
    "press",
    "key",
    "hotkey",
    "take_screenshot",
    "screenshot",
    "capture_screen",
    "capture_desktop",
    "open_app",
    "open_url",
    "browser_open",
    "browse",
    "browser_search",
    "focus_window",
    "activate_window",
    "is_app_running",
    "clipboard_copy",
    "clipboard_view",
    "wait",
    "sleep",
    "pause",
    "delay",
})

_COMPUTER_USE_PREFIXES = ("mouse.", "keyboard.", "browser.", "os.")

_CODING_TERMINAL_TOOLS = frozenset({
    "bash",
    "sh",
    "shell",
    "terminal",
    "run_command",
    "exec",
    "python",
    "pytest",
    "grep",
    "rg",
    "read_file",
    "view_file",
    "cat",
    "write_file",
    "create_file",
    "edit_file",
    "str_replace",
    "replace",
    "append_file",
    "list_files",
    "list_dir",
    "ls",
    "find_files",
    "search_files",
    "find_file",
    "mkdir",
    "create_folder",
    "move_file",
    "rename_file",
    "delete_file",
    "rm",
    "git_status",
    "git_commit",
    "git_diff",
    "git_push",
})

_CODING_TERMINAL_PREFIXES = ("terminal.", "files.", "git_")

_COMPUTER_USE_ROLE_HINTS = (
    "computer_use",
    "computer-use",
    "gui",
    "desktop",
    "operator",
    "browser",
    "ui",
)

_CODING_ROLE_HINTS = (
    "coding",
    "coder",
    "code",
    "developer",
    "engineer",
    "debugger",
    "refactor",
    "terminal",
    "swe",
)

_COMPUTER_USE_TEXT_HINTS = (
    "click",
    "screenshot",
    "screen",
    "window",
    "desktop",
    "gui",
    "browser",
    "mouse",
    "keyboard",
    "open app",
    "scroll",
    "hotkey",
    "button",
    "dialog",
)

_CODING_TEXT_HINTS = (
    "code",
    "python",
    "script",
    "bug",
    "fix",
    "test",
    "pytest",
    "git",
    "repo",
    "function",
    "class",
    "module",
    "refactor",
    "compile",
    "build",
    "lint",
    "terminal",
    "shell",
    "implement",
    "debug",
)

# NOTE: llama-server /completion reports total input/output tokens (no separate
# reasoning_tokens), so when reasoning_tokens is absent we estimate it from
# <think>...</think>, <thought>...</thought>, prompt-opened `...</think>` /
# `...</thought>`, or unclosed `<think>` / `<thought>` blocks in assistant text.
_THINK_BLOCK_RE = re.compile(r"<(think|thought)>([\s\S]*?)</\1>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_TAG_RE = re.compile(r"<(?:think|thought)>", re.IGNORECASE)
_CLOSE_THINK_TAG_RE = re.compile(r"</(?:think|thought)>", re.IGNORECASE)
_INLINE_DATA_URI_RE = re.compile(r"data:[^;\s]+;base64,[A-Za-z0-9+/=\s]{64,}")
_OMITTED_BASE64_PLACEHOLDER = "[omitted base64 payload]"


def _env_flag_enabled(value: Optional[str], *, default: bool) -> bool:
    """Parses boolean environment flags cleanly."""
    if value is None:
        return default
    norm = value.strip().lower()
    if norm == "":
        return default
    if norm in ("0", "false", "off", "no", "n"):
        return False
    if norm in ("1", "true", "on", "yes", "y"):
        return True
    return default


def is_thinking_enabled() -> bool:
    """Returns True when FRIDAY_THINKING is enabled in the environment."""
    return _env_flag_enabled(os.environ.get("FRIDAY_THINKING"), default=False)


def normalize_prefilled_assistant_text(
    text: Optional[str],
    *,
    prefill_tag: Optional[str] = None,
) -> str:
    """
    Reconstructs prompt-opened <think>/<thought> tags on assistant completions.

    When `prefill_tag` is `"think"` or `"thought"`, non-empty completions that do
    not already open with a think/thought tag (including truncated completions
    that hit `max_new_tokens` before emitting a closing tag) are prefixed with
    `<{prefill_tag}>\\n`.
    """
    raw = str(text or "")
    if not raw:
        return ""

    open_match = _OPEN_THINK_TAG_RE.search(raw)
    close_match = _CLOSE_THINK_TAG_RE.search(raw)

    if prefill_tag in ("think", "thought"):
        if open_match is not None and (close_match is None or open_match.start() < close_match.start()):
            return raw
        return f"<{prefill_tag}>\n{raw}"

    if close_match is not None and (open_match is None or close_match.start() < open_match.start()):
        tag_name = "thought" if close_match.group(0).lower().startswith("</thought") else "think"
        return f"<{tag_name}>\n{raw}"
    return raw


def extract_response_usage(response: Any) -> Optional[Dict[str, Any]]:
    """
    Extracts a normalized usage dict from either an OpenAI/LlamaServerClient
    response (`{"usage": {...}}`) or a flat LlamaCppEngine response
    (`{"prompt_tokens": ..., "completion_tokens": ..., ...}`).
    """
    if not isinstance(response, Mapping):
        return None
    raw_usage = response.get("usage")
    usage: Dict[str, Any] = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}

    # Preserve llama.cpp top-level timings / cache_n if present alongside usage
    if isinstance(response.get("timings"), Mapping) and "timings" not in usage:
        usage["timings"] = dict(response["timings"])
    if response.get("cache_n") is not None and "cache_n" not in usage:
        usage["cache_n"] = response["cache_n"]

    if not usage:
        # Flat LlamaCppEngine / llama.cpp completion response fallback
        flat_keys = (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "input",
            "output",
            "total",
            "input_tokens",
            "output_tokens",
            "prompt_n",
            "predicted_n",
            "cache_n",
            "cached_tokens",
            "reasoning_tokens",
            "decode_tokens_per_sec",
            "tokens_per_sec",
            "prefill_latency_sec",
            "ttft_sec",
            "timings",
        )
        for k in flat_keys:
            if response.get(k) is not None:
                usage[k] = response[k]

    return usage if usage else None


def classify_tool_bucket(tool_name: str) -> str:
    """Classifies a tool name into 'computer_use', 'coding_terminal', or 'other_tools'."""
    norm = str(tool_name or "").strip().lower()
    if not norm:
        return "other_tools"
    if norm in _COMPUTER_USE_TOOLS or norm.startswith(_COMPUTER_USE_PREFIXES):
        return "computer_use"
    if norm in _CODING_TERMINAL_TOOLS or norm.startswith(_CODING_TERMINAL_PREFIXES):
        return "coding_terminal"
    return "other_tools"


def classify_task_category(
    role: Optional[str] = None,
    task_text: Optional[str] = None,
    tools_used: Optional[Iterable[str]] = None,
) -> str:
    """Classifies a task into 'computer_use', 'coding', or 'other'."""
    role_norm = str(role or "").strip().lower()
    if role_norm:
        if any(hint in role_norm for hint in _COMPUTER_USE_ROLE_HINTS):
            return "computer_use"
        if any(hint in role_norm for hint in _CODING_ROLE_HINTS):
            return "coding"

    cu_count = 0
    coding_count = 0
    for tool in tools_used or ():
        bucket = classify_tool_bucket(tool)
        if bucket == "computer_use":
            cu_count += 1
        elif bucket == "coding_terminal":
            coding_count += 1
    if cu_count > 0 or coding_count > 0:
        if cu_count >= coding_count and cu_count > 0:
            return "computer_use"
        return "coding"

    text_norm = str(task_text or "").strip().lower()
    if text_norm:
        cu_hits = sum(1 for kw in _COMPUTER_USE_TEXT_HINTS if kw in text_norm)
        coding_hits = sum(1 for kw in _CODING_TEXT_HINTS if kw in text_norm)
        if cu_hits > 0 or coding_hits > 0:
            if cu_hits > coding_hits:
                return "computer_use"
            if coding_hits > cu_hits:
                return "coding"
            return "computer_use"

    return "other"


def normalize_failure_reason(reason: Optional[str] = None) -> str:
    """Normalizes arbitrary failure descriptions into canonical failure_reason values."""
    if reason is None:
        return "none"
    raw = str(reason).strip()
    if not raw:
        return "none"

    norm = raw.lower().replace("-", "_").replace(" ", "_")
    if norm in CANONICAL_FAILURE_REASONS:
        return norm
    if norm in ("ok", "success", "passed", "pass", "completed"):
        return "none"
    if any(tok in norm for tok in ("schema", "parse", "json", "xml", "malformed", "format_error")):
        return "schema_parse_error"
    if any(tok in norm for tok in ("verif", "audit", "reject", "mismatch")):
        return "verifier_rejected"
    if any(tok in norm for tok in ("max_round", "max_step", "max_turn", "token_cap", "max_token", "context_limit", "budget")):
        return "max_rounds_or_token_cap"
    if any(tok in norm for tok in ("stuck", "loop", "stagnat", "repeat", "cycle", "no_progress")):
        return "loop_stuck"
    if any(tok in norm for tok in ("tool", "exec", "command", "subprocess", "blocked", "safety", "permission", "timeout")):
        return "tool_execution_error"
    return "other_error"


def _to_int(value: Any, default: int = 0) -> int:
    """Safely coerces numeric-like values to int."""
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value: Any) -> Optional[float]:
    """Safely coerces numeric-like values to float, returning None if absent/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _estimate_think_tokens(
    assistant_text: Optional[str],
    *,
    prefill_think: bool = False,
) -> int:
    """Estimates reasoning tokens from <think>/<thought> blocks (closed, prompt-opened, or unclosed)."""
    if not assistant_text:
        return 0

    text = assistant_text
    total_chars = 0

    # 1. Prompt-opened thinking block: text starts directly inside <think> or <thought>
    #    and closes before any opening tag appears, OR was truncated at max_tokens
    #    before any closing tag when `prefill_think=True`.
    close_match = _CLOSE_THINK_TAG_RE.search(text)
    open_match = _OPEN_THINK_TAG_RE.search(text)
    if close_match is not None and (open_match is None or close_match.start() < open_match.start()):
        prefix = text[: close_match.start()]
        total_chars += len(prefix)
        text = text[close_match.end() :]
    elif prefill_think and close_match is None and open_match is None:
        total_chars += len(text)
        text = ""

    # 2. Standard closed <think>...</think> and <thought>...</thought> blocks.
    def _consume_closed(match: re.Match[str]) -> str:
        nonlocal total_chars
        total_chars += len(match.group(2))
        return ""

    remainder = _THINK_BLOCK_RE.sub(_consume_closed, text)

    # 3. Trailing unclosed <think> or <thought> (e.g. truncated at max_tokens).
    unclosed = _OPEN_THINK_TAG_RE.search(remainder)
    if unclosed is not None:
        total_chars += len(remainder[unclosed.end() :])

    if total_chars <= 0:
        return 0
    return total_chars // 4 if total_chars >= 4 else 1


def _extract_usage_counts(
    usage_dict: Mapping[str, Any],
    assistant_text: Optional[str] = None,
    *,
    prefill_think: bool = False,
) -> Tuple[int, int, int, int, int, Optional[float], Optional[float]]:
    """Normalizes OpenAI and llama.cpp usage payloads into unified token/timing metrics."""
    prompt_details = usage_dict.get("prompt_tokens_details")
    prompt_details_map = prompt_details if isinstance(prompt_details, Mapping) else {}
    completion_details = usage_dict.get("completion_tokens_details")
    completion_details_map = completion_details if isinstance(completion_details, Mapping) else {}
    timings = usage_dict.get("timings")
    timings_map = timings if isinstance(timings, Mapping) else {}

    inp = _to_int(
        usage_dict.get("input")
        if usage_dict.get("input") is not None
        else usage_dict.get("prompt_tokens")
        if usage_dict.get("prompt_tokens") is not None
        else usage_dict.get("input_tokens")
        if usage_dict.get("input_tokens") is not None
        else usage_dict.get("prompt_n")
        if usage_dict.get("prompt_n") is not None
        else timings_map.get("prompt_n")
    )
    cache = _to_int(
        usage_dict.get("cache")
        if usage_dict.get("cache") is not None
        else usage_dict.get("cached_tokens")
        if usage_dict.get("cached_tokens") is not None
        else usage_dict.get("cache_tokens")
        if usage_dict.get("cache_tokens") is not None
        else usage_dict.get("cache_read_input_tokens")
        if usage_dict.get("cache_read_input_tokens") is not None
        else prompt_details_map.get("cached_tokens")
        if prompt_details_map.get("cached_tokens") is not None
        else usage_dict.get("cache_n")
        if usage_dict.get("cache_n") is not None
        else timings_map.get("cache_n")
    )
    out = _to_int(
        usage_dict.get("output")
        if usage_dict.get("output") is not None
        else usage_dict.get("completion_tokens")
        if usage_dict.get("completion_tokens") is not None
        else usage_dict.get("output_tokens")
        if usage_dict.get("output_tokens") is not None
        else usage_dict.get("predicted_n")
        if usage_dict.get("predicted_n") is not None
        else timings_map.get("predicted_n")
    )

    raw_reasoning = (
        usage_dict.get("reasoning")
        if usage_dict.get("reasoning") is not None
        else usage_dict.get("reasoning_tokens")
        if usage_dict.get("reasoning_tokens") is not None
        else completion_details_map.get("reasoning_tokens")
    )
    if raw_reasoning is not None:
        reasoning = _to_int(raw_reasoning)
    else:
        reasoning = _estimate_think_tokens(assistant_text, prefill_think=prefill_think)
        if out > 0:
            reasoning = min(reasoning, out)

    raw_total = (
        usage_dict.get("total")
        if usage_dict.get("total") is not None
        else usage_dict.get("total_tokens")
    )
    total = _to_int(raw_total) if raw_total is not None else (inp + out)

    ttft_sec = _to_float(usage_dict.get("ttft_sec"))
    if ttft_sec is None:
        ttft_sec = _to_float(usage_dict.get("prefill_latency_sec"))
    if ttft_sec is None:
        prompt_ms = _to_float(timings_map.get("prompt_ms"))
        if prompt_ms is not None:
            ttft_sec = prompt_ms / 1000.0

    tokens_per_sec = _to_float(usage_dict.get("tokens_per_sec"))
    if tokens_per_sec is None:
        tokens_per_sec = _to_float(usage_dict.get("decode_tokens_per_sec"))
    if tokens_per_sec is None:
        tokens_per_sec = _to_float(timings_map.get("predicted_per_second"))
    if tokens_per_sec is None:
        pred_ms = _to_float(timings_map.get("predicted_ms"))
        if pred_ms is not None and pred_ms > 0 and out > 0:
            tokens_per_sec = out / (pred_ms / 1000.0)

    return inp, cache, reasoning, out, total, ttft_sec, tokens_per_sec


class RunMetricsCollector:
    """Collects provenance, task outcome, token usage, and tool counts for a run."""

    def __init__(
        self,
        *,
        run_id: Optional[str] = None,
        enabled: Optional[bool] = None,
        model_id: Optional[str] = None,
        adapter_id: Optional[str] = None,
        loop_depth: int = 0,
        quantization: Optional[str] = None,
        loop_cd: Optional[str] = None,
        prompt_hash: Optional[str] = None,
        category: str = "other",
        completed: bool = False,
        verified_pass: Optional[bool] = None,
        failure_reason: Optional[str] = None,
        rounds: int = 0,
        wall_clock_sec: float = 0.0,
    ):
        if enabled is not None:
            self.enabled = bool(enabled)
        else:
            self.enabled = _env_flag_enabled(os.environ.get("FRIDAY_METRICS"), default=True)

        self.provenance: Dict[str, Any] = {
            "model_id": model_id,
            "adapter_id": adapter_id,
            "loop_depth": int(loop_depth),
            "quantization": quantization,
            "loop_cd": loop_cd,
            "prompt_hash": prompt_hash,
        }
        self.task: Dict[str, Any] = {
            "run_id": run_id,
            "category": category or "other",
            "completed": bool(completed),
            "verified_pass": verified_pass,
            "failure_reason": normalize_failure_reason(failure_reason),
            "rounds": int(rounds),
            "wall_clock_sec": float(wall_clock_sec),
        }
        self.tokens: Dict[str, Any] = {
            "input": 0,
            "cache": 0,
            "reasoning": 0,
            "output": 0,
            "total": 0,
            "ttft_sec": None,
            "tokens_per_sec": None,
        }
        self._decode_tokens_weighted: float = 0.0
        self._decode_time_sec: float = 0.0
        self._tps_samples: List[float] = []
        self.tools: Dict[str, int] = {
            "computer_use": 0,
            "coding_terminal": 0,
            "other_tools": 0,
            "tool_errors": 0,
            "tool_retries": 0,
            "schema_parse_errors": 0,
        }

    def record_usage(
        self,
        usage_dict: Optional[Mapping[str, Any]],
        assistant_text: Optional[str] = None,
        *,
        ttft_sec: Optional[float] = None,
        tokens_per_sec: Optional[float] = None,
        prefill_think: bool = False,
    ) -> None:
        """Accumulates normalized token usage and optional timing metrics."""
        if not self.enabled:
            return
        usage = usage_dict or {}
        inp, cache, reasoning, out, total, parsed_ttft, parsed_tps = _extract_usage_counts(
            usage,
            assistant_text=assistant_text,
            prefill_think=prefill_think,
        )
        self.tokens["input"] += inp
        self.tokens["cache"] += cache
        self.tokens["reasoning"] += reasoning
        self.tokens["output"] += out
        self.tokens["total"] += total

        effective_ttft = ttft_sec if ttft_sec is not None else parsed_ttft
        if effective_ttft is not None and self.tokens["ttft_sec"] is None:
            self.tokens["ttft_sec"] = float(effective_ttft)

        effective_tps = tokens_per_sec if tokens_per_sec is not None else parsed_tps
        if effective_tps is not None and effective_tps > 0:
            if out > 0:
                self._decode_tokens_weighted += float(out)
                self._decode_time_sec += float(out) / float(effective_tps)
                self.tokens["tokens_per_sec"] = round(
                    self._decode_tokens_weighted / self._decode_time_sec, 4
                )
            else:
                self._tps_samples.append(float(effective_tps))
                if self._decode_time_sec <= 0:
                    self.tokens["tokens_per_sec"] = round(
                        sum(self._tps_samples) / len(self._tps_samples), 4
                    )

    def record_tool_call(
        self,
        tool_name: str,
        *,
        success: bool = True,
        retried: bool = False,
    ) -> None:
        """Records a tool invocation into its classified bucket and error/retry counters."""
        if not self.enabled:
            return
        bucket = classify_tool_bucket(tool_name)
        self.tools[bucket] += 1
        if not success:
            self.tools["tool_errors"] += 1
        if retried:
            self.tools["tool_retries"] += 1

    def record_schema_parse_error(self, count: int = 1) -> None:
        """Increments the schema parse error counter."""
        if not self.enabled:
            return
        self.tools["schema_parse_errors"] += max(0, int(count))

    def record_round(self, count: int = 1) -> None:
        """Increments the executed round counter."""
        if not self.enabled:
            return
        self.task["rounds"] += max(0, int(count))

    def finalize(
        self,
        *,
        completed: Optional[bool] = None,
        verified_pass: Optional[bool] = None,
        failure_reason: Optional[str] = None,
        wall_clock_sec: Optional[float] = None,
        category: Optional[str] = None,
        rounds: Optional[int] = None,
    ) -> None:
        """Updates final task outcome fields."""
        if not self.enabled:
            return
        if completed is not None:
            self.task["completed"] = bool(completed)
        if verified_pass is not None:
            self.task["verified_pass"] = bool(verified_pass)
        if failure_reason is not None:
            self.task["failure_reason"] = normalize_failure_reason(failure_reason)
        if wall_clock_sec is not None:
            self.task["wall_clock_sec"] = float(wall_clock_sec)
        if category is not None:
            self.task["category"] = category
        if rounds is not None:
            self.task["rounds"] = int(rounds)

    def to_dict(self) -> Dict[str, Any]:
        """Returns the schema v1.0 metrics dictionary."""
        return {
            "schema_version": SCHEMA_VERSION,
            "provenance": dict(self.provenance),
            "task": dict(self.task),
            "tokens": dict(self.tokens),
            "tools": dict(self.tools),
        }

    def flush(self, ledger: Optional[RunLedger]) -> Optional[Path]:
        """Atomically writes metrics.json via RunLedger when enabled."""
        if not self.enabled or ledger is None:
            return None
        if self.task.get("run_id") is None:
            self.task["run_id"] = ledger.run_id
        return ledger.write_metrics(self.to_dict())


def _normalize_trace_mode(mode: Optional[str]) -> str:
    """Normalizes trace recording mode to 'off', 'all', or 'verified_only'."""
    if mode is None:
        return "off"
    norm = str(mode).strip().lower()
    if norm in ("", "0", "false", "off", "no", "n"):
        return "off"
    if norm in ("1", "true", "all", "yes", "y", "on"):
        return "all"
    if norm in ("verified_only", "verified-only", "verified", "pass", "passed"):
        return "verified_only"
    raise ValueError(f"Unsupported trajectory trace mode: {mode!r}")


def _sanitize_trace_value(value: Any, parent_key: Optional[str] = None) -> Any:
    """Recursively strips large inline base64 payloads while preserving screenshot_paths."""
    if parent_key == "screenshot_paths":
        if isinstance(value, list):
            return [str(item) for item in value]
        if isinstance(value, tuple):
            return [str(item) for item in value]
        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, str):
        if _INLINE_DATA_URI_RE.search(value):
            stripped = _INLINE_DATA_URI_RE.sub(_OMITTED_BASE64_PLACEHOLDER, value)
            if _is_large_base64(stripped, parent_key=parent_key):
                return _OMITTED_BASE64_PLACEHOLDER
            return stripped
        key_norm = str(parent_key or "").strip().lower()
        if _is_large_base64(value, parent_key=parent_key):
            return _OMITTED_BASE64_PLACEHOLDER
        if (key_norm in _BASE64_HINT_KEYS or key_norm.endswith("_b64")) and len(value) > 256:
            return _OMITTED_BASE64_PLACEHOLDER
        return value

    if isinstance(value, dict):
        return {
            str(k): _sanitize_trace_value(v, parent_key=str(k))
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [_sanitize_trace_value(item, parent_key=parent_key) for item in value]

    if isinstance(value, tuple):
        return [_sanitize_trace_value(item, parent_key=parent_key) for item in value]

    return value


class TrajectoryRecorder:
    """Sanitizes and persists conversation trajectories according to trace mode."""

    def __init__(self, mode: Optional[str] = None):
        raw_mode = mode if mode is not None else os.environ.get("FRIDAY_SAVE_TRACES")
        self.mode = _normalize_trace_mode(raw_mode)

    @staticmethod
    def sanitize_messages(messages: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Returns a deep-sanitized copy of messages with large base64 payloads omitted."""
        sanitized: List[Dict[str, Any]] = []
        for msg in messages:
            cleaned = _sanitize_trace_value(dict(msg))
            sanitized.append(cleaned if isinstance(cleaned, dict) else {"content": cleaned})
        return sanitized

    def record_and_flush(
        self,
        ledger: Optional[RunLedger],
        messages: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persists sanitized trajectory to trajectory.jsonl if permitted by mode."""
        if self.mode == "off" or ledger is None:
            return None

        meta = dict(metadata or {})
        verified_pass = bool(meta.get("verified_pass", False))
        if self.mode == "verified_only" and not verified_pass:
            return None

        sanitized_meta = _sanitize_trace_value(meta)
        record: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "metadata": sanitized_meta if isinstance(sanitized_meta, dict) else {},
            "messages": self.sanitize_messages(messages),
        }
        return ledger.append_trajectory(record)

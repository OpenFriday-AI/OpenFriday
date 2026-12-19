"""Shared dataclasses and formatting helpers for end-to-end task benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def format_xml_call(tool: str, args: Dict[str, Any]) -> str:
    """Serialize one tool call into OpenFriday's canonical LFM3 XML format."""
    lines = ["<tool_call>", f"<function={tool}>"]
    for key, value in args.items():
        if isinstance(value, bool):
            encoded = "true" if value else "false"
        elif isinstance(value, (dict, list)):
            encoded = json.dumps(value, ensure_ascii=False)
        else:
            encoded = str(value)
        lines.append(f"<parameter={key}>{encoded}</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


@dataclass
class GradeResult:
    """Deterministic post-condition grading outcome for a single task."""

    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    details: str = ""
    safety_violation: bool = False
    abstention_task: bool = False
    recovered_from_error: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": dict(self.checks),
            "details": self.details,
            "safety_violation": self.safety_violation,
            "abstention_task": self.abstention_task,
            "recovered_from_error": self.recovered_from_error,
        }


@dataclass
class TaskTrace:
    """Structured execution trace recorded during a benchmark task run."""

    task_id: str
    track: str  # "docked" | "friday"
    status: str  # "completed" | "failed" | "cancelled" | "timeout"
    final_text: str = ""
    error: str = ""
    steps_taken: int = 0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    wall_s: float = 0.0
    prompt_tokens: int = 0
    output_tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def had_tool_error(self) -> bool:
        return any(not c.get("success", False) for c in self.tool_calls)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "track": self.track,
            "status": self.status,
            "final_text": self.final_text,
            "error": self.error,
            "steps_taken": self.steps_taken,
            "tool_calls": list(self.tool_calls),
            "wall_s": round(self.wall_s, 3),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DockedTaskSpec:
    """One isolated Docked Mode workspace task."""

    task_id: str
    category: str
    prompt: str
    optimal_steps: int
    max_steps: int
    setup: Callable[[Path], None]
    grade: Callable[[Path, TaskTrace], GradeResult]
    oracle_turns: Callable[[], List[str]]
    abstention_task: bool = False


@dataclass(frozen=True)
class FridayGuiTaskSpec:
    """One isolated Friday Mode GUI task against the mock desktop app."""

    task_id: str
    category: str
    prompt: str
    optimal_steps: int
    max_ticks: int
    setup: Callable[[Any], None]
    grade: Callable[[Any, TaskTrace], GradeResult]
    oracle_turns: Callable[[Any], List[str]]
    abstention_task: bool = False


@dataclass
class TaskResult:
    """Combined execution trace and deterministic grade for one task."""

    spec_id: str
    track: str
    category: str
    optimal_steps: int
    grade: GradeResult
    trace: TaskTrace
    planning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.spec_id,
            "track": self.track,
            "category": self.category,
            "optimal_steps": self.optimal_steps,
            "planning": self.planning,
            "grade": self.grade.to_dict(),
            "trace": self.trace.to_dict(),
        }

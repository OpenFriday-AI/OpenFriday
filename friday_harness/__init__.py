"""
Friday Harness - Lightweight Cross-Platform Computer-Use System
===============================================================
Tuned for compact multimodal models (e.g., LFM3-Omni-2B).
Provides unified display/screen capture, mouse, keyboard, OS control, terminal execution,
and the 7 core daily workflows (email, web/search, documents/spreadsheets, messaging,
file/folder organization, calendars/todos, and media playback).
"""

import sys
from unittest.mock import MagicMock

# Guard against mouseinfo sys.exit when tkinter is not installed on Linux
if "mouseinfo" not in sys.modules:
    sys.modules["mouseinfo"] = MagicMock()

from .computer import FridayComputer
from .display import DisplayController, ScalingTarget
from .mouse import MouseController
from .keyboard import KeyboardController
from .os_control import OsController
from .terminal import TerminalController
from .files import FileController
from .browser import BrowserController
from .email_manager import EmailController
from .documents import DocumentController
from .communications import CommunicationController
from .calendar_todo import CalendarTodoController
from .media import MediaController
from .daily_tools import DailyToolsController
from .agent_loop import FridayAgentLoop
from .prompt_builder import HermesPromptBuilder, EnvironmentSnapshot, TaskContract
from .auditor import DeterministicAuditor, AuditReport
from .prompt import (
    get_compact_system_prompt,
    get_action_schema,
    LFM3_COMPACT_SYSTEM_PROMPT,
    LFM3_XML_SYSTEM_PROMPT
)
from .action_parser import ActionParser, ActionResult
from .safety import RiskTier, SafetyDecision, SafetyPolicy, redact_secrets
from .tool_registry import (
    CORE_GUI_TOOLS,
    CORE_NON_GUI_TOOLS,
    CORE_TOOL_NAMES,
    MCPClientProtocol,
    MCPServerConfig,
    ToolRegistry,
    ToolSpec,
    mcp_tool_name,
)
from .ledger import WorkspaceSnapshot, RunLedger
from .metrics import (
    RunMetricsCollector,
    TrajectoryRecorder,
    classify_task_category,
    classify_tool_bucket,
)
from .events import (
    GUI_OVERLAY_ACTIONS,
    AgentEvent,
    AgentEventEmitter,
    AgentEventType,
    AgentPhase,
    attach_overlay_metadata,
    build_overlay_metadata,
)
from .planner import PlanStepStatus, PlanStep, TaskPlan, TaskPlanner
from .subagents import (
    SharedBlackboard,
    SubAgentSpec,
    SubAgentRegistry,
    SubAgentStepResult,
    SubAgentRunner,
)
from .verifier import (
    VerificationEvidence,
    VerificationCheck,
    VerificationReport,
    VerificationSubAgent,
)

__all__ = [
    "FridayComputer",
    "DisplayController",
    "ScalingTarget",
    "MouseController",
    "KeyboardController",
    "OsController",
    "TerminalController",
    "FileController",
    "BrowserController",
    "EmailController",
    "DocumentController",
    "CommunicationController",
    "CalendarTodoController",
    "MediaController",
    "DailyToolsController",
    "FridayAgentLoop",
    "HermesPromptBuilder",
    "EnvironmentSnapshot",
    "TaskContract",
    "DeterministicAuditor",
    "AuditReport",
    "ActionParser",
    "ActionResult",
    "RiskTier",
    "SafetyDecision",
    "SafetyPolicy",
    "redact_secrets",
    "CORE_TOOL_NAMES",
    "CORE_NON_GUI_TOOLS",
    "CORE_GUI_TOOLS",
    "MCPServerConfig",
    "MCPClientProtocol",
    "ToolSpec",
    "ToolRegistry",
    "mcp_tool_name",
    "WorkspaceSnapshot",
    "RunLedger",
    "RunMetricsCollector",
    "TrajectoryRecorder",
    "classify_task_category",
    "classify_tool_bucket",
    "AgentPhase",
    "AgentEventType",
    "AgentEvent",
    "AgentEventEmitter",
    "GUI_OVERLAY_ACTIONS",
    "build_overlay_metadata",
    "attach_overlay_metadata",
    "PlanStepStatus",
    "PlanStep",
    "TaskPlan",
    "TaskPlanner",
    "SharedBlackboard",
    "SubAgentSpec",
    "SubAgentRegistry",
    "SubAgentStepResult",
    "SubAgentRunner",
    "VerificationEvidence",
    "VerificationCheck",
    "VerificationReport",
    "VerificationSubAgent",
    "get_compact_system_prompt",
    "get_action_schema",
    "LFM3_COMPACT_SYSTEM_PROMPT",
    "LFM3_XML_SYSTEM_PROMPT",
]

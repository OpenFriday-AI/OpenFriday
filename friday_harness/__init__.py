"""
Friday Harness — Core Cross-Platform Computer-Use & Persistent Runtime
======================================================================
Provides OS/file/terminal/browser/GUI primitives, fail-closed safety & OS
sandboxing, unified Core ToolRegistry + MCP clients, knowledge delegation,
adaptive screen perception, and the persistent async `FridayRuntime`.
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
from .documents import DocumentController
from .media import MediaController
from .auditor import DeterministicAuditor, AuditReport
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
from .verifier import (
    VerificationEvidence,
    VerificationCheck,
    VerificationReport,
    VerificationSubAgent,
)
from .runtime import (
    FridayRuntime,
    FridayRuntimeService,
    MemoryCore,
    PerceptionService,
    PolicyBroker,
    ToolExecutor,
    TurnRunner,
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
    "DocumentController",
    "MediaController",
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
    "AgentEvent",
    "AgentEventEmitter",
    "AgentEventType",
    "AgentPhase",
    "GUI_OVERLAY_ACTIONS",
    "attach_overlay_metadata",
    "build_overlay_metadata",
    "VerificationEvidence",
    "VerificationCheck",
    "VerificationReport",
    "VerificationSubAgent",
    "FridayRuntime",
    "FridayRuntimeService",
    "MemoryCore",
    "PerceptionService",
    "PolicyBroker",
    "ToolExecutor",
    "TurnRunner",
]

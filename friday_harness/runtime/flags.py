"""
Runtime transition flag plumbing (Phases 0-7 of CLEANUP_AND_WIRING_PLAN.md).

`FRIDAY_RUNTIME_ENGINE` selects which production execution path the desktop UI
uses:

    runtime  -> shared persistent `FridayRuntime` path via `RuntimeBridge` (default as of Phase 7)
    legacy   -> legacy agent-loop/worker pipeline (one-release opt-out via FRIDAY_RUNTIME_ENGINE=legacy)

The environment variable takes precedence over the persisted config value so
developers and CI can force either path without mutating user settings.
"""

from __future__ import annotations

import os
from typing import Optional

RUNTIME_ENGINE_ENV = "FRIDAY_RUNTIME_ENGINE"
VALID_RUNTIME_ENGINES = ("legacy", "runtime")
DEFAULT_RUNTIME_ENGINE = "runtime"


def normalize_runtime_engine(value: Optional[str]) -> str:
    raw = str(value or "").strip().lower()
    return raw if raw in VALID_RUNTIME_ENGINES else DEFAULT_RUNTIME_ENGINE


def resolve_runtime_engine(configured: Optional[str] = None) -> str:
    """Resolve the active runtime engine: env override > config > default."""
    env_value = os.environ.get(RUNTIME_ENGINE_ENV)
    if env_value is not None and env_value.strip():
        return normalize_runtime_engine(env_value)
    return normalize_runtime_engine(configured)

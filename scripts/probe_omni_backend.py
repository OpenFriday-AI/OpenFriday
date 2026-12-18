#!/usr/bin/env python3
"""
Probe the active LFM3-Omni-2B OmniAdapter backends and print their verified
CapabilityMatrix as JSON.

Usage:
    python3 scripts/probe_omni_backend.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_bridge.omni_adapter import probe_backend_capabilities  # noqa: E402


def main() -> int:
    matrix = asyncio.run(probe_backend_capabilities(PROJECT_ROOT))
    print(json.dumps(matrix, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

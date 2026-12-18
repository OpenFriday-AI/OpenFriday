#!/usr/bin/env python3
"""
OpenFriday Headless CLI
=======================
Thin CLI client over the shared persistent `FridayRuntimeService`.

Examples:
  openfriday --prompt "Summarize my project README"
  openfriday --diagnostics
  openfriday --probe
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_bridge.omni_adapter import LlamaServerOmniAdapter
from friday_harness.runtime.service import FridayRuntimeService


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


async def _run_cli(args: argparse.Namespace) -> int:
    adapter = LlamaServerOmniAdapter(project_root=PROJECT_ROOT)
    if args.probe:
        caps = await adapter.capabilities()
        print(json.dumps(caps.to_dict(), indent=2))
        return 0

    service = FridayRuntimeService(
        adapter=adapter,
        project_root=PROJECT_ROOT,
        enable_mcp=not args.no_mcp,
    )
    service.start()
    try:
        if args.diagnostics:
            print(json.dumps(service.diagnostics_snapshot(), indent=2, default=str))
            return 0

        if args.prompt:
            res = await service.submit_text(args.prompt)
            if res.get("text"):
                print(res["text"])
            if res.get("status") != "completed":
                print(f"[{res.get('status')}] {res.get('error', '')}", file=sys.stderr)
                return 1
            return 0

        # Interactive headless REPL
        print("OpenFriday Runtime CLI (type 'exit' or Ctrl-D to quit)")
        while True:
            try:
                line = input("friday> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line.lower() in ("exit", "quit"):
                if line.lower() in ("exit", "quit"):
                    break
                continue
            res = await service.submit_text(line)
            print(res.get("text") or f"[{res.get('status')}] {res.get('error', '')}")
        return 0
    finally:
        service.shutdown()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenFriday headless runtime CLI")
    parser.add_argument("--prompt", "-p", type=str, default="", help="Run a single text prompt")
    parser.add_argument("--probe", action="store_true", help="Print backend capability matrix JSON")
    parser.add_argument("--diagnostics", action="store_true", help="Print runtime diagnostics JSON")
    parser.add_argument("--no-mcp", action="store_true", help="Disable MCP server connections")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    raise SystemExit(main())

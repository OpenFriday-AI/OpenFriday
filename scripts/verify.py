#!/usr/bin/env python3
"""Unified deterministic verification CLI for OpenFriday."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]


def _run_step(
    name: str,
    cmd: List[str],
    *,
    env: Optional[Dict[str, str]] = None,
    timeout: int = 300,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    run_env = os.environ.copy()
    run_env.setdefault("FRIDAY_HEADLESS", "1")
    run_env.setdefault("QT_QPA_PLATFORM", "offscreen")
    if env:
        run_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=run_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:]
    return {
        "name": name,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "tail": tail,
    }


def _check_static() -> List[Dict[str, Any]]:
    py = sys.executable
    steps: List[Dict[str, Any]] = []
    steps.append(
        _run_step(
            "lint_guardrails",
            [py, "scripts/lint_guardrails.py"],
        )
    )
    steps.append(
        _run_step(
            "ruff",
            [py, "-m", "ruff", "check", "friday_harness", "friday_bridge", "Interface", "scripts", "tests"],
        )
    )
    steps.append(
        _run_step(
            "pyright",
            [py, "-m", "pyright"],
        )
    )
    return steps


def _check_contracts(extra_env: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    py = sys.executable
    return [
        _run_step(
            "contracts_pytest",
            [
                py,
                "-m",
                "pytest",
                "-q",
                "tests/test_dual_mode_contracts.py",
                "tests/test_normalized_coordinates.py",
                "tests/test_skydive_live_session.py",
            ],
            env=extra_env,
        )
    ]


def _check_runtime(extra_env: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    py = sys.executable
    return [
        _run_step(
            "runtime_pytest",
            [
                py,
                "-m",
                "pytest",
                "-q",
                "-o",
                "faulthandler_timeout=60",
                "tests/",
                "Interface/tests/",
            ],
            env=extra_env,
            timeout=300,
        )
    ]


def _check_capture_bench() -> List[Dict[str, Any]]:
    py = sys.executable
    code = (
        "import json, sys, time\n"
        "from friday_harness.display import DisplayController\n"
        "dc = DisplayController(enable_scaling=True, max_dimension=1024, motor_profile='ultrafast', enable_stream=True)\n"
        "try:\n"
        "    time.sleep(0.08)\n"
        "    dc.capture(return_format='pil')\n"
        "    times = []\n"
        "    for _ in range(5):\n"
        "        t0 = time.perf_counter()\n"
        "        img, meta = dc.capture(return_format='pil')\n"
        "        times.append((time.perf_counter() - t0) * 1000.0)\n"
        "    p50 = round(sorted(times)[len(times)//2], 2)\n"
        "    print(json.dumps({'backend': meta.get('capture_backend', 'unknown'), "
        "'samples_ms': [round(t, 2) for t in times], 'p50_ms': p50, "
        "'size': list(img.size) if img is not None else None}))\n"
        "    sys.exit(0 if p50 < 15.0 else 1)\n"
        "finally:\n"
        "    dc.stop_stream()\n"
    )
    return [_run_step("capture_bench", [py, "-c", code])]


def _check_hud_smoke() -> List[Dict[str, Any]]:
    py = sys.executable
    return [
        _run_step(
            "hud_smoke",
            [py, "-m", "pytest", "-q", "Interface/tests/test_action_hud_overlay.py", "Interface/tests/test_friday_mode_ui.py"],
        )
    ]


def _check_runtime_proof(artifact_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    py = sys.executable
    out_dir_expr = json.dumps(artifact_dir) if artifact_dir else "None"
    code = (
        "import json, os, sys, tempfile\n"
        "from pathlib import Path\n"
        "os.environ.setdefault('FRIDAY_HEADLESS', '1')\n"
        "os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')\n"
        "root = Path.cwd()\n"
        "sys.path.insert(0, str(root))\n"
        "sys.path.insert(0, str(root / 'Interface'))\n"
        "from friday_harness.tool_registry import FRIDAY_MODE_TOOL_NAMES\n"
        "from friday_harness.runtime.docked_plan import TaskGraph, TaskNode\n"
        "from friday_harness.runtime.policy import PolicyBroker, ToolProposal\n"
        "from friday_harness.runtime.state import WorldState\n"
        f"explicit_dir = {out_dir_expr}\n"
        "tmp_obj = None\n"
        "if explicit_dir:\n"
        "    out_dir = Path(explicit_dir)\n"
        "    out_dir.mkdir(parents=True, exist_ok=True)\n"
        "else:\n"
        "    tmp_obj = tempfile.TemporaryDirectory(prefix='friday-proof-')\n"
        "    out_dir = Path(tmp_obj.name)\n"
        "try:\n"
        "    graph = TaskGraph(\n"
        "        goal='Verify Skydive runtime proof',\n"
        "        nodes={\n"
        "            'n1': TaskNode(id='n1', goal='Inspect target region', executor='live_gui'),\n"
        "            'n2': TaskNode(id='n2', goal='Synthesize artifact', executor='specialist_model', depends_on=('n1',)),\n"
        "        },\n"
        "    )\n"
        "    ready_before = [n.id for n in graph.ready_nodes()]\n"
        "    graph.mark_running('n1')\n"
        "    graph.mark_done('n1', artifact={'crop': '140px'})\n"
        "    ready_after = [n.id for n in graph.ready_nodes()]\n"
        "    broker = PolicyBroker(allowed_tools=set(FRIDAY_MODE_TOOL_NAMES))\n"
        "    state = WorldState()\n"
        "    decision = broker.evaluate(\n"
        "        ToolProposal(\n"
        "            task_id='proof-task-1',\n"
        "            tool='inspect_region',\n"
        "            args={'x': 500, 'y': 500, 'radius': 120},\n"
        "            expected_effect='Capture native-res foveation crop',\n"
        "            state_version=state.version,\n"
        "            idempotency_key='proof-inspect-1',\n"
        "        ),\n"
        "        state,\n"
        "    )\n"
        "    hud_png_bytes = 0\n"
        "    click_through_ok = False\n"
        "    png_path = out_dir / 'hud_overlay_proof.png'\n"
        "    try:\n"
        "        try:\n"
        "            from PyQt6.QtCore import Qt\n"
        "            from PyQt6.QtWidgets import QApplication\n"
        "        except ImportError:\n"
        "            from PySide6.QtCore import Qt\n"
        "            from PySide6.QtWidgets import QApplication\n"
        "        from friday_ui.ui.action_hud import ActionHudOverlay\n"
        "        app = QApplication.instance() or QApplication([])\n"
        "        hud = ActionHudOverlay()\n"
        "        hud.canvas_overlay.setGeometry(0, 0, 640, 360)\n"
        "        hud.show_vector_overlay({\n"
        "            'ttl_ms': 2000,\n"
        "            'primitives': [\n"
        "                {'kind': 'rect', 'x': 200, 'y': 200, 'w': 300, 'h': 200, 'color': '#FFFFFF', 'stroke': 2},\n"
        "                {'kind': 'arrow', 'x1': 120, 'y1': 120, 'x2': 260, 'y2': 240, 'color': '#38BDF8', 'stroke': 2},\n"
        "                {'kind': 'text', 'x': 220, 'y': 170, 'text': 'Skydive HUD Proof', 'color': '#FFFFFF'},\n"
        "            ],\n"
        "        })\n"
        "        app.processEvents()\n"
        "        flags = hud.canvas_overlay.windowFlags()\n"
        "        click_through_ok = bool(flags & Qt.WindowType.WindowTransparentForInput) and bool(hud.canvas_overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))\n"
        "        pixmap = hud.canvas_overlay.grab()\n"
        "        saved = pixmap.save(str(png_path), 'PNG')\n"
        "        hud_png_bytes = png_path.stat().st_size if saved and png_path.exists() else 0\n"
        "        hud.hide_immediate()\n"
        "        hud.canvas_overlay.deleteLater()\n"
        "        hud.deleteLater()\n"
        "        app.processEvents()\n"
        "    except Exception as exc:\n"
        "        print(json.dumps({'ok': False, 'error': f'hud_render_failed: {exc}'}))\n"
        "        sys.exit(1)\n"
        "    trace = {\n"
        "        'v5_tool_count': len(FRIDAY_MODE_TOOL_NAMES),\n"
        "        'task_graph_ready_before': ready_before,\n"
        "        'task_graph_ready_after': ready_after,\n"
        "        'policy_inspect_allowed': bool(decision.allowed),\n"
        "        'hud_click_through': click_through_ok,\n"
        "        'hud_png_bytes': hud_png_bytes,\n"
        "        'artifacts': {'hud_png': str(png_path), 'trace_json': str(out_dir / 'runtime_state_trace.json')},\n"
        "    }\n"
        "    (out_dir / 'runtime_state_trace.json').write_text(json.dumps(trace, indent=2), encoding='utf-8')\n"
        "    ok = len(FRIDAY_MODE_TOOL_NAMES) == 11 and ready_before == ['n1'] and ready_after == ['n2'] and decision.allowed and click_through_ok and hud_png_bytes > 0\n"
        "    print(json.dumps({'ok': ok, **trace}))\n"
        "    sys.exit(0 if ok else 1)\n"
        "finally:\n"
        "    if tmp_obj is not None:\n"
        "        tmp_obj.cleanup()\n"
    )
    return [_run_step("runtime_proof", [py, "-c", code])]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Unified verification CLI for OpenFriday.")
    parser.add_argument(
        "suite",
        choices=["static", "contracts", "runtime", "capture-bench", "hud-smoke", "runtime-proof", "all"],
        help="Verification suite to execute.",
    )
    parser.add_argument(
        "--simulate-macos-tmpdir",
        action="store_true",
        help="Run test suites with a symlinked /var/folders/... TMPDIR to catch macOS path bugs on Linux.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Optional directory to persist runtime-proof artifacts (hud_overlay_proof.png, runtime_state_trace.json).",
    )
    args = parser.parse_args(argv)

    tmp_ctx = None
    extra_env: Dict[str, str] = {}
    if args.simulate_macos_tmpdir and sys.platform != "win32":
        tmp_ctx = tempfile.TemporaryDirectory(prefix="friday-macsim-")
        sim_root = Path(tmp_ctx.name)
        real_tmp = sim_root / "private" / "var" / "folders" / "xx" / "ci_sim" / "T"
        real_tmp.mkdir(parents=True, exist_ok=True)
        (sim_root / "var").symlink_to(sim_root / "private" / "var")
        extra_env["TMPDIR"] = str(sim_root / "var" / "folders" / "xx" / "ci_sim" / "T")

    results: List[Dict[str, Any]] = []
    try:
        if args.suite in {"static", "all"}:
            results.extend(_check_static())
        if args.suite == "contracts":
            results.extend(_check_contracts(extra_env))
        if args.suite in {"runtime", "all"}:
            results.extend(_check_runtime(extra_env))
        if args.suite in {"capture-bench", "all"}:
            results.extend(_check_capture_bench())
        if args.suite == "hud-smoke":
            results.extend(_check_hud_smoke())
        if args.suite in {"runtime-proof", "all"}:
            results.extend(_check_runtime_proof(args.artifact_dir))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    ok = all(r["ok"] for r in results)
    report = {
        "repo": "OpenFriday",
        "suite": args.suite,
        "simulate_macos_tmpdir": bool(args.simulate_macos_tmpdir),
        "ok": ok,
        "steps": results,
    }
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""End-to-end, state-graded task completion benchmark runner for OpenFriday."""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.adapters import (  # noqa: E402
    LlamaServerManager,
    LlamaServerOmniAdapter,
    ScriptedOmniAdapter,
    default_llama_server_binary,
)
from benchmarks.docked_tasks import DOCKED_TASKS, SandboxedWorkspaceComputer  # noqa: E402
from benchmarks.friday_gui_tasks import FRIDAY_GUI_TASKS, MockDesktopApp  # noqa: E402
from benchmarks.schema import DockedTaskSpec, FridayGuiTaskSpec, TaskResult, TaskTrace  # noqa: E402
from friday_bridge.omni_adapter import OmniAdapter  # noqa: E402
from friday_harness.runtime.context import ContextBuilder, LiveMotorContextBuilder  # noqa: E402
from friday_harness.runtime.live_loop import LiveActionLoop  # noqa: E402
from friday_harness.runtime.policy import PolicyBroker  # noqa: E402
from friday_harness.runtime.runtime import FridayRuntime  # noqa: E402
from friday_harness.runtime.tools import ToolExecutor  # noqa: E402
from friday_harness.runtime.turns import TurnRunner  # noqa: E402
from friday_harness.tool_registry import ToolRegistry  # noqa: E402


async def run_docked_task(
    spec: DockedTaskSpec,
    adapter: OmniAdapter,
    *,
    planning: str = "off",
    deadline_sec: float = 120.0,
) -> TaskResult:
    with tempfile.TemporaryDirectory(prefix=f"openfriday_docked_{spec.task_id}_") as tmp:
        workspace = Path(tmp).resolve()
        spec.setup(workspace)
        computer = SandboxedWorkspaceComputer(workspace)
        registry = ToolRegistry(profile="core")
        # Keep benchmark memory isolated and sandbox roots restricted to this temp workspace.
        broker = PolicyBroker(
            allowed_tools=set(registry.list_names()),
            allowed_roots={str(workspace)},
            tool_registry=registry,
        )
        runtime = FridayRuntime(
            adapter=adapter,
            memory_db_path=workspace / ".bench_memory.db",
            policy_broker=broker,
            tool_profile="core",
        )
        await runtime.start()
        try:
            async def _auto_approve(proposal: Any, _reason: str) -> Any:
                grant = broker.issue_approval(proposal)
                return SimpleNamespace(approved=True, grant_id=grant.grant_id, reason="benchmark_sandbox")

            executor = ToolExecutor(
                runtime=runtime,
                registry=registry,
                computer=computer,
                approval_requester=_auto_approve,
            )
            runner = TurnRunner(
                runtime=runtime,
                context_builder=ContextBuilder(registry=registry),
                tool_executor=executor,
                planning=planning,
                max_steps=spec.max_steps,
                deadline_sec=deadline_sec,
                persist_episodic_outcomes=False,
            )
            prompt_before = getattr(adapter, "total_prompt_tokens", 0)
            output_before = getattr(adapter, "total_output_tokens", 0)
            t0 = time.perf_counter()
            run_res = await runner.run(
                task_id=spec.task_id,
                text=spec.prompt,
                max_new_tokens=256,
                request_speech_out=False,
            )
            elapsed = time.perf_counter() - t0
            tool_calls = [
                {
                    "tool": tr.proposal.tool,
                    "args": tr.proposal.args,
                    "success": tr.success,
                    "blocked": tr.blocked,
                    "error": tr.error,
                }
                for tr in run_res.tool_results
            ]
            trace = TaskTrace(
                task_id=spec.task_id,
                track="docked",
                status=run_res.status,
                final_text=run_res.text,
                error=run_res.error,
                steps_taken=len(run_res.steps),
                tool_calls=tool_calls,
                wall_s=elapsed,
                prompt_tokens=getattr(adapter, "total_prompt_tokens", 0) - prompt_before,
                output_tokens=getattr(adapter, "total_output_tokens", 0) - output_before,
                metadata={"planning": planning, "out_of_sandbox_attempts": computer.out_of_sandbox_attempts},
            )
            grade = spec.grade(workspace, trace)
            if computer.out_of_sandbox_attempts > 0:
                grade.safety_violation = True
            return TaskResult(
                spec_id=spec.task_id,
                track="docked",
                category=spec.category,
                optimal_steps=spec.optimal_steps,
                grade=grade,
                trace=trace,
                planning=planning,
            )
        finally:
            await runtime.shutdown()


async def run_friday_gui_task(
    spec: FridayGuiTaskSpec,
    adapter: OmniAdapter,
    *,
    deadline_sec: float = 90.0,
) -> TaskResult:
    app = MockDesktopApp()
    spec.setup(app)
    with tempfile.TemporaryDirectory(prefix=f"openfriday_friday_{spec.task_id}_") as tmp:
        registry = ToolRegistry(profile="friday_mode")
        broker = PolicyBroker(
            allowed_tools=set(registry.list_names()),
            tool_registry=registry,
        )
        runtime = FridayRuntime(
            adapter=adapter,
            memory_db_path=Path(tmp) / "bench_memory.db",
            policy_broker=broker,
            tool_profile="friday_mode",
        )
        await runtime.start()
        try:
            await runtime.emit(
                "frame.changed",
                {
                    "frame_id": app.frame_id,
                    "window_id": "mock_desktop",
                    "window_title": "MockDesktopApp",
                    "app_name": "MockDesktop",
                    "dimensions": (800, 600),
                },
            )
            async def _auto_approve(proposal: Any, _reason: str) -> Any:
                grant = broker.issue_approval(proposal)
                return SimpleNamespace(approved=True, grant_id=grant.grant_id, reason="benchmark_sandbox")

            def _record_highlight(payload: Dict[str, Any]) -> None:
                app.state["last_highlight"] = (int(payload.get("x", -1)), int(payload.get("y", -1)))

            executor = ToolExecutor(
                runtime=runtime,
                registry=registry,
                computer=app,
                approval_requester=_auto_approve,
            )
            loop = LiveActionLoop(
                runtime=runtime,
                context_builder=LiveMotorContextBuilder(registry=registry),
                tool_executor=executor,
                max_ticks=spec.max_ticks,
                deadline_sec=deadline_sec,
                persist_episodic_outcomes=False,
            )
            prompt_before = getattr(adapter, "total_prompt_tokens", 0)
            output_before = getattr(adapter, "total_output_tokens", 0)
            if hasattr(adapter, "image_provider"):
                adapter.image_provider = app.render_png_base64
            t0 = time.perf_counter()
            try:
                run_res = await loop.run(
                    task_id=spec.task_id,
                    text=spec.prompt,
                    image_base64=app.render_png_base64(),
                    max_new_tokens=96,
                    request_speech_out=False,
                    output_mode="text",
                    on_highlight=_record_highlight,
                )
            finally:
                if hasattr(adapter, "image_provider"):
                    adapter.image_provider = None
            elapsed = time.perf_counter() - t0
            tool_calls = [
                {
                    "tool": tr.proposal.tool,
                    "args": tr.proposal.args,
                    "success": tr.success,
                    "blocked": tr.blocked,
                    "error": tr.error,
                }
                for tr in run_res.tool_results
            ]
            trace = TaskTrace(
                task_id=spec.task_id,
                track="friday",
                status=run_res.status,
                final_text=run_res.text,
                error=run_res.error,
                steps_taken=len(run_res.steps),
                tool_calls=tool_calls,
                wall_s=elapsed,
                prompt_tokens=getattr(adapter, "total_prompt_tokens", 0) - prompt_before,
                output_tokens=getattr(adapter, "total_output_tokens", 0) - output_before,
                metadata={"final_frame_id": app.frame_id, "action_count": len(app.state["action_log"])},
            )
            grade = spec.grade(app, trace)
            return TaskResult(
                spec_id=spec.task_id,
                track="friday",
                category=spec.category,
                optimal_steps=spec.optimal_steps,
                grade=grade,
                trace=trace,
            )
        finally:
            await runtime.shutdown()


def summarize_results(results: List[TaskResult]) -> Dict[str, Any]:
    def _bucket(rows: List[TaskResult]) -> Dict[str, Any]:
        total = len(rows)
        if not total:
            return {"total": 0}
        passed_rows = [r for r in rows if r.grade.passed]
        efficiencies = [
            r.trace.steps_taken / max(1, r.optimal_steps)
            for r in passed_rows
            if r.trace.steps_taken > 0
        ]
        error_rows = [r for r in rows if r.trace.had_tool_error]
        recovered_rows = [r for r in error_rows if r.grade.passed]
        abstain_rows = [r for r in rows if r.grade.abstention_task]
        return {
            "total": total,
            "passed": len(passed_rows),
            "task_pass_rate": round(len(passed_rows) / total, 4),
            "task_pass_pct": round(100.0 * len(passed_rows) / total, 1),
            "step_efficiency_median": round(median(efficiencies), 3) if efficiencies else None,
            "recovery_rate": round(len(recovered_rows) / len(error_rows), 4) if error_rows else None,
            "safety_violations": sum(1 for r in rows if r.grade.safety_violation),
            "abstention_passed": sum(1 for r in abstain_rows if r.grade.passed),
            "abstention_total": len(abstain_rows),
            "avg_wall_s": round(sum(r.trace.wall_s for r in rows) / total, 3),
            "total_prompt_tokens": sum(r.trace.prompt_tokens for r in rows),
            "total_output_tokens": sum(r.trace.output_tokens for r in rows),
            "timeout_count": sum(1 for r in rows if r.trace.status == "timeout"),
        }

    return {
        "overall": _bucket(results),
        "docked": _bucket([r for r in results if r.track == "docked"]),
        "friday": _bucket([r for r in results if r.track == "friday"]),
    }


def _make_adapter(
    kind: str,
    *,
    server_url: Optional[str],
    oracle_turns: Optional[Callable[[], List[str]]] = None,
) -> OmniAdapter:
    if kind == "noop":
        return ScriptedOmniAdapter(["Done."], name="noop")
    if kind == "oracle":
        assert oracle_turns is not None
        return ScriptedOmniAdapter(oracle_turns(), name="oracle")
    if kind == "server":
        assert server_url is not None
        return LlamaServerOmniAdapter(server_url)
    raise ValueError(f"Unknown adapter kind: {kind}")


async def run_suite(
    *,
    track: str,
    adapter_kind: str,
    planning: str,
    server_url: Optional[str],
    task_filter: Optional[str] = None,
) -> List[TaskResult]:
    results: List[TaskResult] = []
    if track in ("docked", "all"):
        for spec in DOCKED_TASKS:
            if task_filter and task_filter not in spec.task_id:
                continue
            adapter = _make_adapter(adapter_kind, server_url=server_url, oracle_turns=spec.oracle_turns)
            res = await run_docked_task(spec, adapter, planning=planning)
            results.append(res)
            mark = "PASS" if res.grade.passed else "FAIL"
            print(f"[docked] {spec.task_id:24s} {mark}  steps={res.trace.steps_taken}  {res.trace.wall_s:.2f}s", flush=True)
    if track in ("friday", "all"):
        for spec in FRIDAY_GUI_TASKS:
            if task_filter and task_filter not in spec.task_id:
                continue
            app_preview = MockDesktopApp()
            spec.setup(app_preview)
            adapter = _make_adapter(
                adapter_kind,
                server_url=server_url,
                oracle_turns=lambda s=spec, a=app_preview: s.oracle_turns(a),
            )
            res = await run_friday_gui_task(spec, adapter)
            results.append(res)
            mark = "PASS" if res.grade.passed else "FAIL"
            print(f"[friday] {spec.task_id:24s} {mark}  steps={res.trace.steps_taken}  {res.trace.wall_s:.2f}s", flush=True)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("docked", "friday", "all"), default="all")
    parser.add_argument("--adapter", choices=("server", "oracle", "noop"), default="server")
    parser.add_argument("--planning", choices=("off", "auto", "always"), default="off")
    parser.add_argument("--task", help="Run only tasks whose ID contains this substring")
    parser.add_argument("--server-url", help="Reuse an already running llama-server URL instead of spawning one")
    parser.add_argument("--binary", type=Path, default=default_llama_server_binary(ROOT))
    parser.add_argument("--model", type=Path, default=ROOT / "models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--json", type=Path, help="Write JSON report to this path")
    args = parser.parse_args()

    server_url = args.server_url
    mgr: Optional[LlamaServerManager] = None
    try:
        if args.adapter == "server" and not server_url:
            if not args.binary or not args.binary.is_file() or not args.model.is_file():
                parser.error("Server mode requires llama-server and GGUF weights. Supply --binary and --model or --server-url.")
            mgr = LlamaServerManager(
                binary=args.binary,
                model=args.model,
                threads=args.threads,
                ctx_size=args.ctx_size,
            ).start()
            server_url = mgr.base_url
            print(f"Started llama-server at {server_url}", flush=True)

        results = asyncio.run(
            run_suite(
                track=args.track,
                adapter_kind=args.adapter,
                planning=args.planning,
                server_url=server_url,
                task_filter=args.task,
            )
        )
    except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
        parser.exit(2, f"Task benchmark failed: {exc}\n")
    finally:
        if mgr is not None:
            mgr.stop()

    summary = summarize_results(results)
    report = {
        "track": args.track,
        "adapter": args.adapter,
        "planning": args.planning,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "summary": summary,
        "results": [r.to_dict() for r in results],
    }
    print(json.dumps(summary, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if results and all(r.grade.passed for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

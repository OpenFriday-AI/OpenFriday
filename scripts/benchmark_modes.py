"""Compare OpenFriday first decisions without dispatching tools or capturing the desktop."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from friday_bridge.omni_adapter import FakeOmniAdapter, TurnInputs  # noqa: E402
from friday_harness.runtime.service import FridayRuntimeService  # noqa: E402
from friday_bridge.inference_connector import InferenceConnector  # noqa: E402
from friday_harness.metrics import is_thinking_enabled  # noqa: E402
from friday_harness.runtime.context import ContextBuilder, LiveMotorContextBuilder  # noqa: E402
from friday_harness.runtime.tools import parse_tool_calls  # noqa: E402
from friday_harness.tool_registry import ToolRegistry  # noqa: E402

MODES = ("friday_mode", "docked")


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    tool: str
    args: dict
    modes: tuple[str, ...] = MODES


CASES = (
    Case("reply", "Reply with exactly the word Ready and nothing else.", "", {}),
    Case("click", "Single left click at x=320, y=240.", "click", {"x": 320, "y": 240}),
    Case("type", "Type exactly Blue Finch into the focused field.", "type_text", {"text": "Blue Finch"}),
    Case("enter", "Press the Enter key once.", "press_key", {"key": "enter"}),
    Case("guide", "Show me where Settings is at x=410, y=64 without clicking.",
         "highlight", {"x": 410, "y": 64}, ("friday_mode",)),
    Case("read", "Read the file notes.txt in the current directory.", "read_file", {"path": "notes.txt"}, ("docked",)),
)


def generate(binary: Path, model: Path, threads: int, inputs: TurnInputs) -> tuple[str, str]:
    prompt = InferenceConnector()._build_chatml_prompt(inputs.text, inputs.system_prompt)
    cmd = [str(binary.resolve()), "-m", str(model), "-t", str(threads), "-c", "8192", "-n", str(inputs.max_new_tokens),
           "--temp", "0", "--seed", "42", "--no-display-prompt", "--no-conversation", "--no-warmup",
           "--no-escape", "--perf", "-p", prompt]
    if inputs.grammar:
        cmd.extend(["--grammar", inputs.grammar])
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    return result.stdout.strip(), result.stderr


def score(mode: str, case: Case, answer: str) -> str:
    """Return an empty string on success, or a stable failure category."""
    if mode == "docked":
        answer = re.sub(r"^<think>.*?</think>\s*", "", answer, count=1, flags=re.S)
    if re.search(r"</?(?:think|thought)>", answer, re.I):
        return "unexpected_thinking"
    if not case.tool:
        if parse_tool_calls(answer):
            return "unexpected_tool"
        return "" if answer == "Ready" else "wrong_reply"
    calls = parse_tool_calls(answer)
    if len(calls) != 1 or calls[0].format != "xml" or calls[0].raw != answer:
        return "expected_one_xml_call"
    call = calls[0]
    if answer.count("<parameter=") != len(call.args):
        return "invalid_parameters"
    if call.tool != case.tool:
        return "wrong_tool"
    args = dict(call.args)
    if case.tool == "click":
        if args.pop("button", "left") != "left" or args.pop("clicks", 1) != 1:
            return "wrong_click"
    if case.tool == "highlight" and isinstance(args.get("label"), str):
        del args["label"]
    if args != case.args or any(type(args[k]) is not type(v) for k, v in case.args.items()):
        return "wrong_arguments"
    return ""


def model_sample(mode: str, case: Case, output: str, log: str, elapsed_ms: float) -> dict:
    # llama-completion prints an end marker outside the generated answer.
    answer = output.removesuffix("[end of text]").strip()
    prefill = re.search(r"prompt eval time\s*=\s*([\d.,]+) ms\s*/\s*(\d+) tokens?", log)
    decode = re.search(r"(?<!prompt )eval time\s*=\s*([\d.,]+) ms\s*/\s*(\d+) runs?", log)
    if not prefill:
        raise ValueError("No llama.cpp prompt timings found. Check llama-completion --perf support.")
    prefill_ms = float(prefill[1].replace(",", "."))
    decode_ms = float(decode[1].replace(",", ".")) if decode else 0.0
    rate = None
    if decode and decode_ms > 0:
        rate = round(1000 * int(decode[2]) / decode_ms, 2)
    return {
        "mode": mode, "case": case.name, "shared": case.modes == MODES,
        "wall_ms": round(elapsed_ms, 2), "prompt_tokens": int(prefill[2]),
        "prefill_ms": prefill_ms, "decode_tok_s": rate,
        "failure": score(mode, case, answer),
    }


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for mode in MODES:
        for shared in (True, False):
            group = [r for r in rows if r["mode"] == mode and r["shared"] == shared]
            if not group:
                continue
            stats = {"samples": len(group)}
            if "failure" in group[0]:
                stats["passed"] = sum(not r["failure"] for r in group)
            for key in (
                "wall_ms", "prompt_tokens", "prefill_ms", "decode_tok_s", "build_us", "estimated_tokens",
                "switch_ms", "first_token_ms", "turn_ms",
            ):
                values = sorted(r[key] for r in group if r.get(key) is not None)
                if values:
                    stats[key + "_median"] = round(median(values), 3)
                    if key in ("wall_ms", "build_us", "switch_ms", "first_token_ms", "turn_ms"):
                        stats[key + "_p95"] = values[math.ceil(.95 * len(values)) - 1]
            summary[mode + ("/shared" if shared else "/specialist")] = stats
    return summary


async def replay(repeat: int) -> list[dict]:
    """Measure service dispatch, mode changes and turns with a zero-delay adapter."""
    rows = []
    contexts = []
    tokens = []

    def respond(inputs, mode, depth):
        contexts.append(inputs)
        return ["Ready"]

    with tempfile.TemporaryDirectory() as directory:
        service = FridayRuntimeService(
            adapter=FakeOmniAdapter(response_fn=respond, token_delay_sec=0, emit_audio_24k=False),
            memory_db_path=Path(directory) / "benchmark.db",
            on_token=lambda token: tokens.append(time.perf_counter_ns()),
            enable_mcp=False, enable_knowledge_tools=False,
        )
        service.set_friday_output_mode("text")
        service.start()
        try:
            await service.set_ui_mode("docked")
            for iteration in range(repeat + 1):
                for mode in MODES:
                    contexts.clear()
                    tokens.clear()
                    start = time.perf_counter_ns()
                    await service.set_ui_mode(mode)
                    switched = time.perf_counter_ns()
                    result = await service.submit_text(f"Reply Ready. {mode}_{iteration}", request_speech_out=False)
                    end = time.perf_counter_ns()
                    failure = ""
                    if result["status"] != "completed" or result["text"] != "Ready" or not tokens:
                        failure = "incomplete_turn"
                    elif len(contexts) != 1 or contexts[0].metadata["context_mode"] != mode:
                        failure = "wrong_context"
                    elif mode == "friday_mode" and "docked_" in contexts[0].text:
                        failure = "history_leak"
                    if iteration:
                        rows.append({
                            "mode": mode, "case": "switch_and_reply", "shared": True,
                            "switch_ms": (switched - start) / 1e6,
                            "first_token_ms": (tokens[0] - switched) / 1e6 if tokens else None,
                            "turn_ms": (end - switched) / 1e6, "failure": failure,
                        })
        finally:
            service.shutdown()
    return rows


def run(args: argparse.Namespace) -> list[dict]:
    if args.backend == "replay":
        return asyncio.run(replay(args.repeat))
    builders = {"friday_mode": LiveMotorContextBuilder(), "docked": ContextBuilder(registry=ToolRegistry(profile="core"))}
    rows = []
    if args.backend == "context":
        for builder in builders.values():
            builder.build(text="Warmup")
    for rep in range(args.repeat):
        for index, case in enumerate(CASES):
            order = reversed(case.modes) if (rep + index) % 2 else case.modes
            for mode in order:
                started = time.perf_counter_ns()
                inputs = builders[mode].build(text=case.prompt, temperature=0, max_new_tokens=128, request_speech_out=False)
                build_us = (time.perf_counter_ns() - started) / 1000
                if args.backend == "context":
                    rows.append({
                        "mode": mode, "case": case.name, "shared": case.modes == MODES,
                        "build_us": build_us, "estimated_tokens": inputs.metadata["context_estimated_tokens"],
                    })
                else:
                    print(f"Run {rep + 1}/{args.repeat}  {mode}  {case.name}", file=sys.stderr, flush=True)
                    started = time.perf_counter_ns()
                    output, log = generate(args.binary, args.model, args.threads, inputs)
                    rows.append(model_sample(mode, case, output, log, (time.perf_counter_ns() - started) / 1e6))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("context", "model", "replay"), default="context")
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json", type=Path, help="Write summary and per-trial metrics")
    exe = "llama-completion" + (".exe" if sys.platform == "win32" else "")
    bundled = ROOT / "lfm3_inference_engines" / "bin" / exe
    parser.add_argument("--binary", type=Path, default=bundled if bundled.exists() else shutil.which(exe))
    parser.add_argument("--model", type=Path, default=ROOT / "models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf")
    args = parser.parse_args()
    if args.repeat is None:
        args.repeat = {"context": 100, "model": 1, "replay": 20}[args.backend]
    if args.repeat < 1 or args.threads < 1:
        parser.error("--repeat and --threads must be positive")
    if args.backend == "model":
        if not args.binary or not args.binary.is_file() or not args.model.is_file():
            parser.error("Model runs require llama-completion and GGUF weights. Supply --binary and --model.")
        if is_thinking_enabled():
            parser.error("Unset FRIDAY_THINKING to avoid prefilling <think> in Friday Mode.")
    try:
        rows = run(args)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        parser.exit(2, f"Benchmark failed: {exc}\n")
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    for row in rows:
        if row.get("failure"):
            print(f"{row['mode']} / {row['case']} failed ({row['failure']})", file=sys.stderr)
    if args.json:
        report = {"backend": args.backend, "repeat": args.repeat, "platform": platform.platform(),
                  "python": platform.python_version(), "summary": summary, "samples": rows}
        if args.backend == "model":
            report.update(model=args.model.name, threads=args.threads)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(r.get("failure") for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())

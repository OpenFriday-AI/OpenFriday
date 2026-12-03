"""Score real LFM decisions without executing generated desktop or shell actions.

Run from either checkpoint with PYTHONPATH=. and pass the same model and binary.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from friday_harness import (
    ActionParser, DeterministicAuditor, EnvironmentSnapshot, FridayComputer,
    HermesPromptBuilder, SafetyPolicy, SharedBlackboard, SubAgentRunner, TaskPlanner,
)

# Each tuple fixes the task, expected worker and exact tool arguments before inference.
CASES = (
    ("Show git status for /work/friday", "code", "git_status", {"repo_path": "/work/friday"}),
    ("Show uncommitted changes in the repository /work/friday", "code", "git_status", {"repo_path": "/work/friday"}),
    ("Read /work/agenda.txt", "files", "read_file", {"path": "/work/agenda.txt"}),
    ("Create folder /work/receipts", "files", "create_folder", {"path": "/work/receipts"}),
    ("Add a todo called Buy oats", "calendar", "add_todo", {"task": "Buy oats"}),
    ("Play BTS on Spotify", "media", "open_spotify", {"query": "BTS"}),
)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model", required=True)
    args.add_argument("--binary", required=True)
    opts = args.parse_args()
    planner = TaskPlanner()
    env = EnvironmentSnapshot(os_name="Linux", username="tester", home_dir="/home/tester", work_dir="/work")
    with tempfile.TemporaryDirectory() as storage:
        computer = FridayComputer(headless=True, storage_root=storage)
        runner = SubAgentRunner(computer, ActionParser(computer), DeterministicAuditor(),
                                HermesPromptBuilder(), SafetyPolicy(), planner.registry)
        for goal, role, tool, arguments in CASES:
            plan = planner.create_plan(goal, task_id="bench", use_llm=False, single_pass_fast_path=True)
            step = plan.steps[0]
            spec = planner.registry.get(step.subagent_role)
            prompt = runner._build_step_prompt(step, spec, SharedBlackboard(goal), env, [], None, False)
            start = perf_counter()
            run = subprocess.run([
                opts.binary, "-m", opts.model, "-p", prompt, "-n", "96", "-t", "4", "-ngl", "0",
                "--seed", "42", "--temp", "0", "--no-conversation", "--no-display-prompt",
                "--no-warmup", "--special",
            ], capture_output=True, text=True, check=True, timeout=120)
            if not run.stdout.strip():
                raise RuntimeError("llama-completion returned no visible output")
            calls = runner._extract_calls_preview(run.stdout)
            match = (len(calls) == 1 and calls[0]["name"] == tool
                     and calls[0].get("args", {}) == arguments)
            print(json.dumps(dict(goal=goal, role=spec.role, route_ok=spec.role == role,
                                  call_ok=match, calls=calls, seconds=round(perf_counter()-start, 2))),
                  flush=True)


if __name__ == "__main__":
    main()

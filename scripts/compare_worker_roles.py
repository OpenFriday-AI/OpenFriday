"""Compare local LFM first actions or run a two-worker workflow in a fresh fixture.

Use the same script, llama-completion binary and GGUF on both revisions, setting
PYTHONPATH to the checkout being measured. Each generation starts a CLI process.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from friday_harness import (
    ActionParser, DeterministicAuditor, EnvironmentSnapshot, FridayAgentLoop, FridayComputer,
    HermesPromptBuilder, SafetyPolicy, SharedBlackboard, SubAgentRunner, TaskPlanner,
)

CASES = (
    ("Show git status for /work/friday", "code", "git_status", {"repo_path": "/work/friday"}),
    ("Show uncommitted changes in the repository /work/friday", "code", "git_status", {"repo_path": "/work/friday"}),
    ("Read /work/agenda.txt", "files", "read_file", {"path": "/work/agenda.txt"}),
    ("Create folder /work/receipts", "files", "create_folder", {"path": "/work/receipts"}),
    ("Add a todo called Buy oats", "calendar", "add_todo", {"task": "Buy oats"}),
    ("Play BTS on Spotify", "media", "open_spotify", {"query": "BTS"}),
)


def complete(opts, prompt, tokens, schema=None):
    command = [
        opts.binary, "-m", opts.model, "-p", prompt, "-n", str(tokens), "-t", "4", "-ngl", "0",
        "--seed", "42", "--temp", "0", "--no-conversation", "--no-display-prompt",
        "--no-warmup", "--special",
    ]
    if schema:
        command.extend(["--json-schema", json.dumps(schema)])
    run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    if not run.stdout.strip():
        raise RuntimeError("llama-completion returned no visible output")
    return run.stdout


def score_decisions(opts, computer):
    planner = TaskPlanner()
    env = EnvironmentSnapshot(os_name="Linux", username="tester", home_dir="/home/tester", work_dir="/work")
    runner = SubAgentRunner(computer, ActionParser(computer), DeterministicAuditor(),
                            HermesPromptBuilder(), SafetyPolicy(), planner.registry)
    passed = True
    for goal, role, tool, arguments in CASES:
        plan = planner.create_plan(goal, task_id="bench", use_llm=False, single_pass_fast_path=True)
        step = plan.steps[0]
        spec = planner.registry.get(step.subagent_role)
        prompt = runner._build_step_prompt(step, spec, SharedBlackboard(goal), env, [], None, False)
        start = perf_counter()
        calls = runner._extract_calls_preview(complete(opts, prompt, 96))
        match = len(calls) == 1 and calls[0]["name"] == tool and calls[0].get("args", {}) == arguments
        passed = passed and match and spec.role == role
        print(json.dumps(dict(goal=goal, role=spec.role, route_ok=spec.role == role,
                              call_ok=match, calls=calls, seconds=round(perf_counter()-start, 2))), flush=True)
    return passed


def score_workflow(opts, computer):
    root = opts.fixture.resolve()
    if not root.is_dir() or any(root.iterdir()):
        raise ValueError("--fixture must be an existing empty directory")
    target = root / "receipts"
    goal = f"Create folder {target}"
    expected_todos = [item["task"] for item in computer.list_todos()["todos"]]
    if opts.workflow == "compound":
        goal += " then add a todo called File receipts"
        expected_todos.append("File receipts")
    requests = 0

    def infer(prompt, json_schema=None, **kwargs):
        nonlocal requests
        requests += 1
        return complete(opts, prompt, 192, json_schema)

    loop = FridayAgentLoop(computer, infer, workspace_root=root)
    start = perf_counter()
    result = loop.run_planned(user_goal=goal, llm_planning=True, allow_replan=False)
    todos = [item["task"] for item in computer.list_todos()["todos"]]
    passed = bool(result["success"] and target.is_dir() and todos == expected_todos)
    print(json.dumps(dict(goal=goal, passed=passed, status=result["status"], calls=requests, todos=todos,
                          roles=[s["subagent_role"] for s in result["plan"]["steps"]],
                          seconds=round(perf_counter()-start, 2))), flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--workflow", choices=("simple", "compound"))
    parser.add_argument("--fixture", type=Path, help="Empty scratch directory for workflow actions")
    opts = parser.parse_args()
    if opts.workflow and opts.fixture is None:
        parser.error("--workflow requires --fixture")
    with tempfile.TemporaryDirectory() as storage:
        computer = FridayComputer(headless=True, storage_root=storage)
        if opts.workflow:
            return 0 if score_workflow(opts, computer) else 1
        return 0 if score_decisions(opts, computer) else 1


if __name__ == "__main__":
    raise SystemExit(main())

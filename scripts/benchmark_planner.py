"""Offline Docked planning experiment. No proposed action is executed."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

if __package__:
    from .benchmark_modes import ROOT, TurnInputs, generate
else:
    from benchmark_modes import ROOT, TurnInputs, generate

PROFILES = {
    "plain": {},
    "three": {"desktop": "apps & GUI", "workspace": "files & code", "research": "web & synthesis"},
    "six": {"apps": "launch apps", "gui": "operate apps", "files": "file operations",
            "code": "programming", "web": "web search", "writing": "synthesis"},
}
CASES = {
    "music": "Play Michael Jackson on Spotify.",
    "running": "Spotify is already open. Play Michael Jackson on Spotify.",
    "simple": "Open Calculator.",
    "notes": "Read notes.txt and summarize it in one sentence.",
    "missing": "Play it on Spotify. There is no prior conversation.",
    "mixed": "Search the web for the weather in San Jose, Costa Rica, then save the forecast to weather.txt.",
}


def planner_inputs(profile, prompt):
    roles = PROFILES[profile]
    system = (
        "You plan for Friday. Output DIRECT for a single action or answer, ASK if essential details are missing, "
        "otherwise a JSON array of 2-4 short ordered goals. Include opening an app before using it unless already open. "
        "Preserve names. No extra steps."
    )
    prefix = ""
    if roles:
        system += " Prefix each goal with a role and colon. " + ", ".join(f"{k} = {v}" for k, v in roles.items())
        prefix = "(" + " | ".join(json.dumps(k + ": ") for k in roles) + ") "
    grammar = (
        'root ::= "DIRECT" | "ASK" | "[" goal "," " "? goal ("," " "? goal){0,2} "]"\n'
        'goal ::= "\\"" ' + prefix + r'[^"\\<>\r\n]{1,96} "\""'
    )
    return TurnInputs(text=prompt, system_prompt=system, grammar=grammar, max_new_tokens=96, temperature=0)


def trial(profile, name, binary, model, threads, guided=False):
    if profile.startswith("compact"):
        inputs = compact_inputs(CASES[name], profile.removeprefix("compact_"))
    else:
        inputs = (guided_inputs if guided else planner_inputs)(profile, CASES[name])
    start = time.perf_counter()
    answer, log = generate(binary, model, threads, inputs)
    elapsed = time.perf_counter() - start
    tokens = re.search(r"prompt eval time\s*=\s*[\d.,]+ ms\s*/\s*(\d+) tokens?", log)
    return dict(profile=profile, case=name, answer=answer.removesuffix("[end of text]").strip(),
                wall_s=round(elapsed, 3), prompt_tokens=int(tokens[1]) if tokens else None)


def guided_inputs(profile, prompt):
    from dataclasses import replace
    from friday_bridge.inference_connector import InferenceConnector

    inputs = planner_inputs(profile, prompt)
    labels = {"plain": ("", ""), "three": ("desktop: ", "desktop: "), "six": ("apps: ", "gui: ")}
    first, second = labels[profile]
    system = inputs.system_prompt + (
        "\nExamples:\nOpen Maps -> DIRECT\nSend it (unknown recipient) -> ASK\n"
        f'Show Paris in Maps -> ["{first}Open Maps", "{second}Show Paris in Maps"]\n'
        "Maps is open. Show Paris in Maps -> DIRECT"
    )
    rendered = InferenceConnector()._build_chatml_prompt(prompt, system) + "<think></think>"
    return replace(inputs, text=rendered, system_prompt=system)


def compact_inputs(prompt: str, profile: str = "compact") -> TurnInputs:
    from friday_bridge.inference_connector import InferenceConnector

    from friday_harness.runtime.docked_plan import PLAN_GRAMMAR, PLAN_PROMPT
    from friday_harness.runtime.planning import plan_inputs

    if profile == "compact":
        return plan_inputs(prompt)

    system, grammar = PLAN_PROMPT, PLAN_GRAMMAR
    if profile in ("three", "six"):
        roles = PROFILES[profile]
        first, second = ("desktop", "desktop") if profile == "three" else ("apps", "gui")
        hint = " Prefix each goal with a role and colon. " + ", ".join(f"{k} = {v}" for k, v in roles.items())
        system = system.replace("output [].", "output []." + hint)
        system = system.replace('"Open ', f'"{first}: Open ').replace('"Find ', f'"{second}: Find ')
        prefix = "(" + " | ".join(json.dumps(k + ": ") for k in roles) + ") "
        grammar = grammar.replace("[^", prefix + "[^")
    rendered = InferenceConnector()._build_chatml_prompt(prompt, system) + "<think></think>"
    return TurnInputs(text=rendered, system_prompt=system, grammar=grammar, max_new_tokens=96, temperature=0)


def score(profile: str, name: str, answer: str) -> bool:
    """Conservative text checks for this fixed suite, independent of specialist labels."""
    compact = profile.startswith("compact")
    profile = profile.removeprefix("compact_")
    from friday_harness.runtime.docked_plan import parse_plan
    if not compact and answer in ("DIRECT", "ASK"):
        return answer == {"running": "DIRECT", "simple": "DIRECT", "missing": "ASK"}.get(name)
    try:
        goals = parse_plan(answer) if compact else json.loads(answer)
    except ValueError:
        return False
    if not isinstance(goals, list) or len(goals) > 4 or (not compact and len(goals) < 2):
        return False
    steps = []
    for goal in goals:
        if not isinstance(goal, str):
            return False
        if PROFILES.get(profile):
            role, _, goal = goal.partition(": ")
            if role not in PROFILES[profile]:
                return False
        if not goal.strip() or len(goal) > 96 or re.search(r'[\[\]<>\x00-\x1f]', goal):
            return False
        steps.append(goal.strip().casefold())
    if name == "missing":
        return not steps
    if name == "simple":
        return len(steps) == 1 and bool(re.fullmatch(r"(open|launch|start) (the )?calculator( app)?\.?", steps[0]))
    if name == "running":
        return len(steps) == 1 and steps[0].startswith("play ") and "michael jackson" in steps[0]
    if len(steps) != 2:
        return False
    first, second = steps
    if name == "music":
        return (bool(re.fullmatch(r"(open|launch|start) (the )?spotify( app)?\.?", first))
                and second.startswith("play ") and "michael jackson" in second)
    if name == "notes":
        return (first.startswith(("read ", "load ")) and "notes.txt" in first and "summar" in second
                and bool(re.search(r"(one|1)[ -]sentence", second)))
    if name == "mixed":
        return (all(term in first for term in ("weather", "san jose", "costa rica"))
                and second.startswith(("save ", "write ")) and "weather.txt" in second)
    raise KeyError(name)


def main() -> int:
    import shutil
    import sys
    from friday_harness.metrics import is_thinking_enabled

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["bare", "guided", "compact", "roles", "direct"], default="compact")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model", type=Path, default=ROOT / "models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf")
    exe = "llama-completion" + (".exe" if sys.platform == "win32" else "")
    bundled = ROOT / "lfm3_inference_engines" / "bin" / exe
    parser.add_argument("--binary", type=Path, default=bundled if bundled.exists() else shutil.which(exe))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.binary or not args.binary.is_file() or not args.model.is_file() or args.threads < 1:
        parser.error("Supply llama-completion, GGUF weights and a positive thread count")
    if is_thinking_enabled():
        parser.error("Unset FRIDAY_THINKING for controlled planner comparisons")
    rows = []
    if args.suite == "direct":
        from friday_harness.runtime.context import ContextBuilder
        from friday_harness.runtime.tools import parse_tool_calls
        from friday_harness.tool_registry import ToolRegistry

        inputs = ContextBuilder(registry=ToolRegistry(profile="core")).build(
            text=CASES["music"], temperature=0, max_new_tokens=96,
        )
        start = time.perf_counter()
        output, _ = generate(args.binary, args.model, args.threads, inputs)
        calls = parse_tool_calls(re.sub(r"^<think>.*?</think>", "", output, flags=re.S))
        passed = (len(calls) == 1 and calls[0].tool == "open_app"
                  and str(calls[0].args.get("app_name", "")).casefold() == "spotify")
        rows.append(dict(case="music", profile="direct", wall_s=round(time.perf_counter() - start, 3),
                         tools=[c.tool for c in calls], passed=passed))
    else:
        profiles = ["compact"] if args.suite == "compact" else list(PROFILES)
        if args.suite == "roles":
            profiles = ["compact_three", "compact_six"]
        for index, name in enumerate(CASES):
            offset = index % len(profiles)
            for profile in profiles[offset:] + profiles[:offset]:
                row = trial(profile, name, args.binary, args.model, args.threads, args.suite == "guided")
                row["passed"] = score(profile, name, row["answer"])
                rows.append(row)
                print(name, profile, row["passed"], flush=True)
    report = {"suite": args.suite, "model": args.model.name, "threads": args.threads, "rows": rows}
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(any(not r["passed"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())

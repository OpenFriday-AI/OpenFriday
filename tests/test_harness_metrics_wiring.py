"""Tests for RunMetricsCollector & TrajectoryRecorder wiring across FridayAgentLoop, SubAgentRunner, and summarize_metrics."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from friday_harness import FridayAgentLoop, FridayComputer, RunMetricsCollector


class _UsageScriptedInference:
    """Deterministic inference stub returning text + per-call usage dicts."""

    def __init__(self, responses: List[Dict[str, Any]], model: str = "lfm3-omni-2b"):
        self._responses = list(responses)
        self.model = model
        self.prompts: List[str] = []

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        self.prompts.append(prompt)
        if self._responses:
            return dict(self._responses.pop(0))
        return {
            "text": "Completed.",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }


def test_agent_loop_run_metrics_and_trajectory_modes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("FRIDAY_METRICS", raising=False)
    monkeypatch.delenv("FRIDAY_SAVE_TRACES", raising=False)

    comp = FridayComputer(headless=True)

    # 1. Default: metrics.json written, trajectory.jsonl NOT written (FRIDAY_SAVE_TRACES off)
    run1_dir = tmp_path / "run_default"
    ws1 = tmp_path / "ws1"
    ws1.mkdir()
    target1 = ws1 / "hello.txt"

    inf1 = _UsageScriptedInference([
        {
            "text": (
                "<think>12345678</think>"
                f'<tool_call><function=create_file><parameter=path>{target1}</parameter>'
                "<parameter=content>hello world</parameter></function></tool_call>"
            ),
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
        },
        {
            "text": "Created the file hello.txt.",
            "usage": {"prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72},
        },
    ])
    loop1 = FridayAgentLoop(computer=comp, inference=inf1, max_steps=4, workspace_root=ws1, use_thought_prefill=False)
    res1 = loop1.run(f"Create a text file at {target1} containing hello world", run_dir=run1_dir)
    assert res1["success"] is True

    metrics_path1 = run1_dir / "metrics.json"
    traj_path1 = run1_dir / "trajectory.jsonl"
    assert metrics_path1.exists()
    assert not traj_path1.exists()

    m1 = json.loads(metrics_path1.read_text(encoding="utf-8"))
    assert m1["schema_version"] == "1.0"
    assert m1["provenance"]["model_id"] == "lfm3-omni-2b"
    assert m1["provenance"]["loop_depth"] == 0
    assert m1["task"]["completed"] is True
    assert m1["task"]["verified_pass"] is True
    assert m1["task"]["failure_reason"] == "none"
    assert m1["tokens"]["input"] == 160
    assert m1["tokens"]["output"] == 42
    assert m1["tokens"]["total"] == 202
    assert m1["tokens"]["reasoning"] == 2  # 8 chars // 4
    assert m1["tools"]["coding_terminal"] >= 1

    # 2. FRIDAY_SAVE_TRACES=all writes redacted trajectory.jsonl
    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "all")
    run2_dir = tmp_path / "run_traces_all"
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    target2 = ws2 / "secret_note.txt"
    inf2 = _UsageScriptedInference([
        {
            "text": (
                f'<tool_call><function=create_file><parameter=path>{target2}</parameter>'
                "<parameter=content>api_key=sk-supersecret1234567890</parameter></function></tool_call>"
            ),
            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
        },
        {
            "text": "Saved note with token ghp_1234567890abcdef123456.",
            "usage": {"prompt_tokens": 40, "completion_tokens": 10},
        },
    ])
    loop2 = FridayAgentLoop(computer=comp, inference=inf2, max_steps=4, workspace_root=ws2)
    res2 = loop2.run(f"Create a text file at {target2}", run_dir=run2_dir)
    assert res2["success"] is True

    traj_path2 = run2_dir / "trajectory.jsonl"
    assert traj_path2.exists()
    raw_traj2 = traj_path2.read_text(encoding="utf-8")
    assert "sk-supersecret1234567890" not in raw_traj2
    assert "ghp_1234567890abcdef123456" not in raw_traj2
    assert "[REDACTED]" in raw_traj2
    parsed_line2 = json.loads(raw_traj2.strip().splitlines()[0])
    assert len(parsed_line2["messages"]) >= 3

    # 3. FRIDAY_SAVE_TRACES=verified_only skips unverified/failed runs and saves verified ones
    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "verified_only")
    run3_fail_dir = tmp_path / "run_traces_verified_fail"
    ws3 = tmp_path / "ws3"
    ws3.mkdir()
    inf3_fail = _UsageScriptedInference([
        {"text": "I cannot do that without a tool.", "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
        {"text": "Still no tool.", "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
        {"text": "Giving up.", "usage": {"prompt_tokens": 20, "completion_tokens": 8}},
    ])
    loop3_fail = FridayAgentLoop(computer=comp, inference=inf3_fail, max_steps=3, workspace_root=ws3)
    res3_fail = loop3_fail.run(f"Create a text file at {ws3 / 'missing.txt'}", run_dir=run3_fail_dir)
    assert res3_fail["success"] is False
    assert (run3_fail_dir / "metrics.json").exists()
    assert not (run3_fail_dir / "trajectory.jsonl").exists()

    run3_ok_dir = tmp_path / "run_traces_verified_ok"
    target3 = ws3 / "ok.txt"
    inf3_ok = _UsageScriptedInference([
        {
            "text": (
                f'<tool_call><function=create_file><parameter=path>{target3}</parameter>'
                "<parameter=content>verified</parameter></function></tool_call>"
            ),
            "usage": {"prompt_tokens": 30, "completion_tokens": 15},
        },
        {"text": "Done.", "usage": {"prompt_tokens": 20, "completion_tokens": 5}},
    ])
    loop3_ok = FridayAgentLoop(computer=comp, inference=inf3_ok, max_steps=4, workspace_root=ws3)
    res3_ok = loop3_ok.run(f"Create a text file at {target3} containing verified", run_dir=run3_ok_dir)
    assert res3_ok["success"] is True
    assert (run3_ok_dir / "trajectory.jsonl").exists()


def test_agent_loop_run_planned_aggregates_subagent_metrics_and_trajectory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.delenv("FRIDAY_METRICS", raising=False)
    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "all")

    comp = FridayComputer(headless=True)
    ws = tmp_path / "ws_planned"
    ws.mkdir()
    run_dir = tmp_path / "run_planned"
    target = ws / "report.txt"

    inf = _UsageScriptedInference([
        {
            "text": (
                f'<tool_call><function=create_file><parameter=path>{target}</parameter>'
                "<parameter=content>planned output</parameter></function></tool_call>"
            ),
            "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
        },
        {
            "text": "Created report.txt successfully.",
            "usage": {"prompt_tokens": 80, "completion_tokens": 15, "total_tokens": 95},
        },
    ])

    loop = FridayAgentLoop(computer=comp, inference=inf, max_steps=6, workspace_root=ws)
    res = loop.run_planned(
        user_goal=f"Create a text file at {target} containing planned output",
        llm_planning=False,
        run_dir=run_dir,
        workspace_root=ws,
    )
    assert res["success"] is True

    metrics_path = run_dir / "metrics.json"
    traj_path = run_dir / "trajectory.jsonl"
    assert metrics_path.exists()
    assert traj_path.exists()

    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert m["provenance"]["loop_depth"] == 1
    assert m["task"]["completed"] is True
    assert m["task"]["verified_pass"] is True
    assert m["task"]["failure_reason"] == "none"
    assert m["tokens"]["input"] == 200
    assert m["tokens"]["output"] == 50
    assert m["tokens"]["total"] == 250
    assert m["tools"]["coding_terminal"] >= 1

    traj_lines = traj_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(traj_lines) == 1
    traj_rec = json.loads(traj_lines[0])
    assert traj_rec["metadata"]["loop_depth"] == 1
    assert traj_rec["metadata"]["verified_pass"] is True
    assert len(traj_rec["messages"]) >= 3


def test_summarize_metrics_before_after_sft(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import summarize_metrics as sm  # type: ignore

    def _write_mock_metric(
        subdir: str,
        *,
        adapter_id: str,
        category: str,
        completed: bool,
        failure_reason: str,
        inp: int,
        cache: int,
        reasoning: int,
        out: int,
        wall_clock: float,
        tps: float,
        cu_tools: int = 0,
        code_tools: int = 0,
    ) -> None:
        d = tmp_path / subdir
        d.mkdir(parents=True, exist_ok=True)
        c = RunMetricsCollector(
            run_id=subdir,
            enabled=True,
            model_id="lfm3-omni-2b",
            adapter_id=adapter_id,
            loop_depth=1,
            quantization="Q4_K_M",
            category=category,
        )
        c.record_usage(
            {
                "input": inp,
                "cache": cache,
                "reasoning": reasoning,
                "output": out,
                "total": inp + out,
                "tokens_per_sec": tps,
            }
        )
        for _ in range(cu_tools):
            c.record_tool_call("click", success=completed)
        for _ in range(code_tools):
            c.record_tool_call("bash", success=completed)
        c.finalize(
            completed=completed,
            verified_pass=completed,
            failure_reason=failure_reason,
            wall_clock_sec=wall_clock,
        )
        (d / "metrics.json").write_text(json.dumps(c.to_dict()), encoding="utf-8")

    # Baseline (before SFT): 1/2 completed
    _write_mock_metric(
        "base_1",
        adapter_id="base",
        category="coding",
        completed=True,
        failure_reason="none",
        inp=200,
        cache=50,
        reasoning=20,
        out=80,
        wall_clock=2.0,
        tps=40.0,
        code_tools=3,
    )
    _write_mock_metric(
        "base_2",
        adapter_id="base",
        category="computer_use",
        completed=False,
        failure_reason="loop_stuck",
        inp=400,
        cache=0,
        reasoning=40,
        out=120,
        wall_clock=6.0,
        tps=20.0,
        cu_tools=5,
    )

    # Post-SFT: 2/2 completed with lower tokens & faster latency
    _write_mock_metric(
        "sft_1",
        adapter_id="sft-v1",
        category="coding",
        completed=True,
        failure_reason="none",
        inp=120,
        cache=60,
        reasoning=10,
        out=40,
        wall_clock=1.0,
        tps=50.0,
        code_tools=2,
    )
    _write_mock_metric(
        "sft_2",
        adapter_id="sft-v1",
        category="computer_use",
        completed=True,
        failure_reason="none",
        inp=180,
        cache=80,
        reasoning=15,
        out=60,
        wall_clock=1.5,
        tps=55.0,
        cu_tools=2,
    )

    assert sm.main(["--runs-dir", str(tmp_path), "--json"]) == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["total_files"] == 4
    groups = {g["group"]["adapter_id"]: g for g in out_json["groups"]}
    assert set(groups.keys()) == {"base", "sft-v1"}

    assert groups["base"]["completed_runs"] == 1
    assert groups["base"]["total_runs"] == 2
    assert groups["base"]["completion_pct"] == 50.0
    assert groups["base"]["categories"]["coding"]["completion_pct"] == 100.0
    assert groups["base"]["categories"]["computer_use"]["completion_pct"] == 0.0
    assert groups["base"]["failure_reasons"] == {"loop_stuck": 1}
    assert groups["base"]["tokens_completed"]["total"]["median"] == 280.0

    assert groups["sft-v1"]["completed_runs"] == 2
    assert groups["sft-v1"]["completion_pct"] == 100.0
    assert groups["sft-v1"]["tokens_completed"]["total"]["median"] == 200.0
    assert groups["sft-v1"]["failure_reasons"] == {}

    assert sm.main(["--runs-dir", str(tmp_path)]) == 0
    md_out = capsys.readouterr().out
    assert "| Model | Adapter |" in md_out
    assert "| lfm3-omni-2b | base |" in md_out
    assert "| lfm3-omni-2b | sft-v1 |" in md_out


def test_thinking_mode_opens_think_tag_and_records_reasoning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.delenv("FRIDAY_METRICS", raising=False)
    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "all")
    monkeypatch.setenv("FRIDAY_THINKING", "1")

    comp = FridayComputer(headless=True)
    ws = tmp_path / "ws_think"
    ws.mkdir()
    run_dir = tmp_path / "run_think"
    target = ws / "notes.txt"

    inf = _UsageScriptedInference([
        {
            "text": (
                "I will write the requested text to notes.txt now.\n</think>\n"
                f'<tool_call><function=create_file><parameter=path>{target}</parameter>'
                "<parameter=content>thoughtful output</parameter></function></tool_call>"
            ),
            "usage": {"prompt_tokens": 110, "completion_tokens": 40, "total_tokens": 150},
        },
        {
            "text": "Verified file creation.\n</think>\nCreated notes.txt successfully.",
            "usage": {"prompt_tokens": 90, "completion_tokens": 20, "total_tokens": 110},
        },
    ])

    loop = FridayAgentLoop(computer=comp, inference=inf, max_steps=6, workspace_root=ws)
    res = loop.run_planned(
        user_goal=f"Create a text file at {target} containing thoughtful output",
        llm_planning=False,
        run_dir=run_dir,
        workspace_root=ws,
    )
    assert res["success"] is True
    assert inf.prompts[0].rstrip().endswith("<|im_start|>assistant\n<think>")

    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m["tokens"]["reasoning"] > 0

    traj_rec = json.loads((run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip())
    assistant_msgs = [msg["content"] for msg in traj_rec["messages"] if msg.get("role") == "assistant"]
    assert len(assistant_msgs) >= 2
    assert all(msg.startswith("<think>\n") and "</think>" in msg for msg in assistant_msgs[:2])


def test_thinking_mode_truncated_reasoning_retry_and_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """When FRIDAY_THINKING=1 and a completion truncates inside <think>, reasoning is still counted and retry history closes <think>."""
    monkeypatch.delenv("FRIDAY_METRICS", raising=False)
    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "all")
    monkeypatch.setenv("FRIDAY_THINKING", "1")

    comp = FridayComputer(headless=True)
    ws = tmp_path / "ws_trunc"
    ws.mkdir()
    run_dir = tmp_path / "run_trunc"
    target = ws / "out.txt"

    inf = _UsageScriptedInference([
        {
            # Truncated inside prompt-opened <think> (no </think>, no <tool_call>)
            "text": "I am thinking very carefully about which tool to call first and...",
            "usage": {"prompt_tokens": 100, "completion_tokens": 512, "total_tokens": 612},
        },
        {
            "text": (
                "Now emit the tool call.\n</think>\n"
                f'<tool_call><function=create_file><parameter=path>{target}</parameter>'
                "<parameter=content>ok</parameter></function></tool_call>"
            ),
            "usage": {"prompt_tokens": 160, "completion_tokens": 30, "total_tokens": 190},
        },
        {
            "text": "Done.\n</think>\nCreated out.txt.",
            "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
        },
    ])

    loop = FridayAgentLoop(computer=comp, inference=inf, max_steps=6, workspace_root=ws)
    res = loop.run_planned(
        user_goal=f"Create a text file at {target} containing ok",
        llm_planning=False,
        run_dir=run_dir,
        workspace_root=ws,
    )
    assert res["success"] is True

    # Retry prompt (turn 2) must close the truncated <think> block cleanly, NOT wrap it in <think></think>
    assert len(inf.prompts) >= 2
    assert "<think></think>I am thinking very carefully" not in inf.prompts[1]
    assert "<think>\nI am thinking very carefully about which tool to call first and...\n</think>" in inf.prompts[1]

    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    # Turn 1 truncated reasoning (64 chars -> 16 tokens) + Turn 2 + Turn 3
    assert m["tokens"]["reasoning"] >= 16

    traj_rec = json.loads((run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip())
    assistant_msgs = [msg["content"] for msg in traj_rec["messages"] if msg.get("role") == "assistant"]
    assert assistant_msgs[0].startswith("<think>\nI am thinking very carefully")


def test_planner_thinking_mode_disables_json_schema_and_bumps_tokens(monkeypatch: pytest.MonkeyPatch):
    """TaskPlanner must not pass json_schema when FRIDAY_THINKING=1 (would block <think> reasoning)."""
    from friday_harness.planner import TaskPlanner

    monkeypatch.setenv("FRIDAY_THINKING", "1")
    captured_kwargs: List[Dict[str, Any]] = []

    def _fake_infer(prompt: str, **kwargs: Any) -> Dict[str, Any]:
        captured_kwargs.append({"prompt": prompt, **kwargs})
        return {
            "text": 'Let me plan this.\n</think>\n{"steps":[{"title":"Write file","description":"Create /tmp/a.txt","role":"SoftwareEngineer","verification":"File exists"}]}',
            "prompt_tokens": 80,
            "completion_tokens": 35,
            "total_tokens": 115,
        }

    planner = TaskPlanner()
    plan = planner.create_plan(
        "Create /tmp/a.txt and then run pytest on it",
        task_id="test_plan_think",
        inference_fn=_fake_infer,
        use_llm=True,
        single_pass_fast_path=False,
    )
    assert plan is not None
    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["prompt"].rstrip().endswith("<|im_start|>assistant\n<think>")
    assert captured_kwargs[0].get("json_schema") is None
    assert captured_kwargs[0]["max_new_tokens"] >= 512
    assert len(planner._usage_records) == 1
    usage_dict, _, prefill_flag = planner._usage_records[0]
    assert usage_dict is not None and usage_dict["prompt_tokens"] == 80
    assert prefill_flag is True


def test_single_agent_loop_thinking_mode_flat_engine_and_loop_depth_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """FridayAgentLoop.run() respects FRIDAY_THINKING, FRIDAY_LOOP_DEPTH, and flat LlamaCppEngine usage."""
    monkeypatch.delenv("FRIDAY_METRICS", raising=False)
    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "all")
    monkeypatch.setenv("FRIDAY_THINKING", "1")
    monkeypatch.setenv("FRIDAY_LOOP_DEPTH", "3")

    comp = FridayComputer(headless=True)
    ws = tmp_path / "ws_single_think"
    ws.mkdir()
    run_dir = tmp_path / "run_single_think"
    target = ws / "single.txt"

    seen_max_tokens: List[int] = []

    class _FlatEngineStub:
        model = "lfm3-omni-2b"

        def __init__(self) -> None:
            self.prompts: List[str] = []
            self._replies = [
                {
                    "text": (
                        "Plan: create single.txt.\n</think>\n"
                        f'<tool_call><function=create_file><parameter=path>{target}</parameter>'
                        "<parameter=content>hi</parameter></function></tool_call>"
                    ),
                    "prompt_tokens": 110,
                    "completion_tokens": 25,
                    "total_tokens": 135,
                    "prefill_latency_sec": 0.15,
                    "decode_tokens_per_sec": 48.0,
                },
                {
                    "text": "All done.\n</think>\nCreated single.txt.",
                    "prompt_tokens": 70,
                    "completion_tokens": 15,
                    "total_tokens": 85,
                    "prefill_latency_sec": 0.10,
                    "decode_tokens_per_sec": 52.0,
                },
            ]

        def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
            self.prompts.append(prompt)
            seen_max_tokens.append(int(kwargs.get("max_new_tokens", 0)))
            return dict(self._replies.pop(0))

    inf = _FlatEngineStub()
    loop = FridayAgentLoop(computer=comp, inference=inf, max_steps=4, workspace_root=ws)
    res = loop.run(f"Create a text file at {target} containing hi", run_dir=run_dir)
    assert res["success"] is True
    assert inf.prompts[0].rstrip().endswith("<|im_start|>assistant\n<think>")
    assert all(tok >= 512 for tok in seen_max_tokens)

    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert m["provenance"]["loop_depth"] == 3
    assert m["tokens"]["input"] == 180
    assert m["tokens"]["output"] == 40
    assert m["tokens"]["total"] == 220
    assert m["tokens"]["reasoning"] > 0
    assert m["tokens"]["ttft_sec"] == 0.15
    assert m["tokens"]["tokens_per_sec"] is not None

    traj_rec = json.loads((run_dir / "trajectory.jsonl").read_text(encoding="utf-8").strip())
    assistant_msgs = [msg["content"] for msg in traj_rec["messages"] if msg.get("role") == "assistant"]
    assert assistant_msgs[0].startswith("<think>\nPlan: create single.txt.")


def test_llama_server_client_timings_cache_and_reasoning_content():
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import verify_20_daily_tasks as v20  # type: ignore

    client = v20.LlamaServerClient()
    usage = client._record_usage({
        "tokens_evaluated": 120,
        "tokens_predicted": 30,
        "timings": {"prompt_n": 120, "predicted_n": 30, "cache_n": 88, "predicted_per_second": 45.0},
    })
    assert usage["cache_n"] == 88
    assert usage["timings"]["cache_n"] == 88

    text = client._extract_chat_message_text([
        {"message": {"content": "Final answer", "reasoning_content": "Step-by-step reasoning"}}
    ])
    assert text == "<think>\nStep-by-step reasoning\n</think>\nFinal answer"

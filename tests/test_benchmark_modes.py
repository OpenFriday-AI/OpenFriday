"""Offline coverage for benchmark scoring, aggregation and execution paths."""

import json
import sys
from types import SimpleNamespace

import pytest

from scripts import benchmark_modes as bench


CLICK = """<tool_call>
<function=click>
<parameter=x>320</parameter>
<parameter=y>240</parameter>
<parameter=button>left</parameter>
</function>
</tool_call>"""


def test_score_requires_exactly_one_correct_action():
    click = next(c for c in bench.CASES if c.name == "click")
    assert not bench.score("friday_mode", click, CLICK)
    assert not bench.score("docked", click, "<think></think>" + CLICK)
    for bad in ("<think></think>" + CLICK, CLICK * 2, CLICK.replace("320", "30"),
                CLICK.replace("left", "right"), CLICK.replace("click", "highlight"), "Sure " + CLICK):
        assert bench.score("friday_mode", click, bad)


def test_context_report_is_paired_and_separates_specialists():
    rows = bench.run(SimpleNamespace(backend="context", repeat=2))
    stats = bench.summarize(rows)
    for mode in bench.MODES:
        assert stats[mode + "/shared"]["samples"] == 8
        assert stats[mode + "/specialist"]["samples"] == 2
        assert stats[mode + "/shared"]["build_us_p95"] >= stats[mode + "/shared"]["build_us_median"]
    assert rows[0]["mode"] != rows[len(rows) // 2]["mode"]


def test_model_report_and_exit_code(tmp_path, monkeypatch):
    report = tmp_path / "metrics.json"
    monkeypatch.delenv("FRIDAY_THINKING", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_modes", "--backend", "model", "--model", __file__, "--binary", sys.executable, "--json", str(report),
    ])
    seen = []

    orig_run = bench.subprocess.run

    def complete(cmd, **kwargs):
        if "--perf" not in cmd:
            return orig_run(cmd, **kwargs)
        seen.append("--grammar" in cmd)
        return SimpleNamespace(returncode=0, stdout="Ready [end of text]",
                               stderr="prompt eval time = 54.32 ms / 25 tokens\neval time = 200.00 ms / 4 runs")

    monkeypatch.setattr(bench.subprocess, "run", complete)
    assert bench.main() == 1
    assert seen.count(True) == seen.count(False) == 5
    result = json.loads(report.read_text(encoding="utf-8"))
    assert len(result["samples"]) == 10
    for mode in bench.MODES:
        stats = result["summary"][mode + "/shared"]
        assert stats["passed"] == 1
        assert stats["decode_tok_s_median"] == 20
        assert stats["prompt_tokens_median"] == 25


def test_no_simulation_on_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_modes", "--backend", "model", "--model", str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 2


def test_replay_checks_both_modes_after_warmup():
    rows = bench.run(SimpleNamespace(backend="replay", repeat=2))
    assert [r["mode"] for r in rows] == list(bench.MODES) * 2
    for row in rows:
        assert not row["failure"]
        assert 0 <= row["first_token_ms"] <= row["turn_ms"]
        assert row["switch_ms"] >= 0

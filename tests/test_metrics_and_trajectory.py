"""Tests for RunLedger metrics/trajectory extensions and friday_harness.metrics."""

import json
import os
from pathlib import Path

import pytest

from friday_harness import (
    RunLedger,
    RunMetricsCollector,
    TrajectoryRecorder,
    classify_task_category,
    classify_tool_bucket,
)
from friday_harness.metrics import SCHEMA_VERSION, normalize_failure_reason


def test_run_ledger_metrics_and_trajectory_paths_and_redaction(tmp_path: Path):
    ledger = RunLedger(run_id="run_test_001", base_dir=tmp_path)
    assert ledger.metrics_path == ledger.run_dir / "metrics.json"
    assert ledger.trajectory_path == ledger.run_dir / "trajectory.jsonl"

    metrics_path = ledger.write_metrics({
        "schema_version": SCHEMA_VERSION,
        "api_key": "sk-supersecret1234567890",
        "note": "Bearer secret_token_abcdef",
    })
    assert metrics_path == ledger.metrics_path
    assert metrics_path.exists()
    written_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert written_metrics["api_key"] == "[REDACTED]"
    assert "[REDACTED]" in written_metrics["note"]

    report_path = ledger.write_report({"status": "ok", "password": "hunter2"})
    assert report_path == ledger.report_path
    written_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert written_report["password"] == "[REDACTED]"

    appended = ledger.append_trajectory({
        "messages": [{"role": "user", "content": "token=ghp_1234567890abcdef123456"}],
        "metadata": {"verified_pass": True},
    })
    assert appended["run_id"] == "run_test_001"
    assert "timestamp" in appended
    lines = ledger.trajectory_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert "ghp_1234567890abcdef123456" not in lines[0]
    assert "[REDACTED]" in parsed["messages"][0]["content"]


def test_classify_tool_bucket():
    assert classify_tool_bucket("click") == "computer_use"
    assert classify_tool_bucket("mouse.click") == "computer_use"
    assert classify_tool_bucket("keyboard.hotkey") == "computer_use"
    assert classify_tool_bucket("browser.open") == "computer_use"
    assert classify_tool_bucket("take_screenshot") == "computer_use"

    assert classify_tool_bucket("bash") == "coding_terminal"
    assert classify_tool_bucket("terminal.run") == "coding_terminal"
    assert classify_tool_bucket("edit_file") == "coding_terminal"
    assert classify_tool_bucket("files.write") == "coding_terminal"
    assert classify_tool_bucket("git_status") == "coding_terminal"

    assert classify_tool_bucket("send_email") == "other_tools"
    assert classify_tool_bucket("add_todo") == "other_tools"
    assert classify_tool_bucket("") == "other_tools"


def test_classify_task_category():
    assert classify_task_category(role="computer_use_agent") == "computer_use"
    assert classify_task_category(role="coding_assistant") == "coding"
    assert classify_task_category(tools_used=["click", "take_screenshot"]) == "computer_use"
    assert classify_task_category(tools_used=["bash", "edit_file", "pytest"]) == "coding"
    assert classify_task_category(task_text="Fix the Python bug and run pytest") == "coding"
    assert classify_task_category(task_text="Click the button on the desktop window") == "computer_use"
    assert classify_task_category(task_text="Schedule a dentist appointment") == "other"
    assert classify_task_category() == "other"


def test_normalize_failure_reason():
    assert normalize_failure_reason(None) == "none"
    assert normalize_failure_reason("") == "none"
    assert normalize_failure_reason("success") == "none"
    assert normalize_failure_reason("schema_parse_error") == "schema_parse_error"
    assert normalize_failure_reason("Invalid JSON schema from model") == "schema_parse_error"
    assert normalize_failure_reason("tool execution failed with exit 1") == "tool_execution_error"
    assert normalize_failure_reason("Verification rejected output") == "verifier_rejected"
    assert normalize_failure_reason("max_rounds reached") == "max_rounds_or_token_cap"
    assert normalize_failure_reason("Agent loop stuck repeating action") == "loop_stuck"
    assert normalize_failure_reason("unexpected cosmic ray") == "other_error"


def test_run_metrics_collector_env_toggle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("FRIDAY_METRICS", raising=False)
    assert RunMetricsCollector().enabled is True

    for off_val in ("0", "false", "FALSE", "off"):
        monkeypatch.setenv("FRIDAY_METRICS", off_val)
        collector = RunMetricsCollector()
        assert collector.enabled is False
        collector.record_usage({"prompt_tokens": 100, "completion_tokens": 20})
        collector.record_tool_call("bash")
        ledger = RunLedger(run_id=f"disabled_{off_val}", base_dir=tmp_path)
        assert collector.flush(ledger) is None
        assert not ledger.metrics_path.exists()

    monkeypatch.setenv("FRIDAY_METRICS", "1")
    assert RunMetricsCollector().enabled is True
    assert RunMetricsCollector(enabled=False).enabled is False


def test_run_metrics_collector_usage_and_flush(tmp_path: Path):
    collector = RunMetricsCollector(
        run_id="run_metrics_1",
        enabled=True,
        model_id="LFM3-Omni-2B",
        adapter_id="lora-v1",
        loop_depth=2,
        quantization="Q4_K_M",
        loop_cd="cd-1",
        prompt_hash="abc123",
        category="coding",
    )

    # OpenAI-style usage without reasoning_tokens -> estimates <think>...</think> chars // 4
    collector.record_usage(
        {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "prompt_tokens_details": {"cached_tokens": 30},
        },
        assistant_text="<think>12345678</think>Final answer",
        ttft_sec=0.25,
        tokens_per_sec=42.5,
    )

    # llama.cpp-style usage with explicit reasoning_tokens -> does not double-estimate
    collector.record_usage(
        {
            "prompt_n": 80,
            "predicted_n": 20,
            "cache_n": 10,
            "reasoning_tokens": 7,
            "timings": {"prompt_ms": 500.0, "predicted_per_second": 50.0},
        },
        assistant_text="<think>ignored because explicit</think>ok",
    )

    collector.record_tool_call("click", success=True)
    collector.record_tool_call("bash", success=False, retried=True)
    collector.record_schema_parse_error(2)
    collector.record_round(3)
    collector.finalize(
        completed=True,
        verified_pass=True,
        failure_reason="none",
        wall_clock_sec=4.2,
    )

    data = collector.to_dict()
    assert data["schema_version"] == "1.0"
    assert data["provenance"] == {
        "model_id": "LFM3-Omni-2B",
        "adapter_id": "lora-v1",
        "loop_depth": 2,
        "quantization": "Q4_K_M",
        "loop_cd": "cd-1",
        "prompt_hash": "abc123",
    }
    assert data["task"] == {
        "run_id": "run_metrics_1",
        "category": "coding",
        "completed": True,
        "verified_pass": True,
        "failure_reason": "none",
        "rounds": 3,
        "wall_clock_sec": 4.2,
    }
    assert data["tokens"] == {
        "input": 200,
        "cache": 40,
        "reasoning": 9,  # 8//4 = 2 + explicit 7
        "output": 65,
        "total": 265,  # 165 + (80+20)
        "ttft_sec": 0.25,
        "tokens_per_sec": 50.0,
    }
    assert data["tools"] == {
        "computer_use": 1,
        "coding_terminal": 1,
        "other_tools": 0,
        "tool_errors": 1,
        "tool_retries": 1,
        "schema_parse_errors": 2,
    }

    ledger = RunLedger(run_id="run_metrics_1", base_dir=tmp_path)
    out_path = collector.flush(ledger)
    assert out_path == ledger.metrics_path
    assert json.loads(out_path.read_text(encoding="utf-8")) == data


def test_trajectory_recorder_modes_and_sanitization(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv("FRIDAY_SAVE_TRACES", raising=False)
    assert TrajectoryRecorder().mode == "off"

    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "false")
    assert TrajectoryRecorder().mode == "off"

    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "true")
    assert TrajectoryRecorder().mode == "all"

    monkeypatch.setenv("FRIDAY_SAVE_TRACES", "verified_only")
    rec_verified = TrajectoryRecorder()
    assert rec_verified.mode == "verified_only"

    ledger = RunLedger(run_id="run_traj_1", base_dir=tmp_path)
    large_raw_b64 = "A" * (65 * 1024)
    data_uri = "data:image/png;base64," + ("B" * 200)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect screen"},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
            "raw_image": large_raw_b64,
            "screenshot_paths": ["/tmp/screen_01.png"],
        },
        {
            "role": "assistant",
            "content": "Using api_key=sk-mysecretkey1234567890",
        },
    ]

    # Unverified run skipped in verified_only mode
    assert rec_verified.record_and_flush(ledger, messages, {"verified_pass": False}) is None
    assert not ledger.trajectory_path.exists()

    # Verified run persisted with base64 omitted, screenshot_paths preserved, secrets redacted
    saved = rec_verified.record_and_flush(ledger, messages, {"verified_pass": True, "category": "computer_use"})
    assert saved is not None
    assert ledger.trajectory_path.exists()

    persisted_lines = ledger.trajectory_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(persisted_lines) == 1
    persisted = json.loads(persisted_lines[0])
    msg0 = persisted["messages"][0]
    assert msg0["content"][1]["image_url"]["url"] == "[omitted base64 payload]"
    assert msg0["raw_image"] == "[omitted base64 payload]"
    assert msg0["screenshot_paths"] == ["/tmp/screen_01.png"]
    assert "sk-mysecretkey1234567890" not in persisted_lines[0]
    assert "[REDACTED]" in persisted["messages"][1]["content"]

    # Ensure original messages were not mutated
    assert messages[0]["raw_image"] == large_raw_b64


def test_estimate_think_tokens_variants():
    from friday_harness.metrics import _estimate_think_tokens

    assert _estimate_think_tokens(None) == 0
    assert _estimate_think_tokens("") == 0
    assert _estimate_think_tokens("<think></think><tool_call></tool_call>") == 0

    # Closed <think>...</think> and <thought>...</thought>
    assert _estimate_think_tokens("<think>12345678</think><tool_call/>") == 2
    assert _estimate_think_tokens("<thought>123456789012</thought>done") == 3

    # Prompt-opened (no opening tag in completion, only closing tag)
    assert _estimate_think_tokens("12345678</think>\n<tool_call/>") == 2
    assert _estimate_think_tokens("123456789012</thought>\nhello") == 3

    # Unclosed trailing <think> (e.g., max_tokens truncation)
    assert _estimate_think_tokens("<think>12345678") == 2
    assert _estimate_think_tokens("<thought>12345678") == 2

    # Tiny non-empty reasoning (< 4 chars) still counts as 1 token
    assert _estimate_think_tokens("<think>ok</think>") == 1

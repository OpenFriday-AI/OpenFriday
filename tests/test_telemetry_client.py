"""Tests for OpenFriday strictly opt-in telemetry client and ConfigManager integration."""

from __future__ import annotations

import json
import sys
import urllib.error
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from friday_harness.telemetry import (
    TELEMETRY_SCHEMA_VERSION,
    RuntimeTelemetryCollector,
    TelemetryClient,
    TelemetryConfig,
    TelemetryV2Metrics,
    install_crash_hook,
    scrub_payload,
    scrub_text,
)
from friday_ui.core.config import ConfigManager, FridayConfig


def test_default_off_zero_network_and_no_thread() -> None:
    cfg = TelemetryConfig()
    assert cfg.share_crashes is False
    assert cfg.share_usage is False
    assert cfg.share_conversations is False
    assert cfg.endpoint == ""
    assert cfg.install_id == ""

    client = TelemetryClient(cfg)
    with patch("urllib.request.urlopen") as mock_urlopen:
        assert client.send_crash(RuntimeError("boom")) is False
        assert client.send_usage(task_category="coding", success=True) is False
        assert client.send_conversation(session_id="s1", messages=[]) is False
        client.flush(timeout=0.5)
        client.close(timeout=0.5)

        mock_urlopen.assert_not_called()
        assert client._worker is None
        assert client.config.install_id == ""


def test_enabled_flags_without_endpoint_do_nothing() -> None:
    cfg = TelemetryConfig(
        share_crashes=True,
        share_usage=True,
        share_conversations=True,
        endpoint="",
    )
    client = TelemetryClient(cfg)
    with patch("urllib.request.urlopen") as mock_urlopen:
        assert client.send_crash(ValueError("x")) is False
        assert client.send_usage(task_category="chat", success=True) is False
        assert client.send_conversation(session_id="s2") is False
        assert install_crash_hook(client) is False
        mock_urlopen.assert_not_called()
        assert client._worker is None


def test_scrub_text_and_payload() -> None:
    raw_b64 = "B" * 300
    data_uri = f"data:image/jpeg;base64,{raw_b64}"
    sample = (
        "Paths: /home/alice/secret.txt, /Users/jane/doc.pdf, C:\\Users\\bob\\creds.ini "
        "Email: jane.doe@example.org "
        "Tokens: Bearer abcdef1234567890 sk-ant-1234567890abcdef123456 "
        f"Blob: {data_uri} and {raw_b64}"
    )
    cleaned = scrub_text(sample)
    assert "alice" not in cleaned
    assert "jane" not in cleaned
    assert "bob" not in cleaned
    assert "jane.doe@example.org" not in cleaned
    assert "abcdef1234567890" not in cleaned
    assert "sk-ant-1234567890abcdef123456" not in cleaned
    assert raw_b64 not in cleaned
    assert "/home/<REDACTED>" in cleaned
    assert "/Users/<REDACTED>" in cleaned
    assert "C:\\Users\\<REDACTED>" in cleaned
    assert "<REDACTED_EMAIL>" in cleaned
    assert "Bearer <REDACTED>" in cleaned
    assert "<REDACTED_API_KEY>" in cleaned
    assert "<REDACTED_BASE64_BLOB>" in cleaned

    nested = scrub_payload(
        {
            "path": "/home/alice/project",
            "items": ["email=alice@corp.io", ("C:\\Users\\alice\\file", 42)],
        }
    )
    assert nested["path"] == "/home/<REDACTED>/project"
    assert nested["items"][0] == "email=<REDACTED_EMAIL>"
    assert nested["items"][1] == ["C:\\Users\\<REDACTED>\\file", 42]


def test_crash_usage_conversation_payloads_match_server_schema() -> None:
    captured: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def fake_urlopen(req: Any, timeout: float = 5.0) -> Any:
        body = json.loads(req.data.decode("utf-8"))
        headers = {k.lower(): v for k, v in req.header_items()}
        captured.append((req.full_url, body, headers))
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = b'{"status":"accepted","id":1}'
        return cm

    generated_ids: list[str] = []
    cfg = TelemetryConfig(
        share_crashes=True,
        share_usage=True,
        share_conversations=True,
        endpoint="https://metrics.openfriday.example/",
        app_version="0.2.0",
        ingest_api_key="ingest-tok",
    )
    client = TelemetryClient(cfg, on_install_id_generated=generated_ids.append)

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        try:
            raise RuntimeError("broken at /home/alice/app.py")
        except RuntimeError as exc:
            assert client.send_crash(exc, context={"step": "init"}) is True

        assert (
            client.send_usage(
                task_category="desktop",
                success=True,
                duration_ms=420.5,
                total_tokens=350,
                decode_tps=51.2,
                model_name="qwen3-8b",
                metadata={"mode": "fast"},
            )
            is True
        )

        assert (
            client.send_conversation(
                session_id="sess-42",
                messages=[{"role": "user", "content": "hi from /Users/alice"}],
                trajectory=[{"tool": "click", "ok": True}],
                rating=5,
                feedback="Nice!",
            )
            is True
        )

        assert client.flush(timeout=3.0) is True
        client.close(timeout=2.0)

    assert len(generated_ids) == 1
    uuid.UUID(generated_ids[0], version=4)
    assert len(captured) == 3

    crash_url, crash_body, crash_headers = captured[0]
    assert crash_url == "https://metrics.openfriday.example/v1/ingest/crash"
    assert crash_headers["authorization"] == "Bearer ingest-tok"
    assert crash_body["install_id"] == generated_ids[0]
    assert crash_body["exception_type"] == "RuntimeError"
    assert "alice" not in crash_body["exception_message"]
    assert "/home/<REDACTED>/app.py" in crash_body["exception_message"]
    assert crash_body["context"] == {"step": "init"}

    usage_url, usage_body, _ = captured[1]
    assert usage_url == "https://metrics.openfriday.example/v1/ingest/usage"
    assert usage_body["task_category"] == "desktop"
    assert usage_body["success"] is True
    assert usage_body["duration_ms"] == 420.5
    assert usage_body["total_tokens"] == 350
    assert usage_body["decode_tps"] == 51.2
    assert usage_body["model_name"] == "qwen3-8b"

    conv_url, conv_body, _ = captured[2]
    assert conv_url == "https://metrics.openfriday.example/v1/ingest/conversation"
    assert conv_body["session_id"] == "sess-42"
    assert conv_body["rating"] == 5
    assert "alice" not in json.dumps(conv_body)


def test_offline_resilience_never_raises() -> None:
    cfg = TelemetryConfig(
        share_crashes=True,
        share_usage=True,
        endpoint="http://127.0.0.1:9",
        timeout_seconds=0.5,
    )
    client = TelemetryClient(cfg)
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("Network unreachable"),
    ):
        assert client.send_usage(task_category="offline", success=False) is True
        assert client.flush(timeout=2.0) is True
        client.close(timeout=2.0)


def test_install_crash_hook_when_enabled() -> None:
    cfg = TelemetryConfig(
        share_crashes=True,
        endpoint="https://metrics.openfriday.example",
    )
    client = TelemetryClient(cfg)
    original_hook = sys.excepthook
    seen_by_prev: list[str] = []

    def prev_hook(exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        seen_by_prev.append(str(exc_val))

    captured: list[dict[str, Any]] = []

    def fake_urlopen(req: Any, timeout: float = 5.0) -> Any:
        captured.append(json.loads(req.data.decode("utf-8")))
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = b"{}"
        return cm

    try:
        sys.excepthook = prev_hook
        assert install_crash_hook(client) is True
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            try:
                raise KeyError("missing_key")
            except KeyError as exc:
                sys.excepthook(type(exc), exc, exc.__traceback__)
    finally:
        sys.excepthook = original_hook
        client.close(timeout=2.0)

    assert len(seen_by_prev) == 1
    assert len(captured) == 1
    assert captured[0]["exception_type"] == "KeyError"


def test_config_manager_telemetry_defaults_and_persistence(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"

    # Legacy config without telemetry fields loads cleanly with all flags False
    cfg_file.write_text(json.dumps({"theme": "dark", "language": "en"}), encoding="utf-8")
    mgr = ConfigManager(config_path=cfg_file)
    assert isinstance(mgr.config, FridayConfig)
    assert mgr.config.telemetry_endpoint == ""
    assert mgr.config.telemetry_share_crashes is False
    assert mgr.config.telemetry_share_usage is False
    assert mgr.config.telemetry_share_conversations is False
    assert mgr.config.telemetry_install_id == ""

    # Opt-in updates persist atomically across reload
    mgr.update(
        telemetry_endpoint="https://metrics.openfriday.example",
        telemetry_share_crashes=True,
        telemetry_share_usage=True,
        telemetry_install_id="11111111-2222-4333-8444-555555555555",
    )
    reloaded = ConfigManager(config_path=cfg_file)
    assert reloaded.config.telemetry_endpoint == "https://metrics.openfriday.example"
    assert reloaded.config.telemetry_share_crashes is True
    assert reloaded.config.telemetry_share_usage is True
    assert reloaded.config.telemetry_share_conversations is False
    assert reloaded.config.telemetry_install_id == "11111111-2222-4333-8444-555555555555"


def test_schema_v2_fields_and_runtime_collector_snapshot() -> None:
    collector = RuntimeTelemetryCollector(tool_profile="core")
    collector.record_latency("capture_to_event_ms", 4.2)
    collector.record_latency("event_to_inference_ms", 12.5)
    collector.record_latency("prefill_ms", 88.3)
    collector.record_latency("end_of_speech_to_first_audio_ms", 410.0)
    collector.record_runtime_health(
        queue_depth=3,
        dropped_frames=1,
        ram_mb=1520.5,
        vram_mb=1340.0,
        mode="friday_mode",
        autonomy_mode="interactive",
    )
    collector.set_loop_depth(2)
    collector.record_knowledge_call("web_search", offline=False, success=True)
    collector.record_knowledge_call("web_search", offline=True, success=False)
    collector.record_factual_query(delegated=False, abstained=False)
    collector.record_gui_action(grounded=True, stale_frame=False, action_to_verified_ms=145.6)
    collector.record_gui_action(grounded=False, stale_frame=True, recovered=True)
    collector.record_barge_in(cancel_ms=28.4)

    snap = collector.snapshot()
    assert isinstance(snap, TelemetryV2Metrics)
    assert snap.capture_to_event_ms == 4.2
    assert snap.event_to_inference_ms == 12.5
    assert snap.prefill_ms == 88.3
    assert snap.end_of_speech_to_first_audio_ms == 410.0
    assert snap.action_to_verified_state_ms == 145.6
    assert snap.barge_in_cancel_ms == 28.4
    assert snap.queue_depth == 3
    assert snap.dropped_frames == 1
    assert snap.ram_mb == 1520.5
    assert snap.vram_mb == 1340.0
    assert snap.mode == "friday_mode"
    assert snap.autonomy_mode == "interactive"
    assert snap.loop_depth_used == 2
    assert snap.knowledge_delegation_rate == round(2 / 3, 4)
    assert snap.abstention_count == 1
    assert snap.gui_grounding_accuracy == 0.5
    assert snap.recovery_success_rate == 1.0
    assert snap.stale_frame_rejections == 1
    assert snap.barge_in_count == 1
    assert snap.tool_profile == "core"

    # Opt-out gating: send_runtime_snapshot must do nothing when share_usage is False
    disabled_client = TelemetryClient(
        TelemetryConfig(share_usage=False, endpoint="https://metrics.openfriday.example")
    )
    with patch("urllib.request.urlopen") as mock_urlopen:
        assert disabled_client.send_runtime_snapshot(collector) is False
        mock_urlopen.assert_not_called()
        assert disabled_client._worker is None

    # Opt-in send: verify full Schema v2 payload & PII scrubbing
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req: Any, timeout: float = 5.0) -> Any:
        captured.append(json.loads(req.data.decode("utf-8")))
        cm = MagicMock()
        cm.__enter__.return_value.read.return_value = b'{"status":"accepted","id":1}'
        return cm

    enabled_client = TelemetryClient(
        TelemetryConfig(
            share_usage=True,
            endpoint="https://metrics.openfriday.example",
            app_version="0.3.0",
        )
    )
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        assert (
            enabled_client.send_runtime_snapshot(
                collector,
                task_category="friday_mode",
                success=True,
                duration_ms=520.0,
                model_name="LFM3-Omni-2B",
                metadata={"note": "Ran from /home/alice/project with alice@example.com"},
            )
            is True
        )
        assert enabled_client.flush(timeout=3.0) is True
        enabled_client.close(timeout=2.0)

    assert len(captured) == 1
    body = captured[0]
    assert body["schema_version"] == TELEMETRY_SCHEMA_VERSION
    assert body["barge_in_cancel_ms"] == 28.4
    assert body["end_of_speech_to_first_audio_ms"] == 410.0
    assert body["action_to_verified_state_ms"] == 145.6
    assert body["knowledge_delegation_rate"] == round(2 / 3, 4)
    assert body["abstention_count"] == 1
    assert body["gui_grounding_accuracy"] == 0.5
    assert body["recovery_success_rate"] == 1.0
    assert body["stale_frame_rejections"] == 1
    assert body["barge_in_count"] == 1
    assert body["loop_depth_used"] == 2
    assert body["mode"] == "friday_mode"
    assert body["autonomy_mode"] == "interactive"
    assert body["tool_profile"] == "core"
    assert "alice" not in json.dumps(body)


def test_runtime_and_knowledge_tools_wire_v2_telemetry(tmp_path: Path) -> None:
    import asyncio
    from friday_bridge.omni_adapter import FakeOmniAdapter, TurnInputs
    from friday_harness.knowledge_tools import register_knowledge_tools
    from friday_harness.runtime.runtime import FridayRuntime
    from friday_harness.tool_registry import ToolRegistry

    async def _run() -> None:
        adapter = FakeOmniAdapter(responses=["Done!"], token_delay_sec=0.0)
        rt = FridayRuntime(
            adapter=adapter,
            tool_profile="core",
            memory_db_path=tmp_path / "telemetry_mem.db",
        )
        await rt.start()
        await rt.switch_ui_mode("friday_mode")
        await rt.run_turn(TurnInputs(text="hello"), loop_depth=2)

        reg = ToolRegistry(profile="core")
        fake_browser = MagicMock()
        fake_browser.search.return_value = {
            "results": [{"title": "T", "url": "https://example.com", "snippet": "S"}]
        }
        register_knowledge_tools(
            reg, browser=fake_browser, telemetry_collector=rt.telemetry_collector
        )
        spec = reg.get("web_search")
        assert spec is not None and spec.handler is not None
        res = spec.handler(query="openfriday")
        assert res["success"] is True

        snap = rt.telemetry_collector.snapshot()
        assert snap.mode == "friday_mode"
        assert snap.loop_depth_used == 2
        assert snap.prefill_ms is not None and snap.prefill_ms >= 0.0
        assert snap.capture_to_event_ms is not None and snap.capture_to_event_ms >= 0.0
        assert snap.knowledge_delegation_rate == 1.0
        assert snap.tool_profile == "core"
        await rt.shutdown()

    asyncio.run(_run())

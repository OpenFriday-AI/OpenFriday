"""Tests for Friday Mode Skydive Architecture: frame pinning, prefix stability,
HUD self-mute, micro-batching, delta frames, live steering, full-phase barge-in,
OS input override suppression, bounded abort, and AEC reference alignment."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import List
from unittest.mock import MagicMock

from PIL import Image

from friday_bridge.audio_pipeline import AudioPlaybackPipeline
from friday_bridge.omni_adapter import FakeOmniAdapter, LlamaServerOmniAdapter, OmniChunk, SessionConfig, TurnInputs
from friday_harness.input_monitor import UserInputOverrideMonitor
from friday_harness.runtime import (
    FridayRuntimeService,
    LiveMotorContextBuilder,
)
from friday_harness.runtime.events import EventPriority


class _ScriptedAdapter(FakeOmniAdapter):
    def __init__(self, responses: List[str], *, on_generate=None, token_delay_sec: float = 0.0) -> None:
        super().__init__(responses=responses, token_delay_sec=token_delay_sec)
        self.received_inputs: List[TurnInputs] = []
        self._on_generate = on_generate

    async def generate(self, session, inputs: TurnInputs, **kwargs):
        self.received_inputs.append(inputs)
        if self._on_generate is not None:
            res = self._on_generate(len(self.received_inputs), session, inputs)
            if asyncio.iscoroutine(res):
                await res
        async for chunk in super().generate(session, inputs, **kwargs):
            yield chunk


def _solid_img(rgb=(20, 30, 40), size=(64, 64)) -> Image.Image:
    return Image.new("RGB", size, color=rgb)


def _split_img(left=(10, 10, 10), right=(240, 240, 240), size=(64, 64)) -> Image.Image:
    img = Image.new("RGB", size, color=left)
    for x in range(size[0] // 2, size[0]):
        for y in range(size[1]):
            img.putpixel((x, y), right)
    return img


def test_prefix_cache_system_prompt_is_byte_identical_across_ticks() -> None:
    builder = LiveMotorContextBuilder()
    t1 = builder.build(
        text="Open settings",
        frame={"frame_id": "frm-1", "app_name": "Firefox", "window_title": "Home", "dimensions": (1280, 720)},
        recent_actions=[],
        user_speaking=False,
    )
    t2 = builder.build(
        text="Open settings",
        frame={"frame_id": "frm-2", "app_name": "Settings", "window_title": "Network", "dimensions": (1920, 1080)},
        recent_actions=["click(x=100, y=200) -> ok"],
        user_speaking=True,
        ui_changed=True,
        delta_summary="dhash_diff=18",
        interrupted=True,
        user_updates=["Actually open Display"],
    )
    assert t1.system_prompt == t2.system_prompt
    assert "frm-1" in t1.text and "frm-2" in t2.text
    assert "[INTERRUPTED]" in t2.text
    assert "[USER_UPDATE] Actually open Display" in t2.text
    assert "ui_changed=True" in t2.text


def test_pinned_frame_id_rejects_stale_click_after_mid_inference_frame_change(tmp_path: Path) -> None:
    async def _run() -> None:
        comp = MagicMock()
        comp.dispatch_tool.return_value = {"success": True}
        frames = [
            {"image": _solid_img((10, 10, 10)), "dimensions": (1000, 1000), "app_name": "AppA", "window_title": "A"},
            {"image": _split_img(), "dimensions": (1000, 1000), "app_name": "AppB", "window_title": "B"},
        ]
        idx = {"n": 0}

        def _cap():
            item = frames[min(idx["n"], len(frames) - 1)]
            idx["n"] += 1
            return item

        svc_holder = {}

        async def _mid_gen(call_num, _sess, _inputs):
            if call_num == 1:
                # Simulate background 2 FPS perception capturing a newer frame while model is thinking.
                await svc_holder["svc"].perception.capture_once(force=True)

        adapter = _ScriptedAdapter(
            responses=[
                "<tool_call><function=click><parameter=x>500</parameter><parameter=y>500</parameter></function></tool_call>",
                "Oops, the window changed. Stopping.",
            ],
            on_generate=_mid_gen,
        )
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            computer=comp,
            frame_capture_fn=_cap,
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc_holder["svc"] = svc
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            res = await svc.submit_text("Click center")
            assert res["status"] == "completed"
            # Tick 1 click MUST be blocked as stale instead of spoofing frame_id=frm-2!
            assert len(res["tool_results"]) == 1
            assert res["tool_results"][0]["success"] is False
            assert "stale" in res["tool_results"][0]["error"].lower()
            comp.dispatch_tool.assert_not_called()
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_perception_capture_mutes_and_unmutes_hud_even_on_error(tmp_path: Path) -> None:
    async def _run() -> None:
        calls: List[bool] = []
        should_raise = {"flag": False}

        def _cap():
            if should_raise["flag"]:
                raise RuntimeError("boom")
            return {"image": _solid_img(), "dimensions": (640, 480), "app_name": "Term", "window_title": "Shell"}

        svc = FridayRuntimeService(
            adapter=FakeOmniAdapter(responses=["ok"]),
            memory_db_path=tmp_path / "mem.db",
            frame_capture_fn=_cap,
            capture_mute_cb=lambda m: calls.append(bool(m)),
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.start()
        try:
            await svc.perception.capture_once(force=True)
            assert calls == [True, False]
            calls.clear()
            should_raise["flag"] = True
            try:
                await svc.perception.capture_once(force=True)
            except RuntimeError:
                pass
            assert calls == [True, False]
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_wait_continues_and_micro_batch_runs_safe_sequence_then_splits_second_coord(tmp_path: Path) -> None:
    async def _run() -> None:
        comp = MagicMock()
        comp.dispatch_tool.return_value = {"success": True}
        frames = [
            _solid_img((15, 15, 15)),
            _split_img(),
            _solid_img((200, 100, 50)),
        ]
        fidx = {"n": 0}

        def _cap():
            img = frames[min(fidx["n"], len(frames) - 1)]
            fidx["n"] += 1
            return {"image": img, "dimensions": (1000, 1000), "app_name": "Editor", "window_title": "Doc"}

        adapter = _ScriptedAdapter(
            responses=[
                # Tick 1: wait MUST continue to tick 2 rather than exiting early.
                "<tool_call><function=wait><parameter=seconds>0.01</parameter></function></tool_call>",
                # Tick 2: click + type_text + press_key execute in 1 micro-batch; second click splits!
                (
                    "<tool_call><function=click><parameter=x>300</parameter><parameter=y>400</parameter></function></tool_call>"
                    "<tool_call><function=type_text><parameter=text>hello</parameter></function></tool_call>"
                    "<tool_call><function=press_key><parameter=key>enter</parameter></function></tool_call>"
                ),
                (
                    "<tool_call><function=click><parameter=x>100</parameter><parameter=y>100</parameter></function></tool_call>"
                    "<tool_call><function=click><parameter=x>800</parameter><parameter=y>800</parameter></function></tool_call>"
                ),
                "Done!",
            ]
        )
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            computer=comp,
            frame_capture_fn=_cap,
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.live_action_loop.post_action_settle_min_sec = 0.0
        svc.live_action_loop.post_action_settle_sec = 0.02
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            res = await svc.submit_text("Wait then type hello and click")
            assert res["status"] == "completed"
            assert res["text"] == "Done!"
            executed_tools = [r["tool"] for r in res["tool_results"]]
            # Tick 2 ran all 3; tick 3 split before the second click!
            assert executed_tools == ["click", "type_text", "press_key", "click"]
            # Tick 1 was `wait` (non-mutating), so smart "auto" delta mode skips redundant
            # second-image prefill on tick 2; tick 2 ran mutating `click` which changed the
            # screen, so tick 3 DOES receive prev_image_base64 + diff region bbox!
            assert adapter.received_inputs[1].metadata.get("has_delta_frame") is False
            assert adapter.received_inputs[2].metadata.get("has_delta_frame") is True
            assert "prev_image_base64" in adapter.received_inputs[2].metadata
            assert "region=" in adapter.received_inputs[2].text
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_live_steering_bypasses_turn_lock_and_redirects_active_loop(tmp_path: Path) -> None:
    async def _run() -> None:
        comp = MagicMock()
        comp.dispatch_tool.return_value = {"success": True}
        tick1_started = threading.Event()

        async def _on_gen(call_num, _sess, _inputs):
            if call_num == 1:
                tick1_started.set()

        adapter = _ScriptedAdapter(
            responses=[
                "<tool_call><function=wait><parameter=seconds>0.4</parameter></function></tool_call>",
                "Switching to Chromium now.",
            ],
            on_generate=_on_gen,
        )
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            computer=comp,
            frame_capture_fn=lambda: {
                "image": _solid_img(),
                "dimensions": (1000, 1000),
                "app_name": "Browser",
                "window_title": "Home",
            },
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.live_action_loop.post_action_settle_min_sec = 0.0
        svc.live_action_loop.post_action_settle_sec = 0.01
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            run_task = asyncio.create_task(svc.submit_text("Open Firefox"))
            assert await asyncio.to_thread(tick1_started.wait, 2.0)
            # Wait briefly until loop enters wait sleep, then steer live!
            await asyncio.sleep(0.05)
            steer_res = await svc.submit_text("Actually open Chromium")
            assert steer_res["status"] == "steered"
            assert steer_res["steered"] is True

            final_res = await asyncio.wait_for(run_task, timeout=3.0)
            assert final_res["status"] == "completed"
            assert "Chromium" in final_res["text"]
            assert any("[USER_UPDATE] Actually open Chromium" in inp.text for inp in adapter.received_inputs)
            assert any("[INTERRUPTED]" in inp.text for inp in adapter.received_inputs)
            assert svc.diagnostics_snapshot()["live_loop"]["steering_pivots"] >= 1
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_full_phase_barge_in_cancels_during_settle_sleep(tmp_path: Path) -> None:
    async def _run() -> None:
        svc = FridayRuntimeService(
            adapter=_ScriptedAdapter(
                responses=[
                    "<tool_call><function=wait><parameter=seconds>0.5</parameter></function></tool_call>",
                    "Should never run.",
                ]
            ),
            memory_db_path=tmp_path / "mem.db",
            frame_capture_fn=lambda: {
                "image": _solid_img(),
                "dimensions": (1000, 1000),
                "app_name": "App",
                "window_title": "Main",
            },
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            t0 = time.monotonic()
            run_task = asyncio.create_task(svc.submit_text("Wait a second"))
            await asyncio.sleep(0.08)
            # At this point cognition.active_job is None (loop is inside wait sleep),
            # yet full-phase barge-in MUST still trigger and revoke authority!
            assert svc.runtime.state.cognition.active_job is None
            assert svc.live_action_loop.is_active is True
            await svc.runtime.emit(
                "speech.started",
                {"rms": 0.2, "barge_in": True},
                source="audio_pipeline",
                priority=EventPriority.USER_INTERRUPTION,
            )
            # Wait a beat or let stop cancel cleanly (speech.started invokes _trigger_barge_in -> cancel)
            svc.audio_service.barge_in.playback.flush()
            res = await asyncio.wait_for(run_task, timeout=1.5)
            elapsed = time.monotonic() - t0
            assert elapsed < 1.2
            assert svc.runtime.policy.gui_lease.last_revoked_reason == "barge_in"
            assert res["status"] in ("cancelled", "completed")
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_input_override_monitor_suppresses_synthetic_and_fires_human_takeover() -> None:
    events: List[str] = []
    mon = UserInputOverrideMonitor(
        on_override=lambda k: events.append(k),
        pointer_threshold_px=12,
        debounce_sec=0.1,
    )
    now = 1_000_000_000
    # Tiny jitter below threshold ignored
    assert mon.report_raw_activity("mouse", delta_px=3, now_ns=now) is False
    # Synthetic window suppresses both mouse & keyboard
    mon.mark_synthetic_input(duration_ms=200.0)
    assert mon.report_raw_activity("mouse", delta_px=50) is False
    assert mon.report_raw_activity("keyboard") is False
    assert mon.suppressed_synthetic_count == 2
    assert events == []

    # After synthetic window expires, real activity triggers override immediately
    future_ns = time.monotonic_ns() + 300_000_000
    assert mon.report_raw_activity("mouse", delta_px=40, now_ns=future_ns) is True
    assert events == ["mouse"]
    # Debounced duplicate suppressed
    assert mon.report_raw_activity("keyboard", now_ns=future_ns + 10_000_000) is False
    # After debounce expires, keyboard triggers override
    assert mon.report_raw_activity("keyboard", now_ns=future_ns + 200_000_000) is True
    assert events == ["mouse", "keyboard"]


def test_aec_reference_is_aligned_to_playback_pop_not_enqueue() -> None:
    pb = AudioPlaybackPipeline(sample_rate=24_000)
    # 20 ms mono int16 at 24 kHz = 480 samples = 960 bytes
    pb.enqueue(b"\x10\x00" * 480)
    # Nothing popped to DAC yet -> reference tap MUST be empty!
    assert pb.pop_aec_reference(320) is None
    # Once audio callback pops chunk to speaker, reference becomes available.
    chunk = pb.pop_chunk()
    assert chunk is not None
    ref = pb.pop_aec_reference(320)
    assert ref is not None and ref.size == 320


def test_llama_adapter_cancel_invokes_connector_abort_active() -> None:
    async def _run() -> None:
        aborted_flag = threading.Event()

        class _StubConnector:
            def generate(self, **kwargs):
                ev = kwargs["abort_event"]
                while not ev.is_set():
                    time.sleep(0.01)
                return {"text": "", "aborted": True}

            def abort_active(self):
                aborted_flag.set()

        adapter = LlamaServerOmniAdapter(connector=_StubConnector())
        sess = await adapter.open_session(SessionConfig())

        async def _consume():
            out = []
            async for ch in adapter.generate(sess, TurnInputs(text="hi")):
                out.append(ch)
            return out

        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.03)
        await adapter.cancel(sess)
        chunks = await asyncio.wait_for(task, timeout=1.0)
        assert aborted_flag.is_set()
        assert any(isinstance(c, OmniChunk) and c.kind == "cancelled" for c in chunks)
        assert adapter.last_abort_wedged is False

    asyncio.run(_run())


def test_gbnf_micro_batch_grammar_allows_1_to_3_calls_and_preserves_single_default() -> None:
    from friday_harness.grammars import build_xml_tool_grammar

    single = build_xml_tool_grammar(["click", "type_text"], allow_thinking=False, require_tool=False)
    assert "root ::= (tool-call | plain-text)" in single
    assert "tool-batch" not in single

    batch = build_xml_tool_grammar(
        ["click", "type_text", "press_key"],
        allow_thinking=False,
        require_tool=False,
        max_tool_calls=3,
    )
    assert "root ::= (tool-batch | plain-text)" in batch
    assert "tool-batch ::= tool-call (ws tool-call (ws tool-call)?)?" in batch
    assert "thought-prefix" not in batch


def test_cross_thread_steer_cancels_active_generation_immediately(tmp_path: Path) -> None:
    async def _run() -> None:
        sync_aborted = threading.Event()
        gen_started = threading.Event()

        class _SlowAdapter(FakeOmniAdapter):
            async def generate(self, session, inputs, **kwargs):
                gen_started.set()
                for _ in range(50):
                    if session._abort_event.is_set():
                        yield OmniChunk(kind="cancelled")
                        return
                    await asyncio.sleep(0.01)
                yield OmniChunk(kind="done", text="too late")

        svc = FridayRuntimeService(
            adapter=_SlowAdapter(responses=["unused"]),
            memory_db_path=tmp_path / "mem.db",
            frame_capture_fn=lambda: {
                "image": _solid_img(),
                "dimensions": (1000, 1000),
                "app_name": "App",
                "window_title": "Main",
            },
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.live_action_loop.set_cancel_callback(sync_aborted.set)
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            run_task = asyncio.create_task(svc.submit_text("Slow task"))
            assert await asyncio.to_thread(gen_started.wait, 2.0)

            # Simulate Qt main thread calling steer_friday_mode from a non-asyncio OS thread!
            steered_holder = {}

            def _qt_thread():
                steered_holder["ok"] = svc.steer_friday_mode("Switch now", interrupt=True)

            t = threading.Thread(target=_qt_thread)
            t.start()
            t.join(timeout=1.0)
            assert steered_holder.get("ok") is True
            assert sync_aborted.is_set()
            assert svc.runtime.session._abort_event.is_set()

            res = await asyncio.wait_for(run_task, timeout=2.0)
            assert res["status"] in ("completed", "cancelled")
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_diff_bbox_norm_detects_changed_region_and_ignores_identical() -> None:
    import numpy as np
    from friday_harness.runtime.live_loop import _compute_diff_bbox_norm

    a = np.zeros((64, 64), dtype=np.int16)
    assert _compute_diff_bbox_norm(a, a) is None
    b = a.copy()
    b[16:32, 32:48] = 200
    bbox = _compute_diff_bbox_norm(a, b)
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    assert 480 <= x1 <= 530 and 230 <= y1 <= 270
    assert 720 <= x2 <= 770 and 470 <= y2 <= 520


def test_evdev_abs_threshold_and_cache_reuse_in_perception(tmp_path: Path) -> None:
    async def _run() -> None:
        mon = UserInputOverrideMonitor(on_override=lambda _k: None, pointer_threshold_px=12)
        assert mon._query_evdev_abs_threshold(-1, 0) == 12

        svc = FridayRuntimeService(
            adapter=FakeOmniAdapter(responses=["ok"]),
            memory_db_path=tmp_path / "mem.db",
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.start()
        try:
            # Verify cached controller slots initialize cleanly and reuse across calls
            assert svc.perception.cached_display is None
            assert svc.perception.cached_os is None
            svc.perception._run_default_capture()
            d1, o1 = svc.perception.cached_display, svc.perception.cached_os
            svc.perception._run_default_capture()
            assert svc.perception.cached_display is d1
            assert svc.perception.cached_os is o1
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_evdev_filters_non_hid_devices_without_blocking_microsoft_peripherals() -> None:
    from friday_harness.input_monitor import _is_ignored_evdev_name

    assert _is_ignored_evdev_name("Lid Switch") is True
    assert _is_ignored_evdev_name("Power Button") is True
    assert _is_ignored_evdev_name("Video Bus") is True
    assert _is_ignored_evdev_name("PC Speaker") is True
    assert _is_ignored_evdev_name("sof-hda-dsp Headphone") is True
    assert _is_ignored_evdev_name("sof-hda-dsp Mic") is True
    assert _is_ignored_evdev_name("Friday-Abs-Mouse") is True
    assert _is_ignored_evdev_name("Microsoft Ergonomic Keyboard") is False
    assert _is_ignored_evdev_name("ELAN07E0:00 04F3:31A5 Touchpad") is False
    assert _is_ignored_evdev_name("AT Translated Set 2 keyboard") is False


def test_input_override_ignored_when_friday_not_controlling_desktop(tmp_path: Path) -> None:
    async def _run() -> None:
        svc = FridayRuntimeService(
            adapter=FakeOmniAdapter(responses=["ok"]),
            memory_db_path=tmp_path / "mem.db",
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        emitted: List[dict] = []
        svc.set_callback("agent_event", lambda ev: emitted.append(ev))
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            # While idle/listening (no active motor loop or gui_lease), mouse/key activity
            # MUST NOT pause Friday Mode, increment override_count, or emit override events.
            assert svc.input_monitor.report_raw_activity("mouse", delta_px=80) is False
            assert svc.input_monitor.report_raw_activity("keyboard") is False
            svc._on_os_input_override("mouse")
            assert svc.input_monitor.override_count == 0
            assert not any(e.get("event_type") == "user_input_override" for e in emitted)
            assert svc.runtime.state.user.override is False

            # While holding a GUI lease (Friday driving the desktop), takeover fires immediately.
            svc.policy_broker.gui_lease.acquire("task-motor-1")
            try:
                assert svc.input_monitor.report_raw_activity("mouse", delta_px=80) is True
                assert svc.input_monitor.override_count == 1
                assert svc.policy_broker.gui_lease.holder is None
                assert any(e.get("event_type") == "user_input_override" for e in emitted)
            finally:
                svc.policy_broker.gui_lease.release("task-motor-1")
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_os_control_kwin_get_active_window_handles_no_last_focused_and_empty_matches(monkeypatch) -> None:
    import subprocess
    from unittest.mock import patch
    from friday_harness.os_control import OsController

    monkeypatch.setenv("FRIDAY_HEADLESS", "0")
    ctrl = OsController()
    ctrl.system = "Linux"
    ctrl._last_focused_window = None

    fake_pywinctl = MagicMock()
    fake_pywinctl.getActiveWindow.return_value = None

    with (
        patch("shutil.which", side_effect=lambda b: "/usr/bin/qdbus6" if b == "qdbus6" else None),
        patch.dict("sys.modules", {"pywinctl": fake_pywinctl}),
    ):
        sample = '[("0_{12345678-1234-1234-1234-123456789abc}", "Docs - Firefox", "firefox", 1.0, 1.0, {})]'
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=sample, stderr="")):
            win = ctrl.get_active_window()
            assert win["title"] == "Docs - Firefox"
            assert win["window_id"] == "0_{12345678-1234-1234-1234-123456789abc}"

        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="[]", stderr="")):
            win = ctrl.get_active_window()
            assert win["title"] == "Unknown"


def test_llamacpp_open_sse_post_skips_retry_when_aborted() -> None:
    from unittest.mock import patch
    from lfm3_inference_engines.engines.llamacpp_engine import LlamaCppInferenceEngine

    eng = object.__new__(LlamaCppInferenceEngine)
    eng.server_url = "http://127.0.0.1:8080"
    eng._http_conn = None
    eng._active_resp_lock = threading.Lock()
    abort_ev = threading.Event()
    attempts = {"n": 0}

    class _FakeConn:
        host = "127.0.0.1"
        port = 8080

        def request(self, *_a, **_kw):
            attempts["n"] += 1
            abort_ev.set()
            raise OSError("socket aborted")

        def close(self):
            pass

    with patch("http.client.HTTPConnection", return_value=_FakeConn()):
        try:
            eng._open_sse_post("/v1/chat/completions", b"{}", abort_event=abort_ev)
            assert False, "Expected OSError on aborted request"
        except OSError:
            pass
    assert attempts["n"] == 1


def test_llamacpp_abort_never_falls_back_to_cli_and_handles_none_close() -> None:
    from unittest.mock import patch
    from lfm3_inference_engines.engines.llamacpp_engine import LlamaCppInferenceEngine

    eng = object.__new__(LlamaCppInferenceEngine)
    eng.active_backend = "cli"
    eng.server_url = "http://127.0.0.1:18089"
    eng.device_name = "test"
    eng.precision = "Q4_K_M"
    eng.n_gpu_layers = 99
    eng.ctx_size = 8192
    eng._inference_lock = threading.RLock()
    eng._active_resp = None
    eng._active_resp_lock = threading.Lock()
    eng._active_proc = None
    eng._http_conn = None

    abort_ev = threading.Event()

    def _boom_server(*_a, **_kw):
        abort_ev.set()
        raise AttributeError("'NoneType' object has no attribute 'close'")

    with (
        patch.object(eng, "_ensure_server_running", return_value=True),
        patch.object(eng, "_generate_server", side_effect=_boom_server),
        patch.object(eng, "_generate_cli", side_effect=AssertionError("Must never fall back to CLI on abort!")),
    ):
        res = eng.generate("hello", abort_event=abort_ev)
    assert res["aborted"] is True
    assert res["text"] == ""


def test_tool_executor_type_text_extends_synthetic_window_even_on_error(tmp_path: Path) -> None:
    async def _run() -> None:
        windows: List[float] = []
        comp = MagicMock()
        comp.dispatch_tool.side_effect = RuntimeError("paste hiccup")
        svc = FridayRuntimeService(
            adapter=FakeOmniAdapter(responses=["ok"]),
            memory_db_path=tmp_path / "mem.db",
            computer=comp,
            frame_capture_fn=lambda: {
                "image": _solid_img(),
                "dimensions": (1000, 1000),
                "app_name": "Editor",
                "window_title": "Note",
            },
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.tool_executor.set_synthetic_input_callback(lambda ms: windows.append(float(ms)))
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            await svc.perception.capture_once(force=True)
            svc.policy_broker.grant_local_task_scope("task-synth")
            try:
                proposal = svc.tool_executor.build_proposal(
                    task_id="task-synth",
                    tool="type_text",
                    args={"text": "∫ x² dx = x³/3 + C"},
                )
                try:
                    await svc.tool_executor.execute(proposal)
                except RuntimeError:
                    pass
            finally:
                svc.policy_broker.revoke_local_task_scope("task-synth")
            assert len(windows) == 2
            assert windows[0] >= 500.0
            assert windows[1] >= 400.0
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_friday_mode_isolated_session_turns_and_episodic_memory(tmp_path: Path) -> None:
    async def _run() -> None:
        comp = MagicMock()
        comp.dispatch_tool.return_value = {"success": True}
        adapter = _ScriptedAdapter(
            responses=[
                "I do not see any cats on this screen.",
                "You just asked me to look for cats.",
                "<tool_call><function=type_text><parameter=text>cats</parameter></function></tool_call>",
                "Typed cats.",
            ]
        )
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            computer=comp,
            frame_capture_fn=lambda: {
                "image": _solid_img(),
                "dimensions": (1000, 1000),
                "app_name": "Browser",
                "window_title": "Home",
            },
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc.live_action_loop.post_action_settle_min_sec = 0.0
        svc.live_action_loop.post_action_settle_sec = 0.01
        svc.start()
        try:
            # Seed a Docked-only memory record that MUST never leak into Friday Mode.
            svc.runtime.memory.put(
                tier="episodic",
                kind="task_outcome",
                content="DockedMode: secret cats file details",
                provenance="observed_result",
                status="verified",
            )
            await svc.set_ui_mode("friday_mode")
            r1 = await svc.submit_text("Look for cats")
            assert r1["status"] == "completed"
            # Bare conversational reply must NOT pollute episodic SQLite table.
            assert all(
                not rec.content.startswith("FridayMode:")
                for rec in svc.runtime.memory.list_records(tier="episodic")
            )

            # Turn 2 MUST include Turn 1 in <session_history> with byte-identical system_prompt.
            r2 = await svc.submit_text("What did I just ask?")
            assert r2["status"] == "completed"
            inp1, inp2 = adapter.received_inputs[0], adapter.received_inputs[1]
            assert inp1.system_prompt == inp2.system_prompt
            assert "<session_history>" in inp2.text
            assert "Look for cats" in inp2.text
            assert "I do not see any cats on this screen." in inp2.text
            assert "secret cats file details" not in inp2.text

            # Turn 3 runs a real verified tool action -> persisted as FridayMode episodic record.
            r3 = await svc.submit_text("Type cats in the search box")
            assert r3["status"] == "completed"
            friday_recs = [
                rec for rec in svc.runtime.memory.list_records(tier="episodic")
                if rec.content.startswith("FridayMode:")
            ]
            assert len(friday_recs) == 1
            assert "Actions: type_text" in friday_recs[0].content

            # Re-entering Friday Mode clears the in-session rolling dialogue buffer.
            await svc.set_ui_mode("docked")
            await svc.set_ui_mode("friday_mode")
            assert svc.live_action_loop.session_turns == []
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_mouse_override_ignored_during_post_action_inference_tick(tmp_path: Path) -> None:
    async def _run() -> None:
        comp = MagicMock()
        comp.dispatch_tool.return_value = {"success": True}
        tick2_started = threading.Event()
        override_during_tick2 = {"fired": False}
        svc_ref = {}

        async def _on_gen(call_num, _sess, _inputs):
            if call_num == 2:
                tick2_started.set()
                override_during_tick2["fired"] = svc_ref["svc"].input_monitor.report_raw_activity(
                    "mouse", delta_px=120
                )

        adapter = _ScriptedAdapter(
            responses=[
                "<tool_call><function=type_text><parameter=text>hello</parameter></function></tool_call>",
                "Typed hello.",
            ],
            on_generate=_on_gen,
        )
        svc = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            computer=comp,
            frame_capture_fn=lambda: {
                "image": _solid_img(),
                "dimensions": (1000, 1000),
                "app_name": "Editor",
                "window_title": "Doc",
            },
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
        )
        svc_ref["svc"] = svc
        svc.live_action_loop.post_action_settle_min_sec = 0.0
        svc.live_action_loop.post_action_settle_sec = 0.01
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            res = await svc.submit_text("Type hello")
            assert tick2_started.is_set()
            assert override_during_tick2["fired"] is False
            assert res["status"] == "completed"
            assert res["text"] == "Typed hello."
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_pbfdaf_aec_128ms_tail_cancels_echo_and_freezes_on_double_talk() -> None:
    import numpy as np
    from friday_bridge.audio_pipeline import AcousticEchoCanceller

    rng = np.random.default_rng(42)
    aec = AcousticEchoCanceller(sample_rate=16_000, filter_taps=2048, block_size=320, prefer_native=False)
    assert aec.tail_ms == 128.0
    assert aec.backend == "pbfdaf_128ms"

    # Simulate a delayed speaker-to-mic echo (400 samples = 25 ms delay, beyond legacy 32-tap AEC!).
    far = rng.normal(0.0, 0.25, size=32_000).astype(np.float32)
    delay = 400
    mic = np.zeros_like(far)
    mic[delay:] = 0.65 * far[:-delay]

    early_err = []
    late_err = []
    for i in range(0, len(far), 320):
        out = aec.process(mic[i : i + 320], far[i : i + 320])
        energy = float(np.mean(out * out))
        if i < 3200:
            early_err.append(energy)
        elif i >= 22400:
            late_err.append(energy)
    # After convergence, residual echo energy MUST drop substantially vs early frames!
    assert np.mean(late_err) < np.mean(early_err) * 0.25

    # Loud near-end barge-in triggers double-talk detection so weights freeze safely.
    loud_near = np.full(320, 0.7, dtype=np.float32)
    quiet_far = np.full(320, 0.02, dtype=np.float32)
    aec.process(loud_near, quiet_far)
    assert aec.double_talk_active is True


def test_adaptive_vad_rejects_low_rumble_and_detects_speech_band() -> None:
    import numpy as np
    from friday_bridge.audio_pipeline import AudioCapturePipeline, float32_to_pcm16_bytes

    cap = AudioCapturePipeline(
        input_sample_rate=16_000,
        block_ms=20,
        vad_rms_threshold=0.025,
        onset_blocks=2,
        enable_aec=False,
        prefer_native_vad=False,
    )
    t = np.arange(320, dtype=np.float32) / 16_000.0
    # 60 Hz HVAC rumble slightly above raw RMS threshold must be rejected by spectral band gate.
    rumble = 0.045 * np.sin(2.0 * np.pi * 60.0 * t)
    rumble_pcm = float32_to_pcm16_bytes(rumble)
    assert cap.process_block(rumble_pcm).kind == "silence"
    assert cap.process_block(rumble_pcm).kind == "silence"

    # 1 kHz voice-band tone cleanly triggers speech.started after onset_blocks.
    voice = 0.055 * np.sin(2.0 * np.pi * 1000.0 * t)
    voice_pcm = float32_to_pcm16_bytes(voice)
    assert cap.process_block(voice_pcm).kind == "silence"
    assert cap.process_block(voice_pcm).kind == "speech.started"


def test_service_negotiates_audio_io_mode_from_capabilities(tmp_path: Path) -> None:
    from friday_bridge.omni_adapter import CapabilityMatrix

    async def _run() -> None:
        class _NativeCapsAdapter(FakeOmniAdapter):
            async def capabilities(self) -> CapabilityMatrix:
                return CapabilityMatrix(
                    backend_name="lfm3-rs-test",
                    streaming_text=True,
                    image=True,
                    audio_in_16k=True,
                    audio_in_mode="incremental_prefill",
                    incremental_audio_prefill=True,
                    speech_out_24k=True,
                    full_duplex=True,
                )

        events: List[dict] = []
        svc = FridayRuntimeService(
            adapter=_NativeCapsAdapter(responses=["ok"]),
            memory_db_path=tmp_path / "mem.db",
            enable_knowledge_tools=False,
            enable_mcp=False,
            enable_input_monitor=False,
            on_agent_event=lambda e: events.append(e),
        )
        svc.start()
        try:
            await svc.set_ui_mode("friday_mode")
            assert svc.audio_io_mode == "native"
            diag = svc.diagnostics_snapshot()
            assert diag["audio"]["io_mode"] == "native"
            assert diag["audio"]["has_active_aec"] is True
            assert diag["audio"]["aec_tail_ms"] == 128.0
            assert any(
                e.get("event_type") == "audio_io_mode_changed" and e["payload"]["mode"] == "native"
                for e in events
            )
            await svc.set_ui_mode("docked")
            assert svc.audio_io_mode == "stt_fallback"
        finally:
            svc.shutdown()

    asyncio.run(_run())


def test_llama_adapter_drains_stale_audio_buffer_when_explicit_audio_supplied() -> None:
    async def _run() -> None:
        seen_audio_sizes: List[int] = []

        class _RecordingConnector:
            def generate(self, **kwargs):
                ap = kwargs.get("audio_path")
                seen_audio_sizes.append(Path(ap).stat().st_size if ap else 0)
                return {"text": "ok", "aborted": False}

        adapter = LlamaServerOmniAdapter(connector=_RecordingConnector())
        sess = await adapter.open_session(SessionConfig())
        # Simulate stale audio left in buffer before explicit turn.
        await adapter.append_audio(sess, b"\x01\x00" * 1600)
        assert sess.buffered_audio_bytes() == 3200

        explicit_pcm = b"\x02\x00" * 800  # 1600 bytes -> 1644-byte WAV
        async for _ in adapter.generate(sess, TurnInputs(text="", audio_16k_pcm=explicit_pcm)):
            pass
        assert sess.buffered_audio_bytes() == 0
        assert seen_audio_sizes[0] == 1600 + 44

        # Next text-only turn must NOT replay the stale 3200-byte buffered clip.
        async for _ in adapter.generate(sess, TurnInputs(text="follow up")):
            pass
        assert seen_audio_sizes[1] == 0

    asyncio.run(_run())


def test_audio_service_no_double_submission_when_on_utterance_set(tmp_path: Path) -> None:
    import numpy as np

    from friday_bridge.audio_pipeline import AudioCapturePipeline, float32_to_pcm16_bytes
    from friday_bridge.audio_service import AudioService
    from friday_harness.runtime.runtime import FridayRuntime

    async def _run() -> None:
        received: List[bytes] = []

        async def _cb(pcm: bytes, *, audio_streamed: bool = False) -> None:
            received.append(pcm)

        rt = FridayRuntime(
            adapter=FakeOmniAdapter(responses=["ok"], incremental_audio_prefill=False),
            memory_db_path=tmp_path / "mem.db",
        )
        await rt.start()
        try:
            cap = AudioCapturePipeline(
                input_sample_rate=16_000,
                block_ms=20,
                preroll_ms=40,
                vad_rms_threshold=0.05,
                onset_blocks=1,
                hangover_blocks=2,
                enable_aec=False,
                prefer_native_vad=False,
            )
            svc = AudioService(runtime=rt, capture=cap, on_utterance=_cb)
            t = np.arange(320, dtype=np.float32) / 16_000.0
            voiced = float32_to_pcm16_bytes((0.35 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32))
            silent = b"\x00\x00" * 320

            await svc.feed_mic_block(voiced)
            await svc.feed_mic_block(silent)
            evt = await svc.feed_mic_block(silent)
            assert evt.kind == "speech.ended"
            await asyncio.sleep(0.02)
            assert len(received) == 1
            assert rt.session.buffered_audio_bytes() == 0
        finally:
            await rt.shutdown()

    asyncio.run(_run())


def test_audio_service_streams_80ms_incremental_chunks_during_speech_active(tmp_path: Path) -> None:
    import numpy as np

    from friday_bridge.audio_pipeline import AudioCapturePipeline, float32_to_pcm16_bytes
    from friday_bridge.audio_service import AudioService
    from friday_bridge.omni_adapter import AUDIO_PREFILL_STEP_BYTES
    from friday_harness.runtime.runtime import FridayRuntime

    async def _run() -> None:
        cb_calls: List[tuple[int, bool]] = []

        async def _cb(pcm: bytes, *, audio_streamed: bool = False) -> None:
            cb_calls.append((len(pcm), audio_streamed))

        adapter = FakeOmniAdapter(responses=["ok"], incremental_audio_prefill=True)
        rt = FridayRuntime(adapter=adapter, memory_db_path=tmp_path / "mem.db")
        await rt.start()
        try:
            rt.capabilities = await adapter.capabilities()
            cap = AudioCapturePipeline(
                input_sample_rate=16_000,
                block_ms=20,
                preroll_ms=40,
                vad_rms_threshold=0.05,
                onset_blocks=1,
                hangover_blocks=2,
                enable_aec=False,
                prefer_native_vad=False,
            )
            svc = AudioService(runtime=rt, capture=cap, on_utterance=_cb)
            t = np.arange(320, dtype=np.float32) / 16_000.0
            voiced = float32_to_pcm16_bytes((0.35 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32))
            silent = b"\x00\x00" * 320

            # 10 blocks x 20 ms = 200 ms = 6400 bytes -> 2 full 80 ms chunks (5120 B) BEFORE speech.ended!
            for _ in range(10):
                evt = await svc.feed_mic_block(voiced)
                assert evt.kind in ("speech.started", "speech.active")
            assert len(adapter.prefilled_audio_chunks) >= 2
            assert all(len(c) == AUDIO_PREFILL_STEP_BYTES for c in adapter.prefilled_audio_chunks)

            # Finish utterance and verify exact byte parity with no loss or duplication.
            await svc.feed_mic_block(silent)
            end_evt = await svc.feed_mic_block(silent)
            assert end_evt.kind == "speech.ended"
            await asyncio.sleep(0.02)

            streamed_total = sum(len(c) for c in adapter.prefilled_audio_chunks) + rt.session.buffered_audio_bytes()
            assert streamed_total == len(end_evt.utterance_pcm_16k or b"")
            assert cb_calls == [(len(end_evt.utterance_pcm_16k or b""), True)]
        finally:
            await rt.shutdown()

    asyncio.run(_run())


def test_barge_in_captured_utterances_is_bounded(tmp_path: Path) -> None:
    import numpy as np

    from friday_bridge.audio_pipeline import (
        AudioCapturePipeline,
        BargeInController,
        float32_to_pcm16_bytes,
    )
    from friday_harness.runtime.runtime import FridayRuntime

    async def _run() -> None:
        rt = FridayRuntime(adapter=FakeOmniAdapter(responses=["ok"]), memory_db_path=tmp_path / "mem.db")
        await rt.start()
        try:
            cap = AudioCapturePipeline(
                input_sample_rate=16_000,
                block_ms=20,
                preroll_ms=20,
                vad_rms_threshold=0.05,
                onset_blocks=1,
                hangover_blocks=1,
                enable_aec=False,
                prefer_native_vad=False,
            )
            bi = BargeInController(runtime=rt, capture=cap, max_captured_utterances=4)
            t = np.arange(320, dtype=np.float32) / 16_000.0
            voiced = float32_to_pcm16_bytes((0.35 * np.sin(2.0 * np.pi * 500.0 * t)).astype(np.float32))
            silent = b"\x00\x00" * 320
            for _ in range(10):
                await bi.ingest_mic_block(voiced)
                await bi.ingest_mic_block(silent)
            assert len(bi.captured_utterances) == 4
        finally:
            await rt.shutdown()

    asyncio.run(_run())


def test_llama_adapter_refuses_concurrent_worker_while_abort_wedged() -> None:
    async def _run() -> None:
        release = threading.Event()
        calls = 0

        class _WedgedConnector:
            def generate(self, **kwargs):
                nonlocal calls
                calls += 1
                release.wait(timeout=2.0)
                return {"text": "", "aborted": True}

            def abort_active(self):
                pass  # Intentionally ignore abort to simulate wedged socket/driver.

        adapter = LlamaServerOmniAdapter(connector=_WedgedConnector())
        sess = await adapter.open_session(SessionConfig())

        async def _consume():
            out = []
            async for ch in adapter.generate(sess, TurnInputs(text="first")):
                out.append(ch)
            return out

        task = asyncio.create_task(_consume())
        await asyncio.sleep(0.03)
        await adapter.cancel(sess)
        first_chunks = await asyncio.wait_for(task, timeout=1.0)
        assert any(c.kind == "cancelled" for c in first_chunks)
        assert adapter.last_abort_wedged is True

        # Second request while first thread is still alive MUST NOT start a concurrent call.
        second_chunks = [c async for c in adapter.generate(sess, TurnInputs(text="second"))]
        assert calls == 1
        assert any(c.kind == "error" and c.metadata.get("wedged_abort") for c in second_chunks)

        release.set()
        await asyncio.sleep(0.05)

    asyncio.run(_run())


def test_browser_read_news_and_lookup_tutorial_return_honest_offline(monkeypatch) -> None:
    import urllib.request
    from friday_harness.browser import BrowserController

    def _boom(*args, **kwargs):
        raise OSError("network offline")

    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    browser = BrowserController()

    news = browser.read_news(topic="ai", open_in_browser=False)
    assert news["success"] is False
    assert news["offline"] is True
    assert news["headlines"] == []
    assert news["results"] == []

    tut = browser.lookup_tutorial(topic="rust async", open_in_browser=False)
    assert tut["success"] is False
    assert tut["offline"] is True
    assert tut["results"] == []
    assert tut["top_tutorial"] is None


def test_audio_service_dispatch_consumer_serializes_async_append_audio_fifo(tmp_path: Path) -> None:
    from friday_bridge.audio_pipeline import AudioBlockEvent
    from friday_bridge.audio_service import AudioService
    from friday_harness.runtime.runtime import FridayRuntime

    async def _run() -> None:
        order: List[str] = []

        class _SlowFirstChunkAdapter(FakeOmniAdapter):
            async def append_audio(self, session, pcm_16k: bytes) -> None:
                tag = pcm_16k.decode("ascii")
                # First chunk intentionally yields longer than second chunk.
                await asyncio.sleep(0.05 if tag == "chunk1" else 0.005)
                order.append(tag)

        async def _cb(pcm: bytes, *, audio_streamed: bool = False) -> None:
            order.append(f"end:{audio_streamed}")

        rt = FridayRuntime(adapter=_SlowFirstChunkAdapter(responses=["ok"]), memory_db_path=tmp_path / "mem.db")
        await rt.start()
        try:
            svc = AudioService(runtime=rt, on_utterance=_cb)
            q: asyncio.Queue = asyncio.Queue()
            task = asyncio.create_task(svc._dispatch_consumer(q))
            q.put_nowait((AudioBlockEvent(kind="speech.active", pcm_16k=b"c1", rms=0.2), [b"chunk1"], True))
            q.put_nowait((AudioBlockEvent(kind="speech.active", pcm_16k=b"c2", rms=0.2), [b"chunk2"], True))
            q.put_nowait((AudioBlockEvent(kind="speech.ended", pcm_16k=b"", rms=0.0, utterance_pcm_16k=b"full"), [], True))
            q.put_nowait(None)
            await asyncio.wait_for(task, timeout=2.0)
            await asyncio.sleep(0.02)
            assert order == ["chunk1", "chunk2", "end:True"]
        finally:
            await rt.shutdown()

    asyncio.run(_run())


def test_browser_and_web_search_distinguish_error_kinds(monkeypatch) -> None:
    import io
    import urllib.error
    import urllib.request

    from friday_harness.browser import BrowserController
    from friday_harness.knowledge_tools import web_search

    class _FakeResp(io.BytesIO):
        def __init__(self, body: bytes, status: int = 200) -> None:
            super().__init__(body)
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    browser = BrowserController()

    # 1. HTTP 429 -> rate_limited (NOT offline)
    def _429(*args, **kwargs):
        raise urllib.error.HTTPError("https://lite.duckduckgo.com/lite/", 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _429)
    res_429 = web_search("python", browser=browser)
    assert res_429["success"] is False
    assert res_429["offline"] is False
    assert res_429["error_kind"] == "rate_limited"

    # 2. CAPTCHA HTML -> blocked (NOT offline)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResp(b"<html><body>Please complete the CAPTCHA challenge-form</body></html>"),
    )
    res_cap = web_search("python", browser=browser)
    assert res_cap["success"] is False
    assert res_cap["offline"] is False
    assert res_cap["error_kind"] == "blocked"

    # 3. Unknown HTML with no result links -> parse_mismatch (NOT offline)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResp(b"<html><body><div>Redesigned markup</div></body></html>"),
    )
    res_pm = web_search("python", browser=browser)
    assert res_pm["success"] is False
    assert res_pm["offline"] is False
    assert res_pm["error_kind"] == "parse_mismatch"

    # 4. Genuine empty results page -> success=True, offline=False, no_results
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *a, **k: _FakeResp(b"<html><body>No results found.</body></html>"),
    )
    res_empty = web_search("zzzznonexistent", browser=browser)
    assert res_empty["success"] is True
    assert res_empty["offline"] is False
    assert res_empty["error_kind"] == "no_results"
    assert res_empty["citations"] == []

    # 5. Network failure -> success=False, offline=True, network_error
    def _net(*args, **kwargs):
        raise OSError("dns failure")

    monkeypatch.setattr(urllib.request, "urlopen", _net)
    res_net = web_search("python", browser=browser)
    assert res_net["success"] is False
    assert res_net["offline"] is True
    assert res_net["error_kind"] == "network_error"


def test_tool_executor_rejects_malformed_coordinate_string_cleanly(tmp_path: Path) -> None:
    from friday_harness.perception import CoordinateBinder, FrameBinding
    from friday_harness.runtime.runtime import FridayRuntime
    from friday_harness.runtime.tools import ToolExecutor
    from friday_harness.tool_registry import ToolRegistry

    async def _run() -> None:
        rt = FridayRuntime(adapter=FakeOmniAdapter(responses=["ok"]), memory_db_path=tmp_path / "mem.db")
        await rt.start()
        try:
            binder = CoordinateBinder()
            binder.bind(
                FrameBinding(
                    display_id="primary",
                    window_id="w1",
                    frame_id="frm-1",
                    dimensions=(1920, 1080),
                    scale=1.0,
                    origin=(0, 0),
                    monotonic_ns=1,
                )
            )
            executor = ToolExecutor(
                runtime=rt,
                registry=ToolRegistry(profile="friday_mode"),
                coordinate_binder=binder,
            )
            proposal = executor.build_proposal(
                task_id="t1",
                tool="click",
                args={"x": "100, 900", "y": 900, "frame_id": "frm-1", "window_id": "w1"},
            )
            err = executor._validate_gui_coordinates(proposal)
            assert err == "Invalid coordinate 'x': expected a single number (0-1000), got '100, 900'."
            assert "invalid literal for int()" not in err
        finally:
            await rt.shutdown()

    asyncio.run(_run())


def test_perception_skips_background_capture_while_live_loop_active(tmp_path: Path) -> None:
    from friday_harness.runtime.perception_service import PerceptionService
    from friday_harness.runtime.runtime import FridayRuntime

    async def _run() -> None:
        rt = FridayRuntime(adapter=FakeOmniAdapter(responses=["ok"]), memory_db_path=tmp_path / "mem.db")
        await rt.start()
        try:
            await rt.emit("mode.changed", {"ui_mode": "friday_mode"}, source="test")
            await rt.emit("task.created", {"task_id": "f1", "goal": "demo"}, source="test")
            await rt.emit("task.transitioned", {"task_id": "f1", "status": "ready"}, source="test")
            await rt.emit("task.transitioned", {"task_id": "f1", "status": "running"}, source="test")
            ps = PerceptionService(runtime=rt)
            assert ps.should_capture() is True
            ps.set_active_loop_probe(lambda: True)
            assert ps.should_capture() is False
            ps.set_active_loop_probe(lambda: False)
            assert ps.should_capture() is True
        finally:
            await rt.shutdown()

    asyncio.run(_run())


def test_llamacpp_chat_completions_payload_defaults_cache_prompt_and_slot() -> None:
    from lfm3_inference_engines.engines.llamacpp_engine import LlamaCppInferenceEngine

    payload = LlamaCppInferenceEngine._build_chat_completions_payload(
        messages=[{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        temperature=0.1,
        top_p=0.9,
    )
    assert payload["cache_prompt"] is True
    assert payload["id_slot"] == 0

    explicit_off = LlamaCppInferenceEngine._build_chat_completions_payload(
        messages=[{"role": "user", "content": "hi"}],
        max_new_tokens=64,
        temperature=0.1,
        top_p=0.9,
        cache_prompt=False,
    )
    assert explicit_off["cache_prompt"] is False


def test_live_loop_allows_repeated_clicks_when_ui_changes_and_stops_when_stuck(tmp_path: Path) -> None:
    from friday_harness.runtime.context import LiveMotorContextBuilder
    from friday_harness.runtime.live_loop import LiveActionLoop
    from friday_harness.runtime.perception_service import PerceptionService
    from friday_harness.runtime.runtime import FridayRuntime
    from friday_harness.runtime.tools import ToolExecutor
    from friday_harness.tool_registry import ToolRegistry

    async def _run() -> None:
        click_xml = "<tool_call><function=click><parameter=x>120</parameter><parameter=y>500</parameter></function></tool_call>"
        done_text = "All 4 pages advanced."
        reg = ToolRegistry(profile="friday_mode")

        class _FakeComp:
            def policy_context(self, **_kwargs):
                import contextlib

                return contextlib.nullcontext()

            def dispatch_tool(self, name, **kwargs):
                return {"success": True, "summary": "clicked"}

        # 1. Valid repeated clicks (e.g. pagination / stepper) where UI genuinely changes must NOT be killed at 3.
        tick_num = {"n": 0}

        def _cap_changing():
            from PIL import Image, ImageDraw

            tick_num["n"] += 1
            img = Image.new("RGB", (64, 64), (20, 20, 20))
            d = ImageDraw.Draw(img)
            d.rectangle([tick_num["n"] * 11, tick_num["n"] * 6, tick_num["n"] * 11 + 14, 60], fill=(240, 240, 240))
            return {"image": img, "window_id": "w1", "dimensions": (1920, 1080), "origin": (0, 0)}

        rt1 = FridayRuntime(
            adapter=FakeOmniAdapter(responses=[click_xml] * 4 + [done_text], token_delay_sec=0.0),
            memory_db_path=tmp_path / "mem1.db",
        )
        await rt1.start()
        try:
            ps1 = PerceptionService(runtime=rt1, frame_capture_fn=_cap_changing)
            ex1 = ToolExecutor(runtime=rt1, registry=reg, computer=_FakeComp(), coordinate_binder=ps1.binder)
            rt1.policy.grant_local_task_scope("t-progress")
            loop1 = LiveActionLoop(
                runtime=rt1,
                context_builder=LiveMotorContextBuilder(registry=reg),
                tool_executor=ex1,
                perception=ps1,
                max_ticks=8,
            )
            res1 = await loop1.run(task_id="t-progress", text="Click Next 4 times")
            assert res1.status == "completed"
            assert len(res1.tool_results) == 4
            assert res1.text == done_text
        finally:
            await rt1.shutdown()

        # 2. Repeated clicks with NO visual change MUST still stop cleanly via no_progress_streak.
        def _cap_static():
            from PIL import Image

            img = Image.new("RGB", (64, 64), (20, 20, 20))
            return {"image": img, "window_id": "w1", "dimensions": (1920, 1080), "origin": (0, 0)}

        rt2 = FridayRuntime(
            adapter=FakeOmniAdapter(responses=[click_xml] * 6, token_delay_sec=0.0),
            memory_db_path=tmp_path / "mem2.db",
        )
        await rt2.start()
        try:
            ps2 = PerceptionService(runtime=rt2, frame_capture_fn=_cap_static)
            ex2 = ToolExecutor(runtime=rt2, registry=reg, computer=_FakeComp(), coordinate_binder=ps2.binder)
            rt2.policy.grant_local_task_scope("t-stuck")
            loop2 = LiveActionLoop(
                runtime=rt2,
                context_builder=LiveMotorContextBuilder(registry=reg),
                tool_executor=ex2,
                perception=ps2,
                max_ticks=8,
            )
            res2 = await loop2.run(task_id="t-stuck", text="Find cats")
            assert res2.status == "completed"
            assert len(res2.tool_results) == loop2.max_no_progress_ticks
            assert "did not change" in res2.text
        finally:
            await rt2.shutdown()

    asyncio.run(_run())


def test_evdev_filter_ignores_hp_wmi_hotkeys_and_keeps_real_hid() -> None:
    from friday_harness.input_monitor import _is_ignored_evdev_name

    assert _is_ignored_evdev_name("HP WMI hotkeys") is True
    assert _is_ignored_evdev_name("AT Translated Set 2 keyboard") is False
    assert _is_ignored_evdev_name("ELAN07E0:00 04F3:31A5 Mouse") is False
    assert _is_ignored_evdev_name("ELAN07E0:00 04F3:31A5 Touchpad") is False


def test_live_loop_logs_and_delivers_steering_updates_to_next_tick(tmp_path: Path) -> None:
    from friday_harness.runtime.context import LiveMotorContextBuilder
    from friday_harness.runtime.live_loop import LiveActionLoop
    from friday_harness.runtime.runtime import FridayRuntime
    from friday_harness.runtime.tools import ToolExecutor
    from friday_harness.tool_registry import ToolRegistry

    async def _run() -> None:
        seen_prompts: List[str] = []

        def _resp(inputs, _mode, _depth):
            seen_prompts.append(inputs.text)
            if len(seen_prompts) == 1:
                return ["Working ", "on ", "cats ", "now"]
            return ["Got cats, dogs, and fish."]

        adapter = FakeOmniAdapter(response_fn=_resp, token_delay_sec=0.02)
        rt = FridayRuntime(adapter=adapter, memory_db_path=tmp_path / "mem.db")
        await rt.start()
        try:
            reg = ToolRegistry(profile="friday_mode")
            loop = LiveActionLoop(
                runtime=rt,
                context_builder=LiveMotorContextBuilder(registry=reg),
                tool_executor=ToolExecutor(runtime=rt, registry=reg),
                max_ticks=4,
            )

            async def _steer_mid_turn():
                await asyncio.sleep(0.015)
                loop.steer(text="and also dogs and fish", interrupt=True)

            t_steer = asyncio.create_task(_steer_mid_turn())
            res = await loop.run(task_id="t-steer-verify", text="Can you look for cats")
            await t_steer
            assert res.status == "completed"
            assert len(seen_prompts) >= 2
            assert "[USER_UPDATE] and also dogs and fish" in seen_prompts[1]
            assert "Can you look for cats" in seen_prompts[1]
        finally:
            await rt.shutdown()

    asyncio.run(_run())

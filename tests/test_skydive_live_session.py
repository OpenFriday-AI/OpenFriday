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

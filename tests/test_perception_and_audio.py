"""Deterministic CI tests for Adaptive Screen Perception, Audio Pipeline & True Barge-In."""

import asyncio
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from friday_bridge.audio_pipeline import (
    AcousticEchoCanceller,
    AudioCapturePipeline,
    AudioPlaybackPipeline,
    BargeInController,
    float32_to_pcm16_bytes,
    pcm16_bytes_to_float32,
    resample_pcm16,
)
from friday_bridge.omni_adapter import FakeOmniAdapter, TurnInputs
from friday_harness.perception import (
    AccessibilityProvider,
    AccessibleNode,
    AdaptiveScreenBuffer,
    compute_dhash,
)
from friday_harness.runtime import FridayRuntime


def _make_frame(bg_rgb, box_rgb=None, box_rect=(20, 20, 120, 120)):
    img = Image.new("RGB", (320, 180), bg_rgb)
    if box_rgb is not None:
        draw = ImageDraw.Draw(img)
        draw.rectangle(box_rect, fill=box_rgb)
    return img


def test_adaptive_screen_buffer_privacy_exclusion_before_buffering():
    buf = AdaptiveScreenBuffer(active_fps=2.0, hash_threshold=4)

    # Excluded password manager app must NEVER enter buffer
    secret_img = _make_frame((10, 10, 10), (255, 0, 0))
    b_excl = buf.ingest(
        secret_img,
        window_id="w-pw",
        app_name="1Password",
        window_title="Vault — 1Password",
        monotonic_ns=1_000_000_000,
    )
    assert b_excl is None
    assert buf.latest() is None
    assert buf.excluded_count == 1
    assert buf.binder.is_valid() is False


def test_adaptive_screen_buffer_cursor_masking_and_idle_suppression():
    buf = AdaptiveScreenBuffer(active_fps=2.0, hash_threshold=3)

    img1 = _make_frame((30, 30, 30), (200, 200, 200), (10, 10, 150, 90))
    # Add a small cursor dot at (260, 140) on img2 -> masked out by cursor_pos!
    img2 = img1.copy()
    ImageDraw.Draw(img2).ellipse([255, 135, 265, 145], fill=(255, 255, 255))

    assert compute_dhash(img1, cursor_pos=(260, 140)) == compute_dhash(img2, cursor_pos=(260, 140))

    b1 = buf.ingest(
        img1,
        window_id="w1",
        app_name="Editor",
        cursor_pos=(260, 140),
        monotonic_ns=1_000_000_000,
    )
    assert b1 is not None

    # Same frame with cursor-only change 1s later -> suppressed by dHash + cursor mask
    b2 = buf.ingest(
        img2,
        window_id="w1",
        app_name="Editor",
        cursor_pos=(260, 140),
        monotonic_ns=2_000_000_000,
    )
    assert b2 is None
    assert buf.suppressed_idle_count >= 1

    # Materially different screen content after rate interval -> accepted
    img3 = _make_frame((240, 240, 240), (10, 10, 200), (160, 20, 300, 160))
    b3 = buf.ingest(img3, window_id="w1", app_name="Editor", monotonic_ns=3_000_000_000)
    assert b3 is not None
    assert buf.binder.validate_action(frame_id=b3.frame_id, window_id="w1", x=50, y=50)[0] is True
    assert buf.binder.validate_action(frame_id=b1.frame_id, window_id="w1", x=50, y=50)[0] is False


def test_accessibility_first_grounding_prefers_tree_over_ocr_fallback():
    tree_node = AccessibleNode("n1", "button", "Submit", (10, 10, 90, 40), backend="atspi")
    ocr_node = AccessibleNode("o1", "text", "Submit", (12, 12, 88, 38), backend="ocr_fallback")

    provider = AccessibilityProvider(
        custom_tree_provider=lambda: [tree_node],
        visual_fallback=lambda: [ocr_node],
    )
    elems, backend = provider.query_elements(query="submit")
    assert backend == "atspi"
    assert len(elems) == 1
    assert elems[0].node_id == "n1"

    # When tree is empty, falls back cleanly to visual/OCR
    provider_fb = AccessibilityProvider(
        custom_tree_provider=lambda: [],
        visual_fallback=lambda: [ocr_node],
    )
    elems_fb, backend_fb = provider_fb.query_elements(query="submit")
    assert backend_fb == "ocr_fallback"
    assert len(elems_fb) == 1


def test_audio_resample_aec_and_vad_preroll():
    # 1. Resample 48 kHz -> 16 kHz (20 ms = 960 samples @ 48k -> 320 samples @ 16k)
    t = np.arange(960, dtype=np.float32) / 48000.0
    sine_48k = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    pcm_48k = float32_to_pcm16_bytes(sine_48k)
    pcm_16k = resample_pcm16(pcm_48k, 48_000, 16_000)
    assert len(pcm_16k) == 320 * 2

    # 2. NLMS AEC suppresses correlated speaker echo
    aec = AcousticEchoCanceller(filter_taps=16, step_size=0.5)
    rng = np.random.default_rng(42)
    ref = (0.3 * rng.standard_normal(3200)).astype(np.float32)
    # Simulated echo: delayed by 2 samples at 0.6 gain
    mic = np.zeros_like(ref)
    mic[2:] = 0.6 * ref[:-2]
    cleaned = aec.process(mic, ref)
    # Residual energy in second half should drop dramatically
    in_rms = float(np.sqrt(np.mean(mic[1600:] ** 2)))
    out_rms = float(np.sqrt(np.mean(cleaned[1600:] ** 2)))
    assert out_rms < in_rms * 0.25

    # 3. VAD onset + pre-roll preservation + speech.ended
    cap = AudioCapturePipeline(
        input_sample_rate=16_000,
        block_ms=20,
        preroll_ms=60,
        vad_rms_threshold=0.05,
        onset_blocks=2,
        hangover_blocks=3,
    )
    silent = b"\x00\x00" * 320
    voiced_arr = (0.3 * np.sin(2.0 * np.pi * 300.0 * np.arange(320) / 16000.0)).astype(np.float32)
    voiced = float32_to_pcm16_bytes(voiced_arr)

    assert cap.process_block(silent).kind == "silence"
    assert cap.process_block(voiced).kind == "silence"  # 1st voiced block (onset=2)
    assert cap.process_block(voiced).kind == "speech.started"
    assert cap.process_block(voiced).kind == "speech.active"
    assert cap.process_block(silent).kind == "speech.active"
    assert cap.process_block(silent).kind == "speech.active"
    end_evt = cap.process_block(silent)
    assert end_evt.kind == "speech.ended"
    # Pre-roll + voiced + hangover blocks preserved cleanly
    assert end_evt.utterance_pcm_16k is not None
    assert len(end_evt.utterance_pcm_16k) >= 320 * 2 * 5


def test_true_barge_in_cancels_generation_flushes_24k_playback_and_preserves_utterance(tmp_path: Path):
    async def _run():
        long_reply = " ".join(f"reply{i}" for i in range(100))
        adapter = FakeOmniAdapter(responses=[long_reply], token_delay_sec=0.01, emit_audio_24k=True)
        rt = FridayRuntime(adapter=adapter, memory_db_path=tmp_path / "mem.db")
        await rt.start()
        rt.policy.gui_lease.acquire("t1")

        cap = AudioCapturePipeline(
            input_sample_rate=16_000,
            block_ms=20,
            preroll_ms=40,
            vad_rms_threshold=0.05,
            onset_blocks=1,
            hangover_blocks=2,
            enable_aec=False,
        )
        playback = AudioPlaybackPipeline()
        barge_in = BargeInController(runtime=rt, capture=cap, playback=playback)

        # Start assistant turn streaming 24 kHz audio
        async def _on_chunk(ch):
            if ch.kind == "audio_24k" and ch.audio_24k_pcm:
                barge_in.enqueue_assistant_audio_24k(ch.audio_24k_pcm)

        turn_task = asyncio.create_task(
            rt.run_turn(TurnInputs(text="Explain everything", request_speech_out=True), on_chunk=_on_chunk)
        )
        await asyncio.sleep(0.03)
        assert playback.queued_chunks() > 0

        # User speaks (barge-in!)
        voiced_arr = (0.35 * np.sin(2.0 * np.pi * 280.0 * np.arange(320) / 16000.0)).astype(np.float32)
        voiced = float32_to_pcm16_bytes(voiced_arr)
        silent = b"\x00\x00" * 320

        evt_start = await barge_in.ingest_mic_block(voiced)
        assert evt_start.kind == "speech.started"

        chunks = await turn_task
        assert chunks[-1].kind == "cancelled"
        assert playback.queued_chunks() == 0
        assert playback.flush_count >= 1
        assert rt.policy.gui_lease.holder is None
        assert rt.state.cognition.interrupted is True
        assert barge_in.last_barge_in_ms is not None
        assert barge_in.last_barge_in_ms < 100.0

        # Finish user's new utterance and verify it is preserved in adapter buffer
        await barge_in.ingest_mic_block(voiced)
        await barge_in.ingest_mic_block(silent)
        evt_end = await barge_in.ingest_mic_block(silent)
        assert evt_end.kind == "speech.ended"
        assert len(barge_in.captured_utterances) == 1
        assert rt.session.buffered_audio_bytes() > 0

        await rt.shutdown()

    asyncio.run(_run())

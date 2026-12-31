"""Deterministic CI tests for OmniAdapter & Backend Capability Matrix (Phase 1A)."""

import asyncio
import time
from pathlib import Path

import pytest

from friday_bridge.omni_adapter import (
    AUDIO_PREFILL_STEP_BYTES,
    ContextBudget,
    FakeOmniAdapter,
    LlamaServerOmniAdapter,
    SessionConfig,
    TurnInputs,
    pcm16_to_wav_bytes,
    probe_backend_capabilities,
)


def test_context_budget_32k_allocation():
    budget = ContextBudget()
    assert budget.max_context_tokens == 32_768
    assert budget.recent_turns_budget == 22_528
    assert budget.fits(system_tools=2048, task_memory=4096, recent_turns=22528)
    assert not budget.fits(system_tools=2048, task_memory=4096, recent_turns=22529)


def test_pcm16_to_wav_bytes_produces_valid_riff_header():
    wav = pcm16_to_wav_bytes(b"\x00\x00" * 160, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    assert b"WAVE" in wav[:16]


def test_llama_adapter_honest_capability_matrix():
    adapter = LlamaServerOmniAdapter(project_root=Path(__file__).resolve().parent.parent)
    caps = asyncio.run(adapter.capabilities())
    assert caps.backend_name == "llama.cpp"
    assert caps.text is True
    assert caps.full_duplex is False
    if caps.audio_in_mode == "incremental_prefill":
        assert caps.incremental_audio_prefill is True
        assert caps.speech_out_24k is True
    else:
        assert caps.incremental_audio_prefill is False
        assert caps.speech_out_24k is False
        assert caps.audio_in_mode in ("none", "buffered_clip")


def test_probe_backend_capabilities_returns_structured_report():
    report = asyncio.run(probe_backend_capabilities(Path(__file__).resolve().parent.parent))
    assert "llama.cpp" in report
    assert "transformers-reference" in report
    assert report["llama.cpp"]["full_duplex"] is False


def test_fake_omni_adapter_streaming_and_buffered_audio():
    async def _run():
        adapter = FakeOmniAdapter(responses=["Hello Friday world"], token_delay_sec=0.0, emit_audio_24k=True)
        caps = await adapter.capabilities()
        assert caps.audio_in_mode == "buffered_clip"
        assert caps.speech_out_24k is True

        sess = await adapter.open_session(SessionConfig())
        await adapter.append_audio(sess, b"\x01\x00" * 1600)
        assert sess.buffered_audio_bytes() == 3200

        chunks = []
        async for ch in adapter.generate(sess, TurnInputs(text="Hi", request_speech_out=True), loop_depth=2):
            chunks.append(ch)

        assert any(c.kind == "text" for c in chunks)
        assert any(c.kind == "audio_24k" and c.audio_24k_pcm for c in chunks)
        assert chunks[-1].kind == "done"
        assert chunks[-1].text == "Hello Friday world"
        assert adapter.recorded_turns[0]["audio_bytes"] == 3200
        assert adapter.recorded_turns[0]["loop_depth"] == 2
        await adapter.close(sess)
        assert sess.closed is True

    asyncio.run(_run())


def test_fake_omni_adapter_incremental_prefill_granularity():
    async def _run():
        adapter = FakeOmniAdapter(incremental_audio_prefill=True, token_delay_sec=0.0)
        caps = await adapter.capabilities()
        assert caps.audio_in_mode == "incremental_prefill"
        assert caps.incremental_audio_prefill is True

        sess = await adapter.open_session(SessionConfig())
        # Feed 2.5 x 80 ms steps -> exactly 2 steps prefilled, 0.5 step left buffered
        await adapter.append_audio(sess, b"\x00" * int(AUDIO_PREFILL_STEP_BYTES * 2.5))
        assert len(adapter.prefilled_audio_chunks) == 2
        assert sess.buffered_audio_bytes() == AUDIO_PREFILL_STEP_BYTES // 2
        await adapter.close(sess)

    asyncio.run(_run())


def test_fake_omni_adapter_cancellation_under_100ms():
    async def _run():
        long_reply = " ".join(f"word{i}" for i in range(100))
        adapter = FakeOmniAdapter(responses=[long_reply], token_delay_sec=0.01)
        sess = await adapter.open_session(SessionConfig())

        chunks = []
        t_cancel = None

        async def _consume():
            nonlocal t_cancel
            async for ch in adapter.generate(sess, TurnInputs(text="Long story")):
                chunks.append(ch)
                if len(chunks) == 3:
                    t_cancel = time.monotonic_ns()
                    await adapter.cancel(sess)

        await _consume()
        assert t_cancel is not None
        assert chunks[-1].kind == "cancelled"
        assert sess.last_interrupted is True
        assert sess.last_cancel_latency_ms is not None
        assert sess.last_cancel_latency_ms < 100.0
        await adapter.close(sess)

    asyncio.run(_run())

"""
Phase 5 Tests — AudioService Device I/O, Barge-In <100 ms, and Friday Mode Live Voice
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from friday_bridge.audio_pipeline import float32_to_pcm16_bytes
from friday_bridge.omni_adapter import CapabilityMatrix, FakeOmniAdapter, OmniChunk, TurnInputs
from friday_harness.runtime.service import FridayRuntimeService


def _voiced_block(
    duration_ms: int = 20, sample_rate: int = 16_000, amp: float = 0.5, freq_hz: float = 440.0
) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave = amp * np.sin(2.0 * np.pi * freq_hz * t)
    return float32_to_pcm16_bytes(wave)


def _silence_block(duration_ms: int = 20, sample_rate: int = 16_000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    return b"\x00\x00" * n


class _SpeechFakeAdapter(FakeOmniAdapter):
    """Fake adapter that emits both text and 24 kHz PCM speech chunks."""

    def __init__(self, *, slow_sec: float = 0.0) -> None:
        super().__init__()
        self._slow_sec = slow_sec

    async def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            backend_name="fake-speech",
            text=True,
            image=True,
            audio_in_16k=True,
            audio_in_mode="buffered_utterance",
            speech_out_24k=True,
            full_duplex=False,
        )

    async def generate(self, session, inputs: TurnInputs, **kwargs):  # type: ignore[override]
        if self._slow_sec > 0:
            await asyncio.sleep(self._slow_sec)
        yield OmniChunk(kind="text", text="Hello from Friday.")
        yield OmniChunk(kind="audio_24k", audio_24k_pcm=_voiced_block(20, 24_000, 0.2))
        yield OmniChunk(kind="done", text="Hello from Friday.")


def test_audio_service_barge_in_flushes_playback_under_100ms(tmp_path: Path):
    async def _run() -> None:
        adapter = _SpeechFakeAdapter(slow_sec=0.2)
        service = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
            enable_mcp=False,
        )
        service.start()
        try:
            # Queue assistant playback audio (220 Hz)
            service.audio_service.enqueue_playback_24k(_voiced_block(20, 24_000, 0.25, freq_hz=220.0))
            service.audio_service.enqueue_playback_24k(_voiced_block(20, 24_000, 0.25, freq_hz=220.0))
            assert service.audio_service.playback.queued_chunks() == 2

            # Feed distinct near-end user speech (700 Hz) to trigger speech.started -> barge-in
            start_ns = time.monotonic_ns()
            evt1 = await service.feed_mic_block(_voiced_block(freq_hz=700.0))
            evt2 = await service.feed_mic_block(_voiced_block(freq_hz=700.0))
            elapsed_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0

            assert evt2.kind == "speech.started"
            assert service.audio_service.playback.queued_chunks() == 0
            assert service.audio_service.playback.flush_count >= 1
            assert elapsed_ms < 100.0
        finally:
            service.shutdown()

    asyncio.run(_run())


def test_audio_service_utterance_auto_routes_and_records_eos_latency(tmp_path: Path):
    async def _run() -> None:
        adapter = _SpeechFakeAdapter()
        answers: List[Dict[str, Any]] = []
        service = FridayRuntimeService(
            adapter=adapter,
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
            enable_mcp=False,
            on_answer_complete=lambda res: answers.append(res),
        )
        service.start()
        try:
            # Start speech (2 voiced blocks) + sustain + end speech (10 silence blocks)
            for _ in range(4):
                await service.feed_mic_block(_voiced_block())
            ended = None
            for _ in range(12):
                evt = await service.feed_mic_block(_silence_block())
                if evt.kind == "speech.ended":
                    ended = evt
                    break
            assert ended is not None
            assert ended.utterance_pcm_16k

            # Wait briefly for auto-routed turn to complete
            deadline = time.monotonic() + 3.0
            while not answers and time.monotonic() < deadline:
                await asyncio.sleep(0.02)

            assert len(answers) == 1
            assert answers[0]["status"] == "completed"
            assert answers[0]["audio_chunks"] >= 1
            assert service.audio_service.barge_in.last_eos_to_first_audio_ms is not None
        finally:
            service.shutdown()

    asyncio.run(_run())


def test_audio_service_headless_degrades_honestly(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FRIDAY_HEADLESS", "1")

    async def _run() -> None:
        service = FridayRuntimeService(
            adapter=FakeOmniAdapter(),
            memory_db_path=tmp_path / "mem.db",
            project_root=tmp_path,
            enable_mcp=False,
        )
        service.start()
        try:
            ok = await service.audio_service.start_device_io()
            assert ok is False
            assert service.audio_service.device_available is False
            assert "headless" in service.audio_service.degraded_reason.lower()
        finally:
            service.shutdown()

    asyncio.run(_run())

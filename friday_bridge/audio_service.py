"""
Friday Mode — AudioService (Device I/O + BargeInController + Capability Fallback)
=================================================================================
Connects `AudioCapturePipeline`, `AudioPlaybackPipeline`, and `BargeInController`
to optional `sounddevice` hardware streams (16 kHz capture / 24 kHz playback)
and to `FridayRuntimeService`:

- Feeds 10–20 ms mic blocks into `BargeInController.ingest_mic_block(...)`
- Triggers barge-in cancellation + instant playback flush + GUI lease revocation
  on `speech.started` (`< 100 ms`)
- Delivers completed `speech.ended` utterances to the runtime (native audio input
  when `CapabilityMatrix.audio_in_16k` is supported, or declared STT fallback)
- Drains 24 kHz assistant speech chunks to the speaker (with AEC reference tap)
  when `CapabilityMatrix.speech_out_24k` is supported, or declares TTS fallback
- Degrades cleanly when `sounddevice` or audio hardware is unavailable/headless.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from typing import Any, Awaitable, Callable, Dict, Optional

from friday_bridge.audio_pipeline import (
    AudioBlockEvent,
    AudioCapturePipeline,
    AudioPlaybackPipeline,
    BargeInController,
)
from friday_bridge.omni_adapter import AUDIO_IN_SAMPLE_RATE, AUDIO_OUT_SAMPLE_RATE

logger = logging.getLogger("FridayAudioService")


class AudioService:
    """
    Shared audio I/O & barge-in coordinator for Friday Mode and Screen Mode.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        capture: Optional[AudioCapturePipeline] = None,
        playback: Optional[AudioPlaybackPipeline] = None,
        on_utterance: Optional[Callable[[bytes], Awaitable[Any]]] = None,
        telemetry_collector: Optional[Any] = None,
        input_sample_rate: int = AUDIO_IN_SAMPLE_RATE,
        output_sample_rate: int = AUDIO_OUT_SAMPLE_RATE,
        block_ms: int = 20,
    ) -> None:
        self.runtime = runtime
        self.capture = capture or AudioCapturePipeline(
            input_sample_rate=input_sample_rate,
            block_ms=block_ms,
        )
        self.playback = playback or AudioPlaybackPipeline(sample_rate=output_sample_rate)
        self.telemetry_collector = (
            telemetry_collector
            if telemetry_collector is not None
            else getattr(runtime, "telemetry_collector", None)
        )
        self.barge_in = BargeInController(
            runtime=runtime,
            capture=self.capture,
            playback=self.playback,
            telemetry_collector=self.telemetry_collector,
        )
        self._on_utterance = on_utterance
        self.input_sample_rate = int(input_sample_rate)
        self.output_sample_rate = int(output_sample_rate)
        self.block_ms = max(10, min(20, int(block_ms)))

        self._in_stream: Any = None
        self._out_stream: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._running: bool = False
        self._device_available: bool = False
        self._degraded_reason: str = ""

    @property
    def running(self) -> bool:
        return self._running

    @property
    def device_available(self) -> bool:
        return self._device_available

    @property
    def degraded_reason(self) -> str:
        return self._degraded_reason

    def set_utterance_callback(self, cb: Optional[Callable[[bytes], Awaitable[Any]]]) -> None:
        self._on_utterance = cb

    async def feed_mic_block(self, pcm_raw: bytes) -> AudioBlockEvent:
        """
        Process one 10–20 ms mic block through AEC + VAD + BargeInController.
        If `speech.ended` completes an utterance, schedules `on_utterance`.
        """
        evt = await self.barge_in.ingest_mic_block(pcm_raw)
        if evt.kind == "speech.ended" and evt.utterance_pcm_16k and self._on_utterance is not None:
            try:
                res = self._on_utterance(evt.utterance_pcm_16k)
                if asyncio.iscoroutine(res):
                    asyncio.create_task(res)
            except Exception:
                logger.debug("on_utterance callback failed", exc_info=True)
        return evt

    def enqueue_playback_24k(self, pcm_24k: bytes) -> None:
        """Queue 24 kHz assistant speech and record EOS-to-first-audio latency."""
        self.barge_in.enqueue_assistant_audio_24k(pcm_24k)

    def pop_playback_chunk(self) -> Optional[bytes]:
        return self.playback.pop_chunk()

    def flush_playback(self) -> int:
        """Immediately flush all queued playback audio (barge-in / stop)."""
        return self.playback.flush()

    async def start_device_io(self, *, loop: Optional[asyncio.AbstractEventLoop] = None) -> bool:
        """
        Open sounddevice RawInputStream (16 kHz) and RawOutputStream (24 kHz)
        when audio hardware is available. Degrades cleanly when headless or missing.
        """
        if self._running:
            return self._device_available
        self._loop = loop or asyncio.get_running_loop()

        if os.environ.get("FRIDAY_HEADLESS", "0") == "1":
            self._device_available = False
            self._degraded_reason = "Headless mode active; audio device I/O disabled."
            self._running = True
            return False

        try:
            import sounddevice as sd
        except Exception as exc:
            self._device_available = False
            self._degraded_reason = f"sounddevice unavailable: {exc}"
            self._running = True
            await self._emit_degraded(self._degraded_reason)
            return False

        in_frames = max(160, int(self.input_sample_rate * self.block_ms / 1000))
        out_frames = max(240, int(self.output_sample_rate * self.block_ms / 1000))

        def _in_cb(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            if not self._running or self._loop is None:
                return
            pcm = bytes(indata)
            with contextlib.suppress(Exception):
                asyncio.run_coroutine_threadsafe(self.feed_mic_block(pcm), self._loop)

        def _out_cb(outdata: Any, frames: int, time_info: Any, status: Any) -> None:
            needed = frames * 2  # int16 mono = 2 bytes/sample
            chunk = self.playback.pop_chunk()
            if not chunk:
                outdata[:] = b"\x00" * needed
                return
            if len(chunk) >= needed:
                outdata[:] = chunk[:needed]
            else:
                outdata[:] = chunk + (b"\x00" * (needed - len(chunk)))

        try:
            self._in_stream = sd.RawInputStream(
                samplerate=self.input_sample_rate,
                blocksize=in_frames,
                channels=1,
                dtype="int16",
                callback=_in_cb,
            )
            self._out_stream = sd.RawOutputStream(
                samplerate=self.output_sample_rate,
                blocksize=out_frames,
                channels=1,
                dtype="int16",
                callback=_out_cb,
            )
            self._in_stream.start()
            self._out_stream.start()
            self._device_available = True
            self._degraded_reason = ""
            self._running = True
            return True
        except Exception as exc:
            self.stop_device_io()
            self._device_available = False
            self._degraded_reason = f"Audio device open failed: {exc}"
            self._running = True
            await self._emit_degraded(self._degraded_reason)
            return False

    def stop_device_io(self) -> None:
        self._running = False
        self.flush_playback()
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.stop()
                with contextlib.suppress(Exception):
                    stream.close()
        self._in_stream = None
        self._out_stream = None
        self._device_available = False

    async def _emit_degraded(self, reason: str) -> None:
        from friday_harness.runtime.events import EventPriority

        with contextlib.suppress(Exception):
            await self.runtime.emit(
                "degraded.component",
                {
                    "component": "audio_device",
                    "reason": reason,
                    "critical": False,
                },
                source="audio_pipeline",
                priority=EventPriority.FOREGROUND_TASK,
            )

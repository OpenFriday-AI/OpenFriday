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
import queue
import threading
import time
from typing import Any, Awaitable, Callable, Optional

from friday_bridge.audio_pipeline import (
    AudioBlockEvent,
    AudioCapturePipeline,
    AudioPlaybackPipeline,
    BargeInController,
)
from friday_bridge.omni_adapter import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_OUT_SAMPLE_RATE,
    AUDIO_PREFILL_STEP_BYTES,
)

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
        self._mic_queue: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=64)
        self._dsp_thread: Optional[threading.Thread] = None
        self._dispatch_queue: Optional[
            "asyncio.Queue[Optional[tuple[AudioBlockEvent, list[bytes], bool]]]"
        ] = None
        self._dispatch_task: Optional["asyncio.Task[None]"] = None
        self._running: bool = False
        self._input_active: bool = False
        self._output_active: bool = False
        self._device_available: bool = False
        self._degraded_reason: str = ""
        self.dropped_mic_blocks: int = 0
        self._incremental_stream_buf = bytearray()
        self._incremental_stream_active: bool = False
        self._stream_lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def input_active(self) -> bool:
        return self._input_active

    @property
    def output_active(self) -> bool:
        return self._output_active

    @property
    def has_active_aec(self) -> bool:
        return bool(getattr(self.capture, "has_active_aec", False))

    @property
    def aec_backend(self) -> str:
        return str(getattr(self.capture, "aec_backend", "disabled"))

    @property
    def aec_tail_ms(self) -> float:
        return float(getattr(self.capture, "aec_tail_ms", 0.0))

    @property
    def vad_backend(self) -> str:
        return str(getattr(self.capture, "vad_backend", "adaptive_spectral"))

    @property
    def device_available(self) -> bool:
        return self._device_available

    @property
    def degraded_reason(self) -> str:
        return self._degraded_reason

    def set_utterance_callback(self, cb: Optional[Callable[[bytes], Awaitable[Any]]]) -> None:
        self._on_utterance = cb

    def _supports_incremental_prefill(self) -> bool:
        caps = getattr(self.runtime, "capabilities", None)
        if caps is None:
            adapter = getattr(self.runtime, "adapter", None)
            caps = getattr(adapter, "_cached_capabilities", None)
        return bool(
            caps is not None
            and getattr(caps, "incremental_audio_prefill", False)
            and getattr(self.runtime, "session", None) is not None
        )

    def _collect_incremental_chunks(self, evt: AudioBlockEvent) -> list[bytes]:
        """Buffer active speech into exact ~80 ms `AUDIO_PREFILL_STEP_BYTES` steps."""
        chunks: list[bytes] = []
        with self._stream_lock:
            if evt.kind == "speech.started":
                self._incremental_stream_buf.clear()
                self._incremental_stream_active = True
                seed = self.capture.snapshot_utterance_buffer()
                self._incremental_stream_buf.extend(seed or evt.pcm_16k)
                while len(self._incremental_stream_buf) >= AUDIO_PREFILL_STEP_BYTES:
                    chunks.append(bytes(self._incremental_stream_buf[:AUDIO_PREFILL_STEP_BYTES]))
                    del self._incremental_stream_buf[:AUDIO_PREFILL_STEP_BYTES]
            elif evt.kind == "speech.active" and self._incremental_stream_active:
                self._incremental_stream_buf.extend(evt.pcm_16k)
                while len(self._incremental_stream_buf) >= AUDIO_PREFILL_STEP_BYTES:
                    chunks.append(bytes(self._incremental_stream_buf[:AUDIO_PREFILL_STEP_BYTES]))
                    del self._incremental_stream_buf[:AUDIO_PREFILL_STEP_BYTES]
            elif evt.kind == "speech.ended":
                if self._incremental_stream_active:
                    self._incremental_stream_buf.extend(evt.pcm_16k)
                    while len(self._incremental_stream_buf) >= AUDIO_PREFILL_STEP_BYTES:
                        chunks.append(bytes(self._incremental_stream_buf[:AUDIO_PREFILL_STEP_BYTES]))
                        del self._incremental_stream_buf[:AUDIO_PREFILL_STEP_BYTES]
                    if self._incremental_stream_buf:
                        chunks.append(bytes(self._incremental_stream_buf))
                self._incremental_stream_buf.clear()
                self._incremental_stream_active = False
        return chunks

    async def _flush_incremental_chunks(self, chunks: list[bytes]) -> None:
        session = getattr(self.runtime, "session", None)
        if session is None or not chunks:
            return
        for chunk in chunks:
            if chunk:
                await self.runtime.adapter.append_audio(session, chunk)

    async def _invoke_utterance_callback(
        self,
        utterance_pcm: bytes,
        *,
        audio_streamed: bool = False,
    ) -> None:
        if self._on_utterance is None:
            return
        if not utterance_pcm and not audio_streamed:
            return
        try:
            if audio_streamed:
                try:
                    res = self._on_utterance(utterance_pcm, audio_streamed=True)  # type: ignore[call-arg]
                except TypeError:
                    res = self._on_utterance(utterance_pcm)
            else:
                res = self._on_utterance(utterance_pcm)
            if asyncio.iscoroutine(res):
                asyncio.create_task(res)
        except Exception:
            logger.debug("on_utterance callback failed", exc_info=True)

    async def feed_mic_block(self, pcm_raw: bytes) -> AudioBlockEvent:
        """
        Process one 10–20 ms mic block through AEC + VAD + BargeInController.
        Streams ~80 ms chunks to `adapter.append_audio()` when the backend supports
        `incremental_audio_prefill`; otherwise routes completed utterances once
        (never both appending to the adapter buffer and passing `audio_16k_pcm`).
        """
        use_incremental = self._supports_incremental_prefill()
        append_on_end = (not use_incremental) and (self._on_utterance is None)
        evt = await self.barge_in.ingest_mic_block(
            pcm_raw,
            append_utterance_to_adapter=append_on_end,
        )
        if use_incremental and evt.kind in ("speech.started", "speech.active", "speech.ended"):
            chunks = self._collect_incremental_chunks(evt)
            await self._flush_incremental_chunks(chunks)
        if evt.kind == "speech.ended" and evt.utterance_pcm_16k and self._on_utterance is not None:
            await self._invoke_utterance_callback(
                evt.utterance_pcm_16k,
                audio_streamed=use_incremental,
            )
        return evt

    def enqueue_playback_24k(self, pcm_24k: bytes) -> None:
        """Queue 24 kHz assistant speech and record EOS-to-first-audio latency."""
        self.barge_in.enqueue_assistant_audio_24k(pcm_24k)

    def pop_playback_chunk(self) -> Optional[bytes]:
        return self.playback.pop_chunk()

    def flush_playback(self) -> int:
        """Immediately flush all queued playback audio (barge-in / stop)."""
        return self.playback.flush()

    async def start_device_io(
        self,
        *,
        loop: Optional[asyncio.AbstractEventLoop] = None,
        enable_input: bool = True,
        enable_output: bool = True,
    ) -> bool:
        """
        Open sounddevice RawInputStream (16 kHz) and/or RawOutputStream (24 kHz)
        when audio hardware is available. Degrades cleanly when headless or missing.
        """
        want_in = bool(enable_input)
        want_out = bool(enable_output)
        if not want_in and not want_out:
            self.stop_device_io()
            return False
        if self._running and self._input_active == want_in and self._output_active == want_out:
            return self._device_available
        if self._running:
            self.stop_device_io()
        self._loop = loop or asyncio.get_running_loop()

        if os.environ.get("FRIDAY_HEADLESS", "0") == "1":
            self._device_available = False
            self._input_active = False
            self._output_active = False
            self._degraded_reason = "Headless mode active; audio device I/O disabled."
            self._running = True
            return False

        try:
            import sounddevice as sd
        except Exception as exc:
            self._device_available = False
            self._input_active = False
            self._output_active = False
            self._degraded_reason = f"sounddevice unavailable: {exc}"
            self._running = True
            await self._emit_degraded(self._degraded_reason)
            return False

        in_frames = max(160, int(self.input_sample_rate * self.block_ms / 1000))
        out_frames = max(240, int(self.output_sample_rate * self.block_ms / 1000))

        def _in_cb(indata: Any, frames: int, time_info: Any, status: Any) -> None:
            if not self._running:
                return
            # Never block or touch asyncio from the realtime audio callback thread.
            try:
                self._mic_queue.put_nowait(bytes(indata))
            except queue.Full:
                self.dropped_mic_blocks += 1

        def _dsp_worker() -> None:
            while self._running:
                try:
                    pcm = self._mic_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if pcm is None or not self._running:
                    break
                loop_ref = self._loop
                if loop_ref is None:
                    continue
                with contextlib.suppress(Exception):
                    ref = self.playback.pop_aec_reference(int(AUDIO_IN_SAMPLE_RATE * self.block_ms / 1000))
                    evt = self.capture.process_block(pcm, playback_ref_16k=ref)
                    use_inc = self._supports_incremental_prefill()
                    inc_chunks = self._collect_incremental_chunks(evt) if use_inc else []
                    if evt.kind in ("speech.started", "speech.ended") or inc_chunks:
                        dispatch_q = self._dispatch_queue
                        if dispatch_q is not None:
                            loop_ref.call_soon_threadsafe(
                                dispatch_q.put_nowait,
                                (evt, inc_chunks, use_inc),
                            )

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
            self._running = True
            if want_in:
                self._dispatch_queue = asyncio.Queue()
                self._dispatch_task = self._loop.create_task(
                    self._dispatch_consumer(self._dispatch_queue),
                    name="FridayAudioDispatch",
                )
                self._in_stream = sd.RawInputStream(
                    samplerate=self.input_sample_rate,
                    blocksize=in_frames,
                    channels=1,
                    dtype="int16",
                    callback=_in_cb,
                )
                self._dsp_thread = threading.Thread(target=_dsp_worker, name="FridayAudioDSP", daemon=True)
                self._dsp_thread.start()
                self._in_stream.start()
                self._input_active = True
            if want_out:
                self._out_stream = sd.RawOutputStream(
                    samplerate=self.output_sample_rate,
                    blocksize=out_frames,
                    channels=1,
                    dtype="int16",
                    callback=_out_cb,
                )
                self._out_stream.start()
                self._output_active = True
            self._device_available = bool(self._input_active or self._output_active)
            self._degraded_reason = ""
            return self._device_available
        except Exception as exc:
            self.stop_device_io()
            self._device_available = False
            self._degraded_reason = f"Audio device open failed: {exc}"
            self._running = True
            await self._emit_degraded(self._degraded_reason)
            return False

    async def _dispatch_consumer(
        self,
        dispatch_q: "asyncio.Queue[Optional[tuple[AudioBlockEvent, list[bytes], bool]]]",
    ) -> None:
        """Strictly serialize DSP events and ~80 ms incremental audio chunks in FIFO order."""
        while True:
            item = await dispatch_q.get()
            if item is None:
                break
            evt, inc_chunks, audio_streamed = item
            try:
                await self._dispatch_dsp_event(
                    evt,
                    incremental_chunks=inc_chunks,
                    audio_streamed=audio_streamed,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Serialized DSP dispatch item failed", exc_info=True)

    async def _dispatch_dsp_event(
        self,
        evt: AudioBlockEvent,
        *,
        incremental_chunks: Optional[list[bytes]] = None,
        audio_streamed: bool = False,
    ) -> None:
        """Emit speech transitions and stream ~80 ms incremental chunks onto the runtime loop."""
        if incremental_chunks:
            await self._flush_incremental_chunks(incremental_chunks)

        if evt.kind == "speech.started":
            await self.barge_in.handle_speech_started(evt)
        elif evt.kind == "speech.ended":
            append_on_end = (not audio_streamed) and (self._on_utterance is None)
            await self.barge_in.handle_speech_ended(
                evt,
                append_utterance_to_adapter=append_on_end,
                audio_streamed=audio_streamed,
            )
            if evt.utterance_pcm_16k and self._on_utterance is not None:
                await self._invoke_utterance_callback(
                    evt.utterance_pcm_16k,
                    audio_streamed=audio_streamed,
                )

    def stop_device_io(self) -> None:
        self._running = False
        with self._stream_lock:
            self._incremental_stream_buf.clear()
            self._incremental_stream_active = False
        try:
            self._mic_queue.put_nowait(None)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._mic_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                self._mic_queue.put_nowait(None)
        if self._dsp_thread is not None and self._dsp_thread.is_alive():
            self._dsp_thread.join(timeout=0.5)
        self._dsp_thread = None
        if self._dispatch_queue is not None and self._loop is not None and not self._loop.is_closed():
            with contextlib.suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._dispatch_queue.put_nowait, None)
        if self._dispatch_task is not None and not self._dispatch_task.done():
            self._dispatch_task.cancel()
        self._dispatch_task = None
        self._dispatch_queue = None
        self.flush_playback()
        for stream in (self._in_stream, self._out_stream):
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.stop()
                with contextlib.suppress(Exception):
                    stream.close()
        self._in_stream = None
        self._out_stream = None
        self._input_active = False
        self._output_active = False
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

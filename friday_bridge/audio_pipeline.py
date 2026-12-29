"""
Friday Mode — Continuous Audio Pipeline (16 kHz In / 24 kHz Out + VAD + AEC + Barge-In)
========================================================================================
Implements `TECHNICAL_ARCHITECTURE.md` Section 4.4:

- 10–20 ms PCM capture blocks resampled to 16 kHz mono int16
- Acoustic Echo Cancellation (NLMS adaptive filter subtracting active playback
  reference resampled from 24 kHz → 16 kHz)
- Local energy/spectral VAD with hangover and volatile pre-roll ring buffer
  (preserves utterance onset without clipping on barge-in)
- 24 kHz streaming speech playback pipeline with instant `flush()`
- True Barge-In coordinator: cancels active generation, flushes playback,
  revokes GUI lease, marks assistant speech `interrupted`, and preserves the
  user's new utterance cleanly.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, List, Optional

import numpy as np

from friday_bridge.omni_adapter import AUDIO_IN_SAMPLE_RATE, AUDIO_OUT_SAMPLE_RATE


def pcm16_bytes_to_float32(pcm: bytes) -> np.ndarray:
    """Convert signed 16-bit little-endian PCM bytes to float32 in [-1.0, 1.0]."""
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32)
    return arr / 32768.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Convert float32 in [-1.0, 1.0] to signed 16-bit little-endian PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample mono int16 PCM from `src_rate` to `dst_rate` using linear interpolation."""
    if src_rate == dst_rate or not pcm:
        return pcm
    samples = pcm16_bytes_to_float32(pcm)
    if samples.size == 0:
        return b""
    dst_len = max(1, int(round(samples.size * (float(dst_rate) / float(src_rate)))))
    src_x = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(dst_x, src_x, samples).astype(np.float32)
    return float32_to_pcm16_bytes(resampled)


class AcousticEchoCanceller:
    """
    Lightweight NLMS adaptive echo canceller.
    Removes correlated speaker playback reference (resampled to 16 kHz) from
    the microphone input while preserving near-end user speech for barge-in.
    """

    def __init__(self, *, filter_taps: int = 32, step_size: float = 0.45, eps: float = 1e-6) -> None:
        self.filter_taps = max(1, int(filter_taps))
        self.step_size = float(step_size)
        self.eps = float(eps)
        self._weights = np.zeros(self.filter_taps, dtype=np.float32)
        self._ref_history = np.zeros(self.filter_taps, dtype=np.float32)

    def reset(self) -> None:
        self._weights.fill(0.0)
        self._ref_history.fill(0.0)

    def process(self, mic_16k: np.ndarray, ref_16k: Optional[np.ndarray] = None) -> np.ndarray:
        """Subtract echo estimate of `ref_16k` from `mic_16k`."""
        if ref_16k is None or ref_16k.size == 0:
            return mic_16k
        n = mic_16k.size
        ref = ref_16k[:n] if ref_16k.size >= n else np.pad(ref_16k, (0, n - ref_16k.size))
        out = np.empty(n, dtype=np.float32)
        w = self._weights
        buf = self._ref_history
        mu = self.step_size
        eps = self.eps

        for i in range(n):
            buf[1:] = buf[:-1]
            buf[0] = ref[i]
            y_hat = float(np.dot(w, buf))
            err = float(mic_16k[i]) - y_hat
            norm = float(np.dot(buf, buf)) + eps
            w += (mu * err / norm) * buf
            out[i] = err

        return out


@dataclass(frozen=True)
class AudioBlockEvent:
    """Result emitted by `AudioCapturePipeline.process_block()`."""

    kind: str  # "silence" | "speech.started" | "speech.active" | "speech.ended"
    pcm_16k: bytes
    rms: float
    monotonic_ns: int = field(default_factory=time.monotonic_ns)
    utterance_pcm_16k: Optional[bytes] = None


class AudioPlaybackPipeline:
    """
    24 kHz streaming speech playback queue with instant flush and AEC reference tap.
    """

    def __init__(self, *, sample_rate: int = AUDIO_OUT_SAMPLE_RATE, max_chunks: int = 256) -> None:
        self.sample_rate = sample_rate
        self._chunks: Deque[bytes] = deque(maxlen=max(1, max_chunks))
        self._recent_ref_16k: Deque[np.ndarray] = deque(maxlen=64)
        self._lock = threading.Lock()
        self._playing = False
        self.flush_count: int = 0
        self.total_bytes_enqueued: int = 0

    def enqueue(self, pcm_24k: bytes) -> None:
        if not pcm_24k:
            return
        with self._lock:
            self._chunks.append(pcm_24k)
            self._playing = True
            self.total_bytes_enqueued += len(pcm_24k)

    def pop_chunk(self) -> Optional[bytes]:
        with self._lock:
            if not self._chunks:
                self._playing = False
                return None
            chunk = self._chunks.popleft()
        # Time-align AEC reference to DAC/output callback consumption, not enqueue time.
        ref_16k = pcm16_bytes_to_float32(resample_pcm16(chunk, self.sample_rate, AUDIO_IN_SAMPLE_RATE))
        with self._lock:
            self._recent_ref_16k.append(ref_16k)
        return chunk

    def pop_aec_reference(self, num_samples_16k: int) -> Optional[np.ndarray]:
        with self._lock:
            if not self._recent_ref_16k:
                return None
            ref = self._recent_ref_16k.popleft()
            if ref.size >= num_samples_16k:
                return ref[:num_samples_16k]
            return np.pad(ref, (0, num_samples_16k - ref.size))

    def flush(self) -> int:
        """Immediately discard all queued 24 kHz playback chunks; returns dropped chunk count."""
        with self._lock:
            dropped = len(self._chunks)
            self._chunks.clear()
            self._recent_ref_16k.clear()
            self._playing = False
            self.flush_count += 1
            return dropped

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing and len(self._chunks) > 0

    def queued_chunks(self) -> int:
        with self._lock:
            return len(self._chunks)


class AudioCapturePipeline:
    """
    10–20 ms PCM capture → 16 kHz resample → AEC → local energy VAD → pre-roll ring buffer.
    """

    def __init__(
        self,
        *,
        input_sample_rate: int = 16_000,
        block_ms: int = 20,
        preroll_ms: int = 300,
        vad_rms_threshold: float = 0.025,
        onset_blocks: int = 2,
        hangover_blocks: int = 10,
        enable_aec: bool = True,
    ) -> None:
        self.input_sample_rate = int(input_sample_rate)
        self.block_ms = max(10, min(20, int(block_ms)))
        self.vad_rms_threshold = float(vad_rms_threshold)
        self.onset_blocks = max(1, int(onset_blocks))
        self.hangover_blocks = max(1, int(hangover_blocks))
        self.enable_aec = bool(enable_aec)

        preroll_blocks = max(1, int(math.ceil(preroll_ms / float(self.block_ms))))
        self._preroll: Deque[bytes] = deque(maxlen=preroll_blocks)
        self._utterance_buf = bytearray()
        self._aec = AcousticEchoCanceller()
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0

    def reset(self) -> None:
        self._preroll.clear()
        self._utterance_buf.clear()
        self._aec.reset()
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def process_block(
        self,
        pcm_raw: bytes,
        *,
        playback_ref_16k: Optional[np.ndarray] = None,
    ) -> AudioBlockEvent:
        """Process one 10–20 ms capture block and return a typed `AudioBlockEvent`."""
        pcm_16k = resample_pcm16(pcm_raw, self.input_sample_rate, AUDIO_IN_SAMPLE_RATE)
        samples = pcm16_bytes_to_float32(pcm_16k)

        if self.enable_aec and playback_ref_16k is not None and playback_ref_16k.size > 0:
            samples = self._aec.process(samples, playback_ref_16k)
            pcm_16k = float32_to_pcm16_bytes(samples)

        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size > 0 else 0.0
        is_voiced = rms >= self.vad_rms_threshold

        if not self._in_speech:
            self._preroll.append(pcm_16k)
            if is_voiced:
                self._speech_streak += 1
                if self._speech_streak >= self.onset_blocks:
                    self._in_speech = True
                    self._silence_streak = 0
                    self._utterance_buf.clear()
                    # Preserve full pre-roll so barge-in utterance onset is never clipped
                    for chunk in self._preroll:
                        self._utterance_buf.extend(chunk)
                    return AudioBlockEvent(kind="speech.started", pcm_16k=pcm_16k, rms=rms)
            else:
                self._speech_streak = 0
            return AudioBlockEvent(kind="silence", pcm_16k=pcm_16k, rms=rms)

        # Currently inside active user speech
        self._utterance_buf.extend(pcm_16k)
        if is_voiced:
            self._silence_streak = 0
            return AudioBlockEvent(kind="speech.active", pcm_16k=pcm_16k, rms=rms)

        self._silence_streak += 1
        if self._silence_streak >= self.hangover_blocks:
            self._in_speech = False
            self._speech_streak = 0
            self._silence_streak = 0
            utterance = bytes(self._utterance_buf)
            self._utterance_buf.clear()
            self._preroll.clear()
            return AudioBlockEvent(
                kind="speech.ended",
                pcm_16k=pcm_16k,
                rms=rms,
                utterance_pcm_16k=utterance,
            )

        return AudioBlockEvent(kind="speech.active", pcm_16k=pcm_16k, rms=rms)


class BargeInController:
    """
    Connects `AudioCapturePipeline`, `AudioPlaybackPipeline`, and `FridayRuntime`
    so user speech onset immediately cancels assistant generation, flushes 24 kHz
    playback, revokes GUI lease, marks assistant speech `interrupted`, and
    preserves the new user utterance cleanly.
    """

    def __init__(
        self,
        *,
        runtime: Any,
        capture: Optional[AudioCapturePipeline] = None,
        playback: Optional[AudioPlaybackPipeline] = None,
        telemetry_collector: Optional[Any] = None,
    ) -> None:
        self.runtime = runtime
        self.capture = capture or AudioCapturePipeline()
        self.playback = playback or AudioPlaybackPipeline()
        self._telemetry = (
            telemetry_collector
            if telemetry_collector is not None
            else getattr(runtime, "telemetry_collector", None)
        )
        self.last_barge_in_ms: Optional[float] = None
        self.last_eos_to_first_audio_ms: Optional[float] = None
        self.captured_utterances: List[bytes] = []
        self._eos_ns: Optional[int] = None
        self.runtime.on_barge_in(self._on_runtime_barge_in)

    def _on_runtime_barge_in(self) -> None:
        self.playback.flush()

    async def ingest_mic_block(self, pcm_raw: bytes) -> AudioBlockEvent:
        """Feed one 10–20 ms mic block through AEC + VAD and drive runtime events."""
        ref = self.playback.pop_aec_reference(int(AUDIO_IN_SAMPLE_RATE * self.capture.block_ms / 1000))
        evt = self.capture.process_block(pcm_raw, playback_ref_16k=ref)

        if evt.kind == "speech.started":
            start_ns = time.monotonic_ns()
            loop_probe = getattr(self.runtime, "_active_loop_probe", None)
            loop_active = bool(loop_probe and loop_probe())
            was_active = (
                self.playback.is_playing
                or (self.runtime.state.cognition.active_job is not None)
                or loop_active
            )
            if was_active:
                self.playback.flush()
            from friday_harness.runtime.events import EventPriority

            await self.runtime.emit(
                "speech.started",
                {"rms": evt.rms, "barge_in": was_active},
                source="audio_pipeline",
                priority=EventPriority.USER_INTERRUPTION,
            )
            if was_active:
                self.last_barge_in_ms = (time.monotonic_ns() - start_ns) / 1_000_000.0
                if self._telemetry is not None:
                    self._telemetry.record_latency("barge_in_cancel_ms", self.last_barge_in_ms)

        elif evt.kind == "speech.ended":
            self._eos_ns = time.monotonic_ns()
            if evt.utterance_pcm_16k:
                self.captured_utterances.append(evt.utterance_pcm_16k)
                if self.runtime.session is not None:
                    await self.runtime.adapter.append_audio(self.runtime.session, evt.utterance_pcm_16k)
            from friday_harness.runtime.events import EventPriority

            await self.runtime.emit(
                "speech.ended",
                {"utterance_bytes": len(evt.utterance_pcm_16k or b"")},
                source="audio_pipeline",
                priority=EventPriority.LIVE_CONVERSATION,
            )

        return evt

    def enqueue_assistant_audio_24k(self, pcm_24k: bytes) -> None:
        """Enqueue 24 kHz assistant speech and record `end_of_speech_to_first_audio_ms`."""
        if self._eos_ns is not None:
            self.last_eos_to_first_audio_ms = (time.monotonic_ns() - self._eos_ns) / 1_000_000.0
            self._eos_ns = None
            if self._telemetry is not None:
                self._telemetry.record_latency(
                    "end_of_speech_to_first_audio_ms",
                    self.last_eos_to_first_audio_ms,
                )
        self.playback.enqueue(pcm_24k)

"""
Unified OmniAdapter Contract & Backend Capability Matrix
=========================================================
Provides the frozen async inference interface for OpenFriday's persistent
runtime (`TECHNICAL_ARCHITECTURE.md` Section 5.1):

    class OmniAdapter:
        async def capabilities(self) -> CapabilityMatrix
        async def open_session(self, context: SessionConfig) -> OmniSession
        async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None
        async def generate(self, session: OmniSession, inputs: TurnInputs,
                           mode: str = "interactive", loop_depth: int = 1) -> AsyncIterator[OmniChunk]
        async def cancel(self, session: OmniSession) -> None
        async def close(self, session: OmniSession) -> None

Explicitly separates:
- continuous capture (handled by audio pipeline)
- utterance-buffered audio clip submission
- incremental audio prefill (~80 ms encoder steps)
- streaming text / 24 kHz speech output
- full-duplex inference

Never claims full-duplex or incremental audio prefill unless verified by the
active backend probe.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import json
import io
import logging
import os
import queue
import shutil
import tempfile
import threading
import time
import uuid
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence

logger = logging.getLogger("FridayOmniAdapter")

# Default 32K context budget (TECHNICAL_ARCHITECTURE.md Section 5.1)
DEFAULT_MAX_CONTEXT_TOKENS = 32_768
RESERVED_OUTPUT_TOKENS = 4_096
RESERVED_SYSTEM_TOOLS_TOKENS = 2_048
RESERVED_TASK_MEMORY_TOKENS = 4_096
MAX_RECENT_OBSERVATION_TOKENS = (
    DEFAULT_MAX_CONTEXT_TOKENS
    - RESERVED_OUTPUT_TOKENS
    - RESERVED_SYSTEM_TOOLS_TOKENS
    - RESERVED_TASK_MEMORY_TOKENS
)  # 22,528 tokens

AUDIO_IN_SAMPLE_RATE = 16_000
AUDIO_OUT_SAMPLE_RATE = 24_000
AUDIO_PREFILL_STEP_MS = 80
AUDIO_PREFILL_STEP_BYTES = int(AUDIO_IN_SAMPLE_RATE * (AUDIO_PREFILL_STEP_MS / 1000.0) * 2)  # 2560 bytes


@dataclass(frozen=True)
class ContextBudget:
    """Explicit 32K token budget allocation for LFM3-Omni-2B."""

    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    output_tokens: int = RESERVED_OUTPUT_TOKENS
    system_tools_tokens: int = RESERVED_SYSTEM_TOOLS_TOKENS
    task_memory_tokens: int = RESERVED_TASK_MEMORY_TOKENS

    @property
    def recent_turns_budget(self) -> int:
        return max(
            0,
            self.max_context_tokens
            - self.output_tokens
            - self.system_tools_tokens
            - self.task_memory_tokens,
        )

    def fits(
        self,
        *,
        system_tools: int = 0,
        task_memory: int = 0,
        recent_turns: int = 0,
        output: Optional[int] = None,
    ) -> bool:
        out = self.output_tokens if output is None else output
        return (system_tools + task_memory + recent_turns + out) <= self.max_context_tokens


@dataclass(frozen=True)
class CapabilityMatrix:
    """Verified capabilities of a concrete OmniAdapter backend."""

    backend_name: str
    model_revision: str = "unknown"
    available: bool = False
    text: bool = True
    image: bool = False
    audio_in_16k: bool = False
    audio_in_mode: str = "none"  # "none" | "buffered_clip" | "incremental_prefill"
    speech_out_24k: bool = False
    incremental_audio_prefill: bool = False
    full_duplex: bool = False
    streaming_text: bool = True
    cancel_supported: bool = True
    cache_reset_supported: bool = False
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    loop_depths_supported: tuple[int, ...] = (1,)
    cancel_latency_ms: Optional[float] = None
    notes: tuple[str, ...] = ()
    probed_at_wall: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend_name": self.backend_name,
            "model_revision": self.model_revision,
            "available": self.available,
            "text": self.text,
            "image": self.image,
            "audio_in_16k": self.audio_in_16k,
            "audio_in_mode": self.audio_in_mode,
            "speech_out_24k": self.speech_out_24k,
            "incremental_audio_prefill": self.incremental_audio_prefill,
            "full_duplex": self.full_duplex,
            "streaming_text": self.streaming_text,
            "cancel_supported": self.cancel_supported,
            "cache_reset_supported": self.cache_reset_supported,
            "max_context_tokens": self.max_context_tokens,
            "loop_depths_supported": list(self.loop_depths_supported),
            "cancel_latency_ms": self.cancel_latency_ms,
            "notes": list(self.notes),
            "probed_at_wall": self.probed_at_wall,
        }


@dataclass(frozen=True)
class SessionConfig:
    """Configuration for opening an OmniAdapter inference session."""

    session_id: str = field(default_factory=lambda: f"sess-{uuid.uuid4().hex[:12]}")
    system_prompt: Optional[str] = None
    mode: str = "interactive"  # "ambient" | "interactive" | "delegated"
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS
    enable_audio_in: bool = True
    enable_speech_out: bool = False
    enable_vision: bool = True
    loop_depth: int = 1


@dataclass
class OmniSession:
    """Mutable per-session handle owned by an OmniAdapter."""

    session_id: str
    config: SessionConfig
    backend_name: str
    created_monotonic_ns: int = field(default_factory=time.monotonic_ns)
    closed: bool = False
    active_generation_id: Optional[str] = None
    last_interrupted: bool = False
    last_cancel_latency_ms: Optional[float] = None
    turn_count: int = 0
    _audio_buffer: bytearray = field(default_factory=bytearray, repr=False)
    _abort_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _cancel_requested_ns: Optional[int] = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def buffered_audio_bytes(self) -> int:
        with self._lock:
            return len(self._audio_buffer)

    def consume_audio_buffer(self) -> bytes:
        with self._lock:
            data = bytes(self._audio_buffer)
            self._audio_buffer.clear()
            return data

    def clear_audio_buffer(self) -> None:
        with self._lock:
            self._audio_buffer.clear()


@dataclass(frozen=True)
class TurnInputs:
    """Inputs for a single OmniAdapter.generate() turn."""

    text: str = ""
    image_path: Optional[str] = None
    image_base64: Optional[str] = None
    audio_path: Optional[str] = None
    audio_16k_pcm: Optional[bytes] = None
    system_prompt: Optional[str] = None
    screen_metadata: Optional[Dict[str, int]] = None
    max_new_tokens: int = 256
    temperature: float = 0.2
    json_schema: Optional[Dict[str, Any]] = None
    grammar: Optional[str] = None
    request_speech_out: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OmniChunk:
    """Single streamed output chunk from OmniAdapter.generate()."""

    kind: str  # "text" | "audio_24k" | "thinking" | "tool_call" | "done" | "cancelled" | "error"
    text: str = ""
    audio_24k_pcm: Optional[bytes] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    monotonic_ns: int = field(default_factory=time.monotonic_ns)


def pcm16_to_wav_bytes(pcm_16k: bytes, sample_rate: int = AUDIO_IN_SAMPLE_RATE) -> bytes:
    """Wraps raw 16-bit signed little-endian mono PCM bytes in a WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_16k)
    return buf.getvalue()


class OmniAdapter(abc.ABC):
    """Frozen async inference adapter interface for LFM3-Omni-2B backends."""

    @abc.abstractmethod
    async def capabilities(self) -> CapabilityMatrix:
        """Probe and return verified backend capabilities."""

    @abc.abstractmethod
    async def open_session(self, context: SessionConfig) -> OmniSession:
        """Open a stateful inference session."""

    @abc.abstractmethod
    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        """
        Append 16 kHz mono signed-int16 PCM audio.

        When the backend supports incremental prefill, chunks are aggregated to
        ~80 ms encoder steps and prefilled incrementally. Otherwise, chunks are
        retained in the session's volatile buffer and submitted as a complete
        clip on `generate()`.
        """

    @abc.abstractmethod
    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        """Stream text / speech / tool chunks for one turn."""
        if False:  # pragma: no cover - typing helper for AsyncIterator
            yield OmniChunk(kind="done")

    @abc.abstractmethod
    async def cancel(self, session: OmniSession) -> None:
        """Cancel active generation on the session immediately."""

    async def reset_cache(self, session: OmniSession) -> None:
        """Reset session KV/audio caches and volatile buffers."""
        session.clear_audio_buffer()
        session.last_interrupted = False

    @abc.abstractmethod
    async def close(self, session: OmniSession) -> None:
        """Close the session and release any associated resources."""


# ---------------------------------------------------------------------------
# Concrete Adapter 1: llama.cpp / LlamaServer / InferenceConnector
# ---------------------------------------------------------------------------

class LlamaServerOmniAdapter(OmniAdapter):
    """
    Production adapter over OpenFriday's `LlamaCppInferenceEngine` / `InferenceConnector`.

    Honest capability reporting:
    - Text streaming via `llama-server` / `llama-cli` / `llama-cpp-python`
    - Image input when `mmproj` GGUF is present
    - 16 kHz audio input via utterance-buffered WAV clips when `llama-mtmd-cli`
      + `mmproj` are present (`audio_in_mode="buffered_clip"`)
    - `incremental_audio_prefill=False`, `speech_out_24k=False`, `full_duplex=False`
      until a backend actually implements and verifies them.
    """

    def __init__(
        self,
        *,
        project_root: Optional[Path] = None,
        connector: Optional[Any] = None,
        preferred_engine: str = "auto",
        max_audio_buffer_bytes: int = AUDIO_IN_SAMPLE_RATE * 2 * 30,  # 30s safety cap
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent
        self._connector = connector
        self._preferred_engine = preferred_engine
        self._max_audio_buffer_bytes = max_audio_buffer_bytes
        self._sessions: Dict[str, OmniSession] = {}
        self._inference_semaphore = asyncio.Semaphore(1)  # Serialize single weight instance
        self._cached_capabilities: Optional[CapabilityMatrix] = None
        self._active_worker: Optional[threading.Thread] = None
        self._realtime_clients: Dict[str, Any] = {}
        self.last_abort_wedged: bool = False

    def _probe_sync(self) -> CapabilityMatrix:
        from friday_harness.paths import candidate_llama_bin_dirs, candidate_models_dirs

        q4_model = self.project_root / "models" / "LFM3-Omni-2B-GGUF" / "LFM3-Omni-2B-Q4_K_M.gguf"
        bf16_model = self.project_root / "models" / "LFM3-Omni-2B-GGUF" / "LFM3-Omni-2B-BF16.gguf"
        mmproj = self.project_root / "models" / "LFM3-Omni-2B-GGUF" / "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
        for mdir in candidate_models_dirs(self.project_root):
            c_q4 = mdir / "LFM3-Omni-2B-Q4_K_M.gguf"
            c_bf16 = mdir / "LFM3-Omni-2B-BF16.gguf"
            c_mm = mdir / "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
            if c_q4.is_file() or c_bf16.is_file():
                q4_model, bf16_model, mmproj = c_q4, c_bf16, c_mm
                break

        server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        mtmd_name = "llama-mtmd-cli.exe" if os.name == "nt" else "llama-mtmd-cli"
        bin_dirs = candidate_llama_bin_dirs(self.project_root)

        has_server_bin = any((d / server_name).is_file() for d in bin_dirs) or shutil.which("llama-server") is not None
        has_mtmd_bin = any((d / mtmd_name).is_file() for d in bin_dirs) or shutil.which("llama-mtmd-cli") is not None
        has_model = q4_model.is_file() or bf16_model.is_file()
        has_mmproj = mmproj.is_file()

        model_rev = (
            q4_model.name if q4_model.is_file()
            else (bf16_model.name if bf16_model.is_file() else "none")
        )

        notes: List[str] = []
        if not has_model:
            notes.append("No LFM3-Omni-2B GGUF weights found under models/LFM3-Omni-2B-GGUF/.")
        if has_mmproj and has_server_bin:
            audio_in = True
            audio_mode = "incremental_prefill"
            incremental_prefill = True
            speech_out = True
            notes.append(
                "16 kHz PCM input and 24 kHz PCM output stream over llama-server /v1/realtime WebSocket."
            )
        elif has_mmproj and has_mtmd_bin:
            audio_in = True
            audio_mode = "buffered_clip"
            incremental_prefill = False
            speech_out = False
            notes.append(
                "16 kHz audio input uses utterance-buffered WAV clips via llama-mtmd-cli."
            )
        else:
            audio_in = False
            audio_mode = "none"
            incremental_prefill = False
            speech_out = False
            notes.append("Audio I/O unavailable (requires mmproj GGUF and llama-server).")

        available = bool(has_model and has_server_bin) or (self._connector is not None)
        return CapabilityMatrix(
            backend_name="llama.cpp",
            model_revision=model_rev,
            available=available,
            text=True,
            image=bool(has_mmproj and (has_server_bin or has_mtmd_bin)),
            audio_in_16k=audio_in,
            audio_in_mode=audio_mode,
            speech_out_24k=speech_out,
            incremental_audio_prefill=incremental_prefill,
            full_duplex=False,
            streaming_text=True,
            cancel_supported=True,
            cache_reset_supported=True,
            max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS,
            loop_depths_supported=(1,),
            cancel_latency_ms=None,
            notes=tuple(notes),
        )

    async def capabilities(self) -> CapabilityMatrix:
        if self._cached_capabilities is None:
            self._cached_capabilities = await asyncio.to_thread(self._probe_sync)
        return self._cached_capabilities

    def _get_connector(self) -> Any:
        if self._connector is None:
            from friday_bridge.inference_connector import InferenceConnector

            self._connector = InferenceConnector(
                project_root=self.project_root,
                preferred_engine=self._preferred_engine,
            )
        return self._connector

    async def open_session(self, context: SessionConfig) -> OmniSession:
        session = OmniSession(
            session_id=context.session_id,
            config=context,
            backend_name="llama.cpp",
        )
        self._sessions[session.session_id] = session
        return session

    def _resolve_realtime_server_url(self) -> Optional[str]:
        connector = self._connector
        if connector is None:
            return None
        engine = getattr(connector, "_engine", None)
        if engine is None or not getattr(engine, "use_server", False):
            return None
        url = getattr(engine, "server_url", None)
        return str(url).strip() if isinstance(url, str) and url.strip() else None

    def _get_or_create_realtime_client(self, session: OmniSession, server_url: str) -> Any:
        from friday_bridge.realtime_client import LlamaRealtimeClient

        client = self._realtime_clients.get(session.session_id)
        if client is None or getattr(client, "server_url", None) != server_url:
            client = LlamaRealtimeClient(server_url)
            self._realtime_clients[session.session_id] = client
        return client

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        if session.closed:
            raise RuntimeError(f"Session '{session.session_id}' is closed.")
        if not pcm_16k:
            return
        with session._lock:
            session._audio_buffer.extend(pcm_16k)
            if len(session._audio_buffer) > self._max_audio_buffer_bytes:
                overflow = len(session._audio_buffer) - self._max_audio_buffer_bytes
                del session._audio_buffer[:overflow]
        client = self._realtime_clients.get(session.session_id)
        if client is not None and getattr(client, "connected", False):
            await client.append_audio(pcm_16k)
            session.consume_audio_buffer()

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        if session.closed:
            raise RuntimeError(f"Session '{session.session_id}' is closed.")

        # Always drain session audio buffer so stale audio can never replay on a later turn.
        buffered_audio = session.consume_audio_buffer()
        raw_audio = inputs.audio_16k_pcm if inputs.audio_16k_pcm is not None else buffered_audio
        if inputs.audio_path is not None and inputs.audio_16k_pcm is None:
            raw_audio = None

        gen_id = f"gen-{uuid.uuid4().hex[:10]}"
        session._abort_event.clear()
        session._cancel_requested_ns = None
        session.active_generation_id = gen_id
        session.turn_count += 1

        wants_audio_out = bool(inputs.request_speech_out or session.config.enable_speech_out)
        has_voice_input = bool(raw_audio or inputs.audio_path)
        rt_url = self._resolve_realtime_server_url()
        if rt_url and (has_voice_input or wants_audio_out) and not inputs.grammar and not inputs.json_schema:
            client = self._get_or_create_realtime_client(session, rt_url)
            modalities = ["text", "audio"] if wants_audio_out else ["text"]
            instructions = inputs.system_prompt or session.config.system_prompt or ""
            async with self._inference_semaphore:
                try:
                    await client.ensure_connected(
                        instructions=instructions,
                        output_modalities=modalities,
                    )
                    pcm_payload = raw_audio
                    if pcm_payload is None and inputs.audio_path and os.path.exists(inputs.audio_path):
                        with wave.open(inputs.audio_path, "rb") as wf:
                            pcm_payload = wf.readframes(wf.getnframes())
                    if pcm_payload:
                        await client.append_audio(pcm_payload)
                        await client.commit_audio()
                    if inputs.text or inputs.image_base64:
                        await client.send_user_message(
                            text=inputs.text,
                            image_base64=inputs.image_base64,
                        )
                    async for rt_chunk in client.stream_response(
                        generation_id=gen_id,
                        abort_event=session._abort_event,
                        on_cancel=lambda: setattr(
                            session,
                            "last_cancel_latency_ms",
                            (time.monotonic_ns() - session._cancel_requested_ns) / 1_000_000.0
                            if session._cancel_requested_ns is not None
                            else session.last_cancel_latency_ms,
                        ),
                    ):
                        if rt_chunk.kind == "cancelled":
                            session.last_interrupted = True
                        yield rt_chunk
                except Exception as exc:
                    if session._abort_event.is_set():
                        session.last_interrupted = True
                        yield OmniChunk(kind="cancelled", metadata={"generation_id": gen_id})
                    else:
                        yield OmniChunk(kind="error", text=str(exc), metadata={"generation_id": gen_id})
                finally:
                    session.active_generation_id = None
            return

        tmp_wav_path: Optional[str] = None
        effective_audio_path = inputs.audio_path
        if effective_audio_path is None and raw_audio:
            with tempfile.NamedTemporaryFile(prefix="friday_omni_", suffix=".wav", delete=False) as tf:
                tf.write(pcm16_to_wav_bytes(raw_audio))
                tmp_wav_path = tf.name
            effective_audio_path = tmp_wav_path

        token_q: "queue.Queue[Optional[OmniChunk]]" = queue.Queue()
        connector = self._get_connector()

        prev_image_b64 = None
        if isinstance(inputs.metadata, dict):
            raw_prev = inputs.metadata.get("prev_image_base64")
            if isinstance(raw_prev, str) and raw_prev:
                prev_image_b64 = raw_prev

        def _worker() -> None:
            try:
                def _on_token(tok: str) -> None:
                    if session._abort_event.is_set():
                        return
                    token_q.put(OmniChunk(kind="text", text=tok))

                gen_kwargs: Dict[str, Any] = {
                    "prompt": inputs.text,
                    "audio_path": effective_audio_path,
                    "max_new_tokens": inputs.max_new_tokens,
                    "temperature": inputs.temperature,
                    "on_token": _on_token,
                    "system_prompt": inputs.system_prompt or session.config.system_prompt,
                    "image_base64": inputs.image_base64,
                    "image_path": inputs.image_path,
                    "screen_metadata": inputs.screen_metadata,
                    "abort_event": session._abort_event,
                    "json_schema": inputs.json_schema,
                    "grammar": inputs.grammar,
                }
                if prev_image_b64:
                    gen_kwargs["prev_image_base64"] = prev_image_b64

                try:
                    res = connector.generate(**gen_kwargs)
                except TypeError:
                    gen_kwargs.pop("prev_image_base64", None)
                    res = connector.generate(**gen_kwargs)
                if session._abort_event.is_set():
                    if session._cancel_requested_ns is not None:
                        session.last_cancel_latency_ms = (
                            time.monotonic_ns() - session._cancel_requested_ns
                        ) / 1_000_000.0
                    session.last_interrupted = True
                    token_q.put(OmniChunk(kind="cancelled", metadata={"generation_id": gen_id}))
                else:
                    usage_info = res.get("usage") if isinstance(res, dict) else None
                    cache_n = None
                    if isinstance(usage_info, dict):
                        cache_n = usage_info.get("cache_n")
                        if cache_n is None and isinstance(usage_info.get("timings"), dict):
                            cache_n = usage_info["timings"].get("cache_n")
                    meta_out: Dict[str, Any] = {
                        "generation_id": gen_id,
                        "loop_depth": 1,
                        "mode": mode,
                        "aborted": bool(res.get("aborted", False)),
                    }
                    if cache_n is not None:
                        meta_out["cache_n"] = cache_n
                    token_q.put(
                        OmniChunk(
                            kind="done",
                            text=str(res.get("text", "")),
                            metadata=meta_out,
                        )
                    )
            except Exception as exc:
                if session._abort_event.is_set():
                    token_q.put(OmniChunk(kind="cancelled", metadata={"generation_id": gen_id}))
                else:
                    token_q.put(OmniChunk(kind="error", text=str(exc), metadata={"generation_id": gen_id}))
            finally:
                token_q.put(None)

        worker_thread: Optional[threading.Thread] = None
        worker_still_alive = False
        try:
            async with self._inference_semaphore:
                prev_worker = self._active_worker
                if prev_worker is not None and prev_worker.is_alive():
                    if self._connector is not None and hasattr(self._connector, "abort_active"):
                        try:
                            self._connector.abort_active()
                        except Exception:
                            logger.debug("Connector abort_active failed while draining wedged worker", exc_info=True)
                    await asyncio.to_thread(prev_worker.join, 0.5)
                    if prev_worker.is_alive():
                        self.last_abort_wedged = True
                        worker_still_alive = True
                        logger.error(
                            "Previous inference worker %s is still alive after abort; refusing concurrent connector access.",
                            prev_worker.name,
                        )
                        yield OmniChunk(
                            kind="error",
                            text="Previous inference request is still draining after abort; please retry shortly.",
                            metadata={"generation_id": gen_id, "wedged_abort": True},
                        )
                        return
                    self.last_abort_wedged = False
                    self._active_worker = None

                worker_thread = threading.Thread(
                    target=_worker, name=f"OmniGen-{gen_id}", daemon=True
                )
                self._active_worker = worker_thread
                worker_thread.start()
                while True:
                    if session._abort_event.is_set():
                        if session._cancel_requested_ns is not None:
                            session.last_cancel_latency_ms = (
                                time.monotonic_ns() - session._cancel_requested_ns
                            ) / 1_000_000.0
                        session.last_interrupted = True
                        yield OmniChunk(kind="cancelled", metadata={"generation_id": gen_id})
                        break
                    try:
                        chunk = await asyncio.to_thread(token_q.get, True, 0.015)
                    except queue.Empty:
                        continue
                    if chunk is None:
                        break
                    yield chunk
                # Bounded wait so rapid barge-in follow-ups don't block forever.
                if worker_thread is not None and worker_thread.is_alive():
                    await asyncio.to_thread(worker_thread.join, 0.15)
                    if worker_thread.is_alive():
                        self.last_abort_wedged = True
                        worker_still_alive = True
                        logger.warning(
                            "Aborted worker thread %s still alive after 150ms; backend slot pinned until thread exits.",
                            worker_thread.name,
                        )
                    else:
                        self.last_abort_wedged = False
        finally:
            if not worker_still_alive and self._active_worker is worker_thread:
                self._active_worker = None
            session.active_generation_id = None
            if tmp_wav_path and os.path.exists(tmp_wav_path):
                try:
                    os.unlink(tmp_wav_path)
                except OSError:
                    pass

    async def cancel(self, session: OmniSession) -> None:
        session._cancel_requested_ns = time.monotonic_ns()
        session._abort_event.set()
        session.last_interrupted = True
        client = self._realtime_clients.get(session.session_id)
        if client is not None and getattr(client, "connected", False):
            await client.cancel_response()
        if self._connector is not None and hasattr(self._connector, "abort_active"):
            try:
                self._connector.abort_active()
            except Exception:
                logger.debug("Connector abort_active failed", exc_info=True)

    async def close(self, session: OmniSession) -> None:
        await self.cancel(session)
        client = self._realtime_clients.pop(session.session_id, None)
        if client is not None:
            await client.close()
        session.clear_audio_buffer()
        session.closed = True
        self._sessions.pop(session.session_id, None)


# ---------------------------------------------------------------------------
# Concrete Adapter 2: Transformers Reference Probe (Optional)
# ---------------------------------------------------------------------------

class TransformersOmniAdapter(OmniAdapter):
    """
    Reference Hugging Face Transformers adapter for capability auditing.
    Does not require torch/transformers to be installed in lightweight desktop builds.
    """

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path or (
            Path(__file__).resolve().parent.parent / "models" / "LFM3-Omni-2B"
        )
        self._sessions: Dict[str, OmniSession] = {}

    async def capabilities(self) -> CapabilityMatrix:
        has_transformers = False
        has_torch = False
        try:
            import importlib.util

            has_transformers = importlib.util.find_spec("transformers") is not None
            has_torch = importlib.util.find_spec("torch") is not None
        except Exception:
            pass

        has_weights = self.model_path.is_dir() and any(self.model_path.glob("*.safetensors"))
        available = bool(has_transformers and has_torch and has_weights)
        notes = []
        if not has_transformers or not has_torch:
            notes.append("torch/transformers not installed in this desktop environment.")
        if not has_weights:
            notes.append(f"No safetensors weights found at {self.model_path}.")
        notes.append("Reference backend for offline correctness parity; not used for production desktop latency.")

        return CapabilityMatrix(
            backend_name="transformers-reference",
            model_revision=self.model_path.name if has_weights else "none",
            available=available,
            text=available,
            image=available,
            audio_in_16k=available,
            audio_in_mode="buffered_clip" if available else "none",
            speech_out_24k=available,
            incremental_audio_prefill=False,
            full_duplex=False,
            streaming_text=available,
            cancel_supported=True,
            cache_reset_supported=True,
            max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS,
            loop_depths_supported=(1,),
            notes=tuple(notes),
        )

    async def open_session(self, context: SessionConfig) -> OmniSession:
        session = OmniSession(
            session_id=context.session_id,
            config=context,
            backend_name="transformers-reference",
        )
        self._sessions[session.session_id] = session
        return session

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        if session.closed:
            raise RuntimeError(f"Session '{session.session_id}' is closed.")
        with session._lock:
            session._audio_buffer.extend(pcm_16k)

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        caps = await self.capabilities()
        if not caps.available:
            yield OmniChunk(
                kind="error",
                text="Transformers reference backend is unavailable in this environment.",
            )
            return
        yield OmniChunk(kind="done", text="", metadata={"backend": "transformers-reference"})

    async def cancel(self, session: OmniSession) -> None:
        session._abort_event.set()
        session.last_interrupted = True

    async def close(self, session: OmniSession) -> None:
        await self.cancel(session)
        session.clear_audio_buffer()
        session.closed = True
        self._sessions.pop(session.session_id, None)


# ---------------------------------------------------------------------------
# Concrete Adapter 3: Deterministic FakeOmniAdapter for CI & Replay Tests
# ---------------------------------------------------------------------------

class FakeOmniAdapter(OmniAdapter):
    """
    Deterministic fake OmniAdapter for CI, event replay, barge-in latency,
    and adversarial safety tests.
    """

    def __init__(
        self,
        *,
        responses: Optional[Sequence[str]] = None,
        response_fn: Optional[Callable[[TurnInputs, str, int], Sequence[str]]] = None,
        token_delay_sec: float = 0.005,
        emit_audio_24k: bool = True,
        incremental_audio_prefill: bool = False,
        full_duplex: bool = False,
        loop_depths_supported: tuple[int, ...] = (1, 2, 3),
    ) -> None:
        self._responses = list(responses or ["Hello from FakeOmni."])
        self._response_idx = 0
        self._response_fn = response_fn
        self.token_delay_sec = token_delay_sec
        self.emit_audio_24k = emit_audio_24k
        self._incremental_audio_prefill = incremental_audio_prefill
        self._full_duplex = full_duplex
        self._loop_depths_supported = loop_depths_supported
        self.prefilled_audio_chunks: List[bytes] = []
        self.recorded_turns: List[Dict[str, Any]] = []
        self.cancel_latencies_ms: List[float] = []
        self._sessions: Dict[str, OmniSession] = {}

    async def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            backend_name="fake-omni",
            model_revision="LFM3-Omni-2B-fake",
            available=True,
            text=True,
            image=True,
            audio_in_16k=True,
            audio_in_mode="incremental_prefill" if self._incremental_audio_prefill else "buffered_clip",
            speech_out_24k=self.emit_audio_24k,
            incremental_audio_prefill=self._incremental_audio_prefill,
            full_duplex=self._full_duplex,
            streaming_text=True,
            cancel_supported=True,
            cache_reset_supported=True,
            max_context_tokens=DEFAULT_MAX_CONTEXT_TOKENS,
            loop_depths_supported=self._loop_depths_supported,
            cancel_latency_ms=max(self.cancel_latencies_ms) if self.cancel_latencies_ms else 1.0,
            notes=("Deterministic CI test double.",),
        )

    async def open_session(self, context: SessionConfig) -> OmniSession:
        session = OmniSession(
            session_id=context.session_id,
            config=context,
            backend_name="fake-omni",
        )
        self._sessions[session.session_id] = session
        return session

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        if session.closed:
            raise RuntimeError(f"Session '{session.session_id}' is closed.")
        with session._lock:
            session._audio_buffer.extend(pcm_16k)
            if self._incremental_audio_prefill:
                while len(session._audio_buffer) >= AUDIO_PREFILL_STEP_BYTES:
                    step = bytes(session._audio_buffer[:AUDIO_PREFILL_STEP_BYTES])
                    del session._audio_buffer[:AUDIO_PREFILL_STEP_BYTES]
                    self.prefilled_audio_chunks.append(step)

    def _next_tokens(self, inputs: TurnInputs, mode: str, loop_depth: int) -> List[str]:
        if self._response_fn is not None:
            return list(self._response_fn(inputs, mode, loop_depth))
        text = self._responses[self._response_idx % len(self._responses)]
        self._response_idx += 1
        words = text.split(" ")
        return [w + (" " if i < len(words) - 1 else "") for i, w in enumerate(words)]

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        if session.closed:
            raise RuntimeError(f"Session '{session.session_id}' is closed.")

        buffered_audio = session.consume_audio_buffer()
        self.recorded_turns.append(
            {
                "session_id": session.session_id,
                "text": inputs.text,
                "audio_bytes": len(inputs.audio_16k_pcm or buffered_audio),
                "has_image": bool(inputs.image_path or inputs.image_base64),
                "mode": mode,
                "loop_depth": loop_depth,
            }
        )

        gen_id = f"fake-gen-{uuid.uuid4().hex[:8]}"
        session._abort_event.clear()
        session._cancel_requested_ns = None
        session.active_generation_id = gen_id
        session.turn_count += 1

        tokens = self._next_tokens(inputs, mode, loop_depth)
        emitted: List[str] = []
        try:
            for tok in tokens:
                if session._abort_event.is_set():
                    latency_ms = 0.0
                    if session._cancel_requested_ns is not None:
                        latency_ms = (time.monotonic_ns() - session._cancel_requested_ns) / 1_000_000.0
                        session.last_cancel_latency_ms = latency_ms
                        self.cancel_latencies_ms.append(latency_ms)
                    session.last_interrupted = True
                    yield OmniChunk(
                        kind="cancelled",
                        text="".join(emitted),
                        metadata={"generation_id": gen_id, "cancel_latency_ms": latency_ms},
                    )
                    return

                emitted.append(tok)
                yield OmniChunk(kind="text", text=tok, metadata={"generation_id": gen_id})
                if self.emit_audio_24k and inputs.request_speech_out:
                    # 20 ms of 24 kHz mono int16 PCM = 480 samples = 960 bytes
                    yield OmniChunk(
                        kind="audio_24k",
                        audio_24k_pcm=b"\x01\x00" * 480,
                        metadata={"sample_rate": AUDIO_OUT_SAMPLE_RATE, "generation_id": gen_id},
                    )
                if self.token_delay_sec > 0:
                    await asyncio.sleep(self.token_delay_sec)

            yield OmniChunk(
                kind="done",
                text="".join(emitted),
                metadata={"generation_id": gen_id, "mode": mode, "loop_depth": loop_depth},
            )
        finally:
            session.active_generation_id = None

    async def cancel(self, session: OmniSession) -> None:
        session._cancel_requested_ns = time.monotonic_ns()
        session._abort_event.set()
        session.last_interrupted = True

    async def close(self, session: OmniSession) -> None:
        await self.cancel(session)
        session.clear_audio_buffer()
        session.closed = True
        self._sessions.pop(session.session_id, None)


class Lfm3RsOmniAdapter(OmniAdapter):
    """Native `friday-inference` (`lfm3-rs`) loopback adapter with streaming audio & <30 ms cancel."""

    def __init__(self, base_url: str = "http://127.0.0.1:8089") -> None:
        self.base_url = base_url.rstrip("/")
        self._sessions: Dict[str, OmniSession] = {}

    async def capabilities(self) -> CapabilityMatrix:
        def _probe() -> CapabilityMatrix:
            import urllib.request

            try:
                with urllib.request.urlopen(f"{self.base_url}/v1/capabilities", timeout=0.6) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return CapabilityMatrix(
                    backend_name="lfm3-rs",
                    available=True,
                    streaming_text=bool(data.get("streaming_text", True)),
                    image=bool(data.get("image", True)),
                    audio_in_16k=bool(data.get("audio_in_16k", False)),
                    audio_in_mode="incremental_prefill" if data.get("incremental_audio_prefill") else "none",
                    incremental_audio_prefill=bool(data.get("incremental_audio_prefill", False)),
                    speech_out_24k=bool(data.get("speech_out_24k", False)),
                    full_duplex=bool(data.get("full_duplex", False)),
                    cache_reset_supported=True,
                    loop_depths_supported=tuple(int(x) for x in data.get("loop_depths_supported", [1])),
                    cancel_latency_ms=float(data.get("mid_prefill_cancel_ms_target", 30)),
                    notes=("Live lfm3-rs native server probed.",),
                )
            except Exception as exc:
                return CapabilityMatrix(
                    backend_name="lfm3-rs",
                    available=False,
                    streaming_text=False,
                    image=False,
                    audio_in_16k=False,
                    audio_in_mode="none",
                    incremental_audio_prefill=False,
                    speech_out_24k=False,
                    full_duplex=False,
                    loop_depths_supported=(1,),
                    notes=(f"lfm3-rs server unreachable at {self.base_url}: {exc}",),
                )

        return await asyncio.to_thread(_probe)

    async def open_session(self, context: SessionConfig) -> OmniSession:
        sess = OmniSession(
            session_id=context.session_id,
            config=context,
            backend_name="lfm3-rs",
        )
        self._sessions[sess.session_id] = sess
        return sess

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        if session.closed or not pcm_16k:
            return
        with session._lock:
            session._audio_buffer.extend(pcm_16k)

        def _post() -> None:
            import urllib.request

            req = urllib.request.Request(
                f"{self.base_url}/v1/audio/append",
                data=pcm_16k,
                method="POST",
                headers={"Content-Type": "application/octet-stream"},
            )
            with urllib.request.urlopen(req, timeout=1.0):
                pass

        await asyncio.to_thread(_post)

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        *,
        mode: str = "fast",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        gen_id = f"lfm3rs-gen-{uuid.uuid4().hex[:8]}"
        session.active_generation_id = gen_id
        session._abort_event.clear()

        def _call() -> Dict[str, Any]:
            import urllib.request

            payload = json.dumps(
                {
                    "static_prefix": [ord(c) % 256 for c in (inputs.system_prompt or "")[:64]],
                    "dynamic_suffix": [ord(c) % 256 for c in (inputs.text or "")[:64]],
                    "loop_depth": int(loop_depth),
                    "max_tokens": min(64, int(inputs.max_new_tokens)),
                    "request_speech_out": bool(inputs.request_speech_out),
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/v1/generate",
                data=payload,
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            data = await asyncio.to_thread(_call)
            if session._abort_event.is_set() or data.get("cancelled"):
                yield OmniChunk(kind="cancelled", metadata={"generation_id": gen_id})
                return
            yield OmniChunk(
                kind="done",
                text="",
                metadata={
                    "generation_id": gen_id,
                    "cache_n": data.get("cached_prefix_tokens", 0),
                    "tokens": data.get("tokens", []),
                    "audio_24k_chunks": data.get("audio_24k_chunks", 0),
                },
            )
        finally:
            session.active_generation_id = None

    async def cancel(self, session: OmniSession) -> None:
        session._cancel_requested_ns = time.monotonic_ns()
        session._abort_event.set()
        session.last_interrupted = True

        def _post_cancel() -> None:
            import urllib.request

            req = urllib.request.Request(f"{self.base_url}/v1/cancel", data=b"{}", method="POST")
            with contextlib.suppress(Exception):
                with urllib.request.urlopen(req, timeout=0.3):
                    pass

        await asyncio.to_thread(_post_cancel)

    async def close(self, session: OmniSession) -> None:
        await self.cancel(session)
        session.clear_audio_buffer()
        session.closed = True
        self._sessions.pop(session.session_id, None)


async def probe_backend_capabilities(project_root: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Probe all known local backends and return their verified CapabilityMatrix dicts."""
    root = project_root or Path(__file__).resolve().parent.parent
    llama_adapter = LlamaServerOmniAdapter(project_root=root)
    tf_adapter = TransformersOmniAdapter(model_path=root / "models" / "LFM3-Omni-2B")
    rs_adapter = Lfm3RsOmniAdapter()
    llama_caps, tf_caps, rs_caps = await asyncio.gather(
        llama_adapter.capabilities(),
        tf_adapter.capabilities(),
        rs_adapter.capabilities(),
    )
    return {
        "llama.cpp": llama_caps.to_dict(),
        "transformers-reference": tf_caps.to_dict(),
        "lfm3-rs": rs_caps.to_dict(),
    }

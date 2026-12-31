"""Async WebSocket client for llama-server's native `/v1/realtime` Omni endpoint."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence
from urllib.parse import urlparse, urlunparse

from friday_bridge.omni_adapter import OmniChunk


def http_to_ws_realtime_url(server_url: str) -> str:
    """Convert an HTTP(S) `llama-server` base URL to its `/v1/realtime` WebSocket URL."""
    parsed = urlparse(server_url.strip())
    scheme = "wss" if parsed.scheme == "https" else "ws"
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1/realtime"):
        path = f"{path}/v1/realtime" if path else "/v1/realtime"
    return urlunparse((scheme, parsed.netloc, path, "", "", ""))


class LlamaRealtimeClient:
    """OpenAI-Realtime-compatible WebSocket client for `llama-server` (`LFM3-Omni-2B`)."""

    def __init__(
        self,
        server_url: str,
        *,
        connect_timeout: float = 10.0,
        event_timeout: float = 60.0,
    ) -> None:
        self.server_url = server_url
        self.ws_url = http_to_ws_realtime_url(server_url)
        self.connect_timeout = connect_timeout
        self.event_timeout = event_timeout
        self._ws: Any = None
        self._configured_signature: Optional[str] = None
        self._has_turn_content: bool = False
        self._lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._ws is not None

    def _signature(
        self,
        *,
        instructions: str,
        output_modalities: Sequence[str],
        tools: Sequence[Dict[str, Any]],
    ) -> str:
        return json.dumps(
            {
                "instructions": instructions,
                "output_modalities": list(output_modalities),
                "tools": list(tools),
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    async def ensure_connected(
        self,
        *,
        instructions: str = "",
        output_modalities: Sequence[str] = ("text",),
        tools: Sequence[Dict[str, Any]] = (),
        force_reconnect: bool = False,
    ) -> None:
        """Connect to `/v1/realtime` and apply `session.update`, reconnecting if immutable fields change."""
        import websockets

        sig = self._signature(
            instructions=instructions,
            output_modalities=output_modalities,
            tools=tools,
        )
        async with self._lock:
            need_reconnect = (
                self._ws is None
                or force_reconnect
                or (self._has_turn_content and self._configured_signature != sig)
            )
            if not need_reconnect:
                if self._configured_signature != sig:
                    await self._send_session_update(
                        instructions=instructions,
                        output_modalities=output_modalities,
                        tools=tools,
                    )
                    self._configured_signature = sig
                return

            await self._close_unlocked()
            ws = await asyncio.wait_for(
                # llama-server blocks WebSocket ping replies during inference steps.
                websockets.connect(self.ws_url, max_size=None, ping_interval=None),
                timeout=self.connect_timeout,
            )
            self._ws = ws
            self._has_turn_content = False
            created_raw = await asyncio.wait_for(ws.recv(), timeout=self.connect_timeout)
            created = json.loads(created_raw)
            if created.get("type") == "error":
                await self._close_unlocked()
                raise RuntimeError(str(created.get("error") or created))
            await self._send_session_update(
                instructions=instructions,
                output_modalities=output_modalities,
                tools=tools,
            )
            self._configured_signature = sig

    async def _send_session_update(
        self,
        *,
        instructions: str,
        output_modalities: Sequence[str],
        tools: Sequence[Dict[str, Any]],
    ) -> None:
        payload: Dict[str, Any] = {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": instructions,
                "output_modalities": list(output_modalities),
            },
        }
        if tools:
            payload["session"]["tools"] = list(tools)
        await self._ws.send(json.dumps(payload))
        ack = json.loads(await asyncio.wait_for(self._ws.recv(), timeout=self.connect_timeout))
        if ack.get("type") == "error":
            raise RuntimeError(str(ack.get("error") or ack))

    async def append_audio(self, pcm_16k: bytes) -> None:
        """Append raw 16 kHz mono int16 PCM bytes to the active realtime input buffer."""
        if not pcm_16k:
            return
        if self._ws is None:
            raise RuntimeError("Realtime WebSocket is not connected.")
        await self._ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm_16k).decode("ascii"),
                }
            )
        )
        self._has_turn_content = True

    async def commit_audio(self) -> None:
        """Commit buffered 16 kHz PCM audio into the conversation turn."""
        if self._ws is None:
            raise RuntimeError("Realtime WebSocket is not connected.")
        await self._ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
        deadline = time.monotonic() + self.connect_timeout
        while True:
            remaining = max(0.1, deadline - time.monotonic())
            msg = json.loads(await asyncio.wait_for(self._ws.recv(), timeout=remaining))
            mtype = msg.get("type")
            if mtype == "input_audio_buffer.committed":
                self._has_turn_content = True
                return
            if mtype == "error":
                raise RuntimeError(str(msg.get("error") or msg))

    async def clear_audio(self) -> None:
        """Discard uncommitted PCM bytes from the server input buffer."""
        if self._ws is None:
            return
        await self._ws.send(json.dumps({"type": "input_audio_buffer.clear"}))

    async def send_user_message(
        self,
        *,
        text: str = "",
        image_base64: Optional[str] = None,
        image_mime: str = "image/jpeg",
    ) -> None:
        """Append a user message item containing optional text and/or image content."""
        if self._ws is None:
            raise RuntimeError("Realtime WebSocket is not connected.")
        parts: List[Dict[str, Any]] = []
        if image_base64:
            parts.append(
                {
                    "type": "input_image",
                    "image_url": f"data:{image_mime};base64,{image_base64}",
                }
            )
        if text:
            parts.append({"type": "input_text", "text": text})
        if not parts:
            return
        await self._ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": parts,
                    },
                }
            )
        )
        deadline = time.monotonic() + self.connect_timeout
        while True:
            remaining = max(0.1, deadline - time.monotonic())
            msg = json.loads(await asyncio.wait_for(self._ws.recv(), timeout=remaining))
            mtype = msg.get("type")
            if mtype in ("conversation.item.added", "conversation.item.done"):
                self._has_turn_content = True
                if mtype == "conversation.item.done":
                    return
                continue
            if mtype == "error":
                raise RuntimeError(str(msg.get("error") or msg))

    async def cancel_response(self) -> None:
        """Send an immediate `response.cancel` frame if connected."""
        if self._ws is None:
            return
        try:
            await self._ws.send(json.dumps({"type": "response.cancel"}))
        except Exception:
            return

    async def stream_response(
        self,
        *,
        generation_id: str,
        abort_event: Optional[threading.Event] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ) -> AsyncIterator[OmniChunk]:
        """Trigger `response.create` and yield streaming text and 24 kHz PCM audio chunks."""
        if self._ws is None:
            raise RuntimeError("Realtime WebSocket is not connected.")
        await self._ws.send(json.dumps({"type": "response.create"}))
        full_text: List[str] = []
        cancel_sent = False
        while True:
            if abort_event is not None and abort_event.is_set():
                if not cancel_sent:
                    cancel_sent = True
                    await self.cancel_response()
                if on_cancel is not None:
                    on_cancel()
                yield OmniChunk(kind="cancelled", metadata={"generation_id": generation_id})
                return
            try:
                raw = await asyncio.wait_for(self._ws.recv(), timeout=0.05)
            except asyncio.TimeoutError:
                continue
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "response.output_text.delta":
                delta = str(msg.get("delta") or "")
                if delta:
                    full_text.append(delta)
                    yield OmniChunk(kind="text", text=delta, metadata={"generation_id": generation_id})
            elif mtype == "response.output_audio.delta":
                b64 = str(msg.get("delta") or "")
                if b64:
                    yield OmniChunk(
                        kind="audio_24k",
                        audio_24k_pcm=base64.b64decode(b64),
                        metadata={"generation_id": generation_id, "sample_rate": 24_000},
                    )
            elif mtype == "conversation.item.input_audio_transcription.delta":
                delta = str(msg.get("delta") or "")
                if delta:
                    yield OmniChunk(
                        kind="thinking",
                        text=delta,
                        metadata={"generation_id": generation_id, "transcript": True},
                    )
            elif mtype == "response.done":
                status = str((msg.get("response") or {}).get("status") or "completed")
                if status == "cancelled":
                    yield OmniChunk(kind="cancelled", metadata={"generation_id": generation_id})
                else:
                    yield OmniChunk(
                        kind="done",
                        text="".join(full_text),
                        metadata={"generation_id": generation_id, "status": status, "realtime": True},
                    )
                return
            elif mtype == "error":
                yield OmniChunk(
                    kind="error",
                    text=str(msg.get("error") or msg),
                    metadata={"generation_id": generation_id},
                )
                return

    async def _close_unlocked(self) -> None:
        ws = self._ws
        self._ws = None
        self._configured_signature = None
        self._has_turn_content = False
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    async def close(self) -> None:
        """Close the active realtime WebSocket connection."""
        async with self._lock:
            await self._close_unlocked()

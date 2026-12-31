"""Deterministic tests for LlamaRealtimeClient and LlamaServerOmniAdapter `/v1/realtime` routing."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from types import SimpleNamespace
from typing import Any, List

import websockets

from friday_bridge.omni_adapter import LlamaServerOmniAdapter, SessionConfig, TurnInputs
from friday_bridge.realtime_client import LlamaRealtimeClient, http_to_ws_realtime_url


def test_http_to_ws_realtime_url() -> None:
    assert http_to_ws_realtime_url("http://127.0.0.1:18089") == "ws://127.0.0.1:18089/v1/realtime"
    assert http_to_ws_realtime_url("https://localhost:8443/") == "wss://localhost:8443/v1/realtime"
    assert http_to_ws_realtime_url("http://127.0.0.1:18089/v1/realtime") == "ws://127.0.0.1:18089/v1/realtime"


def test_realtime_client_streams_text_and_24k_audio_and_commits() -> None:
    seen_events: List[str] = []
    audio_out = b"\x01\x02" * 240

    async def _handler(ws: Any) -> None:
        await ws.send(json.dumps({"type": "session.created", "session": {"type": "realtime"}}))
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            seen_events.append(str(mtype))
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                await ws.send(json.dumps({"type": "input_audio_buffer.committed"}))
            elif mtype == "conversation.item.create":
                await ws.send(json.dumps({"type": "conversation.item.added"}))
                await ws.send(json.dumps({"type": "conversation.item.done"}))
            elif mtype == "response.create":
                await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "Hi "}))
                await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "there"}))
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio.delta",
                            "delta": base64.b64encode(audio_out).decode("ascii"),
                        }
                    )
                )
                await ws.send(json.dumps({"type": "response.done", "response": {"status": "completed"}}))

    async def _run() -> None:
        async with websockets.serve(_handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            url = f"http://127.0.0.1:{port}"
            client = LlamaRealtimeClient(url)
            await client.ensure_connected(instructions="Be brief.", output_modalities=["text", "audio"])
            await client.append_audio(b"\x00\x00" * 1600)
            await client.commit_audio()
            await client.send_user_message(text="Say hi")
            chunks = [c async for c in client.stream_response(generation_id="gen-1")]
            await client.close()

            assert [c.text for c in chunks if c.kind == "text"] == ["Hi ", "there"]
            assert [c.audio_24k_pcm for c in chunks if c.kind == "audio_24k"] == [audio_out]
            assert chunks[-1].kind == "done"
            assert chunks[-1].text == "Hi there"
            assert seen_events == [
                "session.update",
                "input_audio_buffer.append",
                "input_audio_buffer.commit",
                "conversation.item.create",
                "response.create",
            ]

    asyncio.run(_run())


def test_realtime_adapter_routes_voice_turns_and_cancels() -> None:
    audio_out = b"\x05\x06" * 120
    cancelled_seen = False

    async def _handler(ws: Any) -> None:
        nonlocal cancelled_seen
        await ws.send(json.dumps({"type": "session.created", "session": {"type": "realtime"}}))
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "input_audio_buffer.commit":
                await ws.send(json.dumps({"type": "input_audio_buffer.committed"}))
            elif mtype == "response.create":
                await ws.send(
                    json.dumps(
                        {
                            "type": "response.output_audio.delta",
                            "delta": base64.b64encode(audio_out).decode("ascii"),
                        }
                    )
                )
                await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "ok"}))
                await ws.send(json.dumps({"type": "response.done", "response": {"status": "completed"}}))
            elif mtype == "response.cancel":
                cancelled_seen = True

    async def _run() -> None:
        async with websockets.serve(_handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            fake_conn = SimpleNamespace(
                _engine=SimpleNamespace(use_server=True, server_url=f"http://127.0.0.1:{port}"),
                generate=lambda **_kw: (_ for _ in ()).throw(AssertionError("HTTP fallback should not run")),
                abort_active=lambda: None,
            )
            adapter = LlamaServerOmniAdapter(connector=fake_conn)
            sess = await adapter.open_session(SessionConfig(enable_speech_out=True))
            await adapter.append_audio(sess, b"\x00\x00" * 800)
            chunks = [c async for c in adapter.generate(sess, TurnInputs(request_speech_out=True))]
            assert any(c.kind == "audio_24k" and c.audio_24k_pcm == audio_out for c in chunks)
            assert chunks[-1].kind == "done" and chunks[-1].text == "ok"

            await adapter.cancel(sess)
            await asyncio.sleep(0.05)
            assert cancelled_seen is True
            await adapter.close(sess)

    asyncio.run(_run())


def test_realtime_client_abort_event_sends_cancel() -> None:
    cancel_sent = False

    async def _handler(ws: Any) -> None:
        nonlocal cancel_sent
        await ws.send(json.dumps({"type": "session.created", "session": {"type": "realtime"}}))
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "session.update":
                await ws.send(json.dumps({"type": "session.updated", "session": msg["session"]}))
            elif mtype == "response.create":
                continue
            elif mtype == "response.cancel":
                cancel_sent = True

    async def _run() -> None:
        async with websockets.serve(_handler, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            client = LlamaRealtimeClient(f"http://127.0.0.1:{port}")
            await client.ensure_connected(output_modalities=["text"])
            ev = threading.Event()
            ev.set()
            chunks = [c async for c in client.stream_response(generation_id="gen-c", abort_event=ev)]
            await asyncio.sleep(0.05)
            await client.close()
            assert len(chunks) == 1 and chunks[0].kind == "cancelled"
            assert cancel_sent is True

    asyncio.run(_run())

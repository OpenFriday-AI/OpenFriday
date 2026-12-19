"""OmniAdapter implementations for end-to-end task completion benchmarks."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence

from friday_bridge.inference_connector import InferenceConnector
from friday_bridge.omni_adapter import (
    CapabilityMatrix,
    OmniAdapter,
    OmniChunk,
    OmniSession,
    SessionConfig,
    TurnInputs,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def default_llama_server_binary(root: Path) -> Optional[Path]:
    exe = "llama-server" + (".exe" if sys.platform == "win32" else "")
    bundled = root / "lfm3_inference_engines" / "bin" / exe
    if bundled.is_file():
        return bundled
    found = shutil.which(exe)
    return Path(found) if found else None


class ScriptedOmniAdapter(OmniAdapter):
    """Deterministic adapter used for oracle and no-op grader self-tests."""

    def __init__(self, responses: Sequence[str], *, name: str = "scripted") -> None:
        self._responses = list(responses)
        self._name = name
        self._index = 0
        self.calls: List[TurnInputs] = []

    async def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            backend_name=self._name,
            available=True,
            text=True,
            streaming_text=True,
            cancel_supported=True,
            cache_reset_supported=True,
        )

    async def open_session(self, context: SessionConfig) -> OmniSession:
        return OmniSession(
            session_id=f"{self._name}-{context.session_id}",
            backend_name=self._name,
            config=context,
        )

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        return None

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        self.calls.append(inputs)
        if self._index < len(self._responses):
            reply = self._responses[self._index]
            self._index += 1
        else:
            reply = "Done."
        yield OmniChunk(
            kind="text",
            text=reply,
            metadata={"prompt_tokens": 0, "output_tokens": 0},
        )
        yield OmniChunk(kind="done")

    async def cancel(self, session: OmniSession) -> None:
        return None

    async def close(self, session: OmniSession) -> None:
        return None


class DynamicOracleAdapter(OmniAdapter):
    """Oracle adapter whose next reply can inspect live fixture state (e.g. GUI bboxes)."""

    def __init__(self, next_reply_fn: Callable[[int, TurnInputs], str]) -> None:
        self._next_reply_fn = next_reply_fn
        self._index = 0

    async def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            backend_name="oracle_dynamic",
            available=True,
            text=True,
            streaming_text=True,
            cancel_supported=True,
            cache_reset_supported=True,
        )

    async def open_session(self, context: SessionConfig) -> OmniSession:
        return OmniSession(
            session_id=f"oracle-{context.session_id}",
            backend_name="oracle_dynamic",
            config=context,
        )

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        return None

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        reply = self._next_reply_fn(self._index, inputs)
        self._index += 1
        yield OmniChunk(
            kind="text",
            text=reply,
            metadata={"prompt_tokens": 0, "output_tokens": 0},
        )
        yield OmniChunk(kind="done")

    async def cancel(self, session: OmniSession) -> None:
        return None

    async def close(self, session: OmniSession) -> None:
        return None


class LlamaServerManager:
    """Lifecycle wrapper around a local `llama-server` process."""

    def __init__(
        self,
        *,
        binary: Path,
        model: Path,
        mmproj: Optional[Path] = None,
        threads: int = 4,
        ctx_size: int = 8192,
        port: Optional[int] = None,
        startup_timeout_s: float = 90.0,
    ) -> None:
        self.binary = Path(binary).resolve()
        self.model = Path(model).resolve()
        if mmproj is not None:
            self.mmproj: Optional[Path] = Path(mmproj).resolve()
        else:
            candidate = self.model.parent / "mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
            self.mmproj = candidate.resolve() if candidate.is_file() else None
        self.threads = max(1, int(threads))
        self.ctx_size = max(1024, int(ctx_size))
        self.port = int(port) if port else _find_free_port()
        self.startup_timeout_s = float(startup_timeout_s)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> "LlamaServerManager":
        if not self.binary.is_file():
            raise FileNotFoundError(f"llama-server binary not found: {self.binary}")
        if not self.model.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model}")
        if os.environ.get("FRIDAY_HEADLESS") == "1" and os.environ.get("FRIDAY_BENCH_ALLOW_SERVER") != "1":
            raise RuntimeError("Refusing to launch llama-server while FRIDAY_HEADLESS=1.")

        cmd = [
            str(self.binary),
            "-m",
            str(self.model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-c",
            str(self.ctx_size),
            "-t",
            str(self.threads),
            "-np",
            "1",
            "--cache-reuse",
            "64",
            "--no-warmup",
        ]
        if self.mmproj is not None and self.mmproj.is_file():
            cmd.extend(["-mm", str(self.mmproj)])
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._wait_until_ready()
        return self

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        health_url = f"{self.base_url}/health"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                stderr_tail = ""
                if self._proc.stderr is not None:
                    stderr_tail = self._proc.stderr.read()[-1000:]
                raise RuntimeError(f"llama-server exited early (code {self._proc.returncode}): {stderr_tail}")
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.25)
        self.stop()
        raise TimeoutError(f"llama-server did not become healthy within {self.startup_timeout_s:.0f}s.")

    def stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        self._proc = None

    def __enter__(self) -> "LlamaServerManager":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class LlamaServerOmniAdapter(OmniAdapter):
    """OmniAdapter talking to a local `llama-server` `/completion` endpoint with KV cache reuse."""

    def __init__(self, base_url: str, *, timeout_s: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._connector = InferenceConnector()
        self.image_provider: Optional[Callable[[], Optional[str]]] = None
        self.total_prompt_tokens = 0
        self.total_output_tokens = 0

    def reset_counters(self) -> None:
        self.total_prompt_tokens = 0
        self.total_output_tokens = 0

    async def capabilities(self) -> CapabilityMatrix:
        return CapabilityMatrix(
            backend_name="llama_server",
            available=True,
            text=True,
            streaming_text=False,
            cancel_supported=True,
            cache_reset_supported=True,
            max_context_tokens=8192,
        )

    async def open_session(self, context: SessionConfig) -> OmniSession:
        return OmniSession(
            session_id=f"srv-{context.session_id}",
            backend_name="llama_server",
            config=context,
        )

    async def append_audio(self, session: OmniSession, pcm_16k: bytes) -> None:
        return None

    def _complete_sync(self, inputs: TurnInputs) -> Dict[str, Any]:
        image_b64 = inputs.image_base64
        if not image_b64 and self.image_provider is not None:
            image_b64 = self.image_provider()

        if image_b64:
            # Modern llama-server (libmtmd) consumes multimodal images via /v1/chat/completions.
            content_parts: List[Dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                {"type": "text", "text": inputs.text or "Continue the task based on the current screen."},
            ]
            messages: List[Dict[str, Any]] = []
            if inputs.system_prompt:
                messages.append({"role": "system", "content": inputs.system_prompt})
            messages.append({"role": "user", "content": content_parts})
            payload: Dict[str, Any] = {
                "messages": messages,
                "max_tokens": max(16, int(inputs.max_new_tokens or 256)),
                "temperature": float(inputs.temperature),
                "seed": 42,
                "cache_prompt": True,
                "reasoning_budget": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "stop": ["<|im_end|>", "<|endoftext|>"],
            }
            if inputs.grammar:
                payload["grammar"] = inputs.grammar
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or [{}]
            message = choices[0].get("message") or {}
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            return {
                "content": message.get("content") or "",
                "tokens_evaluated": usage.get("prompt_tokens") or timings.get("prompt_n") or 0,
                "tokens_predicted": usage.get("completion_tokens") or timings.get("predicted_n") or 0,
                "timings": timings,
            }

        prompt = self._connector._build_chatml_prompt(inputs.text, inputs.system_prompt)
        payload = {
            "prompt": prompt,
            "n_predict": max(16, int(inputs.max_new_tokens or 256)),
            "temperature": float(inputs.temperature),
            "seed": 42,
            "cache_prompt": True,
            "stop": ["<|im_end|>", "<|endoftext|>"],
        }
        if inputs.grammar:
            payload["grammar"] = inputs.grammar
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def generate(
        self,
        session: OmniSession,
        inputs: TurnInputs,
        mode: str = "interactive",
        loop_depth: int = 1,
    ) -> AsyncIterator[OmniChunk]:
        data = await asyncio.to_thread(self._complete_sync, inputs)
        text = str(data.get("content") or "").strip()
        timings = data.get("timings") or {}
        prompt_tok = int(data.get("tokens_evaluated") or timings.get("prompt_n") or 0)
        output_tok = int(data.get("tokens_predicted") or timings.get("predicted_n") or 0)
        self.total_prompt_tokens += prompt_tok
        self.total_output_tokens += output_tok
        yield OmniChunk(
            kind="text",
            text=text,
            metadata={
                "prompt_tokens": prompt_tok,
                "output_tokens": output_tok,
                "timings": timings,
            },
        )
        yield OmniChunk(kind="done")

    async def cancel(self, session: OmniSession) -> None:
        return None

    async def close(self, session: OmniSession) -> None:
        return None

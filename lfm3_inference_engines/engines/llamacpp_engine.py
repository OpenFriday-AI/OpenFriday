#!/usr/bin/env python3
"""
llama.cpp / GGML Inference Engine for LiquidAI LFM3-Omni-2B
============================================================
Supports:
1. GGUF format model weights (e.g., LiquidAI/LFM3-Omni-2B-GGUF, Q4_K_M, BF16).
2. Dual backends:
   - python bindings: `llama-cpp-python` (Vulkan / Metal / OpenBLAS / AVX)
   - system binaries: `llama-server` / `llama-cli` / `llama-completion` / `llama-mtmd-cli`
   - clean fallback & mock mode for dry-run verification
3. Hardware execution targets:
   - GPU offloading (`n_gpu_layers > 0`) via Vulkan / Metal / CUDA
   - CPU acceleration (`n_gpu_layers == 0`) via AVX2 / AVX-VNNI / NEON
4. Generation and Benchmarking with tokens/sec breakdown (prefill TPS, decode TPS, latency).
"""

import os
import sys
import time
import math
import re
import json
import shutil
import logging
import argparse
import subprocess
import threading
import http.client
import urllib.parse
import urllib.request
import urllib.error
from typing import Dict, Any, List, Optional, Callable, Generator

logger = logging.getLogger("LlamaCppEngine")

LOCAL_BIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "bin"))
DEFAULT_SERVER_PORT = 18089


def _candidate_bin_dirs() -> List[str]:
    dirs = [LOCAL_BIN_DIR]
    try:
        from friday_harness.paths import candidate_llama_bin_dirs

        for cand in candidate_llama_bin_dirs():
            s = str(cand)
            if s not in dirs:
                dirs.append(s)
    except Exception:
        pass
    return dirs


def _get_llama_env() -> Dict[str, str]:
    """Return environment dictionary with local llama.cpp shared libraries on LD_LIBRARY_PATH."""
    env = os.environ.copy()
    existing = [d for d in _candidate_bin_dirs() if os.path.isdir(d)]
    if existing:
        ld_path = env.get("LD_LIBRARY_PATH", "")
        parts = existing + ([ld_path] if ld_path else [])
        env["LD_LIBRARY_PATH"] = os.pathsep.join(parts)
    return env


# ---------------------------------------------------------------------------
# Hardware & Environment Probing
# ---------------------------------------------------------------------------

def check_cpu_features() -> Dict[str, bool]:
    """Detect AVX2 and AVX-VNNI CPU acceleration support."""
    flags = {"avx2": False, "avx_vnni": False, "fma": False}
    try:
        with open("/proc/cpuinfo", "r") as f:
            content = f.read()
            for line in content.splitlines():
                if line.startswith("flags"):
                    cpu_flags = set(line.split(":")[1].split())
                    flags["avx2"] = "avx2" in cpu_flags
                    flags["avx_vnni"] = "avx_vnni" in cpu_flags
                    flags["fma"] = "fma" in cpu_flags
                    break
    except Exception as e:
        logger.debug(f"Failed to read /proc/cpuinfo: {e}")
    return flags


def check_vulkan_devices() -> List[str]:
    """Detect available Vulkan devices (e.g. Intel Arc Graphics Xe-LPG)."""
    devices = []
    try:
        res = subprocess.run(
            ["vulkaninfo", "--summary"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                if "deviceName" in line:
                    parts = line.split("=")
                    if len(parts) > 1:
                        devices.append(parts[1].strip())
    except FileNotFoundError:
        pass
    except Exception as e:
        logger.debug(f"vulkaninfo check error: {e}")
    return devices


def find_llama_cli_binary() -> Optional[str]:
    """Search for llama-completion / llama-cli binary in local/user bin/, system PATH, and common dirs."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    candidates: List[str] = []
    for bdir in _candidate_bin_dirs():
        candidates.append(os.path.join(bdir, f"llama-completion{exe_suffix}"))
        candidates.append(os.path.join(bdir, f"llama-cli{exe_suffix}"))
    candidates.extend([
        "llama-completion",
        "llama-cli",
        "llama-run",
        "llama.cpp",
        "main",
        "/usr/bin/llama-cli",
        "/usr/local/bin/llama-cli",
        "/opt/llama.cpp/llama-cli",
        "/opt/llama-cpp/bin/llama-cli",
    ])
    for cand in candidates:
        path = (cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None) or shutil.which(cand)
        if path:
            return os.path.abspath(path)
    return None


def find_llama_server_binary() -> Optional[str]:
    """Search for llama-server binary in local/user bin/ or system PATH."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    candidates: List[str] = [os.path.join(bdir, f"llama-server{exe_suffix}") for bdir in _candidate_bin_dirs()]
    candidates.extend([
        "llama-server",
        "/usr/bin/llama-server",
        "/usr/local/bin/llama-server",
    ])
    for cand in candidates:
        path = (cand if os.path.isfile(cand) and os.access(cand, os.X_OK) else None) or shutil.which(cand)
        if path:
            return os.path.abspath(path)
    return None


def is_llama_cpp_python_available() -> bool:
    """Check if llama_cpp Python package can be imported."""
    try:
        import llama_cpp
        return True
    except ImportError:
        return False


def resolve_gguf_model(
    model_path_or_repo: str,
    hf_filename: str = "LFM3-Omni-2B-Q4_K_M.gguf",
    cache_dir: Optional[str] = None
) -> str:
    """
    Resolve model path:
    1. Local file path directly pointing to a .gguf file.
    2. Local directory containing .gguf files (excluding mmproj*, preferring Q4_K_M).
    3. HuggingFace repo identifier (e.g. 'LiquidAI/LFM3-Omni-2B-GGUF').
    """
    # 1. Local path exists
    if os.path.exists(model_path_or_repo):
        if os.path.isfile(model_path_or_repo):
            return os.path.abspath(model_path_or_repo)
        elif os.path.isdir(model_path_or_repo):
            # Check for specific filename first
            candidate = os.path.join(model_path_or_repo, hf_filename)
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
            # Find any non-mmproj .gguf files
            ggufs = [
                os.path.join(model_path_or_repo, f)
                for f in os.listdir(model_path_or_repo)
                if f.endswith(".gguf") and "mmproj" not in f.lower()
            ]
            if ggufs:
                # Prefer Q4_K_M if available
                q4_preferred = [g for g in ggufs if "q4_k_m" in g.lower()]
                selected = q4_preferred[0] if q4_preferred else ggufs[0]
                return os.path.abspath(selected)
            raise FileNotFoundError(
                f"Directory '{model_path_or_repo}' does not contain any .gguf model files."
            )

    # 2. Treat as Hugging Face repository (e.g. 'LiquidAI/LFM3-Omni-2B-GGUF')
    repo_id = model_path_or_repo
    target_file = hf_filename
    if ":" in repo_id:
        repo_id, target_file = repo_id.split(":", 1)

    logger.info(f"Attempting Hugging Face download for repo='{repo_id}', file='{target_file}'...")
    try:
        from huggingface_hub import hf_hub_download
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=target_file,
            cache_dir=cache_dir
        )
        logger.info(f"Successfully resolved model from HF Hub: {downloaded_path}")
        return downloaded_path
    except ImportError:
        logger.warning("huggingface_hub library not found. Checking local Hugging Face cache...")
    except Exception as e:
        logger.warning(f"Hugging Face download failed ({e}). Checking local cache...")

    # Check local Hugging Face hub cache directory directly
    user_hf_cache = os.path.expanduser("~/.cache/huggingface/hub")
    repo_dir_name = f"models--{repo_id.replace('/', '--')}"
    repo_cache_path = os.path.join(user_hf_cache, repo_dir_name)

    if os.path.exists(repo_cache_path):
        for root, _, files in os.walk(repo_cache_path):
            for file in files:
                if file == target_file or (file.endswith(".gguf") and target_file in file):
                    return os.path.abspath(os.path.join(root, file))

    raise FileNotFoundError(
        f"GGUF model could not be found or downloaded for '{model_path_or_repo}' (file: '{target_file}').\n"
        f"Ensure network connectivity or download the file manually to a local directory."
    )


def extract_precision_tag(model_path: str) -> str:
    """Extract quantization precision (e.g. Q4_K_M, Q8_0, F16) from model filename."""
    basename = os.path.basename(model_path).upper()
    match = re.search(
        r"(Q[0-9]+_[A-Z0-9_]+|F16|F32|BF16|IQ[0-9]+_[A-Z0-9]+|Q[0-9]+_0|Q[0-9]+_1)",
        basename
    )
    if match:
        return match.group(1)
    if "Q4_K" in basename:
        return "Q4_K_M"
    if "Q8_0" in basename:
        return "Q8_0"
    return "GGUF"


# ---------------------------------------------------------------------------
# LlamaCppInferenceEngine
# ---------------------------------------------------------------------------

class LlamaCppInferenceEngine:
    """
    Unified Inference Engine for llama.cpp / GGML.
    
    Supports:
    - GPU offloading via Vulkan for Intel Arc Graphics Xe-LPG (`n_gpu_layers > 0`).
    - CPU execution utilizing AVX2 / AVX-VNNI instructions (`n_gpu_layers == 0`).
    - Python API (`llama-cpp-python`) or CLI Subprocess (`llama-cli`).
    - Mock/dry-run fallback mode for tests.
    """

    def __init__(self, backend: str = "auto", dry_run: bool = False):
        """
        Parameters:
        - backend: 'auto', 'python', 'cli', or 'mock'
        - dry_run: if True, simulate inference metrics if binaries/models are absent
        """
        self.requested_backend = backend.lower()
        self.dry_run = dry_run
        self.active_backend: Optional[str] = None
        self.model_path: Optional[str] = None
        self.precision: str = "Unknown"
        self.n_gpu_layers: int = 99
        self.n_threads: int = 8
        self.device_name: str = "Unknown"
        self.model = None  # Holds Python llama_cpp.Llama instance if used
        self.llama_bin: Optional[str] = None
        self.server_bin: Optional[str] = None
        self.server_url: str = f"http://127.0.0.1:{DEFAULT_SERVER_PORT}"
        self.use_server: bool = True
        env_ctx = os.environ.get("OPENFRIDAY_CTX_SIZE", "").strip()
        try:
            parsed_ctx = int(env_ctx) if env_ctx else 8192
        except ValueError:
            parsed_ctx = 8192
        self.ctx_size: int = max(2048, min(32768, parsed_ctx))
        self.mmproj_path: Optional[str] = None
        self._inference_lock = threading.RLock()
        self._active_resp: Any = None
        self._active_resp_lock = threading.Lock()
        self._active_proc: Any = None
        self._http_conn: Optional[http.client.HTTPConnection] = None

        self._initialize_backend()

    def _reset_http_conn(self, expected_conn: Optional[http.client.HTTPConnection] = None) -> None:
        with self._active_resp_lock:
            conn = self._http_conn
            if expected_conn is not None and conn is not expected_conn:
                conn = expected_conn
            else:
                self._http_conn = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _open_sse_post(
        self,
        path: str,
        body_bytes: bytes,
        timeout: float = 45.0,
        abort_event: Optional[Any] = None,
    ) -> Any:
        """POST JSON over a persistent keep-alive HTTP/1.1 connection to llama-server.

        Uses local connection references under `_active_resp_lock` so concurrent
        `abort_active_request()` calls never cause `AttributeError: 'NoneType'`.
        Transparently reconnects once if the previous keep-alive socket was closed
        by the server, unless `abort_event` was tripped.
        """
        parsed = urllib.parse.urlparse(self.server_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or DEFAULT_SERVER_PORT
        headers = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
            "Connection": "keep-alive",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            if abort_event is not None and abort_event.is_set():
                raise OSError("Request aborted before connect.")
            conn: Optional[http.client.HTTPConnection] = None
            stale_conn: Optional[http.client.HTTPConnection] = None
            try:
                with self._active_resp_lock:
                    cur = self._http_conn
                    if cur is None or cur.host != host or cur.port != port:
                        stale_conn = cur
                        conn = http.client.HTTPConnection(host, port, timeout=timeout)
                        self._http_conn = conn
                    else:
                        conn = cur
                if stale_conn is not None:
                    try:
                        stale_conn.close()
                    except Exception:
                        pass
                if abort_event is not None and abort_event.is_set():
                    self._reset_http_conn(conn)
                    raise OSError("Request aborted before send.")
                conn.request("POST", path, body=body_bytes, headers=headers)
                if abort_event is not None and abort_event.is_set():
                    self._reset_http_conn(conn)
                    raise OSError("Request aborted before response.")
                resp = conn.getresponse()
                if resp.status >= 400:
                    err_body = resp.read().decode("utf-8", errors="replace")[:300]
                    resp.close()
                    raise RuntimeError(f"llama-server HTTP {resp.status}: {err_body}")
                return resp
            except (http.client.HTTPException, OSError, AttributeError) as exc:
                last_exc = exc
                self._reset_http_conn(conn)
                if attempt == 1 or (abort_event is not None and abort_event.is_set()):
                    raise
        raise last_exc or RuntimeError("Failed to connect to llama-server.")

    def abort_active_request(self) -> None:
        """Immediately close any live llama-server SSE stream or kill active CLI subprocess."""
        with self._active_resp_lock:
            resp = self._active_resp
            self._active_resp = None
            conn = self._http_conn
            self._http_conn = None
            proc = self._active_proc
            self._active_proc = None
        if conn is not None:
            sock = getattr(conn, "sock", None)
            if sock is not None:
                try:
                    sock.shutdown(2)
                except OSError:
                    pass
            try:
                conn.close()
            except Exception:
                pass
        if resp is not None:
            try:
                # Close underlying socket first so blocked readline() wakes immediately.
                raw_sock = getattr(getattr(resp, "fp", None), "raw", None)
                if raw_sock is not None and hasattr(raw_sock, "_sock") and raw_sock._sock is not None:
                    try:
                        raw_sock._sock.shutdown(2)
                    except OSError:
                        pass
                resp.close()
            except Exception:
                pass
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
            except Exception:
                pass

    def _initialize_backend(self):
        """Determine and initialize the execution backend."""
        cli_bin = find_llama_cli_binary()
        server_bin = find_llama_server_binary()
        has_python = is_llama_cpp_python_available()

        if self.requested_backend == "mock" or self.dry_run:
            self.active_backend = "mock"
            logger.info("Using 'mock' backend (dry-run / simulation mode).")
            return

        if self.requested_backend == "python":
            if not has_python:
                raise RuntimeError(
                    "Explicit backend 'python' requested, but 'llama-cpp-python' is not installed.\n"
                    "Install via: pip install llama-cpp-python"
                )
            self.active_backend = "python"
        elif self.requested_backend == "cli":
            if not cli_bin and not server_bin:
                raise RuntimeError(
                    "Explicit backend 'cli' requested, but 'llama-cli' or 'llama-server' binary was not found in PATH."
                )
            self.active_backend = "cli"
            self.llama_bin = cli_bin or server_bin
            self.server_bin = server_bin
        else:  # 'auto'
            if has_python:
                self.active_backend = "python"
                logger.info("Auto-detected backend: 'llama-cpp-python'")
            elif cli_bin or server_bin:
                self.active_backend = "cli"
                self.llama_bin = cli_bin or server_bin
                self.server_bin = server_bin
                logger.info(f"Auto-detected backend: llama.cpp binary at {self.llama_bin}")
            else:
                if self.dry_run:
                    self.active_backend = "mock"
                    logger.warning("No backend found; falling back to 'mock' mode because dry_run=True.")
                else:
                    self.active_backend = None

    def _is_server_healthy(self) -> bool:
        """Check if persistent llama-server is running and healthy."""
        try:
            req = urllib.request.Request(f"{self.server_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("status") == "ok"
        except Exception:
            pass
        return False

    def _ensure_server_running(self) -> bool:
        """Ensure persistent llama-server is running with the loaded GGUF model in VRAM."""
        if not self.use_server or not self.server_bin or not self.model_path:
            return False
        if self._is_server_healthy():
            return True

        cmd = [
            self.server_bin,
            "-m", str(self.model_path),
            "-c", str(self.ctx_size),
            "-np", "1",
            "-ngl", str(self.n_gpu_layers),
            "-t", str(self.n_threads),
            "--port", str(DEFAULT_SERVER_PORT),
            "--host", "127.0.0.1",
            "--cache-reuse", "256",
        ]
        if self.mmproj_path and os.path.isfile(self.mmproj_path):
            cmd.extend(["--mmproj", str(self.mmproj_path), "--mmproj-offload"])
        elif self.model_path:
            model_dir = os.path.dirname(os.path.abspath(self.model_path))
            if os.path.isdir(model_dir):
                for cand in os.listdir(model_dir):
                    if cand.startswith("mmproj") and cand.endswith(".gguf"):
                        cand_path = os.path.join(model_dir, cand)
                        self.mmproj_path = cand_path
                        cmd.extend(["--mmproj", cand_path, "--mmproj-offload"])
                        break
        logger.info(f"Starting persistent llama-server on {self.server_url} (Vulkan ngl={self.n_gpu_layers}, ctx={self.ctx_size}, mmproj={self.mmproj_path})...")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=_get_llama_env(),
                start_new_session=True,
            )
            for _ in range(55):
                time.sleep(0.15)
                if self._is_server_healthy():
                    logger.info(f"Persistent llama-server ready at {self.server_url}.")
                    return True
                if proc.poll() is not None:
                    break
        except Exception as e:
            logger.warning(f"Could not start persistent llama-server: {e}")
        self.use_server = False
        return False

    @classmethod
    def check_environment(cls) -> Dict[str, Any]:
        """Probes the host environment and returns runtime readiness."""
        cli_bin = find_llama_cli_binary()
        has_python = is_llama_cpp_python_available()
        cpu_features = check_cpu_features()
        vulkan_devices = check_vulkan_devices()

        return {
            "llama_cli_binary": cli_bin,
            "llama_cpp_python_installed": has_python,
            "cpu_avx2": cpu_features.get("avx2", False),
            "cpu_avx_vnni": cpu_features.get("avx_vnni", False),
            "vulkan_devices": vulkan_devices,
            "ready": bool(cli_bin or has_python)
        }

    def _ensure_backend_available(self):
        """Raises a clear, actionable exception if neither backend is available."""
        if self.active_backend is not None:
            return

        env_status = self.check_environment()
        err_msg = [
            "\n" + "=" * 70,
            "ERROR: Neither 'llama-cpp-python' nor a 'llama.cpp' binary was found.",
            "=" * 70,
            "To enable llama.cpp / GGML inference on this machine, choose one:",
            "",
            "1. Install llama.cpp (e.g. `brew install llama.cpp`, your Linux package manager,",
            "   or place compiled binaries in `lfm3_inference_engines/bin/`).",
            "",
            "2. Install Python bindings with GPU/CPU support:",
            '   CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python',
            "   or for CPU-only execution:",
            "   pip install llama-cpp-python",
            "",
            f"Hardware Status: CPU AVX2={env_status['cpu_avx2']}, AVX-VNNI={env_status['cpu_avx_vnni']}, Vulkan={env_status['vulkan_devices']}",
            "=" * 70
        ]
        raise RuntimeError("\n".join(err_msg))

    def load(
        self,
        model_path: str,
        n_gpu_layers: int = 99,
        n_threads: Optional[int] = None,
        hf_filename: str = "LFM3-Omni-2B-Q4_K_M.gguf",
        mmproj_path: Optional[str] = None,
        **kwargs
    ) -> "LlamaCppInferenceEngine":
        """
        Load a GGUF format model (LiquidAI LFM3-Omni-2B).
        
        Parameters:
        - model_path: Local .gguf path, folder, or Hugging Face repo (e.g. 'LiquidAI/LFM3-Omni-2B-GGUF')
        - n_gpu_layers: GPU offload layers (99 = all layers to GPU; 0 = pure CPU)
        - n_threads: Number of CPU threads (defaults to optimal thread count)
        - hf_filename: GGUF filename if downloading from Hugging Face
        - mmproj_path: Optional multimodal projector GGUF (e.g. mmproj-LFM3-Omni-2B-Q4_K_M.gguf)
        """
        self.n_gpu_layers = n_gpu_layers
        self.mmproj_path = mmproj_path
        
        # Configure threads
        if n_threads is not None and n_threads > 0:
            self.n_threads = n_threads
        else:
            cpu_count = os.cpu_count() or 4
            # Cap default threads at 8 to limit hybrid-core context switching overhead
            self.n_threads = min(8, cpu_count)

        # Device identification
        if self.n_gpu_layers > 0:
            vulkan_devs = check_vulkan_devices()
            if vulkan_devs:
                self.device_name = f"{vulkan_devs[0]} (Vulkan)"
            elif sys.platform == "darwin":
                self.device_name = "GPU (Metal)"
            else:
                self.device_name = "GPU Offload"
        else:
            cpu_flags = check_cpu_features()
            features = []
            if cpu_flags.get("avx2"):
                features.append("AVX2")
            if cpu_flags.get("avx_vnni"):
                features.append("AVX-VNNI")
            feat_str = "/".join(features) if features else "Standard"
            self.device_name = f"CPU ({feat_str})"

        # Handle mock backend
        if self.active_backend == "mock":
            self.model_path = model_path
            self.precision = extract_precision_tag(hf_filename if "GGUF" in model_path else model_path)
            logger.info(f"[Mock] Loaded simulated GGUF model: {self.model_path} ({self.precision}) on {self.device_name}")
            return self

        # Check backend availability
        self._ensure_backend_available()

        # Resolve GGUF model path
        resolved_path = resolve_gguf_model(model_path, hf_filename=hf_filename)
        self.model_path = resolved_path
        self.precision = extract_precision_tag(resolved_path)

        logger.debug(f"Target Device   : {self.device_name}")
        logger.debug(f"Model Path      : {self.model_path}")
        logger.debug(f"Precision       : {self.precision}")
        logger.debug(f"GPU Layers (ngl): {self.n_gpu_layers}")
        logger.debug(f"CPU Threads     : {self.n_threads}")

        # Initialize python model if using python backend
        if self.active_backend == "python":
            import llama_cpp
            logger.info("Initializing llama_cpp.Llama model instance...")
            self.model = llama_cpp.Llama(
                model_path=self.model_path,
                n_gpu_layers=self.n_gpu_layers,
                n_threads=self.n_threads,
                verbose=False,
                logits_all=False,
                **kwargs
            )
            logger.info("Model loaded successfully into llama-cpp-python.")
        elif self.active_backend == "cli":
            model_name = os.path.basename(str(self.model_path))
            logger.info(f"llama.cpp ready: {model_name} on {self.device_name} ({self.precision}, ngl={self.n_gpu_layers})")
            self._ensure_server_running()

        return self

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        on_token: Optional[Callable[[str], None]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        grammar: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Run inference generation for a given prompt.
        
        Returns a dictionary containing:
        - text: generated text
        - prompt_tokens: number of prompt tokens
        - completion_tokens: number of generated tokens
        - prefill_tokens_per_sec: prompt processing throughput (tokens/s)
        - decode_tokens_per_sec: token generation throughput (tokens/s)
        - total_latency_sec: total wall clock latency
        - device: target device used
        """
        with self._inference_lock:
            if self.active_backend == "mock":
                return self._generate_mock(prompt, max_new_tokens)
            elif self.active_backend == "python":
                return self._generate_python(
                    prompt,
                    max_new_tokens,
                    temperature,
                    top_p,
                    on_token=on_token,
                    **kwargs
                )
            elif self.active_backend == "cli":
                has_audio = bool(kwargs.get("audio_path"))
                abort_event = kwargs.get("abort_event")
                if not has_audio and self._ensure_server_running():
                    try:
                        return self._generate_server(
                            prompt,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            on_token=on_token,
                            json_schema=json_schema,
                            grammar=grammar,
                            **kwargs
                        )
                    except Exception as e:
                        # Never spawn a cold CLI subprocess when the request was cancelled/aborted!
                        if abort_event is not None and abort_event.is_set():
                            logger.info("llama-server request aborted cleanly (%s); skipping CLI fallback.", e)
                            return {
                                "text": "",
                                "prompt": prompt,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "total_tokens": 0,
                                "usage": {},
                                "device": self.device_name,
                                "precision": self.precision,
                                "backend": "llama-server (GPU)" if self.n_gpu_layers > 0 else "llama-server (CPU)",
                                "n_gpu_layers": self.n_gpu_layers,
                                "streamed": True,
                                "aborted": True,
                            }
                        logger.warning(f"llama-server request failed ({e}), falling back to CLI subprocess...")
                if abort_event is not None and abort_event.is_set():
                    return {
                        "text": "",
                        "prompt": prompt,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "usage": {},
                        "device": self.device_name,
                        "precision": self.precision,
                        "backend": "llama-server (GPU)" if self.n_gpu_layers > 0 else "llama-server (CPU)",
                        "n_gpu_layers": self.n_gpu_layers,
                        "streamed": True,
                        "aborted": True,
                    }
                return self._generate_cli(prompt, max_new_tokens, temperature, top_p, on_token=on_token, **kwargs)
            else:
                self._ensure_backend_available()
                return {}

    @staticmethod
    def _build_completion_payload(
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Optional[List[str]] = None,
        stream: bool = True,
        image_data: Optional[List[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        grammar: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build JSON request payload for llama-server /completion endpoint."""
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "id_slot": 0,
            "n_predict": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop": stop if stop is not None else ["<|im_end|>", "<|im_start|>"],
            "cache_prompt": True,
            "stream": stream,
        }
        if image_data is not None:
            payload["image_data"] = image_data
        if json_schema is not None:
            payload["json_schema"] = json_schema
        if grammar is not None:
            payload["grammar"] = grammar
        return payload

    @staticmethod
    def _build_chat_completions_payload(
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Optional[List[str]] = None,
        stream: bool = True,
        json_schema: Optional[Dict[str, Any]] = None,
        grammar: Optional[str] = None,
        cache_prompt: Optional[bool] = None,
        reasoning_budget: Optional[int] = None,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build JSON request payload for llama-server /v1/chat/completions endpoint."""
        payload: Dict[str, Any] = {
            "messages": messages,
            "id_slot": 0,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "cache_prompt": True if cache_prompt is None else bool(cache_prompt),
            "stream": stream,
        }
        if stop is not None:
            payload["stop"] = stop
        if reasoning_budget is not None:
            payload["reasoning_budget"] = int(reasoning_budget)
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = dict(chat_template_kwargs)
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_object",
                "schema": json_schema,
            }
        if grammar is not None:
            payload["grammar"] = grammar
        return payload

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 160,
        temperature: float = 0.2,
        top_p: float = 0.9,
        json_schema: Optional[Dict[str, Any]] = None,
        grammar: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """Yields tokens in real time from persistent llama-server SSE stream."""
        with self._inference_lock:
            if self.active_backend == "cli" and self._ensure_server_running():
                payload = self._build_completion_payload(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    stream=True,
                    json_schema=json_schema,
                    grammar=grammar,
                )
                req = urllib.request.Request(
                    f"{self.server_url}/completion",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        try:
                            chunk = json.loads(data_str)
                            tok = chunk.get("content", "")
                            if tok:
                                yield tok
                            if chunk.get("stop"):
                                break
                        except Exception:
                            pass
                return

            res = self.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                json_schema=json_schema,
                grammar=grammar,
            )
            for word in res.get("text", "").split(" "):
                yield word + " "

    def _generate_server_chat(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        on_token: Optional[Callable[[str], None]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        grammar: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Real-time SSE streaming inference against llama-server /v1/chat/completions."""
        with self._inference_lock:
            payload = self._build_chat_completions_payload(
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=kwargs.get("stop"),
                stream=True,
                json_schema=json_schema,
                grammar=grammar,
                cache_prompt=kwargs.get("cache_prompt"),
                reasoning_budget=kwargs.get("reasoning_budget"),
                chat_template_kwargs=kwargs.get("chat_template_kwargs"),
            )
            body_bytes = json.dumps(payload).encode("utf-8")
            t_start = time.perf_counter()
            first_token_time: Optional[float] = None
            chunks: List[str] = []
            timings: Dict[str, Any] = {}
            usage: Dict[str, Any] = {}
            abort_event = kwargs.get("abort_event")
            aborted = False

            resp = None
            try:
                resp = self._open_sse_post(
                    "/v1/chat/completions", body_bytes, timeout=45.0, abort_event=abort_event
                )
                with self._active_resp_lock:
                    self._active_resp = resp
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                else:
                    for raw_line in resp:
                        if abort_event is not None and abort_event.is_set():
                            aborted = True
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if chunk.get("timings"):
                            timings = chunk["timings"]
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            tok = delta.get("content") or ""
                            if tok:
                                if first_token_time is None:
                                    first_token_time = time.perf_counter()
                                chunks.append(tok)
                                if on_token:
                                    on_token(tok)
                            if choices[0].get("finish_reason") is not None:
                                break
            except (OSError, ValueError, AttributeError, http.client.HTTPException):
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                else:
                    raise
            finally:
                if resp is not None:
                    with self._active_resp_lock:
                        if self._active_resp is resp:
                            self._active_resp = None
                    try:
                        # Drain trailing bytes only when not aborted so keep-alive stays reusable.
                        if not aborted and not resp.isclosed():
                            resp.read()
                    except Exception:
                        self._reset_http_conn()
                    try:
                        resp.close()
                    except Exception:
                        self._reset_http_conn()
                if aborted:
                    self._reset_http_conn()

            t_end = time.perf_counter()
            wall_latency = max(t_end - t_start, 1e-6)
            full_text = "".join(chunks).strip()
            prompt_summary = "\n".join(str(m.get("content", "")) for m in messages)

            prompt_tokens = int(
                timings.get("prompt_n")
                or usage.get("prompt_tokens")
                or max(1, len(prompt_summary.split()))
            )
            completion_tokens = int(
                timings.get("predicted_n")
                or usage.get("completion_tokens")
                or max(1, len(chunks))
            )
            prefill_ms = float(timings.get("prompt_ms", 0.0) or ((first_token_time - t_start) * 1000.0 if first_token_time else 10.0))
            decode_ms = float(timings.get("predicted_ms", 0.0) or ((t_end - (first_token_time or t_start)) * 1000.0))
            prefill_tps = float(timings.get("prompt_per_second", 0.0) or (prompt_tokens / max(prefill_ms / 1000.0, 1e-6)))
            decode_tps = float(timings.get("predicted_per_second", 0.0) or (completion_tokens / max(decode_ms / 1000.0, 1e-6)))

            usage_payload: Dict[str, Any] = dict(usage) if isinstance(usage, dict) else {}
            usage_payload.setdefault("prompt_tokens", prompt_tokens)
            usage_payload.setdefault("completion_tokens", completion_tokens)
            usage_payload.setdefault("total_tokens", prompt_tokens + completion_tokens)
            if timings and "timings" not in usage_payload:
                usage_payload["timings"] = dict(timings)
            if timings.get("cache_n") is not None and "cache_n" not in usage_payload:
                usage_payload["cache_n"] = timings["cache_n"]
            usage_payload.setdefault("ttft_sec", round(prefill_ms / 1000.0, 4))
            usage_payload.setdefault("tokens_per_sec", round(decode_tps, 2))
            logger.info(
                "llama-server chat done: aborted=%s cache_n=%s prompt_n=%d prompt_ms=%.0f pred_n=%d pred_ms=%.0f wall_ms=%.0f",
                aborted,
                usage_payload.get("cache_n"),
                prompt_tokens,
                prefill_ms,
                completion_tokens,
                decode_ms,
                wall_latency * 1000.0,
            )

            return {
                "text": full_text,
                "prompt": prompt_summary,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "usage": usage_payload,
                "prefill_tokens_per_sec": round(prefill_tps, 2),
                "decode_tokens_per_sec": round(decode_tps, 2),
                "prefill_latency_sec": round(prefill_ms / 1000.0, 4),
                "decode_latency_sec": round(decode_ms / 1000.0, 4),
                "total_latency_sec": round(wall_latency, 4),
                "device": self.device_name,
                "precision": self.precision,
                "backend": "llama-server (GPU)" if self.n_gpu_layers > 0 else "llama-server (CPU)",
                "n_gpu_layers": self.n_gpu_layers,
                "streamed": True,
                "aborted": aborted,
            }

    def _generate_server(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        on_token: Optional[Callable[[str], None]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
        grammar: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Real-time SSE streaming inference against persistent llama-server."""
        messages = kwargs.pop("messages", None)
        if messages is not None:
            return self._generate_server_chat(
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                on_token=on_token,
                json_schema=json_schema,
                grammar=grammar,
                **kwargs
            )

        with self._inference_lock:
            effective_prompt = prompt
            image_path = kwargs.get("image_path")
            image_data: Optional[List[Dict[str, Any]]] = None
            if image_path and os.path.exists(image_path):
                import base64
                with open(image_path, "rb") as f:
                    b64_data = base64.b64encode(f.read()).decode("utf-8")
                image_data = [{"data": b64_data, "id": 10}]
                if "<|vision_start|><|image|><|vision_end|>" in effective_prompt:
                    effective_prompt = effective_prompt.replace(
                        "<|vision_start|><|image|><|vision_end|>", "[img-10]"
                    )
                elif "[img-" not in effective_prompt:
                    effective_prompt = f"[img-10]\n{effective_prompt}"

            payload = self._build_completion_payload(
                prompt=effective_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=kwargs.get("stop", ["<|im_end|>", "<|im_start|>"]),
                stream=True,
                image_data=image_data,
                json_schema=json_schema,
                grammar=grammar,
            )
            body_bytes = json.dumps(payload).encode("utf-8")
            t_start = time.perf_counter()
            first_token_time: Optional[float] = None
            chunks: List[str] = []
            timings: Dict[str, Any] = {}
            cache_n: Optional[int] = None
            abort_event = kwargs.get("abort_event")
            aborted = False

            resp = None
            try:
                resp = self._open_sse_post(
                    "/completion", body_bytes, timeout=45.0, abort_event=abort_event
                )
                with self._active_resp_lock:
                    self._active_resp = resp
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                else:
                    for raw_line in resp:
                        if abort_event is not None and abort_event.is_set():
                            aborted = True
                            break
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue
                        chunk = json.loads(data_str)
                        tok = chunk.get("content", "")
                        if tok:
                            if first_token_time is None:
                                first_token_time = time.perf_counter()
                            chunks.append(tok)
                            if on_token:
                                on_token(tok)
                        if chunk.get("stop"):
                            timings = chunk.get("timings", {}) or {}
                            raw_cache = chunk.get("cache_n")
                            if raw_cache is None and isinstance(timings, dict):
                                raw_cache = timings.get("cache_n")
                            if raw_cache is not None:
                                cache_n = int(raw_cache)
                            break
            except (OSError, ValueError, AttributeError, http.client.HTTPException):
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                else:
                    raise
            finally:
                if resp is not None:
                    with self._active_resp_lock:
                        if self._active_resp is resp:
                            self._active_resp = None
                    try:
                        # Drain trailing bytes only when not aborted so keep-alive stays reusable.
                        if not aborted and not resp.isclosed():
                            resp.read()
                    except Exception:
                        self._reset_http_conn()
                    try:
                        resp.close()
                    except Exception:
                        self._reset_http_conn()
                if aborted:
                    self._reset_http_conn()

            t_end = time.perf_counter()
            wall_latency = max(t_end - t_start, 1e-6)
            full_text = "".join(chunks).strip()

            prompt_tokens = int(timings.get("prompt_n", 0) or max(1, len(effective_prompt.split())))
            completion_tokens = int(timings.get("predicted_n", 0) or max(1, len(chunks)))
            prefill_ms = float(timings.get("prompt_ms", 0.0) or ((first_token_time - t_start) * 1000.0 if first_token_time else 10.0))
            decode_ms = float(timings.get("predicted_ms", 0.0) or ((t_end - (first_token_time or t_start)) * 1000.0))
            prefill_tps = float(timings.get("prompt_per_second", 0.0) or (prompt_tokens / max(prefill_ms / 1000.0, 1e-6)))
            decode_tps = float(timings.get("predicted_per_second", 0.0) or (completion_tokens / max(decode_ms / 1000.0, 1e-6)))

            usage_payload: Dict[str, Any] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "ttft_sec": round(prefill_ms / 1000.0, 4),
                "tokens_per_sec": round(decode_tps, 2),
            }
            if timings:
                usage_payload["timings"] = dict(timings)
            if cache_n is not None:
                usage_payload["cache_n"] = cache_n

            return {
                "text": full_text,
                "prompt": effective_prompt,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "usage": usage_payload,
                "prefill_tokens_per_sec": round(prefill_tps, 2),
                "decode_tokens_per_sec": round(decode_tps, 2),
                "prefill_latency_sec": round(prefill_ms / 1000.0, 4),
                "decode_latency_sec": round(decode_ms / 1000.0, 4),
                "total_latency_sec": round(wall_latency, 4),
                "device": self.device_name,
                "precision": self.precision,
                "backend": "llama-server (GPU)" if self.n_gpu_layers > 0 else "llama-server (CPU)",
                "n_gpu_layers": self.n_gpu_layers,
                "streamed": True,
                "aborted": aborted,
            }

    def _generate_python(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        **kwargs
    ) -> Dict[str, Any]:
        """Inference execution using llama-cpp-python streaming API."""
        if self.model is None:
            raise RuntimeError("Engine model not loaded. Call load() first.")

        on_token = kwargs.pop("on_token", None)
        abort_event = kwargs.pop("abort_event", None)
        kwargs.pop("image_path", None)
        kwargs.pop("audio_path", None)
        kwargs.pop("json_schema", None)
        kwargs.pop("grammar", None)
        kwargs.pop("messages", None)

        # Estimate prompt tokens
        prompt_tokens_ids = self.model.tokenize(prompt.encode("utf-8"))
        num_prompt_tokens = len(prompt_tokens_ids)

        t_start = time.perf_counter()
        stream = self.model.create_completion(
            prompt=prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stream=True,
            **kwargs
        )

        first_token_time = None
        generated_chunks = []

        for chunk in stream:
            if abort_event is not None and abort_event.is_set():
                break
            if first_token_time is None:
                first_token_time = time.perf_counter()
            choice = chunk["choices"][0]
            tok = choice.get("text", "")
            generated_chunks.append(tok)
            if on_token and tok:
                on_token(tok)

        t_end = time.perf_counter()
        total_time = max(t_end - t_start, 1e-6)

        if first_token_time is not None:
            prefill_time = max(first_token_time - t_start, 1e-6)
            decode_time = max(t_end - first_token_time, 1e-6)
        else:
            prefill_time = total_time
            decode_time = 1e-6

        completion_tokens = len(generated_chunks)
        prefill_tps = num_prompt_tokens / prefill_time
        decode_tps = completion_tokens / decode_time if completion_tokens > 0 else 0.0

        full_text = "".join(generated_chunks)

        return {
            "text": full_text,
            "prompt": prompt,
            "prompt_tokens": num_prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": num_prompt_tokens + completion_tokens,
            "prefill_tokens_per_sec": round(prefill_tps, 2),
            "decode_tokens_per_sec": round(decode_tps, 2),
            "prefill_latency_sec": round(prefill_time, 4),
            "decode_latency_sec": round(decode_time, 4),
            "total_latency_sec": round(total_time, 4),
            "device": self.device_name,
            "precision": self.precision,
            "backend": "llama-cpp-python",
            "n_gpu_layers": self.n_gpu_layers,
            "streamed": bool(on_token),
        }

    def _generate_cli(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        on_token: Optional[Callable[[str], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Inference execution using system llama-completion / llama-cli subprocess."""
        if not self.llama_bin:
            raise RuntimeError("llama-cli binary not found.")

        exec_bin = self.llama_bin
        has_image = bool(kwargs.get("image_path") and self.mmproj_path and os.path.exists(self.mmproj_path))
        has_audio = bool(kwargs.get("audio_path") and self.mmproj_path and os.path.exists(self.mmproj_path))
        if has_image or has_audio:
            mtmd_cand = os.path.join(LOCAL_BIN_DIR, "llama-mtmd-cli")
            if os.path.isfile(mtmd_cand) and os.access(mtmd_cand, os.X_OK):
                exec_bin = mtmd_cand
            else:
                path_mtmd = shutil.which("llama-mtmd-cli")
                if path_mtmd:
                    exec_bin = path_mtmd

        cmd = [
            exec_bin,
            "-m", str(self.model_path),
            "-p", prompt,
            "-n", str(max_new_tokens),
            "-c", str(self.ctx_size),
            "-ngl", str(self.n_gpu_layers),
            "-t", str(self.n_threads),
            "--temp", str(temperature),
            "--top-p", str(top_p),
        ]
        if "llama-mtmd-cli" not in os.path.basename(exec_bin):
            cmd.append("--no-display-prompt")
        if "llama-completion" in os.path.basename(exec_bin):
            cmd.append("--no-conversation")
        if "llama-mtmd-cli" in os.path.basename(exec_bin):
            cmd.append("--no-warmup")

        if has_image or has_audio:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
            if has_image:
                cmd.extend(["--image", str(kwargs["image_path"])])
            if has_audio:
                cmd.extend(["--audio", str(kwargs["audio_path"])])

        t_start = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_get_llama_env()
        )
        with self._active_resp_lock:
            self._active_proc = proc

        abort_event = kwargs.get("abort_event")
        collected_stdout: List[str] = []
        is_streamed = False

        try:
            if on_token:
                is_streamed = True
                for line in proc.stdout:
                    if abort_event and abort_event.is_set():
                        proc.terminate()
                        try:
                            proc.wait(timeout=0.2)
                        except Exception:
                            proc.kill()
                        break
                    collected_stdout.append(line)
                    clean_chunk = re.sub(r"<think>[\s\S]*?</think>", "", line)
                    clean_chunk = re.sub(r"<\|[a-zA-Z0-9_]+(?:_start|_end)?\|>:?", "", clean_chunk)
                    if clean_chunk.strip():
                        on_token(clean_chunk)
                proc.wait()
                stdout = "".join(collected_stdout)
                stderr = proc.stderr.read() if proc.stderr else ""
            else:
                stdout, stderr = proc.communicate()
        finally:
            with self._active_resp_lock:
                if self._active_proc is proc:
                    self._active_proc = None

        t_end = time.perf_counter()
        wall_latency = max(t_end - t_start, 1e-6)

        if proc.returncode != 0 and (not abort_event or not abort_event.is_set()):
            logger.error(f"llama-cli exited with error code {proc.returncode}:\n{stderr}")
            raise RuntimeError(f"llama-cli execution failed: {stderr}")

        # Parse timings from llama_print_timings in stderr
        # Sample:
        # prompt eval time =     45.67 ms /    15 tokens (   3.04 ms per token,   328.45 tokens per second)
        # eval time =    890.12 ms /   127 runs   (   7.01 ms per token,   142.68 tokens per second)
        prompt_eval_match = re.search(
            r"prompt eval time\s*=\s*([\d\.]+)\s*ms\s*/\s*(\d+)\s*tokens\s*\(\s*[\d\.]+\s*ms per token,\s*([\d\.]+)\s*tokens per second\)",
            stderr
        )
        eval_match = re.search(
            r"\beval time\s*=\s*([\d\.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\(\s*[\d\.]+\s*ms per token,\s*([\d\.]+)\s*tokens per second\)",
            stderr
        )
        total_time_match = re.search(
            r"total time\s*=\s*([\d\.]+)\s*ms",
            stderr
        )

        if prompt_eval_match:
            prefill_ms = float(prompt_eval_match.group(1))
            prompt_tokens = int(prompt_eval_match.group(2))
            prefill_tps = float(prompt_eval_match.group(3))
        else:
            prompt_tokens = max(1, len(prompt.split()))
            prefill_ms = 10.0
            prefill_tps = (prompt_tokens / (prefill_ms / 1000.0))

        if eval_match:
            decode_ms = float(eval_match.group(1))
            completion_tokens = int(eval_match.group(2))
            decode_tps = float(eval_match.group(3))
        else:
            completion_tokens = max_new_tokens
            decode_ms = wall_latency * 1000.0
            decode_tps = (completion_tokens / wall_latency) if wall_latency > 0 else 0.0

        total_latency = (float(total_time_match.group(1)) / 1000.0) if total_time_match else wall_latency

        return {
            "text": stdout.strip(),
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prefill_tokens_per_sec": round(prefill_tps, 2),
            "decode_tokens_per_sec": round(decode_tps, 2),
            "prefill_latency_sec": round(prefill_ms / 1000.0, 4),
            "decode_latency_sec": round(decode_ms / 1000.0, 4),
            "total_latency_sec": round(total_latency, 4),
            "device": self.device_name,
            "precision": self.precision,
            "backend": "llama-cli",
            "n_gpu_layers": self.n_gpu_layers,
            "streamed": is_streamed
        }

    def _generate_mock(self, prompt: str, max_new_tokens: int) -> Dict[str, Any]:
        """Synthetic benchmark generation for verification and dry-run environments."""
        prompt_words = prompt.split()
        prompt_tokens = max(4, int(len(prompt_words) * 1.3))
        completion_tokens = max_new_tokens

        # Simulation numbers for LFM3-Omni-2B dry-run verification
        if self.n_gpu_layers > 0:
            # GPU offload estimate
            prefill_tps = 240.0 + (hash(prompt) % 30)
            decode_tps = 46.5 + (hash(prompt) % 5)
        else:
            # CPU AVX2/AVX-VNNI estimate
            prefill_tps = 145.0 + (hash(prompt) % 20)
            decode_tps = 26.0 + (hash(prompt) % 3)

        prefill_latency = prompt_tokens / prefill_tps
        decode_latency = completion_tokens / decode_tps
        total_latency = prefill_latency + decode_latency

        mock_text = (
            f"[MOCK GENERATION - {self.device_name}] "
            f"LiquidAI LFM3-Omni-2B generated {completion_tokens} response tokens for prompt: '{prompt[:30]}...'"
        )

        return {
            "text": mock_text,
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prefill_tokens_per_sec": round(prefill_tps, 2),
            "decode_tokens_per_sec": round(decode_tps, 2),
            "prefill_latency_sec": round(prefill_latency, 4),
            "decode_latency_sec": round(decode_latency, 4),
            "total_latency_sec": round(total_latency, 4),
            "device": self.device_name,
            "precision": self.precision,
            "backend": "mock (dry-run)",
            "n_gpu_layers": self.n_gpu_layers
        }

    def benchmark(
        self,
        prompt: str = "Explain the theory of relativity in simple terms.",
        num_runs: int = 3,
        max_new_tokens: int = 128,
        warmup: int = 1
    ) -> Dict[str, Any]:
        """
        Execute iterative benchmark runs and calculate statistics.
        
        Parameters:
        - prompt: benchmark input prompt
        - num_runs: number of timed measurement runs
        - max_new_tokens: tokens to decode per iteration
        - warmup: warmup runs prior to measurements
        """
        print("\n" + "=" * 80)
        print(f"  BENCHMARK: llama.cpp / GGML Inference Engine ({self.device_name})")
        print("=" * 80)
        print(f"Model       : {self.model_path or 'Simulated'}")
        print(f"Precision   : {self.precision}")
        print(f"Backend     : {self.active_backend}")
        print(f"Layers (ngl): {self.n_gpu_layers} (Vulkan GPU offload: {self.n_gpu_layers > 0})")
        print(f"Threads     : {self.n_threads}")
        print(f"Runs        : {num_runs} (Warmup: {warmup})")
        print(f"Max Tokens  : {max_new_tokens}")
        print("-" * 80)

        # Warmup
        if warmup > 0:
            print(f"[INFO] Performing {warmup} warmup run(s)...")
            for _ in range(warmup):
                self.generate(prompt=prompt, max_new_tokens=min(16, max_new_tokens))

        runs_data = []
        prefill_tps_list = []
        decode_tps_list = []
        latency_list = []

        print("[INFO] Starting benchmark iterations...")
        for i in range(1, num_runs + 1):
            res = self.generate(prompt=prompt, max_new_tokens=max_new_tokens)
            runs_data.append(res)
            prefill_tps_list.append(res["prefill_tokens_per_sec"])
            decode_tps_list.append(res["decode_tokens_per_sec"])
            latency_list.append(res["total_latency_sec"])
            print(
                f"  Run {i:2d}/{num_runs}: "
                f"Prefill: {res['prefill_tokens_per_sec']:6.1f} T/s | "
                f"Decode: {res['decode_tokens_per_sec']:5.1f} T/s | "
                f"Latency: {res['total_latency_sec']:5.2f} s"
            )

        def _stats(arr: List[float]) -> Dict[str, float]:
            mean_val = sum(arr) / len(arr)
            variance = sum((x - mean_val) ** 2 for x in arr) / len(arr) if len(arr) > 1 else 0.0
            return {
                "mean": round(mean_val, 2),
                "std": round(math.sqrt(variance), 2),
                "min": round(min(arr), 2),
                "max": round(max(arr), 2)
            }

        summary = {
            "prefill_tokens_per_sec": _stats(prefill_tps_list),
            "decode_tokens_per_sec": _stats(decode_tps_list),
            "total_latency_sec": _stats(latency_list)
        }

        print("\n" + "=" * 80)
        print("                         BENCHMARK RESULTS SUMMARY")
        print("=" * 80)
        print(f"Metric                    Mean       Std Dev    Min        Max")
        print("-" * 80)
        print(
            f"Prefill Throughput (T/s): {summary['prefill_tokens_per_sec']['mean']:<10.2f} "
            f"± {summary['prefill_tokens_per_sec']['std']:<8.2f} "
            f"{summary['prefill_tokens_per_sec']['min']:<10.2f} "
            f"{summary['prefill_tokens_per_sec']['max']:<10.2f}"
        )
        print(
            f"Decode Throughput (T/s) : {summary['decode_tokens_per_sec']['mean']:<10.2f} "
            f"± {summary['decode_tokens_per_sec']['std']:<8.2f} "
            f"{summary['decode_tokens_per_sec']['min']:<10.2f} "
            f"{summary['decode_tokens_per_sec']['max']:<10.2f}"
        )
        print(
            f"Total Latency (s)       : {summary['total_latency_sec']['mean']:<10.3f} "
            f"± {summary['total_latency_sec']['std']:<8.3f} "
            f"{summary['total_latency_sec']['min']:<10.3f} "
            f"{summary['total_latency_sec']['max']:<10.3f}"
        )
        print("=" * 80 + "\n")

        return {
            "engine": "llama.cpp",
            "model_path": self.model_path,
            "device": self.device_name,
            "precision": self.precision,
            "n_gpu_layers": self.n_gpu_layers,
            "n_threads": self.n_threads,
            "num_runs": num_runs,
            "max_new_tokens": max_new_tokens,
            "summary": summary,
            "runs": runs_data
        }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="llama.cpp / GGML Inference & Benchmark Engine for LiquidAI LFM3-Omni-2B"
    )
    parser.add_argument(
        "--model-path", "-m",
        default="LiquidAI/LFM3-Omni-2B-GGUF",
        help="Path to GGUF model file, directory, or Hugging Face repo ID (default: LiquidAI/LFM3-Omni-2B-GGUF)"
    )
    parser.add_argument(
        "--hf-filename",
        default="LFM3-Omni-2B-Q4_K_M.gguf",
        help="GGUF filename to target in Hugging Face repository (e.g. LFM3-Omni-2B-Q4_K_M.gguf)"
    )
    parser.add_argument(
        "--mmproj",
        default="",
        help="Optional multimodal projector file (e.g. mmproj-LFM3-Omni-2B-Q4_K_M.gguf) for vision/audio inputs"
    )
    parser.add_argument(
        "--image",
        default="",
        help="Optional image input file path for multimodal reasoning"
    )
    parser.add_argument(
        "--n-gpu-layers", "-ngl",
        type=int,
        default=99,
        help="Number of layers to offload to Vulkan GPU (default: 99 = all layers; set 0 for CPU AVX2/AVX-VNNI)"
    )
    parser.add_argument(
        "--n-threads", "-t",
        type=int,
        default=None,
        help="Number of CPU compute threads (default: auto optimal thread count)"
    )
    parser.add_argument(
        "--prompt", "-p",
        default="Explain the theory of relativity in simple terms.",
        help="Prompt text for inference or benchmark"
    )
    parser.add_argument(
        "--max-new-tokens", "-n",
        type=int,
        default=128,
        help="Maximum new tokens to generate (default: 128)"
    )
    parser.add_argument(
        "--runs", "-r",
        type=int,
        default=3,
        help="Number of benchmark iterations (default: 3)"
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "python", "cli", "mock"],
        default="auto",
        help="Execution backend to utilize (default: auto)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Execute simulated benchmark (useful when weights or llama-cli are not yet installed)"
    )
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Run single generation and print text rather than full benchmark"
    )
    parser.add_argument(
        "--output-json",
        default="",
        help="Optional path to save benchmark results JSON"
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="Probe and print system hardware and llama.cpp software status, then exit"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.check_env:
        status = LlamaCppInferenceEngine.check_environment()
        print("\n--- System Environment & Hardware Probing ---")
        print(f"llama-cli Binary           : {status['llama_cli_binary'] or 'Not found'}")
        print(f"llama-cpp-python Installed : {status['llama_cpp_python_installed']}")
        print(f"CPU AVX2 Supported         : {status['cpu_avx2']}")
        print(f"CPU AVX-VNNI Supported     : {status['cpu_avx_vnni']}")
        print(f"Vulkan Devices Detected    : {', '.join(status['vulkan_devices']) if status['vulkan_devices'] else 'None'}")
        print(f"Engine Ready               : {status['ready']}")
        sys.exit(0)

    try:
        engine = LlamaCppInferenceEngine(backend=args.backend, dry_run=args.dry_run)
        engine.load(
            model_path=args.model_path,
            n_gpu_layers=args.n_gpu_layers,
            n_threads=args.n_threads,
            hf_filename=args.hf_filename,
            mmproj_path=args.mmproj
        )

        if args.generate_only:
            gen_kwargs = {"image_path": args.image} if args.image else {}
            result = engine.generate(
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                **gen_kwargs
            )
            print("\n--- Generated Output ---")
            print(result["text"])
            print("\n--- Performance Metrics ---")
            print(f"Prefill TPS : {result['prefill_tokens_per_sec']} T/s ({result['prompt_tokens']} tokens)")
            print(f"Decode TPS  : {result['decode_tokens_per_sec']} T/s ({result['completion_tokens']} tokens)")
            print(f"Latency     : {result['total_latency_sec']} s")
        else:
            bench_results = engine.benchmark(
                prompt=args.prompt,
                num_runs=args.runs,
                max_new_tokens=args.max_new_tokens
            )
            if args.output_json:
                os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
                with open(args.output_json, "w") as f:
                    json.dump(bench_results, f, indent=2)
                print(f"[INFO] Benchmark results saved to {args.output_json}")

    except Exception as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()

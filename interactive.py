#!/usr/bin/env python3
"""
OpenFriday Interactive Chat
===========================
Interactive terminal chat with customizable system prompts and configurable reasoning levels.

Usage:
    python3 interactive.py --system "You are a helpful assistant"
    python3 interactive.py --system "You are Friday, an expert coding assistant" --reasoning high
    python3 interactive.py -s "You are a concise translator" -t 0.3
"""

import os
import re
import sys
import json
import time
import signal
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

def assistant_prefix(thinking: bool = False) -> str:
    return "<|im_start|>assistant\n<think>\n" if thinking else "<|im_start|>assistant\n"


def assistant_history(text: str, thinking: bool = False) -> str:
    return f"{assistant_prefix(thinking)}{text}<|im_end|>\n"

try:
    import readline  # Enable arrow keys, line editing, and history in input()
except ImportError:
    pass

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SERVER_URL = "http://127.0.0.1:18089"
DEFAULT_Q4_MODEL = PROJECT_ROOT / "models" / "LFM3-Omni-2B-GGUF" / "LFM3-Omni-2B-Q4_K_M.gguf"
DEFAULT_BF16_MODEL = PROJECT_ROOT / "models" / "LFM3-Omni-2B-GGUF" / "LFM3-Omni-2B-BF16.gguf"
DEFAULT_MODEL_PATH = DEFAULT_Q4_MODEL if (DEFAULT_Q4_MODEL.is_file() or not DEFAULT_BF16_MODEL.is_file()) else DEFAULT_BF16_MODEL

# ANSI Colors for terminal output
class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"
    RESET = "\033[0m"


def check_server_health(base_url: str = DEFAULT_SERVER_URL) -> bool:
    """Verifies whether llama-server is listening and ready."""
    try:
        req = urllib.request.Request(f"{base_url}/health")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("status") == "ok"
    except Exception:
        return False


def ensure_server_running(base_url: str = DEFAULT_SERVER_URL, model_path: Optional[Path] = None) -> bool:
    """Ensures llama-server is online; auto-starts it if needed."""
    if check_server_health(base_url):
        return True

    target_model = model_path or DEFAULT_MODEL_PATH
    if not target_model.is_file():
        print(f"{Colors.RED}[Error]{Colors.RESET} Model file not found at: {target_model}")
        return False

    server_bin = PROJECT_ROOT / "lfm3_inference_engines" / "bin" / "llama-server"
    if not server_bin.is_file():
        import shutil
        sys_server = shutil.which("llama-server")
        if sys_server:
            server_bin = Path(sys_server)
        else:
            print(f"{Colors.RED}[Error]{Colors.RESET} llama-server binary not found.")
            return False

    print(f"{Colors.YELLOW}[*]{Colors.RESET} Launching local llama-server (GPU/CPU)...")
    env = os.environ.copy()
    local_bin_dir = str(PROJECT_ROOT / "lfm3_inference_engines" / "bin")
    ld_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{local_bin_dir}:{ld_path}" if ld_path else local_bin_dir

    import subprocess
    cmd = [
        str(server_bin),
        "-m", str(target_model),
        "-c", "4096",
        "-np", "1",
        "-ngl", "99",
        "-t", "8",
        "--port", "18089",
        "--host", "127.0.0.1"
    ]
    subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        start_new_session=True
    )

    for _ in range(40):
        time.sleep(0.2)
        if check_server_health(base_url):
            print(f"{Colors.GREEN}[✓]{Colors.RESET} llama-server is ready at {base_url}.")
            return True

    print(f"{Colors.RED}[Error]{Colors.RESET} Timed out waiting for llama-server to start.")
    return False


class InteractiveSession:
    """
    Manages conversational turns, system prompt, reasoning mode, and streaming generation.
    """
    def __init__(
        self,
        system_prompt: str,
        reasoning_mode: str = "high",
        server_url: str = DEFAULT_SERVER_URL,
        temperature: float = 0.5,
        max_tokens: int = 512
    ):
        self.system_prompt = system_prompt
        self.reasoning_mode = reasoning_mode.lower()
        self.server_url = f"{server_url.rstrip('/')}/completion"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.history: List[Dict[str, str]] = []

    def set_system_prompt(self, new_sys: str):
        self.system_prompt = new_sys
        print(f"{Colors.GREEN}[System Prompt Updated]{Colors.RESET} {self.system_prompt}")

    def set_reasoning_mode(self, mode: str):
        m = mode.lower()
        if m in ("high", "default", "off", "none"):
            self.reasoning_mode = m if m != "none" else "off"
            print(f"{Colors.GREEN}[Reasoning Mode Updated]{Colors.RESET} {self.reasoning_mode.upper()}")
        else:
            print(f"{Colors.RED}[Error]{Colors.RESET} Valid reasoning modes: high, default, off")

    def clear_history(self):
        self.history.clear()
        print(f"{Colors.YELLOW}[Conversation Context Cleared]{Colors.RESET}")

    def build_chatml_prompt(self, user_input: str) -> Tuple[str, str]:
        """
        Builds the ChatML message sequence and returns (full_prompt, thought_prefix).
        """
        chatml_parts = [f"<|im_start|>system\n{self.system_prompt}<|im_end|>"]

        # Append previous conversation history
        for turn in self.history:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role == "assistant":
                content = assistant_history(content)
            chatml_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")

        # Append active user message
        chatml_parts.append(f"<|im_start|>user\n{user_input}<|im_end|>")

        # Assistant turn with reasoning prefill
        thought_prefix = ""
        if self.reasoning_mode == "high":
            thought_prefix = "<think>\n1. Objective Analysis:\n"
            chatml_parts.append(f"{assistant_prefix(True)}1. Objective Analysis:\n")
        elif self.reasoning_mode == "default":
            thought_prefix = "<think>\n"
            chatml_parts.append(assistant_prefix(True))
        else:
            chatml_parts.append(assistant_prefix(False))

        return "\n".join(chatml_parts), thought_prefix

    def generate_reply_stream(self, user_input: str):
        """Streams reply token-by-token with formatted reasoning output."""
        full_prompt, thought_prefix = self.build_chatml_prompt(user_input)

        req_payload = json.dumps({
            "prompt": full_prompt,
            "n_predict": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
            "stop": ["<|im_end|>", "<|endoftext|>"]
        }).encode("utf-8")

        req = urllib.request.Request(
            self.server_url,
            data=req_payload,
            headers={"Content-Type": "application/json"}
        )

        in_thought = bool(thought_prefix)
        thought_buffer = [thought_prefix] if thought_prefix else []
        response_buffer = []

        print(f"\n{Colors.BOLD}{Colors.BLUE}Friday:{Colors.RESET} ", end="", flush=True)

        if in_thought:
            print(f"\n{Colors.DIM}{Colors.CYAN}--- Thinking ---{Colors.RESET}")
            print(f"{Colors.DIM}{Colors.CYAN}{thought_prefix}", end="", flush=True)

        t_start = time.perf_counter()
        token_count = 0

        try:
            with urllib.request.urlopen(req) as resp:
                for line in resp:
                    line_str = line.decode("utf-8", errors="ignore").strip()
                    if not line_str.startswith("data: "):
                        continue

                    chunk = json.loads(line_str[6:])
                    token = chunk.get("content", "")
                    token_count += 1

                    if in_thought:
                        thought_buffer.append(token)
                        combined_thought = "".join(thought_buffer)
                        if re.search(r"</(?:think|thought)>", combined_thought, re.IGNORECASE):
                            # Finished thinking block
                            in_thought = False
                            print(f"{Colors.RESET}")
                            print(f"{Colors.DIM}{Colors.CYAN}----------------{Colors.RESET}\n")
                            # Preserve a same-chunk answer exactly once.
                            after_parts = re.split(r"</(?:think|thought)>", combined_thought, maxsplit=1, flags=re.IGNORECASE)
                            thought_buffer = [after_parts[0] + "</think>"]
                            after_tag = after_parts[1].lstrip(">\n ") if len(after_parts) > 1 else ""
                            if after_tag:
                                print(f"{Colors.GREEN}{after_tag}{Colors.RESET}", end="", flush=True)
                                response_buffer.append(after_tag)
                        else:
                            print(f"{Colors.DIM}{Colors.CYAN}{token}{Colors.RESET}", end="", flush=True)
                    else:
                        print(token, end="", flush=True)
                        response_buffer.append(token)

        except KeyboardInterrupt:
            print(f"\n{Colors.YELLOW}[Generation Interrupted by User]{Colors.RESET}")
        except Exception as e:
            print(f"\n{Colors.RED}[Connection Error]: {e}{Colors.RESET}")

        t_elapsed = max(time.perf_counter() - t_start, 0.01)
        speed = token_count / t_elapsed
        print(f"\n{Colors.DIM}(Generated {token_count} tokens in {t_elapsed:.2f}s • {speed:.1f} tok/s){Colors.RESET}\n")

        # Save turn to dialogue history
        final_assistant_content = assistant_history(("".join(thought_buffer) + "".join(response_buffer)).strip())
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": final_assistant_content})


def print_banner(system_prompt: str, reasoning_mode: str, temp: float):
    print(f"""
{Colors.CYAN}{Colors.BOLD}======================================================================
               Friday Interactive Terminal Assistant                  
======================================================================{Colors.RESET}
  * {Colors.BOLD}Model:{Colors.RESET}          LiquidAI LFM3-Omni-2B (llama.cpp local runtime)
  * {Colors.BOLD}System Prompt:{Colors.RESET}  {Colors.GREEN}{system_prompt}{Colors.RESET}
  * {Colors.BOLD}Reasoning:{Colors.RESET}      {Colors.YELLOW}{reasoning_mode.upper()}{Colors.RESET} (Thought prefill & CoT analysis)
  * {Colors.BOLD}Temperature:{Colors.RESET}    {temp}
  * {Colors.BOLD}Commands:{Colors.RESET}       /clear (reset memory), /system <prompt>, /reasoning <high|default|off>, /exit
{Colors.CYAN}----------------------------------------------------------------------{Colors.RESET}
""")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive terminal chat with customizable system prompts and reasoning."
    )
    parser.add_argument(
        "--system", "-s",
        type=str,
        default="You are a helpful assistant.",
        help="System prompt defining the assistant's behavior and persona."
    )
    parser.add_argument(
        "--reasoning", "-r",
        type=str,
        default="high",
        choices=["high", "default", "off"],
        help="Reasoning depth: 'high' (deep step-by-step CoT), 'default' (standard thought), 'off' (direct)."
    )
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=0.5,
        help="Generation sampling temperature (default: 0.5)."
    )
    parser.add_argument(
        "--max-tokens", "-m",
        type=int,
        default=512,
        help="Maximum tokens to generate per turn (default: 512)."
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default=DEFAULT_SERVER_URL,
        help="Base URL for the persistent llama-server (default: http://127.0.0.1:18089)."
    )
    args = parser.parse_args()

    # Ensure model server is ready
    if not ensure_server_running(base_url=args.server_url):
        sys.exit(1)

    session = InteractiveSession(
        system_prompt=args.system,
        reasoning_mode=args.reasoning,
        server_url=args.server_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens
    )

    print_banner(session.system_prompt, session.reasoning_mode, session.temperature)

    while True:
        try:
            user_input = input(f"{Colors.BOLD}{Colors.YELLOW}You:{Colors.RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Colors.CYAN}Goodbye!{Colors.RESET}")
            break

        if not user_input:
            continue

        # Handle slash commands
        low = user_input.lower()
        if low in ("/exit", "/quit", "exit", "quit", ":q"):
            print(f"{Colors.CYAN}Goodbye!{Colors.RESET}")
            break
        elif low == "/clear":
            session.clear_history()
            continue
        elif low.startswith("/system "):
            new_sys = user_input[8:].strip()
            if new_sys:
                session.set_system_prompt(new_sys)
            continue
        elif low.startswith("/reasoning "):
            new_mode = user_input[11:].strip()
            session.set_reasoning_mode(new_mode)
            continue
        elif low in ("/help", "help"):
            print(f"""
{Colors.BOLD}Available Interactive Commands:{Colors.RESET}
  /system <prompt>          - Dynamically change the system prompt
  /reasoning <high|default|off> - Adjust the reasoning / thinking level
  /clear                    - Reset the conversation history
  /exit or quit             - Exit the interactive chat session
""")
            continue

        session.generate_reply_stream(user_input)


if __name__ == "__main__":
    main()

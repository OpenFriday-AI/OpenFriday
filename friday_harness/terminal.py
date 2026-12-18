"""
Friday Harness - Terminal & Command Execution Module
====================================================
Safe, bounded execution of shell commands across Unix (Bash/Zsh) and Windows (PowerShell).
Automatically limits stdout size to prevent token blowup in compact LLMs.
"""

import os
import platform
import re
import signal
import subprocess
from typing import Dict, Any, Optional

from .safety import SafetyPolicy, redact_secrets
from .sandbox import SandboxConfig, SandboxProbe, build_sandboxed_command

_SENSITIVE_ENV_RE = re.compile(
    r"(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|PRIVATE_KEY|ACCESS_KEY|AUTH_HEADER)",
    re.IGNORECASE,
)


class TerminalController:
    """Executes system commands with sanitized env, process-group timeout kills, and output truncation."""

    def __init__(
        self,
        max_output_chars: int = 1200,
        default_timeout_sec: float = 15.0,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        sandbox_config: Optional[SandboxConfig] = None,
    ):
        self.max_output_chars = max_output_chars
        self.default_timeout_sec = default_timeout_sec
        self.system = platform.system()
        self.safety_policy = safety_policy
        self.human_hook = human_hook
        self.sandbox_config = sandbox_config

    @staticmethod
    def _build_sanitized_env() -> Dict[str, str]:
        """Builds a child environment stripping secret variables and disabling interactive pagers."""
        env: Dict[str, str] = {}
        for k, v in os.environ.items():
            if _SENSITIVE_ENV_RE.search(k):
                continue
            env[k] = v
        env.setdefault("PYTHONUNBUFFERED", "1")
        env["PAGER"] = "cat"
        env["GIT_PAGER"] = "cat"
        env["GIT_TERMINAL_PROMPT"] = "0"
        return env

    def _truncate_output(self, text: str, is_stderr: bool = False) -> str:
        text = redact_secrets(text or "")
        if len(text) <= self.max_output_chars:
            return text.strip()
        if is_stderr:
            return (text[: self.max_output_chars] + "\n... [Error output truncated] ...").strip()
        half = self.max_output_chars // 2
        return (
            text[:half]
            + f"\n... [Truncated {len(text) - self.max_output_chars} chars] ...\n"
            + text[-half:]
        ).strip()

    def _terminate_process_group(self, process: subprocess.Popen) -> None:
        """Terminates the entire process group gracefully (SIGTERM) and escalates to SIGKILL."""
        if self.system == "Windows":
            try:
                process.terminate()
                process.wait(timeout=0.5)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=1.0)
                except Exception:
                    pass
            return

        try:
            pgid = os.getpgid(process.pid)
        except Exception:
            pgid = process.pid

        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except Exception:
            try:
                process.terminate()
            except Exception:
                pass

        try:
            process.wait(timeout=0.5)
            return
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass

        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except Exception:
            try:
                process.kill()
            except Exception:
                pass

        try:
            process.wait(timeout=1.0)
        except Exception:
            pass

    def run(
        self,
        command: str,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
        sandbox_config: Optional[SandboxConfig] = None,
        sandbox_probe: Optional[SandboxProbe] = None,
        external_policy_checked: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes a shell command safely and returns output, errors, and status.
        Unconditionally blocks catastrophic commands and enforces SafetyPolicy if provided.
        When `sandbox_config` is supplied, wraps execution via `build_sandboxed_command`
        and reports `sandbox_backend` in the returned dict.
        """
        is_cat, cat_reason = SafetyPolicy.is_catastrophic_bash(command)
        if is_cat:
            return {
                "success": False,
                "return_code": -1,
                "stdout": "",
                "stderr": f"Blocked by safety policy: {cat_reason}",
                "blocked_by_policy": True,
                "sandbox_backend": "blocked",
            }

        policy = safety_policy if safety_policy is not None else self.safety_policy
        hook = human_hook if human_hook is not None else self.human_hook
        if policy is not None and not external_policy_checked:
            decision = policy.authorize("bash", {"command": command}, human_hook=hook)
            if not decision.allowed:
                return {
                    "success": False,
                    "return_code": -1,
                    "stdout": "",
                    "stderr": decision.reason,
                    "blocked_by_policy": decision.blocked_by_policy,
                    "requires_confirmation": decision.requires_confirmation,
                    "risk_tier": decision.tier.value,
                    "sandbox_backend": "blocked",
                }

        t = timeout if timeout is not None else self.default_timeout_sec
        active_sandbox = sandbox_config if sandbox_config is not None else self.sandbox_config
        sandbox_backend = "disabled"
        shell_cmd: Any = command
        executable = None
        use_shell = True

        if active_sandbox is not None and active_sandbox.enabled:
            shell_cmd, sandbox_backend = build_sandboxed_command(
                command,
                active_sandbox,
                probe=sandbox_probe,
            )
            use_shell = False
            executable = None
        elif self.system == "Windows":
            shell_cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command]
            use_shell = False
            sandbox_backend = "none"
        else:
            executable = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"

        popen_kwargs: Dict[str, Any] = {
            "shell": use_shell,
            "executable": executable,
            "cwd": cwd,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "env": self._build_sanitized_env(),
        }
        if self.system == "Windows":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        process: Optional[subprocess.Popen] = None
        try:
            process = subprocess.Popen(shell_cmd, **popen_kwargs)
            stdout, stderr = process.communicate(timeout=t)

            return {
                "success": process.returncode == 0,
                "return_code": process.returncode,
                "stdout": self._truncate_output(stdout or "", is_stderr=False),
                "stderr": self._truncate_output(stderr or "", is_stderr=True),
                "sandbox_backend": sandbox_backend,
            }

        except subprocess.TimeoutExpired:
            if process is not None:
                self._terminate_process_group(process)
                try:
                    process.communicate(timeout=0.5)
                except Exception:
                    pass
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            return {
                "success": False,
                "return_code": -1,
                "stdout": "",
                "stderr": f"Command timed out after {t} seconds.",
                "sandbox_backend": sandbox_backend,
            }
        except Exception as e:
            return {
                "success": False,
                "return_code": -1,
                "stdout": "",
                "stderr": str(e),
                "sandbox_backend": sandbox_backend,
            }

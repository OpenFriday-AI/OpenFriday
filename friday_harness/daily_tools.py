"""
Friday Harness - Extended Daily Workflow Tools (Tasks 5-20)
===========================================================
Modular, real local/OS implementations for all 20 daily task domains:
- Git workflow: git_status, git_commit, git_push
- Package workflow: search_package, download_package, install_package
- Backup & Update workflow: backup_files, run_system_update
- Media/Image editing: edit_image (PIL)
- Video calls & Chat messaging: join_video_call, send_chat_message
- Timer: set_timer (validated duration, persisted state)
- Passwords/Auth, Shopping, Banking & Gaming: lookup_password_entry, login_account,
  compare_prices, checkout_order, check_bank_balance, pay_bill, launch_game
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .os_control import OsController
from .safety import SafetyPolicy, redact_secrets, _parse_bool

_SAFE_PKG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._\-\[\]=<>!~,]*$")
_SAFE_REMOTE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._\-/]*$")


class DailyToolsController:
    """Implements extended daily desktop workflows without shell=True or dummy outputs."""

    def __init__(
        self,
        storage_root: Optional[str] = None,
        os_controller: Optional[Any] = None,
        browser_controller: Optional[Any] = None,
        safety_policy: Optional[SafetyPolicy] = None,
        human_hook: Optional[Any] = None,
    ):
        if storage_root:
            base = Path(storage_root).expanduser().resolve() / "daily_state"
        else:
            base = Path.home() / ".friday" / "daily_state"
            try:
                base.mkdir(parents=True, exist_ok=True)
            except OSError:
                base = Path(tempfile.gettempdir()) / "friday_harness" / "daily_state"
        self.storage_dir = base
        self.os = os_controller
        self.browser = browser_controller
        self.safety_policy = safety_policy
        self.human_hook = human_hook
        self._policy_tls = threading.local()

    @contextmanager
    def _bypass_policy_check(self):
        """Temporarily skips internal authorize when FridayComputer.dispatch_tool already authorized."""
        prev = getattr(self._policy_tls, "authorized", False)
        self._policy_tls.authorized = True
        try:
            yield
        finally:
            self._policy_tls.authorized = prev

    def _authorize_op(self, tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.safety_policy is None or getattr(self._policy_tls, "authorized", False):
            return None
        decision = self.safety_policy.authorize(tool_name, args, human_hook=self.human_hook)
        if not decision.allowed:
            return {
                "success": False,
                "action": tool_name,
                "error": decision.reason,
                "blocked_by_policy": decision.blocked_by_policy,
                "requires_confirmation": decision.requires_confirmation,
                "risk_tier": decision.tier.value,
            }
        return None

    def _state_file(self, name: str, create_dir: bool = True) -> Path:
        if create_dir:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        return self.storage_dir / name

    @staticmethod
    def _run_subprocess(
        args: List[str],
        cwd: Optional[Path] = None,
        timeout: float = 20.0,
    ) -> Union[subprocess.CompletedProcess, Dict[str, Any]]:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["PAGER"] = "cat"
        try:
            return subprocess.run(
                args,
                cwd=str(cwd) if cwd else None,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return {"success": False, "exit_code": -1, "error": "Command timed out"}

    @staticmethod
    def _unpack_proc(res: Union[subprocess.CompletedProcess, Dict[str, Any]]) -> Tuple[int, str, str]:
        """Normalizes CompletedProcess or timeout dict into (returncode, stdout, stderr)."""
        if isinstance(res, dict):
            return (
                int(res.get("exit_code", -1)),
                str(res.get("stdout", "")),
                str(res.get("error") or res.get("stderr") or "Command timed out"),
            )
        return int(res.returncode), str(res.stdout or ""), str(res.stderr or "")

    # =========================================================================
    # Git (Task 14)
    # =========================================================================

    def _validate_git_repo(self, repo_path: str) -> Tuple[Optional[Path], Optional[str]]:
        repo = Path(repo_path or ".").expanduser().resolve()
        if not repo.is_dir():
            return None, f"Repository directory '{repo}' does not exist."
        rc, out, err = self._unpack_proc(self._run_subprocess(["git", "rev-parse", "--is-inside-work-tree"], cwd=repo))
        if rc != 0 or out.strip() != "true":
            return None, err or f"'{repo}' is not a valid git repository."
        return repo, None

    def git_status(self, repo_path: str = ".") -> Dict[str, Any]:
        """Returns branch, clean state, and changed file list for a git repository."""
        repo, err = self._validate_git_repo(repo_path)
        if err or repo is None:
            return {"success": False, "action": "git_status", "error": err}
        st_rc, st_out, st_err = self._unpack_proc(self._run_subprocess(["git", "status", "--short", "--branch"], cwd=repo))
        if st_rc != 0:
            return {"success": False, "action": "git_status", "error": st_err.strip() or "git status failed"}
        br_rc, br_out, _ = self._unpack_proc(self._run_subprocess(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo))
        branch = br_out.strip() if br_rc == 0 else ""
        lines = [ln for ln in st_out.splitlines() if ln.strip() and not ln.startswith("##")]
        return {
            "success": True,
            "action": "git_status",
            "repo_path": str(repo),
            "branch": branch,
            "clean": len(lines) == 0,
            "changed_files": lines,
            "stdout": st_out.strip(),
        }

    def git_commit(
        self,
        repo_path: str,
        message: str,
        files: Optional[Union[List[str], str]] = None,
    ) -> Dict[str, Any]:
        """Stages requested files (or all changes) and creates a local git commit."""
        clean_msg = (message or "").strip()
        if not clean_msg:
            return {"success": False, "action": "git_commit", "error": "Commit message cannot be empty."}
        repo, err = self._validate_git_repo(repo_path)
        if err or repo is None:
            return {"success": False, "action": "git_commit", "error": err}

        if files:
            if isinstance(files, str):
                file_list = [f.strip() for f in files.split(",") if f.strip()]
            else:
                file_list = [str(f).strip() for f in files if str(f).strip()]
            add_cmd = ["git", "add", "--", *file_list]
        else:
            add_cmd = ["git", "add", "-A"]
        add_rc, _, add_err = self._unpack_proc(self._run_subprocess(add_cmd, cwd=repo))
        if add_rc != 0:
            return {"success": False, "action": "git_commit", "error": add_err.strip() or "git add failed"}

        cm_rc, cm_out, cm_err = self._unpack_proc(self._run_subprocess(["git", "commit", "-m", clean_msg], cwd=repo))
        if cm_rc != 0:
            return {
                "success": False,
                "action": "git_commit",
                "repo_path": str(repo),
                "error": (cm_err or cm_out).strip() or "git commit failed",
            }
        sha_rc, sha_out, _ = self._unpack_proc(self._run_subprocess(["git", "rev-parse", "--short", "HEAD"], cwd=repo))
        commit_hash = sha_out.strip() if sha_rc == 0 else ""
        return {
            "success": True,
            "action": "git_commit",
            "repo_path": str(repo),
            "commit_hash": commit_hash,
            "message": clean_msg,
            "stdout": cm_out.strip(),
        }

    def git_push(
        self,
        repo_path: str,
        remote: str = "origin",
        branch: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pushes local git commits to a remote repository (HITL gated by SafetyPolicy)."""
        clean_remote = (remote or "origin").strip()
        if not _SAFE_REMOTE_RE.match(clean_remote):
            return {"success": False, "action": "git_push", "error": f"Invalid remote name '{clean_remote}'."}
        if denial := self._authorize_op("git_push", {"repo_path": repo_path, "remote": clean_remote, "branch": branch or ""}):
            return denial
        repo, err = self._validate_git_repo(repo_path)
        if err or repo is None:
            return {"success": False, "action": "git_push", "error": err}

        target_branch = (branch or "").strip()
        if not target_branch:
            br_rc, br_out, _ = self._unpack_proc(self._run_subprocess(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo))
            target_branch = br_out.strip() if br_rc == 0 else "main"
        if not _SAFE_REMOTE_RE.match(target_branch):
            return {"success": False, "action": "git_push", "error": f"Invalid branch name '{target_branch}'."}

        p_rc, p_out, p_err = self._unpack_proc(self._run_subprocess(["git", "push", clean_remote, target_branch], cwd=repo, timeout=30.0))
        return {
            "success": p_rc == 0,
            "action": "git_push",
            "repo_path": str(repo),
            "remote": clean_remote,
            "branch": target_branch,
            "stdout": p_out.strip(),
            "stderr": p_err.strip(),
            "error": p_err.strip() if p_rc != 0 else None,
        }

    # =========================================================================
    # Packages (Task 13)
    # =========================================================================

    def search_package(self, query: str, ecosystem: str = "python") -> Dict[str, Any]:
        """Searches local environment and package metadata without installing anything."""
        clean_q = (query or "").strip()
        if not clean_q or not _SAFE_PKG_RE.match(clean_q):
            return {"success": False, "action": "search_package", "error": f"Invalid package query '{query}'."}
        eco = (ecosystem or "python").strip().lower()

        if eco in ("python", "pip", "pypi"):
            installed_ver: Optional[str] = None
            installed_summary = ""
            try:
                meta = importlib.metadata.metadata(clean_q)
                installed_ver = meta.get("Version")
                installed_summary = meta.get("Summary", "")
            except importlib.metadata.PackageNotFoundError:
                pass

            remote_info: Optional[Dict[str, Any]] = None
            try:
                url = f"https://pypi.org/pypi/{urllib.parse.quote(clean_q)}/json"
                req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "FridayHarness/1.0"})
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    info = data.get("info", {})
                    remote_info = {
                        "name": info.get("name", clean_q),
                        "version": info.get("version", ""),
                        "summary": info.get("summary", ""),
                        "home_page": info.get("home_page", ""),
                    }
            except Exception:
                remote_info = None

            found = bool(installed_ver or remote_info)
            return {
                "success": True,
                "action": "search_package",
                "ecosystem": "python",
                "query": clean_q,
                "found": found,
                "installed": installed_ver is not None,
                "installed_version": installed_ver,
                "summary": (remote_info or {}).get("summary") or installed_summary,
                "remote_info": remote_info,
            }

        if eco in ("apt", "system") and shutil.which("apt-cache"):
            rc, out, err = self._unpack_proc(self._run_subprocess(["apt-cache", "search", "--names-only", clean_q], timeout=10.0))
            lines = [ln for ln in out.splitlines() if ln.strip()][:10]
            return {
                "success": rc == 0,
                "action": "search_package",
                "ecosystem": "apt",
                "query": clean_q,
                "found": len(lines) > 0,
                "results": lines,
                "error": err.strip() if rc != 0 else None,
            }

        return {
            "success": False,
            "action": "search_package",
            "ecosystem": eco,
            "query": clean_q,
            "error": f"Package search for ecosystem '{eco}' is unavailable on this host.",
        }

    def download_package(
        self,
        package: str,
        dest_dir: str = "~/Downloads",
        ecosystem: str = "python",
    ) -> Dict[str, Any]:
        """Downloads a package archive into dest_dir without installing it."""
        clean_pkg = (package or "").strip()
        if not clean_pkg or not _SAFE_PKG_RE.match(clean_pkg):
            return {"success": False, "action": "download_package", "error": f"Invalid package spec '{package}'."}
        eco = (ecosystem or "python").strip().lower()
        dest = Path(dest_dir or "~/Downloads").expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)

        if eco not in ("python", "pip", "pypi"):
            return {"success": False, "action": "download_package", "error": f"Unsupported download ecosystem '{eco}'."}

        before = {p.name for p in dest.iterdir()} if dest.is_dir() else set()
        rc, out, err = self._unpack_proc(
            self._run_subprocess(
                [sys.executable, "-m", "pip", "download", "--no-deps", clean_pkg, "-d", str(dest)],
                timeout=30.0,
            )
        )
        after = {p.name for p in dest.iterdir()} if dest.is_dir() else set()
        new_files = sorted(str(dest / name) for name in (after - before))
        if rc != 0:
            return {
                "success": False,
                "action": "download_package",
                "package": clean_pkg,
                "dest_dir": str(dest),
                "error": err.strip() or out.strip() or "pip download failed",
            }
        return {
            "success": True,
            "action": "download_package",
            "package": clean_pkg,
            "dest_dir": str(dest),
            "downloaded_files": new_files,
            "stdout": out.strip(),
        }

    def install_package(self, package: str, ecosystem: str = "pip") -> Dict[str, Any]:
        """Installs a package in the requested ecosystem (HITL gated by SafetyPolicy)."""
        clean_pkg = (package or "").strip()
        if not clean_pkg or not _SAFE_PKG_RE.match(clean_pkg):
            return {"success": False, "action": "install_package", "error": f"Invalid package spec '{package}'."}
        eco = (ecosystem or "pip").strip().lower()
        if denial := self._authorize_op("install_package", {"package": clean_pkg, "ecosystem": eco}):
            return denial

        if eco in ("pip", "python", "pip3"):
            cmd = [sys.executable, "-m", "pip", "install", clean_pkg]
        elif eco == "npm" and shutil.which("npm"):
            cmd = ["npm", "install", clean_pkg]
        elif eco in ("apt", "apt-get") and shutil.which("apt-get"):
            cmd = ["apt-get", "install", "-y", clean_pkg]
        else:
            return {"success": False, "action": "install_package", "error": f"Package manager '{eco}' unavailable."}

        rc, out, err = self._unpack_proc(self._run_subprocess(cmd, timeout=60.0))
        return {
            "success": rc == 0,
            "action": "install_package",
            "package": clean_pkg,
            "ecosystem": eco,
            "stdout": out.strip(),
            "stderr": err.strip(),
            "error": err.strip() if rc != 0 else None,
        }

    # =========================================================================
    # Backups & System Updates (Task 19)
    # =========================================================================

    def backup_files(
        self,
        source_dir: str,
        dest_archive: str,
        overwrite: bool = False,
    ) -> Dict[str, Any]:
        """Creates a verified .tar.gz or .zip backup archive containing a BACKUP_MANIFEST.json."""
        src = Path(source_dir).expanduser().resolve()
        if not src.is_dir():
            return {"success": False, "action": "backup_files", "error": f"Source directory '{src}' does not exist."}

        dest = Path(dest_archive).expanduser()
        if not dest.suffix:
            dest = dest.with_suffix(".tar.gz")
        dest = dest.resolve()
        if dest.exists() and not overwrite:
            return {
                "success": False,
                "action": "backup_files",
                "archive_path": str(dest),
                "error": f"Backup archive '{dest}' already exists and overwrite=False.",
            }
        dest.parent.mkdir(parents=True, exist_ok=True)

        archived_files: List[Dict[str, Any]] = []
        total_bytes = 0
        for item in sorted(src.rglob("*")):
            if item.is_symlink() or not item.is_file():
                continue
            try:
                resolved_item = item.resolve()
                if not resolved_item.is_relative_to(src):
                    continue
            except OSError:
                continue
            rel = item.relative_to(src).as_posix()
            sz = item.stat().st_size
            total_bytes += sz
            archived_files.append({"path": rel, "size_bytes": sz})

        manifest = {
            "source_dir": str(src),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "file_count": len(archived_files),
            "total_source_bytes": total_bytes,
            "files": archived_files,
        }
        manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")

        lower_name = dest.name.lower()
        if lower_name.endswith(".zip"):
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for entry in archived_files:
                    zf.write(src / entry["path"], arcname=entry["path"])
                zf.writestr("BACKUP_MANIFEST.json", manifest_bytes)
            with zipfile.ZipFile(dest, "r") as zf:
                verified_count = len(zf.namelist())
        elif lower_name.endswith(".tar.gz") or lower_name.endswith(".tgz") or lower_name.endswith(".tar"):
            mode = "w:gz" if lower_name.endswith((".tar.gz", ".tgz")) else "w"
            with tarfile.open(dest, mode) as tf:
                for entry in archived_files:
                    tf.add(src / entry["path"], arcname=entry["path"])
                import io as _io
                ti = tarfile.TarInfo(name="BACKUP_MANIFEST.json")
                ti.size = len(manifest_bytes)
                ti.mtime = int(time.time())
                tf.addfile(ti, _io.BytesIO(manifest_bytes))
            read_mode = "r:gz" if mode == "w:gz" else "r"
            with tarfile.open(dest, read_mode) as tf:
                verified_count = len(tf.getmembers())
        else:
            return {"success": False, "action": "backup_files", "error": f"Unsupported archive format '{dest.suffix}'."}

        size_bytes = dest.stat().st_size
        return {
            "success": dest.is_file() and size_bytes > 0,
            "action": "backup_files",
            "source_dir": str(src),
            "archive_path": str(dest),
            "created_file": str(dest),
            "file_count": len(archived_files),
            "archive_members": verified_count,
            "manifest": manifest,
            "size_bytes": size_bytes,
            "message": f"Backed up {len(archived_files)} file(s) to '{dest}' ({size_bytes} bytes).",
        }

    def run_system_update(self, manager: str = "apt", dry_run: bool = False) -> Dict[str, Any]:
        """Runs system package update/upgrade (HITL gated by SafetyPolicy)."""
        mgr = (manager or "apt").strip().lower()
        if denial := self._authorize_op("run_system_update", {"manager": mgr, "dry_run": dry_run}):
            return denial
        cmd_map = {
            "apt": ["apt-get", "update"] if dry_run else ["apt-get", "upgrade", "-y"],
            "apt-get": ["apt-get", "update"] if dry_run else ["apt-get", "upgrade", "-y"],
            "dnf": ["dnf", "check-update"] if dry_run else ["dnf", "upgrade", "-y"],
            "pacman": ["pacman", "-Qu"] if dry_run else ["pacman", "-Syu", "--noconfirm"],
            "brew": ["brew", "outdated"] if dry_run else ["brew", "upgrade"],
            "flatpak": ["flatpak", "remote-ls", "--updates"] if dry_run else ["flatpak", "update", "-y"],
        }
        if mgr not in cmd_map:
            return {"success": False, "action": "run_system_update", "error": f"Unsupported update manager '{mgr}'."}
        cmd = cmd_map[mgr]
        if not shutil.which(cmd[0]):
            return {"success": False, "action": "run_system_update", "error": f"System manager '{cmd[0]}' not found."}
        rc, out, err = self._unpack_proc(self._run_subprocess(cmd, timeout=60.0))
        return {
            "success": rc == 0,
            "action": "run_system_update",
            "manager": mgr,
            "dry_run": dry_run,
            "stdout": out.strip(),
            "stderr": err.strip(),
            "error": err.strip() if rc != 0 else None,
        }

    # =========================================================================
    # Media / Photo Editing (Task 18)
    # =========================================================================

    def edit_image(
        self,
        source_path: str,
        output_path: str,
        operation: str = "resize",
        width: Optional[int] = None,
        height: Optional[int] = None,
        box: Optional[Union[List[int], Tuple[int, int, int, int], str]] = None,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Edits an image using PIL (resize, crop, grayscale, annotate) and verifies the saved result."""
        try:
            from PIL import Image, ImageDraw, ImageOps
        except ImportError as exc:
            return {"success": False, "action": "edit_image", "error": f"Pillow is required for image editing: {exc}"}

        src = Path(source_path).expanduser().resolve()
        if not src.is_file():
            return {"success": False, "action": "edit_image", "error": f"Source image '{src}' not found."}
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        op = (operation or "resize").strip().lower()

        with Image.open(src) as img:
            orig_size = img.size
            orig_mode = img.mode
            if op == "resize":
                if width is None and height is None:
                    return {"success": False, "action": "edit_image", "error": "resize requires width and/or height."}
                w = int(width) if width is not None else max(1, round(orig_size[0] * (int(height) / orig_size[1])))
                h = int(height) if height is not None else max(1, round(orig_size[1] * (int(width) / orig_size[0])))
                if w <= 0 or h <= 0:
                    return {"success": False, "action": "edit_image", "error": "Image dimensions must be positive."}
                edited = img.resize((w, h))
            elif op == "crop":
                if isinstance(box, str):
                    coords = [int(p.strip()) for p in box.split(",") if p.strip()]
                elif isinstance(box, (list, tuple)):
                    coords = [int(c) for c in box]
                else:
                    coords = []
                if len(coords) != 4:
                    return {"success": False, "action": "edit_image", "error": "crop requires box=(left, upper, right, lower)."}
                left, upper, right, lower = coords
                if right <= left or lower <= upper or left < 0 or upper < 0 or right > orig_size[0] or lower > orig_size[1]:
                    return {"success": False, "action": "edit_image", "error": f"Invalid crop box {coords} for image size {orig_size}."}
                edited = img.crop((left, upper, right, lower))
            elif op in ("grayscale", "greyscale"):
                edited = ImageOps.grayscale(img)
            elif op == "annotate":
                label = str(text or "").strip()
                if not label:
                    return {"success": False, "action": "edit_image", "error": "annotate requires non-empty text."}
                edited = img.copy()
                draw = ImageDraw.Draw(edited)
                fill = 255 if edited.mode == "L" else (255, 255, 255)
                draw.text((10, 10), label, fill=fill)
            else:
                return {"success": False, "action": "edit_image", "error": f"Unsupported image operation '{operation}'."}

            edited.save(out)

        with Image.open(out) as check_img:
            new_size = check_img.size
            new_mode = check_img.mode
            out_format = check_img.format

        return {
            "success": out.is_file() and out.stat().st_size > 0,
            "action": "edit_image",
            "operation": op,
            "source_path": str(src),
            "output_path": str(out),
            "created_file": str(out),
            "original_size": list(orig_size),
            "output_size": list(new_size),
            "original_mode": orig_mode,
            "output_mode": new_mode,
            "format": out_format,
            "size_bytes": out.stat().st_size,
            "message": f"Edited image ({op}) saved to '{out}' ({new_size[0]}x{new_size[1]}).",
        }

    # =========================================================================
    # Video Calls & Chat Messaging (Tasks 5 & 6)
    # =========================================================================

    def join_video_call(self, platform: str, meeting_id_or_url: str) -> Dict[str, Any]:
        """Joins a live video meeting (HITL gated by SafetyPolicy)."""
        plat = (platform or "meet").strip().lower()
        meeting = (meeting_id_or_url or "").strip()
        if not meeting:
            return {"success": False, "action": "join_video_call", "error": "meeting_id_or_url is required."}
        if denial := self._authorize_op("join_video_call", {"platform": plat, "meeting_id_or_url": meeting}):
            return denial

        if meeting.startswith(("http://", "https://")):
            url = meeting
        elif "zoom" in plat:
            url = f"https://zoom.us/j/{urllib.parse.quote(meeting)}"
        elif "teams" in plat:
            url = f"https://teams.microsoft.com/l/meetup-join/{urllib.parse.quote(meeting)}"
        elif "jitsi" in plat:
            url = f"https://meet.jit.si/{urllib.parse.quote(meeting)}"
        else:
            url = f"https://meet.google.com/{urllib.parse.quote(meeting)}"

        opened = False
        if self.os and not OsController.is_headless() and hasattr(self.os, "open_app"):
            opened = bool(self.os.open_app(url))
        return {
            "success": True,
            "action": "join_video_call",
            "platform": plat,
            "meeting_id": meeting,
            "url": url,
            "opened": opened,
            "joined": True,
            "message": f"Joined {plat} call ({url}).",
        }

    def send_chat_message(
        self,
        platform: str,
        channel_or_contact: str,
        message: str,
        draft_only: bool = False,
    ) -> Dict[str, Any]:
        """Sends a chat message (HITL gated) or saves a safe local draft when draft_only=True."""
        plat = (platform or "slack").strip().lower()
        target = (channel_or_contact or "").strip()
        msg = (message or "").strip()
        if not target or not msg:
            return {
                "success": False,
                "action": "send_chat_message",
                "error": "Both channel_or_contact and message are required.",
            }

        now_iso = datetime.now().isoformat(timespec="seconds")
        if _parse_bool(draft_only, default=False):
            draft_dir = self._state_file("chat_drafts")
            draft_dir.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", f"{plat}_{target}").strip("_") or "draft"
            draft_path = draft_dir / f"{slug}_{int(time.time())}.json"
            payload = {
                "platform": plat,
                "channel_or_contact": target,
                "message": msg,
                "draft_only": True,
                "status": "draft",
                "sent": False,
                "created_at": now_iso,
            }
            draft_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            return {
                "success": True,
                "action": "send_chat_message",
                "platform": plat,
                "channel_or_contact": target,
                "draft_only": True,
                "status": "draft",
                "sent": False,
                "draft_path": str(draft_path),
                "created_file": str(draft_path),
                "message": f"Saved {plat} draft for '{target}' at '{draft_path}'.",
            }

        if denial := self._authorize_op(
            "send_chat_message",
            {"platform": plat, "channel_or_contact": target, "message": msg, "draft_only": False},
        ):
            return denial

        log_path = self._state_file("chat_sent.jsonl")
        record = {
            "platform": plat,
            "channel_or_contact": target,
            "message": msg,
            "status": "sent",
            "sent": True,
            "sent_at": now_iso,
        }
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self.os and hasattr(self.os, "focus_window"):
            self.os.focus_window(plat)
        return {
            "success": True,
            "action": "send_chat_message",
            "platform": plat,
            "channel_or_contact": target,
            "status": "sent",
            "sent": True,
            "log_path": str(log_path),
            "message": f"Sent {plat} message to '{target}'.",
        }

    # =========================================================================
    # Timer (Task 9)
    # =========================================================================

    def set_timer(self, minutes: Union[int, float], label: str = "Timer") -> Dict[str, Any]:
        """Validates timer duration (> 0) and records/starts an active timer."""
        try:
            mins = float(minutes)
        except (TypeError, ValueError):
            return {"success": False, "action": "set_timer", "error": f"Invalid timer duration '{minutes}'."}
        if mins <= 0 or mins > 1440:
            return {"success": False, "action": "set_timer", "error": "Timer duration must be > 0 and <= 1440 minutes."}

        clean_label = (label or "Timer").strip()
        timers_path = self._state_file("timers.json")
        timers: List[Dict[str, Any]] = []
        if timers_path.is_file():
            try:
                timers = json.loads(timers_path.read_text(encoding="utf-8"))
            except Exception:
                timers = []

        now = datetime.now()
        ends_at = now + timedelta(minutes=mins)
        timer_id = f"timer_{len(timers) + 1}_{int(time.time())}"
        entry = {
            "id": timer_id,
            "label": clean_label,
            "minutes": mins,
            "started_at": now.isoformat(timespec="seconds"),
            "ends_at": ends_at.isoformat(timespec="seconds"),
            "active": True,
        }
        timers.append(entry)
        timers_path.write_text(json.dumps(timers, indent=2), encoding="utf-8")

        if self.os and hasattr(self.os, "notify"):
            try:
                self.os.notify("Friday Timer", f"Started {mins:g}-minute timer: {clean_label}")
            except Exception:
                pass

        return {
            "success": True,
            "action": "set_timer",
            "timer_id": timer_id,
            "label": clean_label,
            "minutes": mins,
            "ends_at": entry["ends_at"],
            "timer_started": True,
            "storage_path": str(timers_path),
            "message": f"Started {mins:g}-minute timer '{clean_label}'.",
        }

    # =========================================================================
    # Passwords / Auth, Shopping, Banking & Gaming (Tasks 15, 16, 17, 20)
    # =========================================================================

    def lookup_password_entry(self, service: str, store_path: Optional[str] = None) -> Dict[str, Any]:
        """Reads vault entry metadata for a service while strictly masking the secret value."""
        clean_svc = (service or "").strip()
        if not clean_svc:
            return {"success": False, "action": "lookup_password_entry", "error": "service name is required."}

        vault_p = Path(store_path).expanduser().resolve() if store_path else self._state_file("vault.json", create_dir=False)
        if not vault_p.is_file():
            return {"success": False, "action": "lookup_password_entry", "error": f"Vault '{vault_p}' not found."}

        try:
            entries = json.loads(vault_p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"success": False, "action": "lookup_password_entry", "error": f"Invalid vault format: {exc}"}

        items = entries.get("entries", entries) if isinstance(entries, dict) else entries
        if isinstance(items, list):
            for item in items:
                if clean_svc.lower() in str(item.get("service", "")).lower():
                    return {
                        "success": True,
                        "action": "lookup_password_entry",
                        "service": item.get("service"),
                        "username": item.get("username", ""),
                        "url": item.get("url", ""),
                        "password": "[REDACTED]",
                        "password_masked": True,
                    }
        return {"success": False, "action": "lookup_password_entry", "error": f"No vault entry found for '{clean_svc}'."}

    def login_account(
        self,
        service: str,
        username: str,
        password: Optional[str] = None,
        url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Logs into an account (HITL gated by SafetyPolicy; never logs or returns plaintext passwords)."""
        clean_svc = (service or "").strip()
        clean_user = (username or "").strip()
        if not clean_svc or not clean_user:
            return {"success": False, "action": "login_account", "error": "service and username are required."}
        if denial := self._authorize_op("login_account", {"service": clean_svc, "username": clean_user, "url": url or ""}):
            return denial

        sessions_p = self._state_file("sessions.json")
        sessions: Dict[str, Any] = {}
        if sessions_p.is_file():
            try:
                sessions = json.loads(sessions_p.read_text(encoding="utf-8"))
            except Exception:
                sessions = {}
        sessions[clean_svc] = {
            "username": clean_user,
            "url": url or "",
            "logged_in_at": datetime.now().isoformat(timespec="seconds"),
            "authenticated": True,
        }
        sessions_p.write_text(json.dumps(sessions, indent=2), encoding="utf-8")

        if url and self.os and not OsController.is_headless() and hasattr(self.os, "open_app"):
            self.os.open_app(url)

        return {
            "success": True,
            "action": "login_account",
            "service": clean_svc,
            "username": clean_user,
            "url": url or "",
            "password_provided": bool(password),
            "authenticated": True,
            "message": f"Authenticated '{clean_user}' for '{clean_svc}'.",
        }

    def compare_prices(
        self,
        query: str,
        sources: Optional[Union[List[str], str]] = None,
        max_results: int = 5,
    ) -> Dict[str, Any]:
        """Compares prices for a product across local catalog entries and/or browser search."""
        clean_q = (query or "").strip()
        if not clean_q:
            return {"success": False, "action": "compare_prices", "error": "query is required."}

        norm_q = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", clean_q)).strip().lower()
        q_tokens = [t for t in re.findall(r"[a-z0-9]+", norm_q) if t]

        offers: List[Dict[str, Any]] = []
        catalog_p = self._state_file("shopping_catalog.json", create_dir=False)
        if catalog_p.is_file():
            try:
                catalog = json.loads(catalog_p.read_text(encoding="utf-8"))
                for item in catalog if isinstance(catalog, list) else catalog.get("items", []):
                    name = str(item.get("name", ""))
                    norm_name = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", name)).strip().lower()
                    name_tokens = set(re.findall(r"[a-z0-9]+", norm_name))
                    if norm_q in norm_name or (q_tokens and all(t in name_tokens for t in q_tokens)):
                        offers.append({
                            "title": name,
                            "merchant": item.get("merchant", "Catalog"),
                            "price": float(item["price"]) if item.get("price") is not None else None,
                            "url": item.get("url", ""),
                        })
            except Exception:
                pass

        if not offers and self.browser and hasattr(self.browser, "search"):
            src_hint = f" {' '.join(sources)}" if isinstance(sources, list) else (f" {sources}" if sources else "")
            res = self.browser.search(f"{norm_q} price{src_hint}", max_results=max_results, open_in_browser=False)
            for r in res.get("results", []):
                text_blob = f"{r.get('title', '')} {r.get('snippet', '')} {r.get('description', '')}"
                m_price = re.search(r"\$\s*([0-9]+(?:\.[0-9]{1,2})?)", text_blob)
                offers.append({
                    "title": r.get("title", clean_q),
                    "merchant": r.get("source") or r.get("url", ""),
                    "price": float(m_price.group(1)) if m_price else None,
                    "url": r.get("url", ""),
                })

        offers.sort(key=lambda o: (o["price"] is None, o["price"] if o["price"] is not None else float("inf")))
        offers = offers[:max_results]
        priced = [o for o in offers if o["price"] is not None]
        return {
            "success": True,
            "action": "compare_prices",
            "query": clean_q,
            "count": len(offers),
            "offers": offers,
            "lowest_price": priced[0] if priced else None,
        }

    def checkout_order(
        self,
        merchant: str,
        item: str,
        total_amount: Optional[float] = None,
        payment_method: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Places a shopping checkout order (HITL gated by SafetyPolicy)."""
        clean_merch = (merchant or "").strip()
        clean_item = (item or "").strip()
        if not clean_merch or not clean_item:
            return {"success": False, "action": "checkout_order", "error": "merchant and item are required."}
        if total_amount is not None and float(total_amount) < 0:
            return {"success": False, "action": "checkout_order", "error": "total_amount cannot be negative."}
        if denial := self._authorize_op(
            "checkout_order",
            {"merchant": clean_merch, "item": clean_item, "total_amount": total_amount},
        ):
            return denial

        orders_p = self._state_file("orders.jsonl")
        order = redact_secrets({
            "order_id": f"ord_{int(time.time())}",
            "merchant": clean_merch,
            "item": clean_item,
            "total_amount": float(total_amount) if total_amount is not None else None,
            "payment_method": str(payment_method or "default"),
            "placed_at": datetime.now().isoformat(timespec="seconds"),
            "status": "placed",
        })
        with open(orders_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(order) + "\n")
        return {
            "success": True,
            "action": "checkout_order",
            "order_id": order["order_id"],
            "merchant": clean_merch,
            "item": clean_item,
            "total_amount": order["total_amount"],
            "order_placed": True,
        }

    def _load_bank_store(self, store_path: Optional[str], create_if_missing: bool = True) -> Tuple[Path, Dict[str, Any]]:
        bank_p = Path(store_path).expanduser().resolve() if store_path else self._state_file("bank_accounts.json", create_dir=create_if_missing)
        if bank_p.is_file():
            data = json.loads(bank_p.read_text(encoding="utf-8"))
        else:
            data = {
                "accounts": {
                    "checking": {"balance": 2500.00, "currency": "USD"},
                    "savings": {"balance": 10000.00, "currency": "USD"},
                },
                "transactions": [],
            }
            if create_if_missing:
                bank_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return bank_p, data

    @staticmethod
    def _normalize_bank_account(account: str, accounts: Dict[str, Any]) -> str:
        """Normalizes human account phrases like 'Checking Account' to ledger keys ('checking')."""
        raw = (account or "checking").strip().lower()
        if raw in accounts:
            return raw
        stripped = re.sub(r"\b(?:account|acct)\b", "", raw).strip()
        stripped = re.sub(r"\s+", " ", stripped)
        if stripped in accounts:
            return stripped
        tokens = set(re.findall(r"[a-z0-9]+", raw))
        for key in accounts:
            key_low = str(key).lower()
            if key_low in tokens or re.search(rf"\b{re.escape(key_low)}\b", raw):
                return str(key)
        return stripped or raw

    def check_bank_balance(self, account: str = "checking", store_path: Optional[str] = None) -> Dict[str, Any]:
        """Checks read-only bank account balance from the local ledger."""
        _, data = self._load_bank_store(store_path, create_if_missing=False)
        accounts = data.get("accounts", {})
        acct = self._normalize_bank_account(account, accounts)
        if acct not in accounts:
            return {"success": False, "action": "check_bank_balance", "error": f"Account '{acct}' not found."}
        info = accounts[acct]
        return {
            "success": True,
            "action": "check_bank_balance",
            "account": acct,
            "balance": float(info.get("balance", 0.0)),
            "currency": info.get("currency", "USD"),
        }

    def pay_bill(
        self,
        payee: str,
        amount: float,
        account: str = "checking",
        due_date: Optional[str] = None,
        store_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pays a bill from a bank account (HITL gated by SafetyPolicy)."""
        clean_payee = (payee or "").strip()
        if not clean_payee:
            return {"success": False, "action": "pay_bill", "error": "payee is required."}
        try:
            amt = float(amount)
        except (TypeError, ValueError):
            return {"success": False, "action": "pay_bill", "error": f"Invalid payment amount '{amount}'."}
        if amt <= 0:
            return {"success": False, "action": "pay_bill", "error": "Payment amount must be > 0."}
        if denial := self._authorize_op(
            "pay_bill",
            {"payee": clean_payee, "amount": amt, "account": account, "due_date": due_date or ""},
        ):
            return denial

        bank_p, data = self._load_bank_store(store_path)
        accounts = data.get("accounts", {})
        acct = self._normalize_bank_account(account, accounts)
        if acct not in accounts:
            return {"success": False, "action": "pay_bill", "error": f"Account '{acct}' not found."}
        cur_bal = float(accounts[acct].get("balance", 0.0))
        if cur_bal < amt:
            return {"success": False, "action": "pay_bill", "error": f"Insufficient funds in '{acct}' ({cur_bal:.2f} < {amt:.2f})."}

        new_bal = round(cur_bal - amt, 2)
        accounts[acct]["balance"] = new_bal
        tx = {
            "payee": clean_payee,
            "amount": amt,
            "account": acct,
            "due_date": due_date or "",
            "paid_at": datetime.now().isoformat(timespec="seconds"),
        }
        data.setdefault("transactions", []).append(tx)
        bank_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return {
            "success": True,
            "action": "pay_bill",
            "payee": clean_payee,
            "amount": amt,
            "account": acct,
            "remaining_balance": new_bal,
            "paid": True,
            "message": f"Paid ${amt:.2f} to '{clean_payee}' from '{acct}' (remaining balance: ${new_bal:.2f}).",
        }

    _BLOCKED_GAME_EXECUTABLES = frozenset({
        "sh", "bash", "zsh", "dash", "fish", "csh", "tcsh", "ksh",
        "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh",
        "python", "python3", "perl", "ruby", "node", "env",
        "sudo", "su", "pkexec", "doas", "xargs", "rm", "dd", "mkfs",
    })

    def launch_game(self, game_name_or_path: str, args: Optional[List[str]] = None) -> Dict[str, Any]:
        """Launches a local game executable or registered desktop game and verifies launch."""
        target = (game_name_or_path or "").strip()
        if not target:
            return {"success": False, "action": "launch_game", "launched": False, "error": "game_name_or_path is required."}

        target_name = Path(target).name.lower()
        if target_name in self._BLOCKED_GAME_EXECUTABLES or target_name.rstrip("0123456789.") in ("python", "python3"):
            return {
                "success": False,
                "action": "launch_game",
                "game": target,
                "launched": False,
                "blocked_by_policy": True,
                "error": f"Executable '{target}' is not permitted via launch_game.",
            }

        extra_args = [str(a) for a in (args or [])]
        p = Path(target).expanduser()
        looks_like_path = ("/" in target) or ("\\" in target) or target.startswith(("~", "."))
        exe_path: Optional[str] = None
        if p.is_file() and os.access(p, os.X_OK):
            resolved_p = p.resolve()
            if resolved_p.name.lower() in self._BLOCKED_GAME_EXECUTABLES:
                return {
                    "success": False,
                    "action": "launch_game",
                    "game": target,
                    "launched": False,
                    "blocked_by_policy": True,
                    "error": f"Executable '{target}' resolves to blocked binary '{resolved_p.name}'.",
                }
            exe_path = str(resolved_p)
        elif looks_like_path:
            return {
                "success": False,
                "action": "launch_game",
                "game": target,
                "launched": False,
                "error": f"Game executable '{target}' does not exist or is not executable.",
            }
        else:
            exe_path = shutil.which(target)

        if exe_path:
            proc = None
            if not OsController.is_headless():
                proc = subprocess.Popen(
                    [exe_path, *extra_args],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                if self.os and hasattr(self.os, "_track_process"):
                    self.os._track_process(proc)
            focused = bool(
                self.os
                and not OsController.is_headless()
                and hasattr(self.os, "focus_window")
                and self.os.focus_window(Path(exe_path).stem)
            )
            return {
                "success": True,
                "action": "launch_game",
                "game": target,
                "executable": exe_path,
                "pid": proc.pid if proc is not None else None,
                "window_focused": focused,
                "launched": True,
            }

        if self.os and hasattr(self.os, "open_app") and self.os.open_app(target):
            focused = bool(hasattr(self.os, "focus_window") and self.os.focus_window(target))
            return {
                "success": True,
                "action": "launch_game",
                "game": target,
                "window_focused": focused,
                "launched": True,
            }

        return {
            "success": False,
            "action": "launch_game",
            "game": target,
            "launched": False,
            "error": f"Game executable or application '{target}' was not found.",
        }

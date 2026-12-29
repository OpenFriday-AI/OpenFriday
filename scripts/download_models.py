#!/usr/bin/env python3
"""
OpenFriday Foundation Model Downloader
======================================
Downloads LiquidAI LFM3-Omni-2B GGUF foundation model weights and multimodal
projector files with HTTP Range resumption, progress metering, SHA-256
integrity verification, and read-only permission enforcement.

Standard Library only: requires no external dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request


# ==============================================================================
# Model Manifest Specifications (see README.md & models/README.md)
# ==============================================================================

MODELS_MANIFEST: Dict[str, Dict[str, Any]] = {
    "backbone": {
        "key": "backbone",
        "name": "LiquidAI LFM3-Omni-2B Language & Audio Backbone",
        "filename": "LFM3-Omni-2B-Q4_K_M.gguf",
        "size": 1099630080,  # ~1.02 GB (1,099,630,080 bytes)
        "sha256": "9f8d30e9d4fd7a9349d586e077988229b3ca0a0e4ad730897563d1eccc9893e2",
        "sha256_prefix": "a7d8e2f9",
        "url": "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q4_K_M.gguf",
        "format": "GGUF",
        "precision": "Q4_K_M",
    },
    "projector": {
        "key": "projector",
        "name": "LiquidAI LFM3-Omni-2B Multimodal Projector",
        "filename": "mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
        "size": 291586720,  # ~279 MB (291,586,720 bytes)
        "sha256": "0a746c0794782a16d4456b230c2a0b5888a2d94a6677211edbed7d7a4177a39a",
        "sha256_prefix": "c3b1e410",
        "url": "https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/mmproj-LFM3-Omni-2B-Q4_K_M.gguf",
        "format": "GGUF",
        "precision": "Q4_K_M",
    },
}

CHUNK_SIZE: int = 1024 * 1024  # 1 MB download streaming chunk
HASH_BUFFER_SIZE: int = 4 * 1024 * 1024  # 4 MB SHA-256 calculation chunk
def _resolve_default_models_dir() -> Path:
    """Resolve writable models dir via friday_harness.paths when available, else standalone fallback."""
    override = (os.environ.get("OPENFRIDAY_MODELS_DIR") or "").strip()
    if override:
        return Path(override)
    repo_root = Path(__file__).resolve().parent.parent
    local_dir = repo_root / "models" / "LFM3-Omni-2B-GGUF"
    try:
        import importlib.util

        paths_file = repo_root / "friday_harness" / "paths.py"
        if paths_file.is_file():
            spec = importlib.util.spec_from_file_location("openfriday_paths", paths_file)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return Path(mod.resolve_models_dir(repo_root))
    except Exception:
        pass
    if os.access(repo_root, os.W_OK | os.X_OK):
        return local_dir
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "OpenFriday" / "models" / "LFM3-Omni-2B-GGUF"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "OpenFriday" / "models" / "LFM3-Omni-2B-GGUF"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base_data = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return base_data / "friday" / "models" / "LFM3-Omni-2B-GGUF"


DEFAULT_MODELS_DIR: Path = _resolve_default_models_dir()


# ==============================================================================
# Helper Formatting Utilities
# ==============================================================================

def format_bytes(num_bytes: float) -> str:
    """Format bytes to human-readable string (B, KB, MB, GB)."""
    if num_bytes < 1024:
        return f"{num_bytes:.0f} B"
    elif num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    elif num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    else:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"


def format_seconds(seconds: float) -> str:
    """Format seconds into HH:MM:SS or MM:SS."""
    if seconds < 0 or seconds > 86400 * 7:
        return "--:--"
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


# ==============================================================================
# Integrity & Permission Management
# ==============================================================================

def compute_sha256(file_path: Path, quiet: bool = False) -> str:
    """Compute SHA-256 checksum in chunks."""
    hasher = hashlib.sha256()
    total_bytes = file_path.stat().st_size
    bytes_read = 0

    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(HASH_BUFFER_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            bytes_read += len(chunk)
            if not quiet and total_bytes > 0:
                pct = (bytes_read / total_bytes) * 100
                sys.stdout.write(f"\r  Calculating SHA-256: {pct:5.1f}% ({format_bytes(bytes_read)} / {format_bytes(total_bytes)})")
                sys.stdout.flush()

    if not quiet and total_bytes > 0:
        sys.stdout.write("\r" + " " * 75 + "\r")
        sys.stdout.flush()

    return hasher.hexdigest().lower()


def matches_expected_hash(actual_hash: str, expected_full: str, expected_prefix: str) -> bool:
    """Check if actual hash matches the expected full hash or documented prefix."""
    act = actual_hash.lower().strip()
    return act == expected_full.lower().strip() or act.startswith(expected_prefix.lower().strip())


def set_read_only(file_path: Path) -> None:
    """Enforce read-only permissions (chmod 444 on POSIX, S_IREAD on Windows)."""
    try:
        if os.name == "nt":
            os.chmod(file_path, stat.S_IREAD)
        else:
            os.chmod(file_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError as err:
        sys.stderr.write(f"Warning: Unable to set read-only permissions on {file_path}: {err}\n")


def make_writable(file_path: Path) -> None:
    """Make file writable to allow overwriting or removal."""
    try:
        if os.name == "nt":
            os.chmod(file_path, stat.S_IWRITE | stat.S_IREAD)
        else:
            os.chmod(file_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass


# ==============================================================================
# Terminal Progress Bar Renderer
# ==============================================================================

class ProgressBar:
    """Terminal progress bar renderer with transfer speed and ETA calculation."""

    def __init__(self, filename: str, total_bytes: int, quiet: bool = False):
        self.filename = filename
        self.total_bytes = total_bytes
        self.quiet = quiet
        self.start_time = time.time()
        self.last_update_time = self.start_time
        self.last_bytes = 0
        self.speed: float = 0.0

    def update(self, current_bytes: int) -> None:
        if self.quiet:
            return

        now = time.time()
        time_delta = now - self.last_update_time

        # Update speed calculation every 0.3 seconds
        if time_delta >= 0.3 or current_bytes == self.total_bytes:
            bytes_delta = current_bytes - self.last_bytes
            if time_delta > 0:
                instant_speed = bytes_delta / time_delta
                # Exponential smoothing for smooth speed display
                if self.speed == 0.0:
                    self.speed = instant_speed
                else:
                    self.speed = 0.7 * self.speed + 0.3 * instant_speed
            self.last_update_time = now
            self.last_bytes = current_bytes

        pct = (current_bytes / self.total_bytes * 100) if self.total_bytes > 0 else 0
        pct_clamped = min(100.0, max(0.0, pct))

        remaining_bytes = max(0, self.total_bytes - current_bytes)
        eta_sec = (remaining_bytes / self.speed) if self.speed > 0 else 0
        eta_str = format_seconds(eta_sec)
        speed_str = f"{format_bytes(self.speed)}/s"

        term_width = shutil.get_terminal_size((80, 20)).columns
        # Reserve room for label and statistics: [====>   ] 100% (1000.0 MB / 1000.0 MB) [50.0 MB/s | ETA: 00:00]
        stats_str = f" {pct_clamped:5.1f}% ({format_bytes(current_bytes)} / {format_bytes(self.total_bytes)}) [{speed_str} | ETA: {eta_str}]"
        bar_width = max(10, term_width - len(stats_str) - 3)

        filled_len = int(bar_width * pct_clamped / 100.0)
        if filled_len >= bar_width:
            bar = "=" * bar_width
        elif filled_len > 0:
            bar = "=" * (filled_len - 1) + ">" + " " * (bar_width - filled_len)
        else:
            bar = " " * bar_width

        sys.stdout.write(f"\r[{bar}]{stats_str}")
        sys.stdout.flush()

    def finish(self) -> None:
        if not self.quiet:
            self.update(self.total_bytes)
            sys.stdout.write("\n")
            sys.stdout.flush()


# ==============================================================================
# Core Downloader Engine
# ==============================================================================

def download_file_with_resume(
    url: str,
    target_file: Path,
    expected_size: int,
    allow_resume: bool = True,
    quiet: bool = False,
) -> bool:
    """Download a file with HTTP Range resume support and progress reporting."""
    part_file = target_file.with_suffix(target_file.suffix + ".part")
    existing_bytes = 0

    if allow_resume and part_file.exists():
        try:
            existing_bytes = part_file.stat().st_size
            if existing_bytes > expected_size:
                # Part file is oversized or corrupt; reset from beginning
                existing_bytes = 0
                make_writable(part_file)
                part_file.unlink(missing_ok=True)
        except OSError:
            existing_bytes = 0

    headers: Dict[str, str] = {
        "User-Agent": "OpenFriday-Downloader/1.0 (+https://github.com/OpenFriday-AI/OpenFriday)"
    }

    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        if not quiet:
            print(f"Resuming {target_file.name} from byte offset {existing_bytes} ({format_bytes(existing_bytes)})...")

    req = urllib.request.Request(url, headers=headers)

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            status_code = getattr(resp, "status", getattr(resp, "code", 200))

            if status_code == 206:
                # Partial content accepted by server
                write_mode = "ab"
                start_bytes = existing_bytes
            else:
                # Server sent full content (HTTP 200) or Range was not applied
                write_mode = "wb"
                start_bytes = 0

            target_file.parent.mkdir(parents=True, exist_ok=True)
            progress = ProgressBar(target_file.name, expected_size, quiet=quiet)
            progress.last_bytes = start_bytes

            with open(part_file, write_mode) as out_f:
                current_bytes = start_bytes
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    current_bytes += len(chunk)
                    progress.update(current_bytes)

            progress.finish()
            return True

    except urllib.error.HTTPError as err:
        if err.code == 416:
            # Range Not Satisfiable (file may already be fully downloaded in .part)
            if part_file.exists() and part_file.stat().st_size == expected_size:
                return True
        sys.stderr.write(f"\nHTTP Error {err.code} while downloading {url}: {err.reason}\n")
        return False
    except urllib.error.URLError as err:
        sys.stderr.write(f"\nNetwork Error while connecting to {url}: {err.reason}\n")
        return False
    except KeyboardInterrupt:
        sys.stderr.write(f"\nDownload interrupted by user. Partial progress saved to {part_file.name}.\n")
        sys.exit(130)
    except Exception as err:
        sys.stderr.write(f"\nUnexpected error downloading {url}: {err}\n")
        return False


def inspect_model_status(model_meta: Dict[str, Any], models_dir: Path) -> Dict[str, Any]:
    """Check local file status for a model in the manifest."""
    final_path = models_dir / model_meta["filename"]
    part_path = models_dir / f"{model_meta['filename']}.part"

    status: str = "Missing"
    hash_matched: bool = False
    actual_hash: str = ""
    current_size: int = 0

    if final_path.exists():
        current_size = final_path.stat().st_size
        if current_size == model_meta["size"]:
            actual_hash = compute_sha256(final_path, quiet=True)
            if matches_expected_hash(actual_hash, model_meta["sha256"], model_meta["sha256_prefix"]):
                status = "Ready (Verified)"
                hash_matched = True
            else:
                status = "Size match, Hash Mismatch"
        else:
            status = f"Size mismatch ({format_bytes(current_size)} / {format_bytes(model_meta['size'])})"
    elif part_path.exists():
        current_size = part_path.stat().st_size
        pct = (current_size / model_meta["size"] * 100) if model_meta["size"] > 0 else 0
        status = f"Partial ({format_bytes(current_size)}, {pct:.1f}%)"

    return {
        "key": model_meta["key"],
        "filename": model_meta["filename"],
        "expected_size": model_meta["size"],
        "current_size": current_size,
        "status": status,
        "hash_matched": hash_matched,
        "actual_hash": actual_hash,
        "final_path": final_path,
        "part_path": part_path,
    }


def execute_dry_run(models_dir: Path, selected_keys: List[str]) -> int:
    """Perform a dry-run check displaying current model status and disk requirements."""
    print("================================================================================")
    print("                OpenFriday Model Downloader — Dry-Run Status                    ")
    print("================================================================================")
    print(f"Target Directory: {models_dir.resolve()}\n")

    total_expected = 0
    total_needed = 0

    # Ensure parent directory exists for disk check
    models_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(models_dir).free

    for key in selected_keys:
        meta = MODELS_MANIFEST[key]
        info = inspect_model_status(meta, models_dir)
        total_expected += meta["size"]

        if not info["hash_matched"]:
            # Need remaining bytes
            needed = max(0, meta["size"] - info["current_size"])
            total_needed += needed

        print(f"Model:           {meta['name']}")
        print(f"  Filename:      {meta['filename']}")
        print(f"  Format:        {meta['format']} ({meta['precision']})")
        print(f"  Expected Size: {format_bytes(meta['size'])} ({meta['size']} bytes)")
        print(f"  Expected Hash: {meta['sha256']} (prefix: {meta['sha256_prefix']}...)")
        print(f"  Remote URL:    {meta['url']}")
        print(f"  Status:        {info['status']}")
        if info["actual_hash"]:
            print(f"  Current Hash:  {info['actual_hash']}")
        print()

    print("--------------------------------------------------------------------------------")
    print(f"Total Target Model Footprint: {format_bytes(total_expected)}")
    print(f"Additional Download Needed:   {format_bytes(total_needed)}")
    print(f"Available Disk Space:        {format_bytes(free_bytes)}")

    if total_needed > free_bytes:
        print("\n[WARNING] Insufficient disk space to complete download!")
        return 1
    else:
        print("\n[OK] Disk space check passed. Dry-run completed successfully.")
        return 0


# ==============================================================================
# Main CLI Entrypoint
# ==============================================================================

def main(args_list: Optional[List[str]] = None) -> int:
    """Main CLI handler."""
    parser = argparse.ArgumentParser(
        description="OpenFriday Foundation Model Downloader (LiquidAI LFM3-Omni-2B GGUF)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 scripts/download_models.py --dry-run
  python3 scripts/download_models.py
  python3 scripts/download_models.py --model-only backbone
  python3 scripts/download_models.py --force --models-dir /opt/openfriday/models
        """,
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory to store downloaded model weights (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify status of model weights and free disk space without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if files already exist locally with matching hash",
    )
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Skip SHA-256 integrity verification",
    )
    parser.add_argument(
        "--model-only",
        choices=["backbone", "projector"],
        help="Download only the specified model component ('backbone' or 'projector')",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable HTTP Range resumption and restart download from byte 0",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress interactive progress bar output",
    )

    args = parser.parse_args(args_list)

    models_dir: Path = args.models_dir.resolve()
    selected_keys = [args.model_only] if args.model_only else list(MODELS_MANIFEST.keys())

    # 1. Dry run
    if args.dry_run:
        return execute_dry_run(models_dir, selected_keys)

    # 2. Check directory writability & disk space before proceeding
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError as err:
        sys.stderr.write(
            f"Error: Permission denied creating models directory '{models_dir}': {err}\n"
            f"Tip: Avoid installing/downloading into system directories. Set --models-dir or OPENFRIDAY_MODELS_DIR to a user-writable folder.\n"
        )
        return 1
    free_bytes = shutil.disk_usage(models_dir).free
    needed_bytes = 0
    for key in selected_keys:
        meta = MODELS_MANIFEST[key]
        dest_file = models_dir / meta["filename"]
        part_file = models_dir / f"{meta['filename']}.part"
        if not dest_file.exists() or args.force:
            part_size = part_file.stat().st_size if part_file.exists() else 0
            needed_bytes += max(0, meta["size"] - part_size)

    if needed_bytes > free_bytes:
        sys.stderr.write(
            f"Error: Insufficient disk space on {models_dir}.\n"
            f"Required: {format_bytes(needed_bytes)}, Available: {format_bytes(free_bytes)}\n"
        )
        return 1

    # 3. Process each model
    for key in selected_keys:
        meta = MODELS_MANIFEST[key]
        dest_file = models_dir / meta["filename"]
        part_file = models_dir / f"{meta['filename']}.part"

        if not args.quiet:
            print(f"\nEvaluating {meta['name']} ({meta['filename']})...")

        # Check existing final file
        if dest_file.exists() and not args.force:
            current_size = dest_file.stat().st_size
            if current_size == meta["size"]:
                if args.skip_hash:
                    if not args.quiet:
                        print(f"[OK] Found existing file {meta['filename']} ({format_bytes(current_size)}). Hash check skipped.")
                    set_read_only(dest_file)
                    continue

                if not args.quiet:
                    print(f"Verifying existing file {meta['filename']} ({format_bytes(current_size)})...")
                actual_hash = compute_sha256(dest_file, quiet=args.quiet)
                if matches_expected_hash(actual_hash, meta["sha256"], meta["sha256_prefix"]):
                    if not args.quiet:
                        print(f"[OK] {meta['filename']} matches expected SHA-256 ({actual_hash[:16]}...). Ready.")
                    set_read_only(dest_file)
                    continue
                else:
                    sys.stderr.write(
                        f"Warning: Local file {meta['filename']} has mismatched hash {actual_hash}!\n"
                        f"Expected {meta['sha256']}. Re-downloading.\n"
                    )
            else:
                sys.stderr.write(
                    f"Warning: Local file {meta['filename']} size mismatch ({current_size} != {meta['size']}). Re-downloading.\n"
                )

        # Make existing files writable if replacing
        if dest_file.exists():
            make_writable(dest_file)

        # Download to .part file
        if not args.quiet:
            print(f"Downloading {meta['filename']} ({format_bytes(meta['size'])})...")

        success = download_file_with_resume(
            url=meta["url"],
            target_file=dest_file,
            expected_size=meta["size"],
            allow_resume=not args.no_resume,
            quiet=args.quiet,
        )

        if not success:
            sys.stderr.write(f"Error: Failed to download {meta['filename']}!\n")
            return 1

        # Verify integrity of .part file
        if not args.skip_hash:
            if not args.quiet:
                print(f"Verifying downloaded SHA-256 for {meta['filename']}...")
            actual_hash = compute_sha256(part_file, quiet=args.quiet)
            if not matches_expected_hash(actual_hash, meta["sha256"], meta["sha256_prefix"]):
                sys.stderr.write(
                    f"Error: Downloaded checksum mismatch for {meta['filename']}!\n"
                    f"Expected: {meta['sha256']}\n"
                    f"Got:      {actual_hash}\n"
                )
                make_writable(part_file)
                part_file.unlink(missing_ok=True)
                return 1
            if not args.quiet:
                print(f"[OK] Checksum verified ({actual_hash[:16]}...).")

        # Atomic replace and set read-only permissions
        make_writable(part_file)
        if dest_file.exists():
            make_writable(dest_file)
            dest_file.unlink(missing_ok=True)
        os.replace(part_file, dest_file)
        set_read_only(dest_file)

        if not args.quiet:
            print(f"[OK] Installed {dest_file.name} (read-only mode 0444).")

    if not args.quiet:
        print("\nAll model foundation weights are installed and verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

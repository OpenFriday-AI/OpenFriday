#!/usr/bin/env python3
"""
OpenFriday — Cross-Platform llama.cpp (llama-server) Installer
==============================================================
Zero-dependency (Python stdlib only) utility that detects the host OS,
CPU architecture, and GPU acceleration backend (Metal / Vulkan / CUDA / CPU),
locates an existing ``llama-server`` installation, or downloads and extracts
official prebuilt binaries from ``ggml-org/llama.cpp`` GitHub Releases.

Usage:
    python3 scripts/install_llama_cpp.py
    python3 scripts/install_llama_cpp.py --dry-run
    python3 scripts/install_llama_cpp.py --version b5000 --force
    python3 scripts/install_llama_cpp.py --target-dir /path/to/bin
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

GITHUB_REPO = "ggml-org/llama.cpp"
GITHUB_API_BASE = f"https://api.github.com/repos/{GITHUB_REPO}/releases"
GITHUB_RELEASES_URL = f"https://github.com/{GITHUB_REPO}/releases"
USER_AGENT = "OpenFriday-Installer/0.2.0"

ROOT_DIR = Path(__file__).resolve().parent.parent


def _resolve_default_target_dir() -> Path:
    """Resolve writable llama-server target dir (stdlib-only)."""
    override = (os.environ.get("OPENFRIDAY_LLAMA_DIR") or "").strip()
    if override:
        return Path(override)
    local_dir = ROOT_DIR / "lfm3_inference_engines" / "bin"
    try:
        import importlib.util

        paths_file = ROOT_DIR / "friday_harness" / "paths.py"
        if paths_file.is_file():
            spec = importlib.util.spec_from_file_location("openfriday_paths", paths_file)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return Path(mod.resolve_llama_bin_dir(ROOT_DIR))
    except Exception:
        pass
    if os.access(ROOT_DIR, os.W_OK | os.X_OK):
        return local_dir
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "OpenFriday" / "bin"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "OpenFriday" / "bin"
    xdg_data = os.environ.get("XDG_DATA_HOME")
    base_data = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
    return base_data / "friday" / "bin"


DEFAULT_TARGET_DIR = _resolve_default_target_dir()


@dataclasses.dataclass(frozen=True)
class PlatformInfo:
    os_name: str      # "linux" | "darwin" | "windows"
    arch: str         # "x86_64" | "arm64"
    gpu_backend: str  # "metal" | "cuda" | "vulkan" | "cpu"


def normalize_os(raw_os: Optional[str] = None) -> str:
    """Normalize OS identifier to 'linux', 'darwin', or 'windows'."""
    val = (raw_os or platform.system() or sys.platform).strip().lower()
    if val.startswith("darwin") or val == "macos" or val == "osx":
        return "darwin"
    if val.startswith("win") or val in ("cygwin", "msys"):
        return "windows"
    return "linux"


def normalize_arch(raw_arch: Optional[str] = None) -> str:
    """Normalize CPU architecture to 'x86_64' or 'arm64'."""
    val = (raw_arch or platform.machine() or "").strip().lower()
    if val in ("arm64", "aarch64", "armv8l", "armv8b"):
        return "arm64"
    if val in ("x86_64", "amd64", "x64", "i686", "i386", "x86"):
        return "x86_64"
    return val or "x86_64"


def _command_succeeds(cmd: Sequence[str], timeout: float = 3.0) -> bool:
    """Return True if an external probe command exits with status 0."""
    try:
        res = subprocess.run(
            list(cmd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
        return res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def detect_gpu_backend(os_name: Optional[str] = None) -> str:
    """Best-effort detection of preferred GPU backend for llama.cpp."""
    resolved_os = normalize_os(os_name)

    if resolved_os == "darwin":
        return "metal"

    # Prefer CUDA when an NVIDIA GPU / driver is present
    if shutil.which("nvidia-smi") and _command_succeeds(["nvidia-smi", "-L"]):
        return "cuda"
    if os.environ.get("CUDA_PATH") or (resolved_os == "linux" and Path("/usr/local/cuda").is_dir()):
        return "cuda"

    # Vulkan detection (Linux & Windows)
    if shutil.which("vulkaninfo") and _command_succeeds(["vulkaninfo", "--summary"]):
        return "vulkan"
    if resolved_os == "linux":
        vulkan_libs = (
            Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1"),
            Path("/usr/lib64/libvulkan.so.1"),
            Path("/usr/lib/libvulkan.so.1"),
            Path("/usr/lib/aarch64-linux-gnu/libvulkan.so.1"),
        )
        if any(p.exists() for p in vulkan_libs):
            return "vulkan"
    elif resolved_os == "windows":
        sys_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
        if (sys_root / "System32" / "vulkan-1.dll").exists():
            return "vulkan"

    return "cpu"


def detect_platform(backend_override: str = "auto") -> PlatformInfo:
    """Detect OS, CPU architecture, and GPU backend."""
    os_name = normalize_os()
    arch = normalize_arch()
    if backend_override and backend_override != "auto":
        gpu_backend = backend_override.lower()
    else:
        gpu_backend = detect_gpu_backend(os_name)
    return PlatformInfo(os_name=os_name, arch=arch, gpu_backend=gpu_backend)


def binary_filename(os_name: Optional[str] = None) -> str:
    """Return the platform-specific llama-server binary filename."""
    return "llama-server.exe" if normalize_os(os_name) == "windows" else "llama-server"


def find_existing_llama_server(
    target_dir: Path = DEFAULT_TARGET_DIR,
    os_name: Optional[str] = None,
    search_path: Optional[str] = None,
) -> Optional[Path]:
    """Locate an existing llama-server binary in target_dir or on PATH."""
    exe_name = binary_filename(os_name)
    local_candidate = Path(target_dir) / exe_name
    if local_candidate.is_file():
        if normalize_os(os_name) == "windows" or os.access(local_candidate, os.X_OK):
            return local_candidate.resolve()

    found_on_path = shutil.which(exe_name, path=search_path)
    if found_on_path:
        return Path(found_on_path).resolve()

    return None


def _is_archive(name: str) -> bool:
    low = name.lower()
    return low.endswith(".tar.gz") or low.endswith(".tgz") or low.endswith(".zip")


def select_release_asset(
    assets: Iterable[Dict[str, object]],
    os_name: str,
    arch: str,
    gpu_backend: str,
) -> Optional[Dict[str, object]]:
    """
    Choose the best matching ggml-org/llama.cpp release asset for the given
    (os_name, arch, gpu_backend) triple.
    """
    os_name = normalize_os(os_name)
    arch = normalize_arch(arch)
    gpu_backend = (gpu_backend or "cpu").lower()

    os_tokens = {
        "linux": ("ubuntu", "linux"),
        "darwin": ("macos", "darwin", "osx"),
        "windows": ("win", "windows"),
    }[os_name]

    arch_tokens = {
        "x86_64": ("x64", "x86_64", "amd64"),
        "arm64": ("arm64", "aarch64"),
    }.get(arch, (arch,))

    best_score = -1
    best_asset: Optional[Dict[str, object]] = None

    for asset in assets:
        name = str(asset.get("name") or "")
        low = name.lower()
        if not name or not _is_archive(low):
            continue

        # Skip non-server / helper-only packages
        if any(skip in low for skip in ("cudart-", "xcframework", "sha256", ".sig", "source", "sycl", "hip-", "rocm")):
            continue
        if "bin-" not in low and "llama-" not in low:
            continue

        # OS match is mandatory
        if not any(tok in low for tok in os_tokens):
            continue

        # Architecture match is mandatory
        if not any(tok in low for tok in arch_tokens):
            continue

        score = 100

        # Prefer official llama-*-bin-* archives
        if "bin-" in low:
            score += 20

        # Backend scoring
        if os_name == "darwin":
            # macOS universal/arm64 builds include Metal by default
            if "metal" in low or arch == "arm64":
                score += 25
        elif gpu_backend == "vulkan":
            if "vulkan" in low:
                score += 40
            elif "cuda" in low:
                score -= 20
            elif "cpu" in low or ("cuda" not in low and "opencl" not in low and "kompute" not in low):
                score += 10
        elif gpu_backend == "cuda":
            if "cuda" in low:
                score += 40
                if "12." in low or "cu12" in low:
                    score += 5
            elif "vulkan" in low:
                score += 20
            elif "cpu" in low:
                score += 5
        else:  # cpu
            if "cpu" in low:
                score += 35
            elif "vulkan" not in low and "cuda" not in low and "opencl" not in low:
                score += 30
            elif "vulkan" in low:
                score += 15
            elif "cuda" in low:
                score -= 25

        # Prefer .tar.gz on POSIX and .zip on Windows
        if os_name == "windows" and low.endswith(".zip"):
            score += 5
        elif os_name != "windows" and (low.endswith(".tar.gz") or low.endswith(".tgz")):
            score += 5

        if score > best_score:
            best_score = score
            best_asset = asset

    return best_asset


def _has_binary_archives(release: Dict[str, object]) -> bool:
    assets = release.get("assets")
    if not isinstance(assets, list):
        return False
    return any(_is_archive(str(a.get("name") or "").lower()) for a in assets if isinstance(a, dict))


def fetch_release_metadata(version: str = "latest", timeout: float = 20.0) -> Dict[str, object]:
    """Query the GitHub Releases API for ggml-org/llama.cpp."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def _get_json(api_url: str) -> object:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    if version != "latest":
        return _get_json(f"{GITHUB_API_BASE}/tags/{version}")  # type: ignore[return-value]

    latest = _get_json(f"{GITHUB_API_BASE}/latest")
    if isinstance(latest, dict) and _has_binary_archives(latest):
        return latest

    # Fallback: ggml-org/llama.cpp occasionally marks a non-binary meta tag as /latest
    recent = _get_json(f"{GITHUB_API_BASE}?per_page=10")
    if isinstance(recent, list):
        for rel in recent:
            if isinstance(rel, dict) and not rel.get("draft") and _has_binary_archives(rel):
                return rel

    return latest if isinstance(latest, dict) else {}


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(url: str, dest: Path, timeout: float = 60.0) -> Path:
    """Download URL to destination path with basic progress reporting."""
    headers = {"User-Agent": USER_AGENT}
    req = urllib.request.Request(url, headers=headers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = min(100, int(downloaded * 100 / total))
                print(f"\r  Downloading {dest.name}: {pct}% ({downloaded // (1024 * 1024)} MB)", end="", flush=True)
    if total > 0:
        print()
    return dest


def _is_within_directory(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _should_install_member(filename: str) -> bool:
    """Return True if an extracted file should be copied to target_dir."""
    low = filename.lower()
    if low in ("llama-server", "llama-server.exe", "llama-cli", "llama-cli.exe", "license"):
        return True
    if low.endswith((".dll", ".dylib", ".metal", ".metallib")):
        return True
    if ".so" in low:
        return True
    return False


def extract_and_install_archive(
    archive_path: Path,
    target_dir: Path,
    os_name: Optional[str] = None,
) -> Path:
    """
    Safely extract a .tar.gz or .zip archive and install llama-server plus
    its shared libraries into target_dir.
    """
    resolved_os = normalize_os(os_name)
    exe_name = binary_filename(resolved_os)
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="openfriday_llama_") as tmp:
        tmp_dir = Path(tmp)
        low_name = archive_path.name.lower()

        if low_name.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    dest_path = tmp_dir / info.filename
                    if not _is_within_directory(tmp_dir, dest_path):
                        raise ValueError(f"Unsafe zip member path: {info.filename}")
                zf.extractall(tmp_dir)
        elif low_name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(archive_path, "r:gz") as tf:
                for member in tf.getmembers():
                    dest_path = tmp_dir / member.name
                    if not _is_within_directory(tmp_dir, dest_path):
                        raise ValueError(f"Unsafe tar member path: {member.name}")
                tf.extractall(tmp_dir)
        else:
            raise ValueError(f"Unsupported archive format: {archive_path.name}")

        installed_exe: Optional[Path] = None
        for root, _, files in os.walk(tmp_dir):
            root_path = Path(root)
            for fname in files:
                if not _should_install_member(fname):
                    continue
                src = root_path / fname
                dst = target_dir / fname
                if src.is_symlink():
                    link_target = os.readlink(src)
                    if dst.exists() or dst.is_symlink():
                        dst.unlink()
                    os.symlink(link_target, dst)
                else:
                    shutil.copy2(src, dst)
                    if resolved_os != "windows" and (
                        fname in ("llama-server", "llama-cli") or ".so" in fname or fname.endswith(".dylib")
                    ):
                        mode = dst.stat().st_mode
                        dst.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                if fname == exe_name:
                    installed_exe = dst

    if not installed_exe or not installed_exe.exists():
        raise FileNotFoundError(
            f"Archive '{archive_path.name}' did not contain expected binary '{exe_name}'."
        )

    return installed_exe.resolve()


def fallback_guidance(info: PlatformInfo) -> str:
    """Return platform-specific manual installation guidance."""
    if info.os_name == "darwin":
        return (
            "Fallback (macOS):\n"
            "  1. Install via Homebrew (recommended, includes Metal GPU support):\n"
            "       brew install llama.cpp\n"
            f"  2. Or download a macOS ({info.arch}) archive manually from:\n"
            f"       {GITHUB_RELEASES_URL}"
        )
    if info.os_name == "windows":
        return (
            "Fallback (Windows):\n"
            "  1. Install via winget:\n"
            "       winget install ggml-org.llama.cpp\n"
            f"  2. Or download a Windows ({info.arch} / {info.gpu_backend}) zip from:\n"
            f"       {GITHUB_RELEASES_URL}\n"
            "     and extract llama-server.exe + DLLs into lfm3_inference_engines\\bin\\"
        )
    return (
        "Fallback (Linux):\n"
        f"  1. Download a Linux ({info.arch} / {info.gpu_backend}) release from:\n"
        f"       {GITHUB_RELEASES_URL}\n"
        "     and extract llama-server + lib*.so into lfm3_inference_engines/bin/\n"
        "  2. Or build from source with Vulkan:\n"
        "       git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp\n"
        "       cmake -B build -DGGML_VULKAN=ON && cmake --build build --target llama-server -j"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install or verify the llama.cpp llama-server binary for OpenFriday."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect platform and resolve target asset without downloading or writing files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Download and reinstall even if llama-server is already available.",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=DEFAULT_TARGET_DIR,
        help=f"Directory to install llama-server into (default: {DEFAULT_TARGET_DIR}).",
    )
    parser.add_argument(
        "--version",
        default="latest",
        help="ggml-org/llama.cpp release tag (e.g. b5000) or 'latest' (default: latest).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "vulkan", "metal", "cuda", "cpu"),
        default="auto",
        help="Override detected GPU acceleration backend.",
    )
    parser.add_argument(
        "--verify-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest for the downloaded archive.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    info = detect_platform(backend_override=args.backend)
    target_dir = Path(args.target_dir).resolve()
    existing = find_existing_llama_server(target_dir=target_dir, os_name=info.os_name)

    summary: Dict[str, object] = {
        "os": info.os_name,
        "arch": info.arch,
        "gpu_backend": info.gpu_backend,
        "target_dir": str(target_dir),
        "version": args.version,
        "dry_run": args.dry_run,
        "existing_binary": str(existing) if existing else None,
        "status": "pending",
    }

    if not args.json:
        print("=" * 72)
        print("  OpenFriday — llama.cpp (llama-server) Provisioning")
        print("=" * 72)
        print(f"  Platform:    {info.os_name} / {info.arch}")
        print(f"  GPU Backend: {info.gpu_backend}")
        print(f"  Target Dir:  {target_dir}")

    if existing and not args.force:
        summary["status"] = "already_installed"
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"  [OK] Existing llama-server found: {existing}")
            if args.dry_run:
                print("  [DRY-RUN] No download required (use --force to re-download).")
        return 0

    release_tag = args.version
    asset: Optional[Dict[str, object]] = None
    api_error: Optional[str] = None

    try:
        release = fetch_release_metadata(args.version)
        release_tag = str(release.get("tag_name") or args.version)
        assets = release.get("assets") or []
        if isinstance(assets, list):
            asset = select_release_asset(assets, info.os_name, info.arch, info.gpu_backend)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        api_error = str(exc)

    summary["resolved_tag"] = release_tag
    if asset:
        summary["asset_name"] = asset.get("name")
        summary["download_url"] = asset.get("browser_download_url")

    if args.dry_run:
        summary["status"] = "dry_run"
        if api_error:
            summary["network_note"] = api_error
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            if asset:
                print(f"  [DRY-RUN] Resolved release: {release_tag}")
                print(f"  [DRY-RUN] Selected asset:   {asset.get('name')}")
                print(f"  [DRY-RUN] Download URL:     {asset.get('browser_download_url')}")
            else:
                print(f"  [DRY-RUN] Could not query GitHub Releases ({api_error or 'no matching asset'}).")
                print(fallback_guidance(info))
        return 0

    if not asset or not asset.get("browser_download_url"):
        summary["status"] = "error"
        summary["error"] = api_error or "No matching prebuilt release asset found."
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"  [ERROR] Unable to resolve a prebuilt llama.cpp archive: {summary['error']}")
            print()
            print(fallback_guidance(info))
        return 1

    asset_name = str(asset["name"])
    download_url = str(asset["browser_download_url"])

    if not args.json:
        print(f"  Release:     {release_tag}")
        print(f"  Asset:       {asset_name}")

    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        summary["status"] = "error"
        summary["error"] = (
            f"Permission denied creating target directory '{target_dir}': {exc}. "
            "Pass --target-dir or set OPENFRIDAY_LLAMA_DIR to a user-writable folder."
        )
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"  [ERROR] {summary['error']}")
        return 1

    try:
        with tempfile.TemporaryDirectory(prefix="openfriday_dl_") as dl_tmp:
            archive_path = Path(dl_tmp) / asset_name
            download_file(download_url, archive_path)
            digest = compute_sha256(archive_path)
            summary["sha256"] = digest
            if args.verify_sha256 and digest.lower() != args.verify_sha256.strip().lower():
                raise ValueError(
                    f"SHA-256 mismatch for {asset_name}: expected {args.verify_sha256}, got {digest}"
                )
            installed_path = extract_and_install_archive(archive_path, target_dir, os_name=info.os_name)
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = str(exc)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"  [ERROR] Installation failed: {exc}")
            print()
            print(fallback_guidance(info))
        return 1

    summary["status"] = "installed"
    summary["installed_binary"] = str(installed_path)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"  [OK] Installed llama-server to: {installed_path}")
        print(f"  [OK] Archive SHA-256: {summary['sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

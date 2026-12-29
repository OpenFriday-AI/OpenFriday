"""
OpenFriday — Canonical Cross-Platform Paths (stdlib-only)
=========================================================
Separates read-only application/install directories from writable per-user data,
config, cache, state, model weights, and inference binary directories across
Linux, macOS, and Windows.

Safe to import from installers, CLI tools, PyInstaller bundles, runtime, and UI.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
from typing import List, Optional

MODELS_SUBDIR = "LFM3-Omni-2B-GGUF"


def is_frozen() -> bool:
    """Return True when executing inside a frozen bundle (e.g. PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    """Return the application root directory (repo root in dev, bundle dir when frozen)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _platform_name() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _legacy_xdg_base(env_var: str, fallback_rel: tuple[str, ...]) -> Path:
    raw = (os.environ.get(env_var) or "").strip()
    if raw:
        return Path(raw)
    return Path.home().joinpath(*fallback_rel)


def _has_env(name: str) -> bool:
    return bool((os.environ.get(name) or "").strip())


def user_config_dir() -> Path:
    """Return writable per-user configuration directory."""
    plat = _platform_name()
    if _has_env("XDG_CONFIG_HOME"):
        return Path(os.environ["XDG_CONFIG_HOME"]) / "friday"
    if plat == "windows":
        base = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Roaming") / "OpenFriday"
    if plat == "darwin":
        legacy = Path.home() / ".config" / "friday"
        native = Path.home() / "Library" / "Application Support" / "OpenFriday"
        return legacy if legacy.exists() and not native.exists() else native
    return _legacy_xdg_base("XDG_CONFIG_HOME", (".config",)) / "friday"


def user_data_dir() -> Path:
    """Return writable per-user data directory (models, helper binaries, runtime DB)."""
    plat = _platform_name()
    if _has_env("XDG_DATA_HOME"):
        return Path(os.environ["XDG_DATA_HOME"]) / "friday"
    if plat == "windows":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "OpenFriday"
    if plat == "darwin":
        legacy = Path.home() / ".local" / "share" / "friday"
        native = Path.home() / "Library" / "Application Support" / "OpenFriday"
        return legacy if legacy.exists() and not native.exists() else native
    return _legacy_xdg_base("XDG_DATA_HOME", (".local", "share")) / "friday"


def user_state_dir() -> Path:
    """Return writable per-user state directory (state.json, logs, run history)."""
    plat = _platform_name()
    if _has_env("XDG_STATE_HOME"):
        return Path(os.environ["XDG_STATE_HOME"]) / "friday"
    if plat == "windows":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "OpenFriday" / "state"
    if plat == "darwin":
        legacy = Path.home() / ".local" / "state" / "friday"
        native = Path.home() / "Library" / "Application Support" / "OpenFriday" / "state"
        return legacy if legacy.exists() and not native.exists() else native
    return _legacy_xdg_base("XDG_STATE_HOME", (".local", "state")) / "friday"


def user_logs_dir() -> Path:
    """Return writable per-user log directory."""
    plat = _platform_name()
    if _has_env("XDG_STATE_HOME"):
        return Path(os.environ["XDG_STATE_HOME"]) / "friday" / "logs"
    if plat == "darwin":
        legacy = Path.home() / ".local" / "state" / "friday" / "logs"
        native = Path.home() / "Library" / "Logs" / "OpenFriday"
        return legacy if legacy.exists() and not native.exists() else native
    return user_state_dir() / "logs"


def user_cache_dir() -> Path:
    """Return writable per-user cache directory."""
    plat = _platform_name()
    if _has_env("XDG_CACHE_HOME"):
        return Path(os.environ["XDG_CACHE_HOME"]) / "friday"
    if plat == "windows":
        base = os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()
        return Path(base) / "OpenFriday" / "cache"
    if plat == "darwin":
        legacy = Path.home() / ".cache" / "friday"
        native = Path.home() / "Library" / "Caches" / "OpenFriday"
        return legacy if legacy.exists() and not native.exists() else native
    return _legacy_xdg_base("XDG_CACHE_HOME", (".cache",)) / "friday"


def user_runtime_dir() -> Path:
    """Return writable per-user runtime directory for ephemeral sockets/locks."""
    raw = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    if raw:
        return Path(raw) / "friday"
    if _platform_name() == "windows":
        return Path(tempfile.gettempdir()) / "friday"
    uid = getattr(os, "getuid", lambda: "1000")()
    return Path(tempfile.gettempdir()) / f"friday-run-{uid}" / "friday"


def ensure_user_dir(path: Path, mode: int = 0o700) -> Path:
    """Create a directory (and parents) with owner-only permissions on POSIX."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True, mode=mode)
    return target


def is_dir_writable(path: Path) -> bool:
    """
    Return True if the current user can create files inside `path` (or its
    nearest existing parent directory). Performs a real temp-file probe on
    Windows where os.access() does not reliably reflect NTFS ACLs.
    """
    candidate = Path(path)
    while not candidate.exists():
        parent = candidate.parent
        if parent == candidate:
            return False
        candidate = parent
    if not candidate.is_dir():
        return False
    if os.name == "nt":
        probe_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=".openfriday-write-test-",
                dir=str(candidate),
                delete=False,
            ) as tmp:
                probe_path = Path(tmp.name)
            return True
        except OSError:
            return False
        finally:
            if probe_path is not None:
                try:
                    probe_path.unlink(missing_ok=True)
                except OSError:
                    pass
    return os.access(candidate, os.W_OK | os.X_OK)


def _has_gguf_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(directory.glob("*.gguf"))


def _dedupe_paths(paths: List[Path]) -> List[Path]:
    seen: set[str] = set()
    out: List[Path] = []
    for p in paths:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def candidate_models_dirs(project_root: Optional[Path] = None) -> List[Path]:
    """Ordered candidate directories to search for existing GGUF model weights."""
    root = Path(project_root) if project_root is not None else app_root()
    candidates: List[Path] = []
    override = (os.environ.get("OPENFRIDAY_MODELS_DIR") or "").strip()
    if override:
        candidates.append(Path(override))
    if not is_frozen():
        candidates.append(root / "models" / MODELS_SUBDIR)
        candidates.append(user_data_dir() / "models" / MODELS_SUBDIR)
    else:
        candidates.append(user_data_dir() / "models" / MODELS_SUBDIR)
        candidates.append(root / "models" / MODELS_SUBDIR)
        # macOS .app bundle Contents/Resources/models
        if sys.platform == "darwin":
            candidates.append(root.parent / "Resources" / "models" / MODELS_SUBDIR)
    return _dedupe_paths(candidates)


def resolve_models_dir(project_root: Optional[Path] = None) -> Path:
    """
    Resolve the canonical directory for storing/downloading model weights.

    Preference order:
    1. OPENFRIDAY_MODELS_DIR env var
    2. Repo-local models/LFM3-Omni-2B-GGUF when running from a writable source checkout
    3. Per-user writable OS data dir (always used for frozen/installed packages)
    """
    override = (os.environ.get("OPENFRIDAY_MODELS_DIR") or "").strip()
    if override:
        return Path(override)
    root = Path(project_root) if project_root is not None else app_root()
    local_dir = root / "models" / MODELS_SUBDIR
    if not is_frozen() and (_has_gguf_files(local_dir) or is_dir_writable(root)):
        return local_dir
    return user_data_dir() / "models" / MODELS_SUBDIR


def candidate_llama_bin_dirs(project_root: Optional[Path] = None) -> List[Path]:
    """Ordered candidate directories to search for llama-server binaries."""
    root = Path(project_root) if project_root is not None else app_root()
    candidates: List[Path] = []
    override = (os.environ.get("OPENFRIDAY_LLAMA_DIR") or "").strip()
    if override:
        candidates.append(Path(override))
    if not is_frozen():
        candidates.append(root / "lfm3_inference_engines" / "bin")
        candidates.append(user_data_dir() / "bin")
    else:
        candidates.append(user_data_dir() / "bin")
        candidates.append(root / "lfm3_inference_engines" / "bin")
        if sys.platform == "darwin":
            candidates.append(root.parent / "Resources" / "bin")
    return _dedupe_paths(candidates)


def resolve_llama_bin_dir(project_root: Optional[Path] = None) -> Path:
    """
    Resolve the canonical directory for installing/provisioning llama-server.

    Preference order:
    1. OPENFRIDAY_LLAMA_DIR env var
    2. Repo-local lfm3_inference_engines/bin when running from a writable source checkout
    3. Per-user writable OS data dir / bin (always used for frozen/installed packages)
    """
    override = (os.environ.get("OPENFRIDAY_LLAMA_DIR") or "").strip()
    if override:
        return Path(override)
    root = Path(project_root) if project_root is not None else app_root()
    local_dir = root / "lfm3_inference_engines" / "bin"
    if not is_frozen() and is_dir_writable(root):
        return local_dir
    return user_data_dir() / "bin"

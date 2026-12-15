import os
import sys
import tempfile
from pathlib import Path


class XDGPaths:
    """
    Implements Freedesktop XDG Base Directory Specification v0.8.
    Provides standard locations for user config, cache, state, and runtime data.
    """

    @staticmethod
    def get_config_dir() -> Path:
        base = os.environ.get("XDG_CONFIG_HOME")
        path = Path(base) if base else Path.home() / ".config"
        target = path / "friday"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target

    @staticmethod
    def get_cache_dir() -> Path:
        base = os.environ.get("XDG_CACHE_HOME")
        path = Path(base) if base else Path.home() / ".cache"
        target = path / "friday"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target

    @staticmethod
    def get_state_dir() -> Path:
        base = os.environ.get("XDG_STATE_HOME")
        path = Path(base) if base else Path.home() / ".local" / "state"
        target = path / "friday"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target

    @staticmethod
    def get_data_dir() -> Path:
        base = os.environ.get("XDG_DATA_HOME")
        path = Path(base) if base else Path.home() / ".local" / "share"
        target = path / "friday"
        target.mkdir(parents=True, exist_ok=True, mode=0o755)
        return target

    @staticmethod
    def get_runtime_dir() -> Path:
        base = os.environ.get("XDG_RUNTIME_DIR")
        if base:
            path = Path(base)
        elif sys.platform == "win32":
            path = Path(tempfile.gettempdir())
        else:
            uid = getattr(os, "getuid", lambda: "1000")()
            path = Path(tempfile.gettempdir()) / f"friday-run-{uid}"
        target = path / "friday"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target

    @classmethod
    def config_file(cls) -> Path:
        return cls.get_config_dir() / "config.json"

    @classmethod
    def state_file(cls) -> Path:
        return cls.get_state_dir() / "state.json"

    @classmethod
    def log_file(cls) -> Path:
        log_dir = cls.get_state_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        return log_dir / "friday.log"

    @classmethod
    def runs_dir(cls) -> Path:
        target = cls.get_state_dir() / "runs"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target

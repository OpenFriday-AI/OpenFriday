from pathlib import Path

from friday_harness import paths as _paths


class XDGPaths:
    """
    Cross-platform user directory resolver preserving Freedesktop XDG Base
    Directory Specification v0.8 semantics on Linux and using OS-native
    locations on macOS and Windows (with legacy fallback).
    """

    @staticmethod
    def get_config_dir() -> Path:
        return _paths.ensure_user_dir(_paths.user_config_dir(), mode=0o700)

    @staticmethod
    def get_cache_dir() -> Path:
        return _paths.ensure_user_dir(_paths.user_cache_dir(), mode=0o700)

    @staticmethod
    def get_state_dir() -> Path:
        return _paths.ensure_user_dir(_paths.user_state_dir(), mode=0o700)

    @staticmethod
    def get_data_dir() -> Path:
        return _paths.ensure_user_dir(_paths.user_data_dir(), mode=0o755)

    @staticmethod
    def get_runtime_dir() -> Path:
        return _paths.ensure_user_dir(_paths.user_runtime_dir(), mode=0o700)

    @classmethod
    def config_file(cls) -> Path:
        return cls.get_config_dir() / "config.json"

    @classmethod
    def state_file(cls) -> Path:
        return cls.get_state_dir() / "state.json"

    @classmethod
    def log_file(cls) -> Path:
        log_dir = _paths.ensure_user_dir(_paths.user_logs_dir(), mode=0o700)
        return log_dir / "friday.log"

    @classmethod
    def runs_dir(cls) -> Path:
        return _paths.ensure_user_dir(cls.get_state_dir() / "runs", mode=0o700)

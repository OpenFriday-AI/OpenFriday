"""
Configuration management for the Friday AI Desktop Assistant UI.
Persists user preferences atomically via XDG configuration paths.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, List, Optional

try:
    from PyQt6.QtCore import QObject, pyqtSignal
except ImportError:
    from PySide6.QtCore import QObject, Signal as pyqtSignal

from .xdg import XDGPaths

VALID_LANGUAGES = ("auto", "en", "es")
VALID_DOCK_MODES = ("right", "floating")
MIN_WAVE_STYLE = 1
MAX_WAVE_STYLE = 4
MIN_GLASS_OPACITY = 0.72
MAX_GLASS_OPACITY = 0.98


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    """Parse an integer and clamp it within [low, high], falling back to default."""
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, parsed))


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    """Parse a finite float and clamp it within [low, high], falling back to default."""
    if isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(low, min(high, parsed))


def _parse_optional_int(value: Any) -> Optional[int]:
    """Parse an optional coordinate integer, returning None when unset or invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class FridayConfig:
    """Persistent UI and interaction configuration for Friday."""

    language: str = "auto"
    wave_style: int = 1
    dock_mode: str = "right"
    collapsed: bool = False
    glass_opacity: float = 0.88
    hud_enabled: bool = True
    show_orb_badge: bool = True
    floating_x: Optional[int] = None
    floating_y: Optional[int] = None
    theme: str = "dark"
    reduced_motion: bool = False
    voice_replies: bool = False
    friday_output_mode: str = "voice"
    screen_context_always_on: bool = False
    permissions_onboarding_dismissed: bool = False
    ui_zoom: float = 1.0
    save_local_metrics: bool = False
    save_local_logs: bool = False
    telemetry_endpoint: str = ""
    telemetry_share_crashes: bool = False
    telemetry_share_usage: bool = False
    telemetry_share_conversations: bool = False
    telemetry_install_id: str = ""
    runtime_engine: str = "runtime"
    excluded_apps: List[str] = field(
        default_factory=lambda: [
            "1password",
            "bitwarden",
            "keepassxc",
            "keepass",
            "keychain",
            "seahorse",
            "gnome-keyring",
            "lastpass",
            "dashlane",
        ]
    )

    def __post_init__(self) -> None:
        self.normalize()

    def normalize(self) -> None:
        """Clamp numeric fields and validate enum-like string options in place."""
        lang = str(self.language).strip().lower() if self.language is not None else "auto"
        self.language = lang if lang in VALID_LANGUAGES else "auto"

        self.wave_style = _clamp_int(self.wave_style, MIN_WAVE_STYLE, MAX_WAVE_STYLE, 1)

        dock = str(self.dock_mode).strip().lower() if self.dock_mode is not None else "right"
        self.dock_mode = dock if dock in VALID_DOCK_MODES else "right"

        self.collapsed = bool(self.collapsed)
        self.glass_opacity = round(
            _clamp_float(self.glass_opacity, MIN_GLASS_OPACITY, MAX_GLASS_OPACITY, 0.88),
            4,
        )
        self.hud_enabled = bool(self.hud_enabled)
        self.show_orb_badge = bool(self.show_orb_badge)
        self.floating_x = _parse_optional_int(self.floating_x)
        self.floating_y = _parse_optional_int(self.floating_y)
        self.theme = self.theme if self.theme in ("dark", "light") else "dark"
        self.reduced_motion = bool(self.reduced_motion)
        self.voice_replies = bool(self.voice_replies)
        fom = str(self.friday_output_mode).strip().lower() if self.friday_output_mode is not None else "voice"
        self.friday_output_mode = fom if fom in ("voice", "text") else "voice"
        self.screen_context_always_on = bool(self.screen_context_always_on)
        self.permissions_onboarding_dismissed = bool(self.permissions_onboarding_dismissed)
        try:
            self.ui_zoom = round(max(0.75, min(1.75, float(self.ui_zoom))), 2)
        except (TypeError, ValueError):
            self.ui_zoom = 1.0
        self.save_local_metrics = bool(self.save_local_metrics)
        self.save_local_logs = bool(self.save_local_logs)
        self.telemetry_endpoint = (
            str(self.telemetry_endpoint).strip() if self.telemetry_endpoint is not None else ""
        )
        self.telemetry_share_crashes = bool(self.telemetry_share_crashes)
        self.telemetry_share_usage = bool(self.telemetry_share_usage)
        self.telemetry_share_conversations = bool(self.telemetry_share_conversations)
        self.telemetry_install_id = (
            str(self.telemetry_install_id).strip() if self.telemetry_install_id is not None else ""
        )
        engine = str(self.runtime_engine).strip().lower() if self.runtime_engine is not None else "runtime"
        self.runtime_engine = engine if engine in ("legacy", "runtime") else "runtime"
        if isinstance(self.excluded_apps, (list, tuple, set)):
            seen: list[str] = []
            for item in self.excluded_apps:
                norm = str(item or "").strip().lower()
                if norm and norm not in seen:
                    seen.append(norm)
            self.excluded_apps = seen
        else:
            self.excluded_apps = []


class ConfigManager(QObject):
    """Loads, validates, atomically saves, and broadcasts FridayConfig updates."""

    config_changed = pyqtSignal(object)

    def __init__(
        self,
        config_path: Optional[Path] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._config_path: Path = Path(config_path) if config_path is not None else XDGPaths.config_file()
        self._config: FridayConfig = self.load()

    @property
    def config(self) -> FridayConfig:
        """Return the current in-memory configuration."""
        return self._config

    @property
    def config_path(self) -> Path:
        """Return the active configuration file path."""
        return self._config_path

    def load(self) -> FridayConfig:
        """Load configuration from disk, gracefully recovering from missing or corrupt JSON."""
        if not self._config_path.exists():
            self._config = FridayConfig()
            return self._config

        try:
            raw_text = self._config_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
        except (OSError, ValueError, TypeError):
            self._config = FridayConfig()
            return self._config

        if not isinstance(data, dict):
            self._config = FridayConfig()
            return self._config

        defaults = asdict(FridayConfig())
        merged = {key: data.get(key, default) for key, default in defaults.items()}
        self._config = FridayConfig(**merged)
        return self._config

    def save(self) -> bool:
        """Atomically persist the current configuration using a temporary file and replace."""
        self._config.normalize()
        parent_dir = self._config_path.parent
        tmp_path: Optional[Path] = None

        try:
            parent_dir.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(asdict(self._config), indent=2, sort_keys=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(parent_dir),
                prefix=f".{self._config_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
                tmp_file.write("\n")
                tmp_file.flush()
                os.fsync(tmp_file.fileno())

            os.replace(tmp_path, self._config_path)
            return True
        except OSError:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            return False

    def update(self, **kwargs: Any) -> FridayConfig:
        """Update configuration fields, normalize, save to disk, and emit config_changed."""
        current = asdict(self._config)
        for key, value in kwargs.items():
            if key in current:
                current[key] = value
        self._config = FridayConfig(**current)
        self.save()
        self.config_changed.emit(self._config)
        return self._config

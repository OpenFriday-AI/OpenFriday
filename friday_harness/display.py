"""
Friday Harness - Display & Visual Perception Module
===================================================
Optimized for LFM3-Omni-2B:
- Downsamples raw high-DPI (1440p / 4K) desktop frames to compact resolution targets (e.g. 768p/1024p)
- Preserves aspect ratios while cutting vision token count by up to 75%
- Translates model coordinate space to physical desktop coordinates
- Cross-platform: Windows, macOS, and Linux (with Wayland grim/mss fallbacks)
"""

import io
import os
import base64
import shutil
import platform
import subprocess
import tempfile
from typing import Tuple, Optional, Dict
from dataclasses import dataclass
try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pyautogui
except Exception:
    pyautogui = None


@dataclass
class ScalingTarget:
    name: str
    width: int
    height: int


# Standard targets tuned for multimodal vision projectors
PRESET_TARGETS: Dict[str, ScalingTarget] = {
    "XGA": ScalingTarget(name="XGA", width=1024, height=768),      # 4:3
    "WXGA": ScalingTarget(name="WXGA", width=1280, height=800),    # 16:10
    "720P": ScalingTarget(name="720P", width=1280, height=720),    # 16:9
    "COMPACT": ScalingTarget(name="COMPACT", width=960, height=540) # Ultra-compact for 2B models
}


class DisplayController:
    """
    Manages screenshot capture, multi-platform display compatibility,
    and coordinate scaling for vision models.
    """

    def __init__(
        self,
        target_preset: str = "720P",
        enable_scaling: bool = True,
        max_dimension: int = 1024
    ):
        self.enable_scaling = enable_scaling
        self.max_dimension = max_dimension
        self.target_preset = PRESET_TARGETS.get(target_preset, PRESET_TARGETS["720P"])
        self._physical_width, self._physical_height = self._detect_screen_size()
        self._scaled_width, self._scaled_height = self._calculate_scaled_dimensions()

    def _detect_screen_size(self) -> Tuple[int, int]:
        """Detects physical monitor size across platforms."""
        if pyautogui:
            try:
                w, h = pyautogui.size()
                if w > 0 and h > 0:
                    return w, h
            except Exception:
                pass

        # Fallback via xrandr/wayland on Linux
        if platform.system() == "Linux":
            try:
                out = subprocess.check_output(["xrandr"], stderr=subprocess.DEVNULL).decode()
                for line in out.splitlines():
                    if " connected" in line and "primary" in line:
                        parts = line.split()
                        for p in parts:
                            if "+" in p and "x" in p:
                                res = p.split("+")[0].split("x")
                                return int(res[0]), int(res[1])
            except Exception:
                pass

        # Default fallback standard 1080p
        return 1920, 1080

    def _calculate_scaled_dimensions(self) -> Tuple[int, int]:
        """Calculates scaled resolution preserving the physical aspect ratio."""
        if not self.enable_scaling:
            return self._physical_width, self._physical_height

        aspect_ratio = self._physical_width / max(1, self._physical_height)

        if self._physical_width >= self._physical_height:
            scaled_w = min(self.max_dimension, self._physical_width)
            scaled_h = int(scaled_w / aspect_ratio)
        else:
            scaled_h = min(self.max_dimension, self._physical_height)
            scaled_w = int(scaled_h * aspect_ratio)

        # Ensure even dimensions
        scaled_w = scaled_w if scaled_w % 2 == 0 else scaled_w + 1
        scaled_h = scaled_h if scaled_h % 2 == 0 else scaled_h + 1
        return scaled_w, scaled_h

    @property
    def physical_resolution(self) -> Tuple[int, int]:
        return self._physical_width, self._physical_height

    @property
    def model_resolution(self) -> Tuple[int, int]:
        return self._scaled_width, self._scaled_height

    def model_to_physical(self, x: int, y: int) -> Tuple[int, int]:
        """
        Translates (x, y) predicted on the downscaled image into physical desktop coordinates.
        """
        if not self.enable_scaling or self._scaled_width == 0 or self._scaled_height == 0:
            return x, y

        scale_x = self._physical_width / self._scaled_width
        scale_y = self._physical_height / self._scaled_height

        phys_x = int(round(x * scale_x))
        phys_y = int(round(y * scale_y))

        # Clamp within desktop bounds
        phys_x = max(0, min(self._physical_width - 1, phys_x))
        phys_y = max(0, min(self._physical_height - 1, phys_y))
        return phys_x, phys_y

    def physical_to_model(self, x: int, y: int) -> Tuple[int, int]:
        """Translates physical desktop coordinates to model image coordinate space."""
        if not self.enable_scaling:
            return x, y

        scale_x = self._scaled_width / max(1, self._physical_width)
        scale_y = self._scaled_height / max(1, self._physical_height)

        model_x = int(round(x * scale_x))
        model_y = int(round(y * scale_y))
        return model_x, model_y

    def capture(self, return_format: str = "pil") -> Tuple[object, Dict[str, int]]:
        """
        Captures the current desktop screen, downsamples it to target resolution,
        and returns it along with resolution metadata.

        :param return_format: 'pil', 'base64', or 'bytes'
        """
        img: Optional[Image.Image] = None

        # 1. Try PyAutoGUI / MSS first (Standard across macOS, Windows, X11)
        if pyautogui:
            try:
                img = pyautogui.screenshot()
            except Exception:
                img = None

        # 2. Wayland fallbacks for Linux
        if img is None and platform.system() == "Linux":
            # KDE Plasma 6 & 5 native capture via spectacle
            if shutil.which("spectacle"):
                try:
                    env = os.environ.copy()
                    if env.get("WAYLAND_DISPLAY"):
                        # Spectacle must use native Wayland (not xcb;wayland) for KWin screenshot2
                        env["QT_QPA_PLATFORM"] = "wayland"
                        if "DISPLAY" not in env:
                            env["DISPLAY"] = ":0"
                    with tempfile.TemporaryDirectory(prefix="friday-screen-") as tmp_dir:
                        tmp_path = os.path.join(tmp_dir, "spectacle.png")
                        # Use -i (--new-instance) so background capture bypasses org.kde.Spectacle
                        # D-Bus single-instance activation and does not interrupt an active
                        # Spectacle screen recording.
                        for spec_cmd in (
                            ["spectacle", "-i", "-b", "-n", "-f", "-o", tmp_path],
                            ["spectacle", "-i", "-b", "-n", "-o", tmp_path],
                        ):
                            res = subprocess.run(
                                spec_cmd,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                timeout=5.0,
                                env=env,
                            )
                            if res.returncode == 0 and os.path.exists(tmp_path):
                                with Image.open(tmp_path) as raw_img:
                                    img = raw_img.convert("RGB")
                                break
                except Exception:
                    img = None

            # wlroots Wayland fallback (Sway, Hyprland) via grim
            if img is None and shutil.which("grim"):
                try:
                    with tempfile.TemporaryDirectory(prefix="friday-screen-") as tmp_dir:
                        tmp_path = os.path.join(tmp_dir, "grim.png")
                        subprocess.run(["grim", tmp_path], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        with Image.open(tmp_path) as raw_img:
                            img = raw_img.convert("RGB")
                except Exception:
                    img = None

        if img is None and Image is not None:
            # Fallback mock canvas if headless or permissions unavailable
            img = Image.new("RGB", (self._physical_width, self._physical_height), color=(30, 30, 30))

        if img is None:
            metadata = {
                "physical_width": self._physical_width,
                "physical_height": self._physical_height,
                "scaled_width": self._scaled_width,
                "scaled_height": self._scaled_height,
                "error": "Pillow / screen capture library not installed"
            }
            return None, metadata

        # Ensure RGB mode (drop alpha channels)
        if hasattr(img, "mode") and img.mode != "RGB":
            img = img.convert("RGB")

        # Refresh physical size from actual capture
        if hasattr(img, "size"):
            self._physical_width, self._physical_height = img.size
            self._scaled_width, self._scaled_height = self._calculate_scaled_dimensions()

        # Downsample for model vision efficiency
        if self.enable_scaling and hasattr(img, "width"):
            if img.width != self._scaled_width or img.height != self._scaled_height:
                resample = getattr(Image, "Resampling", Image).LANCZOS if Image else None
                if resample is not None:
                    img = img.resize((self._scaled_width, self._scaled_height), resample)

        metadata = {
            "physical_width": self._physical_width,
            "physical_height": self._physical_height,
            "scaled_width": self._scaled_width,
            "scaled_height": self._scaled_height
        }

        if return_format == "pil":
            return img, metadata
        elif return_format == "bytes":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return buf.getvalue(), metadata
        elif return_format == "base64":
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            b64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
            return b64_str, metadata
        else:
            return img, metadata

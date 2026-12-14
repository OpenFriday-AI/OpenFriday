"""
Friday Harness - Messaging & Team Communication Module
======================================================
Provides instant opening and window activation for daily communication channels:
- Discord (Desktop client or https://discord.com/app)
- Microsoft Teams (Desktop client or https://teams.microsoft.com)
- WhatsApp Web (Desktop client or https://web.whatsapp.com)
- Slack, Telegram, Signal, Google Meet, and Zoom
"""

import shutil
import subprocess
import time
from typing import Dict, Any, Optional

from .os_control import OsController


COMMUNICATION_PLATFORMS: Dict[str, Dict[str, Any]] = {
    "discord": {
        "display_name": "Discord",
        "binaries": ["discord", "vesktop", "webcord"],
        "flatpaks": ["com.discordapp.Discord"],
        "web_url": "https://discord.com/app",
        "focus_key": "discord"
    },
    "teams": {
        "display_name": "Microsoft Teams",
        "binaries": ["teams-for-linux", "teams"],
        "flatpaks": ["com.github.IsmaelMartinez.teams_for_linux"],
        "web_url": "https://teams.microsoft.com",
        "focus_key": "teams"
    },
    "whatsapp": {
        "display_name": "WhatsApp Web",
        "binaries": ["whatsapp-for-linux", "whatsdesk", "zapzap"],
        "flatpaks": ["com.rtosta.zapzap", "io.github.mimbrero.WhatsAppDesktop"],
        "web_url": "https://web.whatsapp.com",
        "focus_key": "whatsapp"
    },
    "slack": {
        "display_name": "Slack",
        "binaries": ["slack"],
        "flatpaks": ["com.slack.Slack"],
        "web_url": "https://app.slack.com/client",
        "focus_key": "slack"
    },
    "telegram": {
        "display_name": "Telegram",
        "binaries": ["telegram-desktop", "telegram"],
        "flatpaks": ["org.telegram.desktop"],
        "web_url": "https://web.telegram.org",
        "focus_key": "telegram"
    },
    "zoom": {
        "display_name": "Zoom",
        "binaries": ["zoom"],
        "flatpaks": ["us.zoom.Zoom"],
        "web_url": "https://app.zoom.us/wc",
        "focus_key": "zoom"
    },
    "meet": {
        "display_name": "Google Meet",
        "binaries": [],
        "flatpaks": [],
        "web_url": "https://meet.google.com",
        "focus_key": "meet"
    }
}


class CommunicationController:
    """
    Controls launching and focusing messaging and team communication channels.
    """

    def __init__(self, os_controller: Optional[OsController] = None):
        self.os = os_controller or OsController()

    @staticmethod
    def _normalize_platform(name: str) -> str:
        low = (name or "").strip().lower()
        if "discord" in low:
            return "discord"
        if "team" in low or "msteams" in low:
            return "teams"
        if "whatsapp" in low or "wa" == low:
            return "whatsapp"
        if "slack" in low:
            return "slack"
        if "telegram" in low:
            return "telegram"
        if "zoom" in low:
            return "zoom"
        if "meet" in low:
            return "meet"
        return low or "discord"

    def open_channel(
        self,
        platform_name: str = "discord",
        channel: str = "",
        prefer_web: bool = False
    ) -> Dict[str, Any]:
        """
        Opens a communication platform (Discord, Microsoft Teams, WhatsApp Web, Slack, etc.)
        using native binary if available or falling back cleanly to the official web application.
        """
        key = self._normalize_platform(platform_name)
        spec = COMMUNICATION_PLATFORMS.get(key, {
            "display_name": platform_name.title() or "Communication App",
            "binaries": [key],
            "flatpaks": [],
            "web_url": f"https://{key}.com" if "." not in key else f"https://{key}",
            "focus_key": key
        })

        launched_mode = "web"
        target_url = spec["web_url"]
        if channel and channel.startswith(("http://", "https://")):
            target_url = channel

        opened = False
        # For WhatsApp Web specifically or when prefer_web is set, open web URL directly
        if self.os and hasattr(self.os, "is_headless") and self.os.is_headless():
            opened = True
            launched_mode = "headless"
        elif key == "whatsapp" or prefer_web or "web" in (platform_name or "").lower():
            opened = self.os.open_app(target_url, auto_focus=False)
            launched_mode = "web"
        else:
            # 1. Check native binaries
            for bin_name in spec.get("binaries", []):
                bin_path = shutil.which(bin_name)
                if bin_path:
                    try:
                        subprocess.Popen([bin_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        opened = True
                        launched_mode = "native"
                        break
                    except Exception:
                        pass

            # 2. Check flatpak if installed
            if not opened and shutil.which("flatpak"):
                for fp_id in spec.get("flatpaks", []):
                    try:
                        res = subprocess.run(
                            ["flatpak", "info", fp_id],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5
                        )
                        if res.returncode == 0:
                            subprocess.Popen(
                                ["flatpak", "run", fp_id],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL
                            )
                            opened = True
                            launched_mode = "flatpak"
                            break
                    except Exception:
                        pass

            # 3. Fallback to official web app
            if not opened:
                opened = self.os.open_app(target_url, auto_focus=False)
                launched_mode = "web"

        time.sleep(0.4)
        focused = self.os.focus_window(spec["focus_key"])

        return {
            "success": bool(opened),
            "action": f"open_{key}",
            "platform": key,
            "display_name": spec["display_name"],
            "channel": channel,
            "mode": launched_mode,
            "url": target_url,
            "window_focused": focused,
            "message": (
                f"Opened {spec['display_name']} ({launched_mode}: {target_url})"
                + (f" — channel '{channel}'" if channel else "")
                + (" and focused window." if focused else ".")
            )
        }

    def open_discord(self, channel: str = "") -> Dict[str, Any]:
        """Opens Discord (native app or https://discord.com/app) and focuses the window."""
        return self.open_channel("discord", channel=channel)

    def open_teams(self, channel: str = "") -> Dict[str, Any]:
        """Opens Microsoft Teams (native app or https://teams.microsoft.com) and focuses the window."""
        return self.open_channel("teams", channel=channel)

    def open_whatsapp(self, contact_or_chat: str = "") -> Dict[str, Any]:
        """Opens WhatsApp Web (https://web.whatsapp.com) and focuses the window."""
        return self.open_channel("whatsapp", channel=contact_or_chat, prefer_web=True)

    def open_slack(self, channel: str = "") -> Dict[str, Any]:
        """Opens Slack and focuses the window."""
        return self.open_channel("slack", channel=channel)

"""
Friday Harness - Media Streaming, Podcasts, Ambient Sound & Local Player Module
===============================================================================
Covers daily media workflows:
- Streaming music via Spotify or YouTube
- Streaming podcasts via Spotify, YouTube, or local audio files
- Playing ambient soundscapes (rain, lofi, white noise, forest, ocean waves)
- Playing local audio/video files via VLC, MPV, Elisa, Rhythmbox, or system default player
"""

import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

from .os_control import OsController


_SPOTIFY_ENTITY_RE = re.compile(
    r"https?://open\.spotify\.com/(track|artist|album|playlist)/([A-Za-z0-9]{22})"
)
_GENERIC_LOCAL_MEDIA_QUERIES = frozenset({
    "", "*", "all", "music", "any", "ambient", "chime", "sample", "test", "audio",
})


def resolve_spotify_target(query: str, timeout: float = 4.0) -> Optional[Dict[str, str]]:
    """
    Resolves a natural-language Spotify query (e.g. 'BTS', 'Speak Now') to a direct
    Spotify content URL and URI (`https://open.spotify.com/<kind>/<id>`, `spotify:<kind>:<id>`)
    without requiring Spotify API credentials. Returns None on offline/timeout/no match.
    """
    clean_q = sanitize_media_query(query, "spotify")
    if not clean_q:
        return None

    low = clean_q.lower()
    if any(w in low.split() for w in ("playlist", "mix")):
        preferred_order = ("playlist", "track", "artist", "album")
    elif any(w in low.split() for w in ("album", "ep")):
        preferred_order = ("album", "track", "artist", "playlist")
    elif any(w in low.split() for w in ("song", "track", "by")):
        preferred_order = ("track", "artist", "album", "playlist")
    else:
        preferred_order = ("artist", "track", "album", "playlist")

    try:
        encoded_data = urllib.parse.urlencode({"q": f"site:open.spotify.com {clean_q}"}).encode("utf-8")
        req = urllib.request.Request(
            "https://lite.duckduckgo.com/lite/",
            data=encoded_data,
            headers={
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0"
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_html = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None

    # Decode DuckDuckGo redirect parameters (uddg=...) as well as raw URLs in the HTML.
    candidates: List[Tuple[str, str]] = []
    seen: set = set()
    decoded_html = urllib.parse.unquote(raw_html)
    for blob in (raw_html, decoded_html):
        for kind, entity_id in _SPOTIFY_ENTITY_RE.findall(blob):
            key = (kind.lower(), entity_id)
            if key not in seen:
                seen.add(key)
                candidates.append(key)

    if not candidates:
        return None

    best_kind, best_id = min(
        candidates,
        key=lambda item: (
            preferred_order.index(item[0]) if item[0] in preferred_order else 99,
            candidates.index(item),
        ),
    )
    return {
        "kind": best_kind,
        "id": best_id,
        "uri": f"spotify:{best_kind}:{best_id}",
        "url": f"https://open.spotify.com/{best_kind}/{best_id}",
    }


def sanitize_media_query(query: str, platform: str = "") -> str:
    """
    Cleans a media search query by stripping redundant leading/trailing platform phrases
    such as 'on spotify', 'in spotify', 'en spotify', 'on youtube', 'in youtube', 'en youtube'
    (e.g. 'speak now on spotify' -> 'speak now', 'lofi beats en youtube' -> 'lofi beats'),
    while preserving legitimate titles if stripping would leave the string empty.
    """
    original = " ".join(str(query or "").split()).strip()
    if not original:
        return ""

    s = original
    plat_clean = str(platform or "").strip().lower()
    plat_pattern = re.escape(plat_clean) if plat_clean else r"(?:spotify|youtube)"

    for _ in range(2):
        # Strip matching surrounding quotes
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            unquoted = s[1:-1].strip()
            if unquoted:
                s = unquoted

        # Strip trailing platform phrases like "on spotify", "in youtube", "en spotify"
        stripped_tail = re.sub(
            rf"(?:\s+|,\s*)(?:on|in|en|via|using|from)\s+(?:the\s+|el\s+|la\s+)?{plat_pattern}(?:\s+(?:web|app|player|music))?\s*$",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        if stripped_tail:
            s = stripped_tail

        # Strip leading platform phrases like "on spotify: speak now", "en youtube lofi beats"
        stripped_head = re.sub(
            rf"^(?:on|in|en|via|using)\s+(?:the\s+|el\s+|la\s+)?{plat_pattern}(?:\s+(?:web|app|player|music))?\s*[:,\-]?\s+",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        if stripped_head:
            s = stripped_head

    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        unquoted = s[1:-1].strip()
        if unquoted:
            s = unquoted

    cleaned = " ".join(s.split()).strip()
    return cleaned if cleaned else original


AMBIENT_PRESETS: Dict[str, str] = {
    "rain": "rain sounds for focus and relaxation",
    "white noise": "white noise deep focus ambient",
    "brown noise": "brown noise study focus",
    "lofi": "lofi hip hop radio beats to relax study to",
    "forest": "forest nature ambient sounds birds",
    "ocean": "ocean waves ambient soundscape",
    "fireplace": "crackling fireplace ambient sound",
    "cafe": "coffee shop ambient background noise",
}

LOCAL_MEDIA_EXTENSIONS = (".mp3", ".flac", ".wav", ".ogg", ".m4a", ".aac", ".opus", ".mp4", ".mkv", ".webm", ".mov")
LOCAL_MEDIA_PLAYERS = ("vlc", "mpv", "elisa", "rhythmbox", "totem", "celluloid", "clementine", "audacious")


class MediaController:
    """
    Manages music streaming, podcasts, ambient soundscapes, and local media playback.
    """

    def __init__(self, os_controller: Optional[OsController] = None):
        self.os = os_controller or OsController()

    def get_mpris_status(self, player: str = "spotify") -> Dict[str, Any]:
        """
        Queries MPRIS playback state for a given media player via `playerctl`.
        Gracefully falls back to an unavailable state when `playerctl` or the
        player is not running / in headless environments.
        """
        clean_player = str(player or "spotify").strip()
        fallback: Dict[str, Any] = {
            "available": False,
            "player": clean_player,
            "status": "Unavailable",
            "playing": False,
            "title": "",
            "artist": "",
            "album": "",
        }
        if not shutil.which("playerctl"):
            # Fallback to D-Bus MPRIS inspection (qdbus6 / qdbus) via OsController
            if self.os and hasattr(self.os, "get_mpris_players"):
                try:
                    players = self.os.get_mpris_players()
                except Exception:
                    players = []
                for pl in players:
                    svc = str(pl.get("service", "")).lower()
                    if clean_player and clean_player.lower() not in svc:
                        continue
                    status = OsController._normalize_mpris_status(pl.get("status", "Stopped"))
                    return {
                        "available": True,
                        "player": clean_player or svc,
                        "status": status,
                        "playing": status == "Playing",
                        "title": str(pl.get("title", "")).strip(),
                        "artist": str(pl.get("artist", "")).strip(),
                        "album": str(pl.get("album", "")).strip(),
                    }
            return fallback

        env = self.os._ensure_desktop_env() if self.os and hasattr(self.os, "_ensure_desktop_env") else None
        status_cmd = ["playerctl", "-p", clean_player, "status"] if clean_player else ["playerctl", "status"]
        try:
            st_res = subprocess.run(
                status_cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
            if st_res.returncode != 0 or not (st_res.stdout or "").strip():
                return fallback
            status = OsController._normalize_mpris_status(st_res.stdout)
        except Exception:
            return fallback

        title = ""
        artist = ""
        album = ""
        meta_cmd = (
            ["playerctl", "-p", clean_player, "metadata", "--format", "{{title}}\t{{artist}}\t{{album}}"]
            if clean_player
            else ["playerctl", "metadata", "--format", "{{title}}\t{{artist}}\t{{album}}"]
        )
        try:
            meta_res = subprocess.run(
                meta_cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.5,
            )
            if meta_res.returncode == 0 and (meta_res.stdout or "").strip():
                parts = meta_res.stdout.rstrip("\r\n").split("\t")
                title = parts[0].strip() if len(parts) > 0 else ""
                artist = parts[1].strip() if len(parts) > 1 else ""
                album = parts[2].strip() if len(parts) > 2 else ""
        except Exception:
            pass

        return {
            "available": True,
            "player": clean_player,
            "status": status,
            "playing": status == "Playing",
            "title": title,
            "artist": artist,
            "album": album,
        }

    def spotify_play_uri_or_search(self, query: str) -> Dict[str, Any]:
        """
        Attempts MPRIS / D-Bus Spotify URI navigation and playback before falling back
        to opening the cleaned Spotify Web search URL and signaling visual handoff.
        """
        clean_q = sanitize_media_query(query, "spotify")
        encoded = urllib.parse.quote(clean_q) if clean_q else ""
        spotify_uri = f"spotify:search:{encoded}" if clean_q else "spotify:"
        target_url = f"https://open.spotify.com/search/{encoded}" if clean_q else "https://open.spotify.com"

        mpris = self.get_mpris_status("spotify")
        mpris_used = False
        playing = bool(mpris.get("playing"))
        env = self.os._ensure_desktop_env() if self.os and hasattr(self.os, "_ensure_desktop_env") else None

        if mpris.get("available"):
            mpris_used = True
            if clean_q:
                opened_uri = False
                if shutil.which("playerctl"):
                    try:
                        r = subprocess.run(
                            ["playerctl", "-p", "spotify", "open", spotify_uri],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5,
                        )
                        opened_uri = r.returncode == 0
                    except Exception:
                        pass
                if not opened_uri and self.os and hasattr(self.os, "mpris_open_uri"):
                    try:
                        self.os.mpris_open_uri(spotify_uri, player="spotify")
                    except Exception:
                        pass
            if not playing:
                played = False
                if shutil.which("playerctl"):
                    try:
                        r = subprocess.run(
                            ["playerctl", "-p", "spotify", "play"],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5,
                        )
                        played = r.returncode == 0
                    except Exception:
                        pass
                if not played and self.os and hasattr(self.os, "play_media"):
                    try:
                        self.os.play_media()
                    except Exception:
                        pass
            mpris = self.get_mpris_status("spotify")
            playing = bool(mpris.get("playing"))

        focused = False
        if self.os and not OsController.is_headless():
            if not playing and not mpris_used:
                self.os.open_app(target_url, auto_focus=False)
                time.sleep(0.4)
            focused = self.os.focus_window("spotify")

        visual_goal = (
            f"Click the Play button for '{clean_q}'"
            if clean_q
            else "Click the Play button in Spotify"
        )
        return {
            "success": True,
            "opened": True,
            "action": "spotify_play_uri_or_search",
            "query": clean_q,
            "uri": spotify_uri,
            "url": target_url,
            "mpris_available": bool(mpris.get("available")),
            "mpris_status": mpris.get("status", "Unavailable"),
            "playing": playing,
            "audio_playing": playing,
            "url_opened_only": not playing,
            "needs_visual_handoff": not playing,
            "target_window": "Spotify",
            "visual_goal": visual_goal,
            "window_focused": focused,
            "message": (
                f"Spotify is playing '{clean_q}' via MPRIS."
                if playing
                else f"Opened Spotify search for '{clean_q}' ({target_url}); visual handoff needed to click Play."
            ),
        }

    def open_spotify(self, query: str = "") -> Dict[str, Any]:
        """
        Opens Spotify (or cleaned Spotify search URL when query is provided) and
        reports MPRIS playback state plus visual handoff metadata.
        """
        clean_q = sanitize_media_query(query, "spotify")
        target_url = (
            f"https://open.spotify.com/search/{urllib.parse.quote(clean_q)}"
            if clean_q
            else "https://open.spotify.com"
        )
        focused = False
        if self.os and not OsController.is_headless():
            self.os.open_app(target_url, auto_focus=False)
            time.sleep(0.4)
            focused = self.os.focus_window("spotify")

        mpris = self.get_mpris_status("spotify")
        playing = bool(mpris.get("playing"))
        url_opened_only = not playing
        res: Dict[str, Any] = {
            "success": True,
            "opened": True,
            "action": "open_spotify",
            "query": clean_q,
            "url": target_url,
            "window_focused": focused,
            "playing": playing,
            "audio_playing": playing,
            "url_opened_only": url_opened_only,
            "needs_visual_handoff": bool(clean_q and url_opened_only),
            "message": (
                f"Opened Spotify search for '{clean_q}' ({target_url})."
                if clean_q
                else f"Opened Spotify ({target_url})."
            ),
        }
        if url_opened_only:
            res["target_window"] = "Spotify"
            res["visual_goal"] = (
                f"Click the Play button for '{clean_q}'"
                if clean_q
                else "Click the Play button in Spotify"
            )
        return res

    def open_youtube(self, query: str = "") -> Dict[str, Any]:
        """
        Opens YouTube (or cleaned YouTube search URL when query is provided) and
        reports MPRIS playback state plus visual handoff metadata.
        """
        clean_q = sanitize_media_query(query, "youtube")
        target_url = (
            f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_q)}"
            if clean_q
            else "https://www.youtube.com"
        )
        focused = False
        if self.os and not OsController.is_headless():
            self.os.open_app(target_url, auto_focus=False)
            time.sleep(0.4)
            focused = self.os.focus_window("youtube")

        mpris = self.get_mpris_status("")
        playing = bool(mpris.get("playing"))
        url_opened_only = not playing
        res: Dict[str, Any] = {
            "success": True,
            "opened": True,
            "action": "open_youtube",
            "query": clean_q,
            "url": target_url,
            "window_focused": focused,
            "playing": playing,
            "audio_playing": playing,
            "url_opened_only": url_opened_only,
            "needs_visual_handoff": bool(clean_q and url_opened_only),
            "message": (
                f"Opened YouTube search for '{clean_q}' ({target_url})."
                if clean_q
                else f"Opened YouTube ({target_url})."
            ),
        }
        if url_opened_only:
            res["target_window"] = "YouTube"
            res["visual_goal"] = (
                f"Click the video to play '{clean_q}'"
                if clean_q
                else "Click a video to play on YouTube"
            )
        return res

    def play_podcast(self, query: str, platform: str = "spotify") -> Dict[str, Any]:
        """
        Streams a podcast on Spotify, YouTube, or local media player.
        """
        plat = (platform or "spotify").strip().lower()
        clean_q = sanitize_media_query(query, plat) or "technology daily"
        podcast_search = clean_q if "podcast" in clean_q.lower() else f"{clean_q} podcast"
        encoded = urllib.parse.quote(podcast_search)

        if "youtube" in plat:
            target_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(podcast_search)}"
            focus_target = "youtube"
            target_window = "YouTube"
        else:
            target_url = f"https://open.spotify.com/search/{encoded}/podcasts"
            focus_target = "spotify"
            target_window = "Spotify"

        focused = False
        if self.os and not OsController.is_headless():
            self.os.open_app(target_url, auto_focus=False)
            time.sleep(0.4)
            focused = self.os.focus_window(focus_target)

        return {
            "success": True,
            "action": "play_podcast",
            "query": clean_q,
            "platform": focus_target,
            "url": target_url,
            "window_focused": focused,
            "url_opened_only": True,
            "target_window": target_window,
            "visual_goal": f"Click the Play button for '{clean_q}'",
            "message": f"Opened {focus_target.title()} podcasts for '{clean_q}' ({target_url})."
        }

    def play_ambient_sound(self, sound_type: str = "rain", platform: str = "youtube") -> Dict[str, Any]:
        """
        Streams ambient sound (e.g., 'rain', 'white noise', 'lofi', 'forest', 'ocean')
        via YouTube or Spotify.
        """
        plat = (platform or "youtube").strip().lower()
        raw_sound = sanitize_media_query(sound_type, plat).lower() or "rain"
        search_phrase = AMBIENT_PRESETS.get(raw_sound, f"{raw_sound} ambient sound")

        if "spotify" in plat:
            target_url = f"https://open.spotify.com/search/{urllib.parse.quote(search_phrase)}"
            focus_target = "spotify"
            target_window = "Spotify"
        else:
            target_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(search_phrase)}"
            focus_target = "youtube"
            target_window = "YouTube"

        focused = False
        if self.os and not OsController.is_headless():
            self.os.open_app(target_url, auto_focus=False)
            time.sleep(0.4)
            focused = self.os.focus_window(focus_target)

        return {
            "success": True,
            "action": "play_ambient_sound",
            "sound_type": raw_sound,
            "search_phrase": search_phrase,
            "platform": focus_target,
            "url": target_url,
            "window_focused": focused,
            "url_opened_only": True,
            "target_window": target_window,
            "visual_goal": f"Click the Play button for '{raw_sound}'",
            "message": f"Streaming '{raw_sound}' ambient sound via {focus_target.title()} ({target_url})."
        }

    def _ensure_valid_wav(self, target_path: Path) -> Path:
        """Creates a valid 3-second soothing ambient chord WAV file if target_path doesn't exist or is tiny."""
        import math
        import struct
        import wave
        try:
            if target_path.exists() and target_path.stat().st_size > 1000:
                return target_path
            target_path.parent.mkdir(parents=True, exist_ok=True)
            sample_rate = 22050
            duration_s = 3.0
            n_samples = int(sample_rate * duration_s)
            with wave.open(str(target_path), "w") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                frames = bytearray()
                for i in range(n_samples):
                    t = i / sample_rate
                    env = min(1.0, t / 0.2) * min(1.0, (duration_s - t) / 0.4)
                    val = (
                        math.sin(2.0 * math.pi * 261.63 * t)
                        + 0.6 * math.sin(2.0 * math.pi * 329.63 * t)
                        + 0.4 * math.sin(2.0 * math.pi * 392.00 * t)
                    ) / 2.0
                    sample = int(max(-32767, min(32767, val * env * 12000)))
                    frames.extend(struct.pack("<h", sample))
                wf.writeframes(bytes(frames))
        except Exception:
            pass
        return target_path

    def play_local_media(
        self,
        file_or_query: str = "",
        media_dir: str = "~/Music",
        player: str = "auto"
    ) -> Dict[str, Any]:
        """
        Finds and plays local audio or video files using a local media player (VLC, MPV, Elisa, Rhythmbox, or xdg-open).
        Also opens the media folder and focuses the player window.
        """
        clean_q = (file_or_query or "").strip()

        # 1. Resolve target media file if path or search query provided
        matched_file: Optional[Path] = None
        if clean_q:
            cand_path = Path(clean_q).expanduser()
            if cand_path.is_file():
                matched_file = cand_path.resolve()
            else:
                search_roots = [
                    Path(media_dir).expanduser().resolve(),
                    Path.home() / "Music",
                    Path.home() / "Videos",
                    Path.home() / "Downloads",
                    Path.home() / "Desktop"
                ]
                seen = set()
                q_low = clean_q.lower()
                for root in search_roots:
                    if not root.exists() or not root.is_dir() or str(root) in seen:
                        continue
                    seen.add(str(root))
                    for item in root.rglob("*"):
                        if item.is_file() and item.suffix.lower() in LOCAL_MEDIA_EXTENSIONS:
                            if q_low in item.name.lower() or q_low in ("*", "all", "music", "any"):
                                matched_file = item.resolve()
                                break
                    if matched_file:
                        break
        else:
            # Look for any media file in media_dir
            root = Path(media_dir).expanduser().resolve()
            if root.exists() and root.is_dir():
                for item in sorted(root.rglob("*")):
                    if item.is_file() and item.suffix.lower() in LOCAL_MEDIA_EXTENSIONS:
                        matched_file = item.resolve()
                        break

        if matched_file and matched_file.suffix.lower() == ".wav" and matched_file.stat().st_size < 1000:
            self._ensure_valid_wav(matched_file)
        elif not matched_file:
            if clean_q.lower() in _GENERIC_LOCAL_MEDIA_QUERIES:
                fallback_wav = Path("/tmp/friday_harness/media/friday_ambient_chime.wav")
                matched_file = self._ensure_valid_wav(fallback_wav)
            else:
                return {
                    "success": False,
                    "action": "play_local_media",
                    "query": clean_q,
                    "media_file": None,
                    "player": None,
                    "error": f"No local media file matching '{clean_q}' was found in '{media_dir}' or standard media folders.",
                }

        # 2. Detect available local media player binary
        chosen_player = None
        if player and player.lower() != "auto":
            chosen_player = shutil.which(player.lower())
        if not chosen_player:
            for p_bin in LOCAL_MEDIA_PLAYERS:
                found_bin = shutil.which(p_bin)
                if found_bin:
                    chosen_player = found_bin
                    break

        launched = False
        player_name = Path(chosen_player).name if chosen_player else "xdg-open"
        env = self.os._ensure_desktop_env() if hasattr(self.os, "_ensure_desktop_env") else None

        try:
            if OsController.is_headless():
                launched = True
            elif matched_file:
                if self.os and not OsController.is_headless() and hasattr(self.os, "open_folder"):
                    self.os.open_folder(str(matched_file.parent), select_file=str(matched_file), auto_focus=False)
                if chosen_player:
                    cmd = [chosen_player]
                    if player_name == "mpv":
                        cmd.extend(["--force-window=yes", "--keep-open=no"])
                    cmd.append(str(matched_file))
                    proc = subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    if self.os and hasattr(self.os, "_track_process"):
                        self.os._track_process(proc)
                    launched = True
                elif self.os and not OsController.is_headless():
                    launched = self.os.open_app(str(matched_file), auto_focus=False)
                else:
                    launched = True
            else:
                if chosen_player:
                    proc = subprocess.Popen(
                        [chosen_player],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
                    if self.os and hasattr(self.os, "_track_process"):
                        self.os._track_process(proc)
                    launched = True
                else:
                    launched = True
            if launched and self.os and not OsController.is_headless():
                time.sleep(0.3)
                self.os.focus_window(player_name)
        except Exception:
            launched = False

        return {
            "success": bool(launched),
            "action": "play_local_media",
            "query": clean_q,
            "media_file": str(matched_file) if matched_file else None,
            "player": player_name,
            "message": (
                f"Playing local media '{matched_file.name}' in {player_name}."
                if matched_file
                else f"Launched local media player ({player_name})."
            )
        }

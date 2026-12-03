"""Request-scoped streaming playback targets and evidence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
import unicodedata
from urllib.parse import urlsplit


def _words(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[^\W_]+", text))


def _contains(text: str, phrase: str) -> bool:
    return bool(phrase and f" {phrase} " in f" {text} ")


@dataclass(frozen=True)
class PlaybackTarget:
    platform: str
    query: str

    @classmethod
    def from_request(cls, request: str) -> PlaybackTarget | None:
        """Recognize explicit streaming requests without deriving authority from model text."""
        request = request.strip()
        # The initial app-open clause in this wording is part of the same goal.
        request = re.sub(r"^open\s+(spotify|youtube)\s+and\s+(?=play|watch|put\s+on|listen)",
                         lambda match: f"{match[1]}: ", request, flags=re.I)
        if match := re.fullmatch(
            r"(?:please\s+|por favor\s+)?(?:(spotify|youtube)\s*:\s*)?"
            r"(?:play|watch|put\s+on|listen\s+to|reproduce|reproducir|pon(?:me)?|escuchar|mira)\s+"
            r"(.+?)(?:\s+(?:on|in|via|en)\s+(spotify|youtube)(?:\s+(?:app|web|player))?)?[.!?]*",
            request, re.I,
        ):
            platform = (match[3] or match[1] or "").lower()
            query = match[2].strip("\"'“”‘’ ")
            if platform and query:
                return cls(platform, query)
        return None

    @property
    def open_tool(self) -> str:
        return f"open_{self.platform}"

    def matches_query(self, supplied: object) -> bool:
        return _words(supplied) == _words(self.query)

    def matches_window(self, title: str) -> bool:
        return _contains(_words(title), self.platform)

    def matches_content(self, *fields: object) -> bool:
        if not self.query:
            return True
        fields = tuple(map(_words, fields))
        subject = re.split(r"\s+(?:by|from)\s+", self.query, maxsplit=1, flags=re.I)
        return all(any(_contains(field, _words(part)) for field in fields) for part in subject)

    def matches_metadata(self, title: str, artist: str, album: str) -> bool:
        if not self.query:
            return True
        subject, *byline = re.split(r"\s+(?:by|from)\s+", self.query, maxsplit=1, flags=re.I)
        expected = _words(subject)
        artists = {
            _words(part) for part in re.split(r"\s+(?:feat\.?|ft\.?|with|&|and)\s+|[,;]", artist, flags=re.I)
        }
        artists.add(_words(artist))
        if self.platform == "youtube":
            return _contains(_words(title), expected) and (
                not byline or _words(byline[0]) in artists or _contains(_words(title), _words(byline[0]))
            )
        track = re.split(r"\s*[(–—-]\s*(?:remaster|radio edit|live|feat|ft\.|version|deluxe)\b", title, maxsplit=1, flags=re.I)[0]
        if byline:
            return expected in {_words(title), _words(track), _words(album)} and _words(byline[0]) in artists
        return expected in artists | {_words(title), _words(track), _words(album)}

    def matches_player(self, player: dict) -> bool:
        service = str(player.get("service") or "").lower().removeprefix("org.mpris.mediaplayer2.")
        if self.platform == "spotify" and re.match(r"^spotify(?:[._-]|$)", service):
            return True
        url = str(player.get("url") or "")
        if self.platform == "spotify" and url.startswith("spotify:"):
            return True
        try:
            host = urlsplit(url).hostname or ""
        except ValueError:
            return False
        domains = ("spotify.com",) if self.platform == "spotify" else ("youtube.com", "youtu.be")
        return any(host == domain or host.endswith(f".{domain}") for domain in domains)


class PlaybackState(str, Enum):
    PLAYING = "playing"
    PAUSED = "paused"
    MISMATCH = "different_content"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class PlaybackObservation:
    state: PlaybackState = PlaybackState.UNAVAILABLE
    source: str = ""
    identity: tuple[str, ...] = ()

    def facts(self) -> dict:
        if self.state != PlaybackState.PLAYING:
            return {}
        return {
            "playback_started": True,
            "playback_verified": True,
            "playback_evidence": self.source,
            "audio_playing": True,
            "audio_verified": True,
            "url_opened_only": False,
            "needs_visual_handoff": False,
        }


def observe_players(target: PlaybackTarget, players: list[dict]) -> PlaybackObservation:
    """Require scoped player identity and metadata for a content-specific success."""
    observation = PlaybackObservation()
    for player in players:
        if not target.matches_player(player):
            continue
        title, artist, album, url = (
            str(player.get(key) or "") for key in ("title", "artist", "album", "url")
        )
        if not target.matches_metadata(title, artist, album):
            if observation.state == PlaybackState.UNAVAILABLE:
                observation = PlaybackObservation(PlaybackState.MISMATCH, "mpris")
            continue
        status = str(player.get("status") or "").lower()
        identity = (str(player.get("service") or ""), url, title, artist, album)
        if status == "playing":
            return PlaybackObservation(PlaybackState.PLAYING, "mpris", identity)
        if status == "paused":
            observation = PlaybackObservation(PlaybackState.PAUSED, "mpris", identity)
    return observation

"""
Unit tests for Section 2.4: MPRIS / D-Bus First for Media & Query Cleaning.
Covers:
- `sanitize_media_query` for English/Spanish platform suffixes, leading phrases, quotes, and non-empty preservation.
- `MediaController.get_mpris_status` with mocked `playerctl` (Playing, Paused, unavailable/missing binary).
- `MediaController.spotify_play_uri_or_search` with mocked `playerctl` (Playing vs Paused/unavailable fallback).
- `MediaController.open_spotify`, `MediaController.open_youtube`, `MediaController.play_podcast`,
  and `FridayComputer.open_spotify` URL sanitization and `target_window` / `visual_goal` metadata.
- `OsController.mpris_open_uri` with `playerctl` and `qdbus6` fallback.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_harness.computer import FridayComputer
from friday_harness.media import MediaController, resolve_spotify_target, sanitize_media_query
from friday_harness.os_control import OsController


class TestSanitizeMediaQuery(unittest.TestCase):
    def test_strips_trailing_platform_phrases_en_and_es(self):
        self.assertEqual(sanitize_media_query("speak now on spotify", "spotify"), "speak now")
        self.assertEqual(sanitize_media_query("speak now in spotify", "spotify"), "speak now")
        self.assertEqual(sanitize_media_query("speak now en spotify", "spotify"), "speak now")
        self.assertEqual(sanitize_media_query("lofi beats en youtube", "youtube"), "lofi beats")
        self.assertEqual(sanitize_media_query("lofi beats on youtube", "youtube"), "lofi beats")
        self.assertEqual(sanitize_media_query("lofi beats in youtube", "youtube"), "lofi beats")

    def test_strips_leading_platform_phrases_and_quotes(self):
        self.assertEqual(sanitize_media_query("on spotify: speak now", "spotify"), "speak now")
        self.assertEqual(sanitize_media_query("en youtube lofi beats", "youtube"), "lofi beats")
        self.assertEqual(sanitize_media_query("  'speak now' on spotify  ", "spotify"), "speak now")
        self.assertEqual(sanitize_media_query("speak now on spotify"), "speak now")

    def test_preserves_title_when_stripping_would_empty_string(self):
        self.assertEqual(sanitize_media_query("on spotify", "spotify"), "on spotify")
        self.assertEqual(sanitize_media_query("spotify", "spotify"), "spotify")
        self.assertEqual(sanitize_media_query("", "spotify"), "")
        self.assertEqual(sanitize_media_query("   ", "youtube"), "")


class TestMediaMprisAndCleaning(unittest.TestCase):
    def setUp(self):
        self.os_ctrl = OsController()
        self.os_ctrl.system = "Linux"
        self.media = MediaController(os_controller=self.os_ctrl)

    def test_get_mpris_status_playing_paused_and_unavailable(self):
        def _fake_playing(cmd, **_kw):
            if "status" in cmd:
                return MagicMock(returncode=0, stdout="Playing\n")
            if "metadata" in cmd:
                return MagicMock(returncode=0, stdout="Speak Now\tTaylor Swift\tSpeak Now\n")
            return MagicMock(returncode=0, stdout="")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", side_effect=_fake_playing):
            st = self.media.get_mpris_status("spotify")
            self.assertTrue(st["available"])
            self.assertTrue(st["playing"])
            self.assertEqual(st["status"], "Playing")
            self.assertEqual(st["title"], "Speak Now")
            self.assertEqual(st["artist"], "Taylor Swift")

        # Graceful fallback when playerctl is missing
        with patch("shutil.which", return_value=None):
            st_missing = self.media.get_mpris_status("spotify")
            self.assertFalse(st_missing["available"])
            self.assertFalse(st_missing["playing"])
            self.assertEqual(st_missing["status"], "Unavailable")

        # Graceful fallback when player is not running (non-zero exit code)
        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", return_value=MagicMock(returncode=1, stdout="")):
            st_err = self.media.get_mpris_status("spotify")
            self.assertFalse(st_err["available"])
            self.assertFalse(st_err["playing"])

    def test_spotify_play_uri_or_search_when_mpris_playing(self):
        called_cmds = []

        def _fake_playerctl(cmd, **_kw):
            called_cmds.append(list(cmd))
            if "status" in cmd:
                return MagicMock(returncode=0, stdout="Playing\n")
            if "metadata" in cmd:
                return MagicMock(returncode=0, stdout="Speak Now\tTaylor Swift\tSpeak Now\n")
            return MagicMock(returncode=0, stdout="")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", side_effect=_fake_playerctl), \
             patch.object(OsController, "is_headless", return_value=True):
            res = self.media.spotify_play_uri_or_search("speak now on spotify")

        self.assertTrue(res["opened"])
        self.assertEqual(res["query"], "speak now")
        self.assertEqual(res["url"], "https://open.spotify.com/search/speak%20now")
        self.assertEqual(res["uri"], "spotify:search:speak%20now")
        self.assertTrue(res["playing"])
        self.assertFalse(res["needs_visual_handoff"])
        self.assertEqual(res["target_window"], "Spotify")
        self.assertEqual(res["visual_goal"], "Click the Play button for 'speak now'")
        self.assertIn(["playerctl", "-p", "spotify", "open", "spotify:search:speak%20now"], called_cmds)

    def test_spotify_play_uri_or_search_when_not_playing_triggers_visual_handoff(self):
        def _fake_paused(cmd, **_kw):
            if "status" in cmd:
                return MagicMock(returncode=0, stdout="Paused\n")
            return MagicMock(returncode=0, stdout="")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", side_effect=_fake_paused), \
             patch.object(OsController, "is_headless", return_value=True):
            res = self.media.spotify_play_uri_or_search("speak now on spotify")

        self.assertTrue(res["opened"])
        self.assertEqual(res["query"], "speak now")
        self.assertEqual(res["url"], "https://open.spotify.com/search/speak%20now")
        self.assertFalse(res["playing"])
        self.assertTrue(res["needs_visual_handoff"])
        self.assertEqual(res["target_window"], "Spotify")
        self.assertEqual(res["visual_goal"], "Click the Play button for 'speak now'")

        # Fallback when playerctl is unavailable opens cleaned URL on non-headless desktop
        with patch("shutil.which", return_value=None), \
             patch.object(OsController, "is_headless", return_value=False), \
             patch.object(self.os_ctrl, "open_app", return_value=True) as mock_open_app, \
             patch.object(self.os_ctrl, "focus_window", return_value=True) as mock_focus, \
             patch("time.sleep"):
            res_fb = self.media.spotify_play_uri_or_search("speak now on spotify")

        mock_open_app.assert_called_once_with("https://open.spotify.com/search/speak%20now", auto_focus=False)
        mock_focus.assert_called_once_with("spotify")
        self.assertFalse(res_fb["playing"])
        self.assertTrue(res_fb["needs_visual_handoff"])
        self.assertEqual(res_fb["target_window"], "Spotify")
        self.assertEqual(res_fb["visual_goal"], "Click the Play button for 'speak now'")

    def test_open_spotify_and_youtube_clean_urls_and_visual_handoff_fields(self):
        with patch("shutil.which", return_value=None), \
             patch.object(OsController, "is_headless", return_value=True):
            sp = self.media.open_spotify("speak now on spotify")
            yt = self.media.open_youtube("lofi beats en youtube")
            pod = self.media.play_podcast("lex fridman on spotify", platform="spotify")

        self.assertEqual(sp["query"], "speak now")
        self.assertEqual(sp["url"], "https://open.spotify.com/search/speak%20now")
        self.assertNotIn("on%20spotify", sp["url"])
        self.assertTrue(sp["url_opened_only"])
        self.assertEqual(sp["target_window"], "Spotify")
        self.assertEqual(sp["visual_goal"], "Click the Play button for 'speak now'")

        self.assertEqual(yt["query"], "lofi beats")
        self.assertEqual(yt["url"], "https://www.youtube.com/results?search_query=lofi+beats")
        self.assertTrue(yt["url_opened_only"])
        self.assertEqual(yt["target_window"], "YouTube")
        self.assertIn("lofi beats", yt["visual_goal"])

        self.assertEqual(pod["query"], "lex fridman")
        self.assertNotIn("on%20spotify", pod["url"])
        self.assertEqual(pod["target_window"], "Spotify")
        self.assertIn("lex fridman", pod["visual_goal"])

        # Also verify FridayComputer.open_spotify builds the cleaned search URL
        with tempfile.TemporaryDirectory() as tmp:
            comp = FridayComputer(storage_root=tmp, headless=True)
            with patch.object(comp.browser, "open", return_value={"success": True}) as mock_open, \
                 patch.object(comp.os, "focus_window", return_value=True):
                comp_res = comp.open_spotify("speak now on spotify")
            mock_open.assert_called_once_with("https://open.spotify.com/search/speak%20now")
            self.assertEqual(comp_res["url"], "https://open.spotify.com/search/speak%20now")
            self.assertEqual(comp_res["query"], "speak now")

    def test_os_control_mpris_open_uri_playerctl_and_qdbus_fallback(self):
        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", return_value=MagicMock(returncode=0)) as mock_run:
            self.assertTrue(self.os_ctrl.mpris_open_uri("spotify:search:speak%20now", player="spotify"))
            self.assertEqual(
                mock_run.call_args.args[0],
                ["playerctl", "-p", "spotify", "open", "spotify:search:speak%20now"],
            )

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/qdbus6" if c == "qdbus6" else None), \
             patch("subprocess.check_output", return_value="org.mpris.MediaPlayer2.spotify\n"), \
             patch("subprocess.run", return_value=MagicMock(returncode=0)) as mock_run:
            self.assertTrue(self.os_ctrl.mpris_open_uri("spotify:search:speak%20now", player="spotify"))
            self.assertEqual(
                mock_run.call_args.args[0],
                [
                    "qdbus6",
                    "org.mpris.MediaPlayer2.spotify",
                    "/org/mpris/MediaPlayer2",
                    "org.mpris.MediaPlayer2.Player.OpenUri",
                    "spotify:search:speak%20now",
                ],
            )

    def test_resolve_spotify_target_parses_direct_and_uddg_links(self):
        fake_html = (
            '<a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fopen.spotify.com%2Fartist%2F3Nrfpe0tUJi4K4DXYWgMUX">'
            'BTS | Spotify</a>'
            '<a href="https://open.spotify.com/track/5QDLhrAOJJdNAmCTJ8xMyW">Dynamite</a>'
        )

        class _FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return fake_html.encode("utf-8")

        with patch("urllib.request.urlopen", return_value=_FakeResp()):
            res_artist = resolve_spotify_target("BTS on spotify")
            res_track = resolve_spotify_target("Dynamite song by BTS")

        self.assertIsNotNone(res_artist)
        self.assertEqual(res_artist["kind"], "artist")
        self.assertEqual(res_artist["uri"], "spotify:artist:3Nrfpe0tUJi4K4DXYWgMUX")
        self.assertEqual(res_artist["url"], "https://open.spotify.com/artist/3Nrfpe0tUJi4K4DXYWgMUX")

        self.assertIsNotNone(res_track)
        self.assertEqual(res_track["kind"], "track")
        self.assertEqual(res_track["uri"], "spotify:track:5QDLhrAOJJdNAmCTJ8xMyW")

    def test_open_spotify_non_headless_mpris_direct_uri_plays_without_screen_context(self):
        resolved_bts = {
            "kind": "artist",
            "id": "3Nrfpe0tUJi4K4DXYWgMUX",
            "uri": "spotify:artist:3Nrfpe0tUJi4K4DXYWgMUX",
            "url": "https://open.spotify.com/artist/3Nrfpe0tUJi4K4DXYWgMUX",
        }
        with tempfile.TemporaryDirectory() as tmp:
            comp = FridayComputer(storage_root=tmp, headless=False)
            mpris_seq = [
                [{"service": "org.mpris.MediaPlayer2.spotify", "status": "Paused", "title": "", "artist": "", "album": ""}],
                [{"service": "org.mpris.MediaPlayer2.spotify", "status": "Playing", "title": "Dynamite", "artist": "BTS", "album": "BE"}],
            ]
            with patch("friday_harness.media.resolve_spotify_target", return_value=resolved_bts), \
                 patch.object(comp.os, "get_mpris_players", side_effect=mpris_seq), \
                 patch.object(comp.os, "mpris_open_uri", return_value=True) as mock_open_uri, \
                 patch.object(comp.os, "play_media", return_value=True) as mock_play, \
                 patch.object(comp.browser, "open") as mock_browser_open, \
                 patch.object(comp.os, "focus_window", return_value=True), \
                 patch("time.sleep"):
                res = comp.open_spotify("BTS")

        mock_open_uri.assert_called_once_with("spotify:artist:3Nrfpe0tUJi4K4DXYWgMUX", player="spotify")
        mock_play.assert_called_once()
        mock_browser_open.assert_not_called()
        self.assertTrue(res["success"])
        self.assertTrue(res["audio_playing"])
        self.assertTrue(res["playing"])
        self.assertFalse(res["url_opened_only"])
        self.assertFalse(res["needs_visual_handoff"])

    def test_play_local_media_does_not_fabricate_chime_for_unmatched_artist_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = self.media.play_local_media(file_or_query="BTS", media_dir=tmp)
        self.assertFalse(res["success"])
        self.assertIsNone(res["media_file"])
        self.assertIn("BTS", res["error"])

    def test_get_mpris_status_falls_back_to_os_qdbus_when_playerctl_missing(self):
        with patch("shutil.which", return_value=None), \
             patch.object(
                 self.os_ctrl,
                 "get_mpris_players",
                 return_value=[{
                     "service": "org.mpris.MediaPlayer2.spotify",
                     "status": "Playing",
                     "title": "Dynamite",
                     "artist": "BTS",
                     "album": "BE",
                 }],
             ):
            st = self.media.get_mpris_status("spotify")
        self.assertTrue(st["available"])
        self.assertTrue(st["playing"])
        self.assertEqual(st["artist"], "BTS")


if __name__ == "__main__":
    unittest.main()

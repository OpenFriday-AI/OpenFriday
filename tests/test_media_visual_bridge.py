"""
Unit & integration tests for the 5 real-desktop Media/Visual Bridge fixes:
1. OsController detached GUI launches (`start_new_session=True`), `list_windows`,
   `get_mpris_players`, and prioritized `play_media`/`pause_media` with `playerctl` fallback.
2. TaskPlanner Literal & Query Preservation Guard + TaskContract coordinate-free
   Spotify/YouTube decomposition & audio verification detection.
3. `open_spotify(query=...)` & `open_youtube(query=...)` search URL navigation
   and `needs_visual_handoff` / MPRIS metadata.
4. Tool-Subagent <-> Visual GUI (`run_visual_gui_task`) bridge in `run_planned`,
   auto-resolved `chat_vision`, dynamic Media->DesktopGUI handoff, screenshot persistence
   (without bloating RunLedger JSON), and `SubAgentRunner` duplicate-verified-call guard.
5. `LlamaServerClient` `/completion` routing for native ChatML `<|im_start|>tool` prompts
   and role-safe `_chatml_to_messages` fallback.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from friday_harness import (
    ActionParser,
    AgentEvent,
    AgentEventType,
    DeterministicAuditor,
    FridayAgentLoop,
    FridayComputer,
    HermesPromptBuilder,
    PlanStep,
    SafetyPolicy,
    SharedBlackboard,
    SubAgentRegistry,
    SubAgentRunner,
    TaskContract,
    TaskPlanner,
)
from friday_harness.os_control import OsController
from verify_20_daily_tasks import LlamaServerClient


def _make_sample_png_b64(color=(25, 180, 90)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _ScriptedMultimodalInference:
    """Scripted inference exposing both `.generate()` and `.chat_vision()`."""

    def __init__(self, text_replies: List[str], vision_replies: List[str]) -> None:
        self._text = list(text_replies)
        self._vision = list(vision_replies)
        self.text_prompts: List[str] = []
        self.vision_calls: List[List[Dict[str, Any]]] = []

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        self.text_prompts.append(prompt)
        reply = self._text.pop(0) if self._text else "Completed."
        return {"text": reply}

    def chat_vision(self, messages: List[Dict[str, Any]], max_tokens: int = 384) -> str:
        self.vision_calls.append(messages)
        return self._vision.pop(0) if self._vision else "```python\nagent.done()\n```"


class TestOsControlDetachedAndInspection(unittest.TestCase):
    def test_gui_popen_launches_use_start_new_session(self):
        ctrl = OsController()
        ctrl.system = "Linux"

        with tempfile.TemporaryDirectory() as tmp:
            sample_txt = Path(tmp) / "notes.txt"
            sample_txt.write_text("hello", encoding="utf-8")

            with patch.dict(os.environ, {"FRIDAY_HEADLESS": "0"}), \
                 patch("shutil.which", side_effect=lambda cmd: f"/usr/bin/{cmd}" if cmd in ("firefox", "dolphin", "kate", "spotify") else None), \
                 patch("subprocess.Popen") as mock_popen, \
                 patch.object(ctrl, "focus_window", return_value=True), \
                 patch.object(ctrl, "is_app_running", return_value=False), \
                 patch("time.sleep"):
                self.assertTrue(ctrl._open_url_linux("https://open.spotify.com/search/speak%20now"))
                self.assertTrue(mock_popen.call_args.kwargs.get("start_new_session") is True)

                self.assertTrue(ctrl.open_app("spotify", auto_focus=False))
                self.assertTrue(mock_popen.call_args.kwargs.get("start_new_session") is True)

                self.assertTrue(ctrl.open_folder(tmp, auto_focus=False))
                self.assertTrue(mock_popen.call_args.kwargs.get("start_new_session") is True)

                self.assertTrue(ctrl.open_file(str(sample_txt), auto_focus=False))
                self.assertTrue(mock_popen.call_args.kwargs.get("start_new_session") is True)

    def test_list_windows_parses_kwin_and_handles_failure(self):
        ctrl = OsController()
        ctrl.system = "Linux"
        kwin_out = (
            '[Argument: a(sssida{sv}) {'
            '[Argument: (sssida{sv}) "0_{11111111-2222-3333-4444-555555555555}", "Spotify – Search - Mozilla Firefox", "firefox", 1, 1, {}], '
            '[Argument: (sssida{sv}) "0_{aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee}", "notes.txt — Kate", "kate", 1, 0.8, {}]'
            '}]'
        )
        with patch("shutil.which", side_effect=lambda c: "/usr/bin/qdbus6" if c == "qdbus6" else None), \
             patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=kwin_out)):
            wins = ctrl.list_windows("spotify")
            self.assertEqual(len(wins), 2)
            self.assertEqual(wins[0]["id"], "0_{11111111-2222-3333-4444-555555555555}")
            self.assertIn("Spotify", wins[0]["title"])
            self.assertEqual(wins[0]["app"], "firefox")

        # Failure/headless safely returns []
        with patch("shutil.which", return_value=None):
            self.assertEqual(ctrl.list_windows("spotify"), [])

    def test_get_mpris_players_qdbus_and_playerctl_fallback(self):
        ctrl = OsController()
        ctrl.system = "Linux"

        def _fake_qdbus(cmd, **_kw):
            if cmd == ["qdbus6"]:
                return MagicMock(
                    returncode=0,
                    stdout="org.mpris.MediaPlayer2.vlc\norg.mpris.MediaPlayer2.spotify\n",
                )
            if "PlaybackStatus" in cmd[-1]:
                return MagicMock(returncode=0, stdout="Playing\n" if "spotify" in cmd[1] else "Paused\n")
            if "Metadata" in cmd[-1]:
                if "spotify" in cmd[1]:
                    return MagicMock(
                        returncode=0,
                        stdout="xesam:title: Speak Now\nxesam:artist: Taylor Swift\nxesam:album: Speak Now\n",
                    )
                return MagicMock(returncode=0, stdout="xesam:title: Clip\n")
            return MagicMock(returncode=0, stdout="")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/qdbus6" if c == "qdbus6" else None), \
             patch("subprocess.run", side_effect=_fake_qdbus):
            players = ctrl.get_mpris_players()
            self.assertEqual(len(players), 2)
            # Spotify prioritized first
            self.assertEqual(players[0]["service"], "org.mpris.MediaPlayer2.spotify")
            self.assertEqual(players[0]["status"], "Playing")
            self.assertEqual(players[0]["title"], "Speak Now")
            self.assertEqual(players[0]["artist"], "Taylor Swift")
            self.assertEqual(players[0]["album"], "Speak Now")

        # playerctl fallback when qdbus is unavailable
        def _fake_playerctl(cmd, **_kw):
            if cmd == ["playerctl", "-l"]:
                return MagicMock(returncode=0, stdout="vlc\nfirefox.instance_1\n")
            if cmd[:4] == ["playerctl", "-p", "firefox.instance_1", "metadata"]:
                return MagicMock(returncode=0, stdout="Playing\tSpeak Now\tTaylor Swift\tSpeak Now\n")
            return MagicMock(returncode=0, stdout="Stopped\t\t\t\n")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", side_effect=_fake_playerctl):
            players_fb = ctrl.get_mpris_players()
            self.assertEqual(len(players_fb), 2)
            self.assertEqual(players_fb[0]["service"], "org.mpris.MediaPlayer2.firefox.instance_1")
            self.assertEqual(players_fb[0]["status"], "Playing")
            self.assertEqual(players_fb[0]["title"], "Speak Now")

    def test_play_pause_media_prioritizes_spotify_and_falls_back_to_playerctl(self):
        ctrl = OsController()
        ctrl.system = "Linux"
        called_cmds: List[List[str]] = []

        def _fake_run(cmd, **_kw):
            called_cmds.append(list(cmd))
            if "PlaybackStatus" in cmd[-1]:
                return MagicMock(returncode=0, stdout="Playing\n")
            return MagicMock(returncode=0, stdout="")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/qdbus6" if c == "qdbus6" else None), \
             patch("subprocess.check_output", return_value="org.mpris.MediaPlayer2.vlc\norg.mpris.MediaPlayer2.spotify\n"), \
             patch("subprocess.run", side_effect=_fake_run):
            self.assertTrue(ctrl.play_media())
            self.assertEqual(called_cmds[0][1], "org.mpris.MediaPlayer2.spotify")

        # playerctl fallback for pause_media
        p_cmds: List[List[str]] = []

        def _fake_pctl(cmd, **_kw):
            p_cmds.append(list(cmd))
            if cmd == ["playerctl", "-l"]:
                return MagicMock(returncode=0, stdout="vlc\nspotify\n")
            return MagicMock(returncode=0, stdout="")

        with patch("shutil.which", side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None), \
             patch("subprocess.run", side_effect=_fake_pctl):
            self.assertTrue(ctrl.pause_media())
            self.assertIn(["playerctl", "-p", "spotify", "pause"], p_cmds)


class TestPlannerGuardAndTaskContract(unittest.TestCase):
    def test_planner_literal_and_query_preservation_guard_spotify_live_failure(self):
        planner = TaskPlanner()
        broken_llm_json = json.dumps({
            "steps": [
                {
                    "title": "Open Spotify",
                    "description": "open_spotify",
                    "role": "media",
                    "verification": "spotify app opened and search for 'speak'",
                }
            ]
        })
        plan = planner.create_plan(
            "Open speak now on spotify",
            task_id="task-spotify-guard",
            inference_fn=lambda _p: broken_llm_json,
            use_llm=True,
        )
        self.assertEqual(plan.planning_source, "hybrid")
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].subagent_role, "media")
        self.assertIn("speak now", plan.steps[0].description.lower())
        self.assertNotEqual(plan.steps[0].description.strip().lower(), "open_spotify")

    def test_planner_role_misrouting_task_132_spotify_browser_override_and_genuine_browser_preserved(self):
        planner = TaskPlanner()
        # Exact live task-132 output from LFM3-Omni-2B: role="browser" + dropped "speak now"
        live_132_json = json.dumps({
            "steps": [
                {
                    "title": "Open Spotify",
                    "description": "Open Spotify to start listening",
                    "role": "browser",
                    "verification": "Spotify app opened and ready for playback",
                }
            ]
        })
        plan = planner.create_plan(
            "Open speak now on spotify",
            task_id="task-132-repro",
            inference_fn=lambda _p: live_132_json,
            use_llm=True,
        )
        self.assertEqual(plan.planning_source, "hybrid")
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].subagent_role, "media")
        self.assertEqual(plan.steps[0].subagent_name, "MediaOps")
        self.assertIn("speak now", plan.steps[0].description.lower())

        # Even when LLM preserves the exact description (needs_repair=False), Role Sanity Guard
        # must still override role="browser" -> "media" for Spotify.
        kept_desc_wrong_role = json.dumps({
            "steps": [
                {
                    "title": "Open Spotify",
                    "description": "Open speak now on spotify",
                    "role": "browser",
                    "verification": "Spotify playing speak now",
                }
            ]
        })
        plan2 = planner.create_plan(
            "Open speak now on spotify",
            task_id="task-132-role-guard",
            inference_fn=lambda _p: kept_desc_wrong_role,
            use_llm=True,
        )
        self.assertEqual(plan2.steps[0].subagent_role, "media")
        self.assertIn("speak now", plan2.steps[0].description.lower())

        # Multi-step misrouting: LLM puts role="browser" on specialized domain steps
        multi_wrong = json.dumps({
            "steps": [
                {"title": "Check inbox", "description": "Check unread emails in inbox", "role": "browser"},
                {"title": "Run pytest", "description": "Run pytest and commit git fix", "role": "browser"},
                {"title": "Update budget", "description": "Update budget.csv spreadsheet with Total row", "role": "browser"},
                {"title": "Schedule standup", "description": "Add calendar meeting for tomorrow", "role": "browser"},
                {"title": "Backup archive", "description": "Create backup.tar.gz archive", "role": "browser"},
            ]
        })
        multi_plan = planner.create_plan(
            "Check unread emails in inbox, run pytest and commit git fix, update budget.csv spreadsheet with Total row, add calendar meeting for tomorrow, and create backup.tar.gz archive",
            task_id="task-role-guard-multi",
            inference_fn=lambda _p: multi_wrong,
            use_llm=True,
        )
        self.assertEqual(
            [s.subagent_role for s in multi_plan.steps],
            ["email", "code", "documents", "calendar", "system"],
        )

        # Genuine browser tasks MUST remain role="browser"
        for browser_goal in (
            "Open Browser, search for 'Python asyncio documentation'",
            "Search web for Python asyncio",
        ):
            browser_llm = json.dumps({
                "steps": [
                    {
                        "title": "Search documentation",
                        "description": browser_goal,
                        "role": "browser",
                        "verification": "Search results loaded",
                    }
                ]
            })
            b_plan = planner.create_plan(
                browser_goal,
                task_id="task-genuine-browser",
                inference_fn=lambda _p, out=browser_llm: out,
                use_llm=True,
            )
            self.assertEqual(b_plan.steps[0].subagent_role, "browser", f"Misrouted genuine browser goal: {browser_goal}")

    def test_planner_guard_preserves_emails_paths_and_quoted_strings(self):
        planner = TaskPlanner()
        # LLM drops exact email address & quoted subject
        bad_email_plan = json.dumps({
            "steps": [
                {
                    "title": "Draft email",
                    "description": "Draft an email to the recipient with the requested subject",
                    "role": "email",
                }
            ]
        })
        goal = "Draft an email to alice@example.com with subject 'Quarterly Review' and body 'See /tmp/q4.md'"
        plan = planner.create_plan(
            goal,
            task_id="task-email-guard",
            inference_fn=lambda _p: bad_email_plan,
            use_llm=True,
        )
        self.assertEqual(plan.planning_source, "hybrid")
        joined = " ".join(s.description for s in plan.steps)
        self.assertIn("alice@example.com", joined)
        self.assertIn("Quarterly Review", joined)
        self.assertIn("/tmp/q4.md", joined)

    def test_task_contract_recognizes_spotify_and_youtube_queries_without_hardcoded_coords(self):
        self.assertEqual(TaskContract.detect_domains("Open speak now on spotify"), ["media"])

        c_coord = TaskContract(objective="Open speak now on spotify", grounding_mode="coordinates")
        self.assertTrue(c_coord.requires_audio_verification)
        self.assertEqual(c_coord.domain, "media")
        self.assertEqual(c_coord.domains, ["media"])
        self.assertTrue(any("speak now" in m.lower() for m in c_coord.milestones))
        self.assertTrue(
            all("(950, 150)" not in m and "(950, 300)" not in m and "(450, 240)" not in m for m in c_coord.milestones)
        )

        c_elem = TaskContract(objective="Put on speak now on spotify", grounding_mode="element")
        self.assertTrue(c_elem.requires_audio_verification)
        self.assertEqual(c_elem.milestones[0], "Open Spotify")
        self.assertIn("speak now", c_elem.milestones[1].lower())
        self.assertTrue(all("(950, 150)" not in m for m in c_elem.milestones))

        c_yt = TaskContract(objective="Open python asyncio on youtube", grounding_mode="coordinates")
        self.assertTrue(c_yt.requires_audio_verification)
        self.assertTrue(any("python asyncio" in m.lower() for m in c_yt.milestones))
        self.assertTrue(all("(x=500, y=35)" not in m and "(x=450, y=240)" not in m for m in c_yt.milestones))

    def test_task_01_email_body_with_slides_not_split(self):
        planner = TaskPlanner()
        goal = (
            "Check unread emails in Inbox and draft an email to sarah.connor@company.com "
            "with subject 'Re: Q4 Architecture Review' and body 'Hi Sarah, I reviewed the slides "
            "and the latency metrics look solid.'"
        )
        plan = planner.create_plan(goal, task_id="task-01-no-split", use_llm=False)
        self.assertEqual(len(plan.steps), 2)
        self.assertEqual([s.subagent_role for s in plan.steps], ["email", "email"])
        self.assertIn("sarah.connor@company.com", plan.steps[1].description)
        self.assertIn("Re: Q4 Architecture Review", plan.steps[1].description)
        self.assertIn("reviewed the slides and the latency metrics look solid", plan.steps[1].description)

    def test_task_09_spreadsheet_append_and_sum_stays_single_documents_step(self):
        planner = TaskPlanner()
        goal = "Update spreadsheet /tmp/ws/budget.csv by appending row ['Chair', 'Office', 250] and summing column 'Cost'."
        det_plan = planner.create_plan(goal, task_id="task-09-det", use_llm=False)
        self.assertEqual(len(det_plan.steps), 1)
        self.assertEqual(det_plan.steps[0].subagent_role, "documents")
        self.assertIn("['Chair', 'Office', 250]", det_plan.steps[0].description)
        self.assertIn("'Cost'", det_plan.steps[0].description)

        # Even if LLM splits & drops ['Chair', 'Office', 250], literal guard repairs back to single cohesive step
        bad_llm = json.dumps({
            "steps": [
                {"title": "Read budget", "description": "Read /tmp/ws/budget.csv", "role": "documents"},
                {"title": "Sum budget", "description": "Sum column in /tmp/ws/budget.csv", "role": "documents"},
            ]
        })
        repaired_plan = planner.create_plan(
            goal,
            task_id="task-09-llm-guard",
            inference_fn=lambda _p: bad_llm,
            use_llm=True,
        )
        self.assertEqual(repaired_plan.planning_source, "hybrid")
        self.assertEqual(len(repaired_plan.steps), 1)
        self.assertEqual(repaired_plan.steps[0].subagent_role, "documents")
        self.assertIn("['Chair', 'Office', 250]", repaired_plan.steps[0].description)
        self.assertIn("update_spreadsheet", SubAgentRegistry().get("documents").instructions)

    def test_task_18_edit_image_overrides_wrong_llm_gui_role_to_media(self):
        planner = TaskPlanner()
        goal = "Edit image /tmp/ws/photo.png to /tmp/ws/photo_small.png using resize with width=80 and height=40."
        wrong_gui_llm = json.dumps({
            "steps": [
                {
                    "title": "Resize photo",
                    "description": goal,
                    "role": "gui",
                    "verification": "Verify /tmp/ws/photo_small.png exists with 80x40 dimensions",
                }
            ]
        })
        plan = planner.create_plan(
            goal,
            task_id="task-18-role-fix",
            inference_fn=lambda _p: wrong_gui_llm,
            use_llm=True,
        )
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].subagent_role, "media")
        self.assertEqual(plan.steps[0].subagent_name, "MediaOps")
        self.assertEqual(plan.steps[0].execution_mode, "tool")

    def test_cohesive_visual_gui_goal_plans_single_desktop_gui_step(self):
        planner = TaskPlanner()
        llm_called = {"count": 0}

        def _should_not_call(_p):
            llm_called["count"] += 1
            return '{"steps":[{"title":"Split","description":"Split","role":"calendar"}]}'

        cal_goal = (
            "Open Calendar, click Event Title Input and type 'Architecture Review', "
            "click Date Input and type '2026-11-17', click Time Input and type '10:00 AM', "
            "click Duration Input and type '45', then click Save Event Button."
        )
        plan_cal = planner.create_plan(
            cal_goal,
            task_id="task-07-visual",
            inference_fn=_should_not_call,
            use_llm=True,
        )
        self.assertEqual(llm_called["count"], 0)
        self.assertEqual(plan_cal.planning_source, "deterministic")
        self.assertEqual(len(plan_cal.steps), 1)
        self.assertEqual(plan_cal.steps[0].subagent_role, "gui")
        self.assertEqual(plan_cal.steps[0].subagent_name, "DesktopGUI")
        self.assertEqual(plan_cal.steps[0].execution_mode, "visual")
        self.assertEqual(plan_cal.steps[0].description, cal_goal)

        # Explicit prefer_visual_gui=True also produces a single cohesive visual DesktopGUI step
        plan_pref = planner.create_plan(
            "Complete the onboarding wizard on screen",
            task_id="task-vis-pref",
            inference_fn=_should_not_call,
            use_llm=True,
            prefer_visual_gui=True,
        )
        self.assertEqual(llm_called["count"], 0)
        self.assertEqual(len(plan_pref.steps), 1)
        self.assertEqual(plan_pref.steps[0].subagent_role, "gui")
        self.assertEqual(plan_pref.steps[0].execution_mode, "visual")


class TestOpenSpotifyAndYoutube(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name, headless=True)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_open_spotify_query_url_and_visual_handoff_metadata(self):
        with patch.object(self.computer.browser, "open", return_value={"success": True}) as mock_open, \
             patch.object(self.computer.os, "focus_window", return_value=True) as mock_focus:
            res = self.computer.open_spotify("speak now")

        mock_open.assert_called_once_with("https://open.spotify.com/search/speak%20now")
        mock_focus.assert_called_once_with("spotify")
        self.assertTrue(res["success"])
        self.assertEqual(res["query"], "speak now")
        self.assertTrue(res["url_opened_only"])
        self.assertFalse(res["audio_playing"])
        self.assertTrue(res["needs_visual_handoff"])

    def test_open_spotify_non_headless_detects_mpris_playing(self):
        comp_live = FridayComputer(storage_root=self.tmp_dir.name, headless=False)
        with patch.object(comp_live.browser, "open", return_value={"success": True}), \
             patch.object(comp_live.os, "focus_window", return_value=True), \
             patch.object(
                 comp_live.os,
                 "get_mpris_players",
                 return_value=[{"service": "org.mpris.MediaPlayer2.spotify", "status": "Playing", "title": "Speak Now", "artist": "Taylor Swift", "album": "Speak Now"}],
             ), \
             patch("time.sleep"):
            res = comp_live.open_spotify("speak now")

        self.assertTrue(res["success"])
        self.assertTrue(res["audio_playing"])
        self.assertFalse(res["url_opened_only"])
        self.assertFalse(res["needs_visual_handoff"])

    def test_open_youtube_query_and_backwards_compat(self):
        with patch.object(self.computer.browser, "open", return_value={"success": True}) as mock_open, \
             patch.object(self.computer.os, "focus_window", return_value=True) as mock_focus:
            res_q = self.computer.open_youtube("python asyncio")
            res_empty = self.computer.open_youtube("")

        self.assertEqual(mock_open.call_args_list[0].args[0], "https://www.youtube.com/results?search_query=python+asyncio")
        self.assertEqual(res_q["query"], "python asyncio")
        self.assertTrue(res_q["url_opened_only"])
        self.assertFalse(res_q["audio_playing"])
        self.assertTrue(res_q["needs_visual_handoff"])

        self.assertEqual(mock_open.call_args_list[1].args[0], "https://www.youtube.com")
        self.assertEqual(res_empty["query"], "")
        self.assertFalse(res_empty["needs_visual_handoff"])
        self.assertEqual(mock_focus.call_count, 2)

    def test_open_spotify_and_youtube_sanitize_platform_noise_and_sleep_non_headless(self):
        with patch.object(self.computer.browser, "open", return_value={"success": True}) as mock_open, \
             patch.object(self.computer.os, "focus_window", return_value=True):
            res_sp = self.computer.open_spotify("speak now on spotify")
            res_sp_in = self.computer.open_spotify("speak now in spotify")
            res_yt = self.computer.open_youtube("python asyncio on youtube")

        self.assertEqual(res_sp["query"], "speak now")
        self.assertEqual(res_sp["url"], "https://open.spotify.com/search/speak%20now")
        self.assertEqual(res_sp_in["query"], "speak now")
        self.assertEqual(res_yt["query"], "python asyncio")
        self.assertEqual(res_yt["url"], "https://www.youtube.com/results?search_query=python+asyncio")
        self.assertEqual(mock_open.call_count, 3)

        # Non-headless waits 3.0s for web SPA rendering before visual handoff
        comp_live = FridayComputer(storage_root=self.tmp_dir.name, headless=False)
        with patch.object(comp_live.browser, "open", return_value={"success": True}), \
             patch.object(comp_live.os, "focus_window", return_value=True), \
             patch.object(comp_live.os, "get_mpris_players", return_value=[]), \
             patch("time.sleep") as mock_sleep:
            comp_live.open_spotify("speak now on spotify")
            comp_live.open_youtube("python asyncio on youtube")
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [3.0, 3.0])


class TestMediaVisualBridgeAndSubAgentLoop(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.policy = SafetyPolicy()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_plan_step_execution_mode_and_registry_count_unchanged(self):
        self.assertEqual(len(SubAgentRegistry().list_specs()), 11)
        s_default = PlanStep(
            id="step_1",
            index=0,
            title="Open Spotify",
            description="Open speak now on spotify",
            subagent_role="media",
            subagent_name="MediaOps",
            domain="media",
            allowed_tools=["open_spotify"],
        )
        self.assertEqual(s_default.execution_mode, "tool")
        self.assertEqual(s_default.to_dict()["execution_mode"], "tool")

        s_vis = PlanStep(
            id="step_1_vis",
            index=1,
            title="Click Play",
            description="Click Play button on Spotify",
            subagent_role="gui",
            subagent_name="DesktopGUI",
            domain="gui",
            allowed_tools=["click"],
            execution_mode="visual",
        )
        self.assertEqual(s_vis.execution_mode, "visual")
        self.assertEqual(s_vis.to_dict()["execution_mode"], "visual")

    def test_run_planned_end_to_end_spotify_media_to_visual_handoff(self):
        # 1. Planner returns the exact broken 2B JSON -> guard preserves "speak now"
        # 2. MediaOps emits open_spotify(query="speak now"), then plain summary
        # 3. Auto-resolved inference.chat_vision runs visual handoff step: click Play -> agent.done()
        broken_plan = json.dumps({
            "steps": [
                {
                    "title": "Open Spotify",
                    "description": "open_spotify",
                    "role": "media",
                    "verification": "spotify app opened and search for 'speak'",
                }
            ]
        })
        inf = _ScriptedMultimodalInference(
            text_replies=[
                broken_plan,
                '<tool_call><function=open_spotify><parameter=query>speak now</parameter></function></tool_call>',
                "Opened Spotify search for speak now.",
            ],
            vision_replies=[
                "```python\nagent.click(420, 260)\n```",
                "```python\nagent.done()\n```",
            ],
        )

        img_b64 = _make_sample_png_b64()
        playing_state = {"playing": False}

        def _vis_capture():
            return (img_b64, "Spotify – Search - Mozilla Firefox", 1024, 576)

        def _vis_execute(action_str: str):
            if "click" in action_str:
                playing_state["playing"] = True
                return True, "Playing Speak Now on Spotify"
            return True, "OK"

        events: List[AgentEvent] = []
        run_dir = self.root / "spotify_e2e_run"
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        with patch.object(self.computer.browser, "open", return_value={"success": True}) as mock_open, \
             patch.object(self.computer.os, "focus_window", return_value=True):
            res = loop.run_planned(
                "Open speak now on spotify",
                inference_fn=inf,
                on_event=events.append,
                run_dir=run_dir,
                workspace_root=self.root,
                llm_planning=True,
                task_id="task-spotify-e2e",
                visual_capture_fn=_vis_capture,
                visual_execute_fn=_vis_execute,
                visual_verify_fn=lambda: (playing_state["playing"], "Speak Now playing"),
                enable_visual_handoff=True,
            )

        mock_open.assert_called_once_with("https://open.spotify.com/search/speak%20now")
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "complete")
        self.assertTrue(playing_state["playing"])
        self.assertTrue(res["verified_facts"].get("playback_verified"))
        self.assertTrue(res["verified_facts"].get("audio_playing"))
        self.assertFalse(res["verified_facts"].get("url_opened_only"))

        # Plan was dynamically updated with DesktopGUI visual handoff step (version 2)
        self.assertEqual(res["plan"]["version"], 2)
        self.assertEqual([s["id"] for s in res["plan"]["steps"]], ["step_1", "step_1_vis"])
        self.assertEqual(res["plan"]["steps"][0]["subagent_role"], "media")
        self.assertEqual(res["plan"]["steps"][1]["subagent_role"], "gui")
        self.assertEqual(res["plan"]["steps"][1]["execution_mode"], "visual")
        self.assertIn("speak now", res["plan"]["steps"][1]["description"].lower())

        # Auto-resolved active_vlm via inference.chat_vision was invoked
        self.assertEqual(len(inf.vision_calls), 2)

        # Saved screenshot paths exist on disk and RunLedger JSON omits bulky base64
        screenshot_paths = res.get("screenshot_paths") or []
        self.assertTrue(len(screenshot_paths) >= 2)
        for sp in screenshot_paths:
            self.assertTrue(Path(sp).is_file(), f"Missing saved screenshot: {sp}")
        self.assertTrue(any(Path(sp).name == "final_screenshot.png" for sp in screenshot_paths))

        vis_report_path = run_dir / "step_1_vis" / "report.json"
        self.assertTrue(vis_report_path.is_file())
        vis_report_data = json.loads(vis_report_path.read_text(encoding="utf-8"))
        self.assertNotIn("last_screenshot_b64", vis_report_data)
        self.assertTrue(vis_report_data.get("screenshot_paths"))

        # Valid AgentEvent stream integrity
        ev_types = [e.event_type for e in events]
        self.assertEqual(ev_types[0], AgentEventType.TASK_STARTED)
        self.assertEqual(ev_types[-1], AgentEventType.TASK_FINISHED)
        self.assertIn(AgentEventType.PLAN_CREATED, ev_types)
        self.assertGreaterEqual(ev_types.count(AgentEventType.PLAN_UPDATED), 3)
        self.assertEqual(ev_types.count(AgentEventType.SUBAGENT_STARTED), 2)
        self.assertEqual(ev_types.count(AgentEventType.SUBAGENT_FINISHED), 2)

        started_traces = [e.trace_id for e in events if e.event_type == AgentEventType.TOOL_STARTED]
        finished_traces = [e.trace_id for e in events if e.event_type == AgentEventType.TOOL_FINISHED]
        audit_traces = [e.trace_id for e in events if e.event_type == AgentEventType.AUDIT_RESULT]
        self.assertEqual(started_traces, finished_traces)
        self.assertEqual(started_traces, audit_traces)
        self.assertGreaterEqual(len(started_traces), 2)

    def test_subagent_runner_stops_cleanly_on_repeated_verified_call(self):
        runner = SubAgentRunner(
            computer=self.computer,
            parser=ActionParser(self.computer, safety_policy=self.policy),
            auditor=self.auditor,
            prompt_builder=HermesPromptBuilder(),
            policy=self.policy,
            workspace_root=self.root,
        )
        spec = SubAgentRegistry().get("media")
        step = PlanStep(
            id="step_1",
            index=0,
            title="Open Spotify",
            description="Open speak now on spotify",
            subagent_role=spec.role,
            subagent_name=spec.name,
            domain=spec.primary_domain,
            allowed_tools=list(spec.allowed_tools),
        )
        # Model stubbornly emits the exact same open_spotify call on every turn
        repeated_call = '<tool_call><function=open_spotify><parameter=query>speak now</parameter></function></tool_call>'
        inf = _ScriptedMultimodalInference(text_replies=[repeated_call, repeated_call, repeated_call], vision_replies=[])
        bb = SharedBlackboard(objective="Open speak now on spotify")

        with patch.object(self.computer.browser, "open", return_value={"success": True}) as mock_open, \
             patch.object(self.computer.os, "focus_window", return_value=True):
            res = runner.execute_step(
                step,
                task_id="task-repeat-stop",
                blackboard=bb,
                inference_fn=inf,
            )

        self.assertEqual(res.status, "done")
        self.assertTrue(res.audit_passed)
        # Executed open_spotify ONCE, did NOT redundantly re-execute on Turn 2
        self.assertEqual(mock_open.call_count, 1)
        self.assertEqual(len(res.tool_history), 1)
        self.assertTrue(res.verified_facts.get("needs_visual_handoff"))

    def test_play_bts_on_spotify_without_screen_context_stops_cleanly_and_reports_honestly(self):
        # Even if a small model would try play_ambient_sound / play_local_media / play_media
        # on subsequent turns, MediaOps must finish after open_spotify and report honestly
        # when visual handoff (Screen context) is disabled.
        inf = _ScriptedMultimodalInference(
            text_replies=[
                '<tool_call><function=open_spotify><parameter=query>BTS</parameter></function></tool_call>',
                '<tool_call><function=play_ambient_sound><parameter=sound_type>rain</parameter><parameter=platform>youtube</parameter></function></tool_call>',
                '<tool_call><function=play_local_media><parameter=file_or_query>BTS</parameter></function></tool_call>',
            ],
            vision_replies=[],
        )
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        with patch.object(self.computer.browser, "open", return_value={"success": True}) as mock_open, \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch.object(self.computer, "play_ambient_sound") as mock_ambient, \
             patch.object(self.computer, "play_local_media") as mock_local:
            res = loop.run_planned(
                "Play bts on spotify",
                inference_fn=inf,
                workspace_root=self.root,
                llm_planning=False,
                task_id="task-bts-no-screen",
                enable_visual_handoff=False,
            )

        mock_open.assert_called_once_with("https://open.spotify.com/search/BTS")
        mock_ambient.assert_not_called()
        mock_local.assert_not_called()
        self.assertIn("playback has not started automatically", res["final_response"].lower())
        self.assertIn("screen context", res["final_response"].lower())

    def test_detect_spotify_play_button_and_grounded_visual_click(self):
        import base64
        import io
        from PIL import Image, ImageDraw
        from friday_harness.auditor import AuditReport
        from friday_harness.grounding import detect_spotify_play_button

        # Synthesize a Spotify-like 1024x576 frame with a bright-green Play button at (260, 338),
        # plus distractors: top-right green profile avatar and bottom-left tiny checkmark.
        img = Image.new("RGB", (1024, 576), (18, 18, 18))
        draw = ImageDraw.Draw(img)
        draw.ellipse((245, 323, 275, 353), fill=(30, 215, 96))
        draw.polygon([(256, 331), (256, 345), (268, 338)], fill=(18, 18, 18))
        # Distractors that must be ignored
        draw.ellipse((996, 82, 1016, 102), fill=(30, 215, 96))
        draw.ellipse((192, 548, 200, 556), fill=(30, 215, 96))

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        det = detect_spotify_play_button(b64, target_width=1024, target_height=576)
        self.assertIsNotNone(det)
        self.assertLessEqual(abs(det["x"] - 260), 2)
        self.assertLessEqual(abs(det["y"] - 338), 2)

        # Verify run_visual_gui_task clicks the exact detected Play button and completes
        # without requiring the VLM to guess raw pixel coordinates.
        clicked = []
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=MagicMock(),
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        def _fake_click(x, y, button="left", clicks=1):
            clicked.append((x, y))
            return {"success": True, "action": "click", "model_coords": [x, y]}

        def _vlm_should_not_be_needed(_msgs):
            raise AssertionError("VLM should not be called when grounded Play click verifies playback")

        with patch.object(self.computer, "click", side_effect=_fake_click), \
             patch.object(
                 self.auditor,
                 "verify_audio_playback",
                 return_value=AuditReport(
                     passed=True,
                     reason="Active audio verified",
                     verified_facts={"audio_playing": True, "audio_verified": True, "playback_verified": True},
                 ),
             ), \
             patch("time.sleep"):
            vis_res = loop.run_visual_gui_task(
                instruction="Target window: 'Spotify'. Click the Play button for 'BTS'.",
                vlm_callable=_vlm_should_not_be_needed,
                capture_fn=lambda: (b64, "Listen to BTS - Mozilla Firefox", 1024, 576),
                max_steps=4,
            )

        self.assertEqual(vis_res["status"], "complete")
        self.assertEqual(len(clicked), 1)
        self.assertLessEqual(abs(clicked[0][0] - 260), 2)
        self.assertLessEqual(abs(clicked[0][1] - 338), 2)

    def test_spotify_pause_button_rejected_and_delayed_audio_completes_in_one_click(self):
        import base64
        import io
        from PIL import Image, ImageDraw
        from friday_harness.auditor import AuditReport
        from friday_harness.grounding import detect_spotify_play_button

        # 1. Green Pause button (||) with bright green vertical gap down center must be rejected
        pause_img = Image.new("RGB", (1024, 576), (18, 18, 18))
        p_draw = ImageDraw.Draw(pause_img)
        p_draw.ellipse((245, 323, 275, 353), fill=(30, 215, 96))
        p_draw.rectangle((254, 331, 258, 345), fill=(18, 18, 18))
        p_draw.rectangle((262, 331, 266, 345), fill=(18, 18, 18))
        p_buf = io.BytesIO()
        pause_img.save(p_buf, format="PNG")
        pause_b64 = base64.b64encode(p_buf.getvalue()).decode("ascii")
        self.assertIsNone(detect_spotify_play_button(pause_b64, target_width=1024, target_height=576))

        # 2. Play button (▶) with delayed audio startup (starts on 3rd poll) must click ONLY ONCE
        play_img = Image.new("RGB", (1024, 576), (18, 18, 18))
        pl_draw = ImageDraw.Draw(play_img)
        pl_draw.ellipse((245, 323, 275, 353), fill=(30, 215, 96))
        pl_draw.polygon([(256, 331), (256, 345), (268, 338)], fill=(18, 18, 18))
        pl_buf = io.BytesIO()
        play_img.save(pl_buf, format="PNG")
        play_b64 = base64.b64encode(pl_buf.getvalue()).decode("ascii")

        clicked = []
        audio_checks = {"n": 0}
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=MagicMock(),
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        def _fake_click(x, y, button="left", clicks=1):
            clicked.append((x, y))
            return {"success": True, "action": "click", "model_coords": [x, y]}

        def _delayed_audio(_expected_query=""):
            audio_checks["n"] += 1
            if audio_checks["n"] >= 3:
                return AuditReport(
                    passed=True,
                    reason="Active audio verified",
                    verified_facts={"audio_playing": True, "audio_verified": True, "playback_verified": True},
                )
            return AuditReport(passed=False, reason="Buffering", verified_facts={"audio_playing": False})

        def _vlm_should_not_be_needed(_msgs):
            raise AssertionError("VLM should not be called when delayed audio verifies on first click")

        with patch.object(self.computer, "click", side_effect=_fake_click), \
             patch.object(self.auditor, "verify_audio_playback", side_effect=_delayed_audio), \
             patch.object(self.computer, "_check_mpris_playing", return_value=False), \
             patch("time.sleep"):
            vis_res = loop.run_visual_gui_task(
                instruction="Target window: 'Spotify'. Click the Play button for 'BTS'.",
                vlm_callable=_vlm_should_not_be_needed,
                capture_fn=lambda: (play_b64, "Spotify - BTS", 1024, 576),
                max_steps=4,
            )

        self.assertEqual(vis_res["status"], "complete")
        self.assertEqual(len(clicked), 1)
        self.assertEqual(audio_checks["n"], 3)

    def test_mouse_controller_wayland_uinput_move_settle_and_click(self):
        from types import SimpleNamespace
        from friday_harness import mouse as mouse_mod

        events = []

        class _FakeUInput:
            def write(self, ev_type, code, value):
                events.append((ev_type, code, value))

            def syn(self):
                events.append((mouse_mod._EV_SYN, mouse_mod._SYN_REPORT, 0))

        fake_display = SimpleNamespace(
            model_resolution=(1024, 576),
            physical_resolution=(1920, 1080),
            model_to_physical=lambda x, y: (int(round(x * 1920 / 1024)), int(round(y * 1080 / 576))),
        )
        ctrl = mouse_mod.MouseController(display_controller=fake_display)
        ctrl._is_wayland = True
        ctrl._uinput = _FakeUInput()

        with patch.object(mouse_mod.os.path, "exists", return_value=True), \
             patch.object(mouse_mod.os, "access", return_value=True), \
             patch.object(mouse_mod.time, "sleep") as mock_sleep:
            ctrl.click(260, 338, button="left", clicks=1, from_model_coords=True)

        # Must emit normalized EV_ABS move followed by BTN_LEFT press & release (no BTN_TOOL_MOUSE)
        btn_events = [(t, c, v) for (t, c, v) in events if t == mouse_mod._EV_KEY]
        self.assertEqual(
            btn_events,
            [
                (mouse_mod._EV_KEY, mouse_mod._BTN_LEFT, 1),
                (mouse_mod._EV_KEY, mouse_mod._BTN_LEFT, 0),
            ],
        )
        abs_x_vals = [v for (t, c, v) in events if t == mouse_mod._EV_ABS and c == mouse_mod._ABS_X]
        abs_y_vals = [v for (t, c, v) in events if t == mouse_mod._EV_ABS and c == mouse_mod._ABS_Y]
        self.assertTrue(abs_x_vals and abs_y_vals)
        # Expected physical (488, 634) -> normalized 0..32767
        self.assertAlmostEqual(abs_x_vals[-1], int(round(488 / 1919 * 32767)), delta=5)
        self.assertAlmostEqual(abs_y_vals[-1], int(round(634 / 1079 * 32767)), delta=5)
        # Verify post-move settle sleep (0.05s) and press hold sleep (0.06s) occurred
        sleep_vals = [c.args[0] for c in mock_sleep.call_args_list]
        self.assertIn(0.05, sleep_vals)
        self.assertIn(0.06, sleep_vals)

    def test_visual_session_guard_wraps_entire_visual_loop_and_skips_friday_window(self):
        from contextlib import contextmanager
        from friday_harness.grounding import _is_friday_window_name

        self.assertTrue(_is_friday_window_name("FRIDAY.AI"))
        self.assertTrue(_is_friday_window_name("Friday Assistant"))
        self.assertTrue(_is_friday_window_name("io.friday.assistant"))
        self.assertFalse(_is_friday_window_name("Spotify - Mozilla Firefox"))

        lifecycle = []

        @contextmanager
        def _guard():
            lifecycle.append("enter")
            try:
                yield
            finally:
                lifecycle.append("exit")

        img_b64 = _make_sample_png_b64()
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=MagicMock(),
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        def _cap():
            lifecycle.append("capture")
            return (img_b64, "Spotify", 1024, 576)

        replies = iter([
            "```python\nagent.click(100, 100)\n```",
            "```python\nagent.done()\n```",
        ])
        vis_res = loop.run_visual_gui_task(
            instruction="Click Submit",
            vlm_callable=lambda _m: next(replies),
            capture_fn=_cap,
            execute_fn=lambda _a: (True, "ok"),
            verify_fn=lambda: (True, "ok"),
            session_guard=_guard,
            max_steps=3,
        )
        self.assertEqual(vis_res["status"], "complete")
        self.assertEqual(lifecycle, ["enter", "capture", "capture", "exit"])

    def test_run_planned_visual_gui_calendar_task_executes_single_cohesive_step(self):
        cal_goal = (
            "Open Calendar, click Event Title Input and type 'Architecture Review', "
            "click Date Input and type '2026-11-17', click Time Input and type '10:00 AM', "
            "click Duration Input and type '45', then click Save Event Button."
        )
        img_b64 = _make_sample_png_b64()
        saved_state = {"saved": False}

        def _vis_exec(action_str: str):
            if "Save Event Button" in action_str:
                saved_state["saved"] = True
                return True, "Saved calendar event Architecture Review"
            if "open" in action_str.lower():
                return True, "Opened Calendar"
            return True, f"Executed {action_str}"

        inf = _ScriptedMultimodalInference(
            text_replies=[],
            vision_replies=[
                "```python\nagent.open('Calendar')\n```",
                "```python\nagent.click('Save Event Button')\n```",
                "```python\nagent.done()\n```",
            ],
        )
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            cal_goal,
            inference_fn=inf,
            run_dir=self.root / "vis_cal_run",
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-07-e2e",
            visual_capture_fn=lambda: (img_b64, "Calendar", 1024, 576),
            visual_execute_fn=_vis_exec,
            visual_verify_fn=lambda: (saved_state["saved"], "Calendar event saved"),
            visual_grounding_mode="element",
        )
        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertEqual(len(inf.text_prompts), 0)  # Planner did NOT waste an LLM call
        self.assertEqual(len(res["plan"]["steps"]), 1)
        self.assertEqual(res["plan"]["steps"][0]["subagent_role"], "gui")
        self.assertEqual(res["plan"]["steps"][0]["subagent_name"], "DesktopGUI")
        self.assertEqual(res["plan"]["steps"][0]["execution_mode"], "visual")
        self.assertTrue(saved_state["saved"])


class TestLlamaServerClientChatMLToolFix(unittest.TestCase):
    def test_generate_routes_chatml_with_tool_turns_to_completion_endpoint(self):
        client = LlamaServerClient(base_url="http://127.0.0.1:18089")
        chatml_prompt = (
            "<|im_start|>system\nYou are MediaOps.<|im_end|>\n"
            "<|im_start|>user\nOpen speak now on spotify<|im_end|>\n"
            "<|im_start|>assistant\n<think></think><tool_call><function=open_spotify>"
            "<parameter=query>speak now</parameter></function></tool_call><|im_end|>\n"
            "<|im_start|>tool\n<tool_response>\nOpened Spotify search for 'speak now'.\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )

        posted: List[tuple] = []

        def _fake_post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            posted.append((path, payload))
            return {"content": "Opened Spotify search for speak now.", "tokens_evaluated": 50, "tokens_predicted": 8}

        with patch.object(client, "_post_json", side_effect=_fake_post):
            out = client.generate(chatml_prompt, max_new_tokens=128, temperature=0.0)

        self.assertEqual(out["text"], "Opened Spotify search for speak now.")
        self.assertEqual(len(posted), 1)
        path, payload = posted[0]
        self.assertEqual(path, "/completion")
        self.assertEqual(payload["prompt"], chatml_prompt)
        self.assertEqual(payload["stop"], ["<|im_end|>", "<|im_start|>"])
        self.assertTrue(payload["cache_prompt"])

    def test_chatml_to_messages_preserves_tool_turns_and_merges_consecutive_roles(self):
        chatml_prompt = (
            "<|im_start|>system\nSystem instructions<|im_end|>\n"
            "<|im_start|>user\nStep 1: Open Spotify<|im_end|>\n"
            "<|im_start|>tool\n<tool_response>\nPrevious observation\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Calling open_spotify<|im_end|>\n"
            "<|im_start|>tool\n<tool_response>\nOpened Spotify search for 'speak now'.\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        messages = LlamaServerClient._chatml_to_messages(chatml_prompt)
        # First tool turn immediately after user is merged into user (no consecutive user roles!)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertIn("Previous observation", messages[1]["content"])
        self.assertIn("Opened Spotify search for 'speak now'.", messages[3]["content"])

        # Verify 404 fallback from /completion cleanly uses /v1/chat/completions with merged messages
        client = LlamaServerClient(base_url="http://127.0.0.1:18089")
        calls: List[tuple] = []

        def _fake_post_404(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
            calls.append((path, payload))
            if path == "/completion":
                raise urllib.error.HTTPError(
                    url="http://127.0.0.1:18089/completion",
                    code=404,
                    msg="Not Found",
                    hdrs=None,
                    fp=None,
                )
            return {"choices": [{"message": {"content": "Done via fallback."}}]}

        with patch.object(client, "_post_json", side_effect=_fake_post_404):
            res = client.generate(chatml_prompt)

        self.assertEqual(res["text"], "Done via fallback.")
        self.assertEqual([c[0] for c in calls], ["/completion", "/v1/chat/completions"])
        fb_roles = [m["role"] for m in calls[1][1]["messages"]]
        self.assertEqual(fb_roles, ["system", "user", "assistant", "user"])


if __name__ == "__main__":
    unittest.main()

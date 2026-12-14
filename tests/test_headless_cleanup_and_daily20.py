"""
Unit tests for:
1. OsController.is_headless() and OsController.close_spawned_apps() process tracking & cleanup.
2. FRIDAY_HEADLESS=1 guard across FileController, DocumentController, CalendarTodoController,
   EmailController, MediaController, BrowserController, and DailyToolsController so tests never
   spawn real dolphin/kate/libreoffice/firefox processes.
3. Upgraded 20-task daily benchmark suite (`scripts/daily_tasks_20.json`, `scripts/daily_desktop_env.py`,
   `scripts/verify_20_daily_tasks.py`) including "Open speak now on spotify" through
   FridayAgentLoop.run_planned(..., verify_with_subagent=True).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from daily_desktop_env import StatefulDesktopEnv, verify_task
from friday_harness import (
    DeterministicAuditor,
    FridayAgentLoop,
    FridayComputer,
    SafetyPolicy,
    TaskContract,
)
from friday_harness.calendar_todo import CalendarTodoController
from friday_harness.documents import DocumentController
from friday_harness.email_manager import EmailController
from friday_harness.files import FileController
from friday_harness.media import MediaController
from friday_harness.os_control import OsController


class TestOsControllerCleanupAndHeadless(unittest.TestCase):
    def test_is_headless_reads_env_and_conftest_default(self):
        # conftest.py sets FRIDAY_HEADLESS=1 by default
        self.assertTrue(OsController.is_headless())
        with patch.dict(os.environ, {"FRIDAY_HEADLESS": "0"}):
            self.assertFalse(OsController.is_headless())
        with patch.dict(os.environ, {"FRIDAY_HEADLESS": "true"}):
            self.assertTrue(OsController.is_headless())
        with patch.dict(os.environ, {"FRIDAY_HEADLESS": "yes"}):
            self.assertTrue(OsController.is_headless())
        with patch.dict(os.environ, {"FRIDAY_HEADLESS": ""}):
            self.assertFalse(OsController.is_headless())

    def test_close_spawned_apps_empty_and_real_subprocess_cleanup(self):
        ctrl = OsController()
        # No tracked processes -> safe no-op returning 0
        self.assertEqual(ctrl.close_spawned_apps(), 0)

        # Spawn two real detached sleep subprocesses and track them
        proc_a = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        proc_b = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        # Also track an already-finished process (should be skipped in count)
        proc_done = subprocess.Popen(
            [sys.executable, "-c", "pass"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        proc_done.wait(timeout=5.0)

        ctrl._track_process(proc_a)
        ctrl._track_process(proc_b)
        ctrl._track_process(proc_done)
        self.assertEqual(len(ctrl._spawned_processes), 3)

        closed_count = ctrl.close_spawned_apps(timeout=2.0)
        self.assertEqual(closed_count, 2)
        self.assertEqual(ctrl._spawned_processes, [])
        self.assertIsNotNone(proc_a.poll())
        self.assertIsNotNone(proc_b.poll())

        # Subsequent call is a clean no-op
        self.assertEqual(ctrl.close_spawned_apps(), 0)

    def test_controllers_never_spawn_gui_apps_when_friday_headless_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_os = MagicMock(spec=OsController)
            mock_os._ensure_desktop_env.return_value = os.environ.copy()

            with patch.dict(os.environ, {"FRIDAY_HEADLESS": "1"}):
                # 1. FileController: rename, move, organize_downloads, move_to_trash, empty_trash
                fc = FileController(os_controller=mock_os, allowed_root=str(root))
                f_src = root / "sample.txt"
                f_src.write_text("hello", encoding="utf-8")
                r_ren = fc.rename(str(f_src), "renamed.txt")
                self.assertTrue(r_ren["success"])
                self.assertFalse(r_ren["folder_opened"])

                dest_dir = root / "Moved"
                r_mv = fc.move(r_ren["new_path"], str(dest_dir))
                self.assertTrue(r_mv["success"])
                self.assertFalse(r_mv["folder_opened"])

                dl_dir = root / "Downloads"
                dl_dir.mkdir()
                (dl_dir / "doc.pdf").write_text("pdf", encoding="utf-8")
                r_org = fc.organize_downloads(str(dl_dir))
                self.assertTrue(r_org["success"])
                self.assertFalse(r_org["folder_opened"])

                trash_dir = root / "Trash"
                r_tr = fc.move_to_trash(r_mv["dest_path"], trash_dir=str(trash_dir))
                self.assertTrue(r_tr["success"])
                self.assertFalse(r_tr["folder_opened"])

                r_emp = fc.empty_trash(trash_dir=str(trash_dir))
                self.assertTrue(r_emp["success"])
                self.assertFalse(r_emp["folder_opened"])

                # 2. DocumentController: take_note, draft_report, create_presentation, create_spreadsheet, review_document, find_documents
                dc = DocumentController(
                    default_docs_dir=str(root / "docs"),
                    default_notes_dir=str(root / "notes"),
                    os_controller=mock_os,
                )
                r_note = dc.take_note("Standup", "All tests green.")
                self.assertTrue(r_note["success"])
                self.assertFalse(r_note["app_opened"])

                r_rep = dc.draft_report("Status", "No leaks.")
                self.assertTrue(r_rep["success"])
                self.assertFalse(r_rep["app_opened"])

                r_pres = dc.create_presentation(
                    str(root / "deck.html"),
                    "Demo",
                    slides=[{"title": "Intro", "bullets": ["Clean"]}],
                )
                self.assertTrue(r_pres["success"])
                self.assertFalse(r_pres["app_opened"])

                r_csv = dc.create_spreadsheet(
                    str(root / "budget.csv"),
                    headers=["Item", "Cost"],
                    rows=[["Desk", 300]],
                )
                self.assertTrue(r_csv["success"])
                self.assertFalse(r_csv["app_opened"])

                r_rev = dc.review_document(r_rep["path"], open_in_office=True)
                self.assertTrue(r_rev["success"])
                self.assertFalse(r_rev["opened_in_office"])

                r_find = dc.find_documents(base_dir=str(root))
                self.assertTrue(r_find["success"])
                self.assertFalse(r_find["folder_opened"])

                # 3. CalendarTodoController: check_schedule, add_meeting, set_reminder, complete_todo
                cc = CalendarTodoController(storage_dir=str(root / "planner"), os_controller=mock_os)
                r_sched = cc.check_schedule(open_view=True)
                self.assertTrue(r_sched["success"])
                self.assertFalse(r_sched["app_opened"])

                r_meet = cc.add_meeting("Sync", start_time="11:00", end_time="11:30")
                self.assertTrue(r_meet["success"])
                self.assertFalse(r_meet["app_opened"])

                r_rem = cc.set_reminder("Check build", remind_at="12:00", notify_desktop=True)
                self.assertTrue(r_rem["success"])

                r_done = cc.complete_todo("todo_1")
                self.assertTrue(r_done["success"])

                # 4. EmailController: check_email, read_email, draft_email, sort_email, delete_spam
                ec = EmailController(storage_dir=str(root / "mailbox"), os_controller=mock_os)
                self.assertTrue(ec.check_email()["success"])
                self.assertTrue(ec.read_email(email_id="msg_001")["success"])
                self.assertTrue(ec.draft_email(to="a@b.com", subject="Hi", body="Draft")["success"])
                self.assertTrue(ec.sort_email(target_folder="Work")["success"])
                self.assertTrue(ec.delete_spam()["success"])

                # 5. MediaController: play_podcast, play_ambient_sound, play_local_media (no dolphin open_folder!)
                mc = MediaController(os_controller=mock_os)
                self.assertTrue(mc.play_podcast("Tech Daily", platform="spotify")["success"])
                self.assertTrue(mc.play_ambient_sound("rain", platform="youtube")["success"])

                music_dir = root / "Music"
                music_dir.mkdir()
                (music_dir / "track.mp3").write_text("mp3", encoding="utf-8")
                with patch("subprocess.Popen") as mock_popen, \
                     patch("shutil.which", return_value="/usr/bin/vlc"):
                    r_loc = mc.play_local_media("track", media_dir=str(music_dir))
                    self.assertTrue(r_loc["success"])
                    self.assertEqual(mock_popen.call_count, 0)

            mock_os.open_folder.assert_not_called()
            mock_os.open_file.assert_not_called()
            mock_os.open_app.assert_not_called()
            mock_os.notify.assert_not_called()


class TestDaily20SpeakNowAndRunPlannedVerifier(unittest.TestCase):
    def test_daily_tasks_20_schema_and_speak_now_task(self):
        tasks_path = PROJECT_ROOT / "scripts" / "daily_tasks_20.json"
        tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
        self.assertEqual(len(tasks), 20)

        t2 = next(t for t in tasks if t["id"] == "task_02_spotify_playback")
        self.assertEqual(t2["instruction"], "Open speak now on spotify")
        self.assertEqual(t2["mode"], "visual")
        self.assertEqual(t2["domain"], "media")

        # TaskContract element-mode decomposition for "Open speak now on spotify"
        contract = TaskContract(objective=t2["instruction"], grounding_mode="element")
        self.assertEqual(
            contract.milestones,
            ["Open Spotify", "Search for 'speak now' in Search Input", "Click Play Button"],
        )

    def test_stateful_desktop_env_spotify_speak_now_and_kendrick_compat(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = StatefulDesktopEnv(Path(tmp))
            self.assertIn("Opened Spotify", env.execute_action("agent.open('Spotify')"))
            self.assertIn("Focused Spotify", env.execute_action("agent.click('Search Input')"))
            out_search = env.execute_action("agent.type('speak now')")
            self.assertIn("Click [Play Button]", out_search)
            self.assertFalse(env.state.spotify_playing)
            self.assertTrue(any("Speak Now" in r for r in env.state.spotify_results))
            self.assertFalse(verify_task("task_02_spotify_playback", env)[0])

            out_play = env.execute_action("agent.click('Play Button')")
            self.assertIn("Speak Now", out_play)
            self.assertTrue(env.state.spotify_playing)
            ok_sn, detail_sn = verify_task("task_02_spotify_playback", env)
            self.assertTrue(ok_sn, detail_sn)

            # Backwards compatibility: Kendrick Lamar also verifies cleanly
            env.state.spotify_query = "Kendrick Lamar"
            self.assertTrue(verify_task("task_02_spotify_playback", env)[0])

            # Anti-cheat: unrelated artist still fails
            env.state.spotify_query = "Taylor Swift"
            self.assertFalse(verify_task("task_02_spotify_playback", env)[0])

    def test_run_planned_visual_benchmark_speak_now_with_verifier_subagent(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            env = StatefulDesktopEnv(ws)
            computer = FridayComputer(storage_root=str(ws), headless=True)

            vision_replies = iter([
                "```python\nagent.open('Spotify')\n```",
                "```python\nagent.click('Search Input')\n```",
                "```python\nagent.type('speak now')\n```",
                "```python\nagent.click('Play Button')\n```",
                "```python\nagent.done()\n```",
                # VerificationSubAgent VLM inspection JSON response
                json.dumps({
                    "observed_screen": (
                        "Active Window: Spotify showing [Search Input]: speak now, "
                        "[Results]: Speak Now (Taylor's Version) — Taylor Swift, "
                        "Status: PLAYING: Speak Now (Taylor's Version) — Taylor Swift"
                    ),
                    "error_detected": False,
                    "goal_visually_satisfied": True,
                    "reason": "Spotify is actively playing Speak Now (Taylor's Version).",
                }),
            ])

            class _FakeClient:
                def generate(self, prompt: str, **_kw):
                    raise AssertionError("Simulated visual benchmark should not invoke text LLM planner")

                def chat_vision(self, messages, max_tokens: int = 384) -> str:
                    return next(vision_replies)

            client = _FakeClient()
            loop = FridayAgentLoop(
                computer=computer,
                inference=client,
                auditor=DeterministicAuditor(default_work_dir=str(ws)),
                safety_policy=SafetyPolicy(),
                max_steps=10,
            )

            def capture_fn():
                return env.render_b64(), env.state.active_app or "Desktop", env.state.width, env.state.height

            def execute_fn(action_call: str):
                out = env.execute_action(action_call)
                ok = not out.startswith(("Parse error", "Invalid action", "Unsupported action", "Error:", "No matching UI"))
                return ok, out

            res = loop.run_planned(
                user_goal="Open speak now on spotify",
                inference_fn=client,
                run_dir=ws / "run_02",
                workspace_root=ws,
                llm_planning=True,
                visual_capture_fn=capture_fn,
                visual_execute_fn=execute_fn,
                vlm_callable=client.chat_vision,
                visual_grounding_mode="element",
                visual_max_steps=8,
                visual_verify_fn=lambda: verify_task("task_02_spotify_playback", env),
                enable_visual_handoff=False,
                verify_with_subagent=True,
                verifier_extra_fn=lambda: verify_task("task_02_spotify_playback", env),
            )
            self.assertTrue(res["success"], res)
            self.assertEqual(len(res["plan"]["steps"]), 1)
            self.assertEqual(res["plan"]["steps"][0]["subagent_role"], "gui")
            self.assertEqual(res["plan"]["steps"][0]["execution_mode"], "visual")

            verif = res.get("verification") or {}
            self.assertTrue(verif.get("passed"), verif)
            self.assertEqual(verif.get("verdict"), "verified")
            self.assertGreaterEqual(len(verif.get("checks") or []), 1)
            self.assertGreaterEqual(len(verif.get("evidence") or []), 1)
            self.assertGreaterEqual(len(verif.get("screenshot_paths") or []), 1)
            self.assertIn("Speak Now", verif.get("visual_observation") or "")

    def test_verify_20_daily_tasks_run_benchmark_records_verifier_telemetry_and_cleans_up(self):
        import verify_20_daily_tasks as v20

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_p = root / "daily_20_report.json"
            runs_dir = root / "runs"

            vision_replies = iter([
                "```python\nagent.open('Spotify')\n```",
                "```python\nagent.click('Search Input')\n```",
                "```python\nagent.type('speak now')\n```",
                "```python\nagent.click('Play Button')\n```",
                "```python\nagent.done()\n```",
                json.dumps({
                    "observed_screen": (
                        "Active Window: Spotify showing [Search Input]: speak now, "
                        "Status: PLAYING: Speak Now (Taylor's Version) — Taylor Swift"
                    ),
                    "error_detected": False,
                    "goal_visually_satisfied": True,
                    "reason": "Spotify is actively playing Speak Now.",
                }),
            ])

            class _StubLlamaClient:
                def __init__(
                    self,
                    base_url: str = "",
                    model: str = "",
                    api_key: str = None,
                    chat_only: bool = False,
                    **_kw,
                ):
                    self.calls = 0

                def reset_usage(self):
                    self.calls = 0

                def usage_snapshot(self):
                    return {"calls": self.calls, "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}

                def chat_vision(self, messages, max_tokens: int = 384) -> str:
                    self.calls += 1
                    return next(vision_replies)

                def generate(self, prompt: str, **_kw):
                    self.calls += 1
                    return {"text": "Done."}

            close_calls = {"count": 0}
            orig_close = OsController.close_spawned_apps

            def _spy_close(self_os, timeout: float = 2.0) -> int:
                close_calls["count"] += 1
                return orig_close(self_os, timeout=timeout)

            with patch.object(v20, "LlamaServerClient", _StubLlamaClient), \
                 patch.object(OsController, "close_spawned_apps", _spy_close):
                summary = v20.run_benchmark(
                    report_path=report_p,
                    runs_dir=runs_dir,
                    task_id_filter="task_02_spotify_playback",
                    max_steps=8,
                    real_desktop=False,
                )

            self.assertEqual(summary["total"], 1)
            self.assertEqual(summary["passed"], 1, summary)
            self.assertGreaterEqual(close_calls["count"], 1)
            self.assertTrue(report_p.is_file())
            saved = json.loads(report_p.read_text(encoding="utf-8"))
            entry = saved["results"][0]
            self.assertTrue(entry["passed"])
            self.assertTrue(entry["verifier_passed"])
            self.assertEqual(entry["verifier_verdict"], "verified")
            self.assertTrue(entry["verifier_summary"])
            self.assertGreaterEqual(len(entry["verifier_checks"]), 1)
            self.assertGreaterEqual(len(entry["verifier_evidence_kinds"]), 1)
            self.assertGreaterEqual(len(entry["verifier_screenshots"]), 1)
            self.assertIn("Speak Now", entry["verifier_visual_observation"])
            self.assertEqual(len(entry["plan_steps"]), 1)


if __name__ == "__main__":
    unittest.main()

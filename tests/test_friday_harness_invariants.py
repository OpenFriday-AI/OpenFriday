#!/usr/bin/env python3
"""
Unit and Integration Tests for Friday Harness Iteration 1 Part B:
- Auditor strictness (no rubber-stamp media/bash/gui/app/milestone audits + verify_final_state)
- PromptBuilder fixes (hist_slice image cutoff, PNG/JPEG MIME detection, XML consistency, no fabricated defaults)
- Unified Safety / Contract / Ledger Loop in FridayAgentLoop.run() & run_visual_gui_task()
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_harness import (
    ActionParser,
    DeterministicAuditor,
    FridayAgentLoop,
    FridayComputer,
    HermesPromptBuilder,
    RiskTier,
    SafetyPolicy,
    TaskContract,
    WorkspaceSnapshot,
)


class _MockInference:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.prompts = []

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return {"text": self.responses[idx]}


class TestAuditorStrictnessAndFinalState(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_media_audits_distinguish_url_opened_from_verified_playback_and_fail_on_error(self):
        for tool in ("open_spotify", "open_youtube", "play_podcast", "play_ambient_sound", "play_local_media"):
            rep_fail = self.auditor.audit_action(tool, {}, {"success": False, "error": "launch failed"})
            self.assertFalse(rep_fail.passed, msg=f"{tool} should fail when tool_output fails")
            rep_none = self.auditor.audit_action(tool, {}, None)
            self.assertFalse(rep_none.passed, msg=f"{tool} should fail on None output")

        rep_spot = self.auditor.audit_action("open_spotify", {"query": "Kind of Blue"}, {"success": True})
        self.assertTrue(rep_spot.passed)
        self.assertTrue(rep_spot.verified_facts["url_opened_only"])
        self.assertFalse(rep_spot.verified_facts["playback_verified"])
        self.assertFalse(rep_spot.verified_facts.get("audio_playing", False))

        rep_pod = self.auditor.audit_action("play_podcast", {"query": "Lex"}, {"success": True, "query": "Lex", "platform": "spotify"})
        self.assertTrue(rep_pod.passed)
        self.assertTrue(rep_pod.verified_facts["url_opened_only"])
        self.assertFalse(rep_pod.verified_facts["playback_verified"])
        self.assertFalse(rep_pod.verified_facts.get("podcast_playing", False))

        rep_pod_verified = self.auditor.audit_action(
            "play_podcast",
            {"query": "Lex"},
            {"success": True, "query": "Lex", "platform": "spotify", "audio_verified": True},
        )
        self.assertTrue(rep_pod_verified.passed)
        self.assertFalse(rep_pod_verified.verified_facts["url_opened_only"])
        self.assertTrue(rep_pod_verified.verified_facts["playback_verified"])
        self.assertTrue(rep_pod_verified.verified_facts["podcast_playing"])

        missing_mp3 = Path(self.tmp_dir.name) / "missing.mp3"
        rep_local_missing = self.auditor.audit_action("play_local_media", {}, {"success": True, "media_file": str(missing_mp3), "player": "vlc"})
        self.assertFalse(rep_local_missing.passed)

    def test_audit_gui_action_validates_output_coords_and_redacts_secrets(self):
        rep_err = self.auditor.audit_action("click", {"x": 10, "y": 20}, {"success": False, "error": "x11 error"})
        self.assertFalse(rep_err.passed)

        rep_missing_click = self.auditor.audit_action("click", {}, {"success": True})
        self.assertFalse(rep_missing_click.passed)

        rep_neg_move = self.auditor.audit_action("move", {"x": -5, "y": 10}, {"success": True})
        self.assertFalse(rep_neg_move.passed)

        rep_label_click = self.auditor.audit_action("click", {"target": "Save Button"}, {"success": True})
        self.assertTrue(rep_label_click.passed)
        self.assertEqual(rep_label_click.verified_facts["click_target"], "Save Button")

        rep_secret = self.auditor.audit_action(
            "type_text",
            {"text": "password=super_secret_pw and sk-abcdef1234567890"},
            {"success": True},
        )
        self.assertTrue(rep_secret.passed)
        self.assertNotIn("super_secret_pw", rep_secret.verified_facts["text_typed"])
        self.assertNotIn("sk-abcdef1234567890", rep_secret.verified_facts["text_typed"])
        self.assertNotIn("super_secret_pw", rep_secret.reason)

    def test_audit_bash_command_never_defaults_missing_exit_code_to_zero(self):
        self.assertFalse(self.auditor.audit_bash_command("echo hi", "ok").passed)
        self.assertFalse(self.auditor.audit_bash_command("echo hi", None).passed)
        self.assertFalse(self.auditor.audit_bash_command("bad", {"success": False}).passed)
        self.assertFalse(self.auditor.audit_bash_command("bad", {}).passed)
        self.assertFalse(self.auditor.audit_bash_command("bad", {"return_code": 2, "stderr": "nope"}).passed)
        rep_ok = self.auditor.audit_bash_command("true", {"return_code": 0})
        self.assertTrue(rep_ok.passed)
        self.assertEqual(rep_ok.verified_facts["exit_code"], 0)

    def test_audit_app_launch_uses_pgrep_x_excludes_pid_and_never_fakes_active(self):
        cur_pid = str(os.getpid())
        with patch("subprocess.run") as mock_run:
            # pgrep -x returns only current PID -> must NOT count as active
            mock_run.return_value = MagicMock(returncode=0, stdout=f"{cur_pid}\n")
            rep = self.auditor.audit_app_launch("spotify", {"success": True})
            self.assertTrue(rep.passed)
            self.assertFalse(rep.verified_facts["process_active"])
            self.assertFalse(rep.verified_facts["is_active"])
            called_cmd = mock_run.call_args[0][0]
            self.assertEqual(called_cmd[:2], ["pgrep", "-x"])

            # pgrep -x returns another PID -> process_active=True
            mock_run.return_value = MagicMock(returncode=0, stdout=f"{cur_pid}\n999999\n")
            rep_active = self.auditor.audit_app_launch("spotify", {"success": True})
            self.assertTrue(rep_active.passed)
            self.assertTrue(rep_active.verified_facts["process_active"])

    def test_evaluate_milestone_progress_rejects_trivial_shortcuts(self):
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Click (950, 300) to start playback",
                {"total_clicks": 5, "url_opened_only": True},
            )
        )
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Play podcast 'AI'",
                {"media_opened": True, "url_opened_only": True},
            )
        )
        self.assertTrue(
            DeterministicAuditor.evaluate_milestone_progress(
                "Click (950, 300) to start playback",
                {"audio_verified": True},
            )
        )
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Set a 25 minute timer",
                {"total_clicks": 2, "window_focused": "Clock", "app_running": "kclock"},
            )
        )
        self.assertTrue(
            DeterministicAuditor.evaluate_milestone_progress(
                "Set a 25 minute timer",
                {"timer_started": True},
            )
        )
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Check weather forecast",
                {"browser_opened": True},
            )
        )
        self.assertTrue(
            DeterministicAuditor.evaluate_milestone_progress(
                "Check weather forecast",
                {"search_query": "weather today"},
            )
        )

    def test_verify_final_state_guards_milestones_audio_and_readonly_workspace(self):
        contract = TaskContract(objective="Check files in workspace")
        ws_root = Path(self.tmp_dir.name)
        (ws_root / "orig.txt").write_text("hello", encoding="utf-8")
        snap_before = WorkspaceSnapshot.capture(ws_root)

        # Unexpected mutation on read-only task -> violation
        (ws_root / "unexpected.txt").write_text("mutated", encoding="utf-8")
        res_mut = self.auditor.verify_final_state(
            contract,
            {"found_files": ["orig.txt"]},
            workspace_before=snap_before,
            workspace_root=ws_root,
        )
        self.assertEqual(res_mut["status"], "incomplete")
        self.assertEqual(res_mut["integrity"], "violation")
        self.assertEqual(res_mut["contract_audit"], "needs_revision")

        # Audio required without verification -> incomplete / suspect
        audio_contract = TaskContract(objective="Play ambient rain")
        res_audio = self.auditor.verify_final_state(
            audio_contract,
            {"ambient_opened": True, "url_opened_only": True},
            needs_audio_audit=True,
            audio_verified=False,
        )
        self.assertEqual(res_audio["status"], "incomplete")
        self.assertEqual(res_audio["integrity"], "suspect")


class TestPromptBuilderInvariants(unittest.TestCase):
    def test_visual_gui_image_history_cutoff_and_dynamic_mime(self):
        png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        jpg_b64 = "/9j/4AAQSkZJRgABAQEASABIAAD/2wBD"
        history = [
            {"step": i + 1, "obs_text": f"step {i+1}", "screenshot_b64": png_b64 if i % 2 == 0 else jpg_b64, "compact_action": "agent.wait(1)"}
            for i in range(6)
        ]
        # With len(history)==6 and max_image_history==2, last 2 items of hist[-4:] (steps 5 and 6) must carry images!
        msgs = HermesPromptBuilder.build_visual_gui_messages(
            instruction="Test",
            screen_width=1024,
            screen_height=576,
            history=history,
            current_screenshot_b64=png_b64,
            max_image_history=2,
        )
        hist_image_urls = [
            part["image_url"]["url"]
            for m in msgs[:-1]
            if m["role"] == "user" and isinstance(m["content"], list)
            for part in m["content"]
            if part.get("type") == "image_url"
        ]
        self.assertEqual(len(hist_image_urls), 2)
        self.assertTrue(hist_image_urls[0].startswith("data:image/png;base64,"))
        self.assertTrue(hist_image_urls[1].startswith("data:image/jpeg;base64,"))

        cur_parts = msgs[-1]["content"]
        self.assertTrue(cur_parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_stable_tier_compact_and_consistent_xml(self):
        builder = HermesPromptBuilder()
        stable = builder.build_stable_tier()
        self.assertIn("<tool_call>", stable)
        self.assertIn("</tool_call>", stable)
        self.assertIn("<think>", stable)
        # Rough upper bound ensuring <1000 tokens for 2B models
        self.assertLess(len(stable.split()), 650)

    def test_no_fabricated_defaults_in_task_contract_hints(self):
        c_meet = TaskContract(objective="Schedule a meeting")
        hint_meet = TaskContract.get_action_hint("Schedule a meeting") or ""
        self.assertNotIn("Team Sync", hint_meet)
        self.assertIn("meeting_title", c_meet.missing_inputs)
        self.assertIn("start_time", c_meet.missing_inputs)

        c_email = TaskContract(objective="Draft an email")
        hint_email = TaskContract.get_action_hint("Draft an email") or ""
        self.assertNotIn("colleague@company.com", hint_email)
        self.assertIn("recipient_email", c_email.missing_inputs)

        c_type = TaskContract(objective="Type and press enter")
        hint_type = TaskContract.get_action_hint("Type and press enter") or ""
        self.assertNotIn("Beat It", hint_type)
        self.assertIn("text_to_type", c_type.missing_inputs)


class TestAgentLoopInvariants(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.computer = FridayComputer(storage_root=self.tmp_dir.name)
        self.auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_run_hitl_blocking_and_approval_plus_ledger(self):
        run_dir = Path(self.tmp_dir.name) / "run_blocked"
        # Destructive bash rm -f requires human confirmation -> fail closed when human_hook=None
        inf = _MockInference([
            "<thought>Removing temp file</thought>\n```python\ncomputer.bash('rm -f /tmp/nope_test_file')\n```"
        ])
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=SafetyPolicy(),
            run_dir=run_dir,
            max_steps=3,
        )
        res = loop.run("Run command rm -f /tmp/nope_test_file")
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "blocked")
        self.assertTrue(res["needs_human_confirmation"])
        self.assertIsNotNone(res["pending_action"])
        self.assertTrue((run_dir / "events.jsonl").is_file())
        self.assertTrue((run_dir / "rounds.jsonl").is_file())
        self.assertTrue((run_dir / "report.json").is_file())

        if sys.platform == "win32":
            return

        # Same command succeeds when human_hook approves
        target_file = Path(self.tmp_dir.name) / "to_delete.txt"
        target_file.write_text("temp", encoding="utf-8")
        run_dir_ok = Path(self.tmp_dir.name) / "run_approved"
        inf_ok = _MockInference([
            f"```python\ncomputer.bash('rm -f {target_file}')\n```",
            "Deleted the file.",
        ])
        loop_ok = FridayAgentLoop(
            computer=self.computer,
            inference=inf_ok,
            auditor=self.auditor,
            safety_policy=SafetyPolicy(),
            human_hook=lambda *a: True,
            run_dir=run_dir_ok,
            max_steps=3,
        )
        res_ok = loop_ok.run(f"Run command rm -f {target_file}")
        self.assertTrue(res_ok["success"])
        self.assertEqual(res_ok["status"], "complete")
        self.assertFalse(target_file.exists())
        report_data = json.loads((run_dir_ok / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report_data["status"], "complete")

    def test_run_audits_python_code_blocks_and_enforces_strict_audio(self):
        note_path = Path(self.tmp_dir.name) / "py_note.txt"
        inf = _MockInference([
            f"```python\ncomputer.create_file('{note_path}', 'Hello Python Audit')\n```",
            "Created the file.",
        ])
        loop = FridayAgentLoop(computer=self.computer, inference=inf, auditor=self.auditor, max_steps=3)
        res = loop.run(f"Create file {note_path}")
        self.assertTrue(res["success"])
        self.assertIsNotNone(res["last_audit"])
        self.assertTrue(res["last_audit"].passed)
        self.assertEqual(res["verified_facts"].get("created_file"), str(note_path))

        # Audio task without verified audio fails strictly
        inf_audio = _MockInference([
            "<tool_call><function=open_spotify><parameter=query>Focus</parameter></function></tool_call>",
            "Playing Focus.",
        ])
        with patch.object(self.computer.browser, "open", return_value={"success": True}), \
             patch.object(self.computer.os, "focus_window", return_value=True), \
             patch.object(self.computer, "play_media", return_value={"success": False}), \
             patch.object(self.auditor, "verify_audio_playback", return_value=MagicMock(passed=False, reason="No audio", verified_facts={"audio_playing": False})):
            loop_audio = FridayAgentLoop(computer=self.computer, inference=inf_audio, auditor=self.auditor, max_steps=3)
            res_audio = loop_audio.run("Play Focus on Spotify")
            self.assertFalse(res_audio["success"])
            self.assertEqual(res_audio["status"], "incomplete")

    def test_run_stuck_loop_escalation(self):
        inf = _MockInference([
            "<tool_call><function=bash><parameter=command>false</parameter></function></tool_call>",
        ])
        loop = FridayAgentLoop(computer=self.computer, inference=inf, auditor=self.auditor, max_steps=6)
        res = loop.run("Run command false")
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "incomplete")
        self.assertIsNotNone(res["escalation_reason"])
        self.assertEqual(res["steps"], 3)

    def test_visual_gui_hitl_blocking_approval_and_premature_done_rejection(self):
        executed = []
        run_dir = Path(self.tmp_dir.name) / "vis_blocked"

        def fake_cap():
            return "iVBORw0KGgoFakePng", "Thunderbird - Write", 1024, 576

        def fake_exe(act):
            executed.append(act)
            return True, "OK"

        # High-risk hotkey in Mail window must block BEFORE calling execute_fn
        loop = FridayAgentLoop(computer=self.computer, inference=_MockInference([]), auditor=self.auditor)
        res_blk = loop.run_visual_gui_task(
            instruction="Send draft",
            max_steps=4,
            capture_fn=fake_cap,
            execute_fn=fake_exe,
            vlm_callable=lambda _m: "```python\nagent.hotkey('ctrl', 'enter')\n```",
            safety_policy=SafetyPolicy(),
            run_dir=run_dir,
        )
        self.assertFalse(res_blk["success"])
        self.assertEqual(res_blk["status"], "blocked")
        self.assertTrue(res_blk["needs_human_confirmation"])
        self.assertEqual(executed, [])
        self.assertTrue((run_dir / "report.json").is_file())

        # Premature agent.done() rejected via verify_fn, injects deterministic correction hint, then completes
        seen_prompts = []
        state = {"saved": False, "win": "Desktop"}
        replies = iter([
            "```python\nagent.open('Editor')\n```",
            "```python\nagent.done()\n```",
            "```python\nagent.hotkey('ctrl', 's')\n```",
            "```python\nagent.done()\n```",
        ])

        def vlm_fn(msgs):
            seen_prompts.append(msgs[-1]["content"][1]["text"])
            return next(replies)

        def exe_save(act):
            if "open('Editor')" in act:
                state["win"] = "Editor"
                return True, "Opened Editor"
            if "hotkey('ctrl', 's')" in act:
                state["saved"] = True
                return True, "Saved note.txt"
            return True, "OK"

        def verify_saved():
            return (True, "File saved") if state["saved"] else (False, "File not saved yet")

        res_ok = loop.run_visual_gui_task(
            instruction="Save note",
            max_steps=5,
            capture_fn=lambda: ("iVBORw0KGgoFakePng", state["win"], 1024, 576),
            execute_fn=exe_save,
            vlm_callable=vlm_fn,
            verify_fn=verify_saved,
        )
        self.assertTrue(res_ok["success"])
        self.assertEqual(res_ok["status"], "complete")
        self.assertTrue(any("Verification failed: File not saved yet. Complete the remaining step before calling agent.done()." in p for p in seen_prompts))

        # Stuck parse errors in run_visual_gui_task escalate cleanly
        res_stuck = loop.run_visual_gui_task(
            instruction="Do something",
            max_steps=4,
            capture_fn=lambda: ("iVBORw0KGgoFakePng", "Desktop", 1024, 576),
            execute_fn=fake_exe,
            vlm_callable=lambda _m: "no python block here",
        )
        self.assertFalse(res_stuck["success"])
        self.assertEqual(res_stuck["status"], "incomplete")
        self.assertIsNotNone(res_stuck["escalation_reason"])

    def test_iteration2b_auditor_and_loop_invariants(self):
        # 1. verify_audio_playback must FAIL when expected_query does not match active stream
        mock_pactl_out = """Sink Input #77
\tDriver: PipeWire
\tapplication.name = "Firefox"
\tmedia.name = "Rain Sounds"
\tpulse.corked = "false"
"""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=mock_pactl_out)
            rep_mismatch = self.auditor.verify_audio_playback(expected_query="bts")
            self.assertFalse(rep_mismatch.passed)
            self.assertIn("none matched", rep_mismatch.reason.lower())

        # 2. evaluate_milestone_progress rejects moved_count==0, found_files==[], reply without draft/send
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Sort emails into Work folder", {"email_sorted": True, "moved_count": 0}
        ))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress(
            "Sort emails into Work folder", {"email_sorted": True, "moved_count": 0, "no_items_needed_moving": True}
        ))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Organize downloads folder", {"downloads_organized": True, "moved_count": 0}
        ))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Find documents about architecture", {"found_files": []}
        ))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Check email and reply to Sarah", {"email_checked": True}
        ))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress(
            "Check email and reply to Sarah", {"email_checked": True, "email_drafted": True}
        ))

        # 3. _is_read_only_objective excludes reply/answer/respond/buy/backup/etc.
        for verb in ("reply", "answer", "respond", "pay", "buy", "install", "push", "backup", "edit", "update", "commit", "organize", "move", "rename", "clean", "delete", "draft", "write", "create", "save"):
            self.assertFalse(
                DeterministicAuditor._is_read_only_objective(f"Check and {verb} the item"),
                msg=f"Expected non-read-only for verb: {verb}",
            )

        # 4. verify_fn=True cannot override missing audio when needs_audio_audit=True
        loop = FridayAgentLoop(computer=self.computer, inference=_MockInference([]), auditor=self.auditor)
        replies_aud = iter([
            "```python\nagent.click('Search Bar')\n```",
            "```python\nagent.done()\n```",
            "```python\nagent.done()\n```",
            "```python\nagent.done()\n```",
            "```python\nagent.done()\n```",
        ])
        res_aud = loop.run_visual_gui_task(
            instruction="Play lofi music in Browser",
            max_steps=6,
            capture_fn=lambda: ("iVBORw0KGgoFakePng", "Browser", 1024, 576),
            execute_fn=lambda _a: (True, "OK"),  # never starts playback!
            vlm_callable=lambda _m: next(replies_aud),
            verify_fn=lambda: (True, "Fake true"),
        )
        self.assertFalse(res_aud["success"])
        self.assertIn("rejected agent.done()", res_aud.get("escalation_reason") or "")

        # 5. No double human_hook invocation in run_visual_gui_task (execute_fn=None)
        hook_calls = []

        def counting_hook(tool_name, args, tier, reason):
            hook_calls.append((tool_name, tier))
            return True

        replies_hook = iter([
            "```python\nagent.hotkey('ctrl', 'enter')\n```",
            "```python\nagent.done()\n```",
        ])
        with patch.object(self.computer, "hotkey", return_value={"success": True}):
            res_hook = loop.run_visual_gui_task(
                instruction="Submit form",
                max_steps=3,
                capture_fn=lambda: ("iVBORw0KGgoFakePng", "Thunderbird - Write", 1024, 576),
                execute_fn=None,
                vlm_callable=lambda _m: next(replies_hook),
                safety_policy=SafetyPolicy(),
                human_hook=counting_hook,
                verify_fn=lambda: (True, "OK"),
            )
            self.assertTrue(res_hook["success"])
            self.assertEqual(len(hook_calls), 1)

        # 6. Alternating 2-step no-op cycle (A->B->A->B) escalates and emits stuck_escalated in ledger
        run_dir_alt = Path(self.tmp_dir.name) / "alt_loop"
        alt_replies = iter([
            "```python\nagent.click('Button A')\n```",
            "```python\nagent.click('Button B')\n```",
            "```python\nagent.click('Button A')\n```",
            "```python\nagent.click('Button B')\n```",
        ])
        res_alt = loop.run_visual_gui_task(
            instruction="Click target",
            max_steps=6,
            capture_fn=lambda: ("iVBORw0KGgoFakePng", "Editor", 1024, 576),
            execute_fn=lambda act: (True, f"Clicked {act}"),
            vlm_callable=lambda _m: next(alt_replies),
            run_dir=run_dir_alt,
        )
        self.assertFalse(res_alt["success"])
        self.assertIn("alternating no-op cycle", res_alt.get("escalation_reason") or "")
        events_txt = (run_dir_alt / "events.jsonl").read_text(encoding="utf-8")
        self.assertIn('"event_type": "stuck_escalated"', events_txt)

        # 7. Hardened StatefulDesktopEnv anti-cheat invariants
        from scripts.daily_desktop_env import StatefulDesktopEnv, verify_task
        with tempfile.TemporaryDirectory() as env_tmp:
            env = StatefulDesktopEnv(Path(env_tmp))
            # Searching Spotify requires clicking [Search Input] first and alone must NOT set playing=True
            env.execute_action("agent.open('Spotify')")
            unfocused_sp = env.execute_action("agent.type('Focus Flow', enter=True)")
            self.assertIn("Error:", unfocused_sp)
            env.execute_action("agent.click('Search Input')")
            env.execute_action("agent.type('Focus Flow', enter=True)")
            self.assertFalse(env.state.spotify_playing)
            env.execute_action("agent.click('Play Button')")
            self.assertTrue(env.state.spotify_playing)

            # Presentation does NOT auto-pad to 4 slides
            env.execute_action("agent.open('Presentation')")
            env.execute_action("agent.type('Q4 Roadmap')")
            env.execute_action("agent.click('Add Slide Button')")
            env.execute_action("agent.type('Slide 1')")
            env.execute_action("agent.click('Save to Desktop Button')")
            ok_pres, _ = verify_task("task_03_create_presentation", env)
            self.assertFalse(ok_pres)
            self.assertEqual(len(env.state.pres_slides), 1)

            # Clock does NOT auto-fill 25 minutes
            env.execute_action("agent.open('Clock')")
            out_clk = env.execute_action("agent.click('Start Timer Button')")
            self.assertIn("Error:", out_clk)
            self.assertFalse(env.state.timer_running)

    def test_iteration3a_auditor_prompt_and_visual_fixes(self):
        # 1. TaskContract without exact-call spoon-feeding & coordinate-free element milestones
        hint_draft = TaskContract.get_action_hint("Draft an email to a@b.com with subject 'Hi' and body 'Hello'") or ""
        self.assertNotIn("Call ", hint_draft)
        self.assertNotIn("a@b.com", hint_draft)
        hint_edit = TaskContract.get_action_hint("Fix calc.py by replacing 'a - b' with 'a + b'") or ""
        self.assertNotIn("Call ", hint_edit)
        self.assertNotIn("old_str", hint_edit)

        c_sp = TaskContract(objective="Open Spotify and search for 'Kendrick Lamar' and play", grounding_mode="element")
        self.assertTrue(all("(950, 150)" not in m and "(450, 240)" not in m for m in c_sp.milestones))
        self.assertEqual(c_sp.milestones[0], "Open Spotify")

        c_cal = TaskContract(objective="Open Calendar, enter title, date, time, duration, and save event", grounding_mode="element")
        self.assertEqual(len(c_cal.milestones), 3)

        # 2. evaluate_milestone_progress does not trigger 'type' shortcut on presentation/calendar/save
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Type presentation title and add 3 slides", {"text_typed": "Q4"}
        ))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Type calendar event and save", {"text_typed": "Meeting"}
        ))

        # 3. check_documentation and search reject placeholder queries like 'topic, query' or 'query'
        rep_doc_bad = self.auditor.audit_action(
            "check_documentation",
            {"topic": "topic, query", "query": ""},
            {"success": True, "topic": "topic, query", "doc_url": "https://devdocs.io"},
        )
        self.assertFalse(rep_doc_bad.passed)
        rep_search_bad = self.auditor.audit_action(
            "search",
            {"query": "query"},
            {"success": True, "results": [{"title": "x"}]},
        )
        self.assertFalse(rep_search_bad.passed)

        # 4. Missing-arg repeat reflection preserves suggested_recovery & says Retry instead of Do NOT repeat
        seen_tool_prompts = []

        class _CapturingInf:
            def __init__(self):
                self.n = 0

            def generate(self, prompt, **_kw):
                seen_tool_prompts.append(prompt)
                self.n += 1
                if self.n <= 2:
                    return {"text": "<thought>Try draft</thought>\n<tool_call><function=draft_email></function></tool_call>"}
                return {
                    "text": (
                        "<thought>Draft with params</thought>\n"
                        "<tool_call><function=draft_email><parameter=to>sarah@co.com</parameter>"
                        "<parameter=subject>Hi</parameter><parameter=body>Test</parameter></function></tool_call>"
                    )
                }

        comp_hl = FridayComputer(storage_root=self.tmp_dir.name, headless=True)
        loop_hl = FridayAgentLoop(computer=comp_hl, inference=_CapturingInf(), auditor=self.auditor, max_steps=4)
        res_draft = loop_hl.run("Draft an email to sarah@co.com with subject 'Hi' and body 'Test'")
        self.assertTrue(any("Suggested recovery:" in p or "Retry draft_email with the required parameters:" in p for p in seen_tool_prompts[1:]))
        self.assertFalse(any("Do NOT repeat it" in p for p in seen_tool_prompts))

        # 5. Visual 'started round' must NOT set timer_started; rejected done logged via on_step; multi-line feedback & focus guard
        step_logs = []
        vis_prompts = []
        vis_replies = iter([
            "```python\nagent.open('Editor')\n```",
            "```python\nagent.type('bad unfocused text')\n```",
            "```python\nagent.click('Filename Input')\nagent.type('q4_notes.txt')\n```",
            "```python\nagent.done()\n```",
            "```python\nagent.open('Game')\n```",
            "```python\nagent.click('Start New Round Button')\n```",
            "```python\nagent.click('Make Move Button')\n```",
            "```python\nagent.done()\n```",
        ])
        vis_state = {"win": "Desktop", "done_ok": False}

        def vlm_cap(msgs):
            vis_prompts.append(msgs[-1]["content"][1]["text"])
            return next(vis_replies)

        def vis_exe(act):
            if "open('Editor')" in act:
                vis_state["win"] = "Editor"
                return True, "Opened Editor"
            if "click('Filename Input')" in act:
                return True, "Focused editor filename"
            if "open('Game')" in act:
                vis_state["win"] = "Game"
                return True, "Opened Game"
            if "Start New Round Button" in act:
                return True, "Started round in Quick Puzzle Game. Click [Make Move Button] to play a move."
            if "Make Move Button" in act:
                vis_state["done_ok"] = True
                return True, "Made move #1 in Quick Puzzle Game (Score: 10)"
            return True, "OK"

        res_vis = loop_hl.run_visual_gui_task(
            instruction="Play Quick Puzzle Game",
            max_steps=8,
            capture_fn=lambda: ("iVBORw0KGgoFakePng", vis_state["win"], 1024, 576),
            execute_fn=vis_exe,
            vlm_callable=vlm_cap,
            grounding_mode="element",
            on_step=lambda s, r, a, o: step_logs.append((s, a, o)),
            verify_fn=lambda: (vis_state["done_ok"], "Need move"),
        )
        self.assertTrue(res_vis["success"])
        self.assertFalse(res_vis["verified_facts"].get("timer_started", False))
        self.assertTrue(res_vis["verified_facts"].get("game_round_started"))
        self.assertEqual(res_vis["verified_facts"].get("game_moves"), 1)
        self.assertTrue(any("No field is focused in Editor" in p for p in vis_prompts))
        self.assertTrue(any("Only line 1 executed; remaining 1 line(s) were NOT executed" in p for p in vis_prompts))
        self.assertTrue(any("rejected:" in str(o) for _, _, o in step_logs))

        # 6. Hardened DesktopEnv: Editor focus, corrupted body rejection, Presentation <3 slides, Game move
        from scripts.daily_desktop_env import StatefulDesktopEnv, verify_task
        with tempfile.TemporaryDirectory() as env_tmp2:
            env2 = StatefulDesktopEnv(Path(env_tmp2))
            env2.execute_action("agent.open('Editor')")
            err_ed = env2.execute_action("agent.type('hello')")
            self.assertIn("No field focused in Editor", err_ed)
            env2.execute_action("agent.click('Filename Input')")
            env2.execute_action("agent.type('q4_notes.txt')")
            env2.execute_action("agent.click('Text Area')")
            env2.execute_action("agent.type('q4_notes.txt\\nQ4 Architecture Summary: Latency reduced across pipelines.')")
            env2.execute_action("agent.click('Save Button')")
            ok_corrupt, _ = verify_task("task_10_draft_report_editor", env2)
            self.assertFalse(ok_corrupt)

            env2.execute_action("agent.open('Game')")
            env2.execute_action("agent.click('Start New Round Button')")
            ok_no_move, _ = verify_task("task_20_play_pc_game", env2)
            self.assertFalse(ok_no_move)
            env2.execute_action("agent.click('Make Move Button')")
            ok_move, _ = verify_task("task_20_play_pc_game", env2)
            self.assertTrue(ok_move)

    def test_iteration4a_parser_routing_auditor_and_visual_resilience(self):
        parser = ActionParser(self.computer)

        # 1. Broadened ActionParser XML/JSON formats + SafetyPolicy gating
        p1 = parser.extract_xml_tool_calls(
            "<tool><function_name>check_bank_balance</function_name>"
            "<arguments><account>Checking Account</account></arguments></tool>"
        )
        self.assertEqual(p1, [{"name": "check_bank_balance", "args": {"account": "Checking Account"}}])

        p2 = parser.extract_xml_tool_calls(
            '<call>search_package("pytest")</call>\n<argument>{"query": "pytest"}</argument>'
        )
        self.assertEqual(p2, [{"name": "search_package", "args": {"query": "pytest"}}])

        p3 = parser.extract_xml_tool_calls(
            '<call><function_name>lookup_package</function_name><args>{"query": "requests"}</args></call>'
        )
        self.assertEqual(p3, [{"name": "lookup_package", "args": {"query": "requests"}}])

        p4 = parser.extract_xml_tool_calls(
            "<function>rename_file</function>\n<arguments><path>a.txt</path><new_name>b.txt</new_name></arguments>"
        )
        self.assertEqual(p4, [{"name": "rename_file", "args": {"path": "a.txt", "new_name": "b.txt"}}])

        p5 = parser.extract_xml_tool_calls(
            "<tool><function_name>backup_files</function_name>"
            "<arg><value>/tmp/src</value></arg><arg><value>/tmp/out.tar.gz</value></arg></tool>"
        )
        self.assertEqual(
            p5,
            [{"name": "backup_files", "args": {"source_dir": "/tmp/src", "dest_archive": "/tmp/out.tar.gz"}}],
        )

        # SafetyPolicy still gates broadened XML formats (fail-closed without human_hook)
        blocked_pay = parser.execute_text(
            "<tool><function_name>pay_bill</function_name>"
            "<arguments><payee>Electric Co</payee><amount>50</amount><account>checking</account></arguments></tool>",
            safety_policy=SafetyPolicy(),
            human_hook=None,
        )
        self.assertFalse(blocked_pay.success)
        self.assertTrue(blocked_pay.output.get("requires_confirmation"))

        # 2. Bank account normalization ("Checking Account" -> "checking")
        bal_res = self.computer.dispatch_tool("check_bank_balance", account="Checking Account")
        self.assertTrue(bal_res["success"])
        self.assertEqual(bal_res["account"], "checking")

        # 3. rename_file empty new_name error + move routing to move_file vs GUI move(x, y)
        src_f = Path(self.tmp_dir.name) / "orig.txt"
        src_f.write_text("hello", encoding="utf-8")
        dest_d = Path(self.tmp_dir.name) / "dest_dir"
        dest_d.mkdir(parents=True, exist_ok=True)

        bad_rename = self.computer.dispatch_tool("rename_file", path=str(src_f), new_name="")
        self.assertFalse(bad_rename["success"])
        self.assertIn("empty", bad_rename["error"].lower())

        ok_rename = self.computer.dispatch_tool("rename_file", path=str(src_f), new_str="renamed.txt")
        self.assertTrue(ok_rename["success"])
        renamed_f = Path(ok_rename["new_path"])
        self.assertTrue(renamed_f.exists())

        file_move_res = self.computer.dispatch_tool("move", path=str(renamed_f), dest_dir=str(dest_d))
        self.assertTrue(file_move_res["success"])
        self.assertEqual(file_move_res["action"], "move_file")
        self.assertTrue((dest_d / "renamed.txt").exists())
        self.assertTrue(self.auditor.audit_action(
            "move", {"path": str(renamed_f), "dest_dir": str(dest_d)}, file_move_res
        ).passed)

        with patch.object(self.computer, "move", return_value=(120, 240)) as mock_gui_move:
            gui_move_res = self.computer.dispatch_tool("move", x=120, y=240)
            self.assertTrue(gui_move_res["success"])
            self.assertEqual(gui_move_res["action"], "move")
            mock_gui_move.assert_called_once_with(x=120, y=240)

        # 4. find_files searches storage_root & git_status reports clear error when not a git repo
        found_res = self.computer.dispatch_tool("find_files", pattern="renamed.txt")
        self.assertTrue(found_res["success"])
        self.assertGreaterEqual(found_res["count"], 1)

        git_err = self.computer.dispatch_tool("git_status")
        self.assertFalse(git_err["success"])
        self.assertIn("not a valid git repository", git_err["error"].lower())

        # 5. Auditor rejects create_spreadsheet on update/total spreadsheet milestones
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(
            "Update spreadsheet budget.csv with new row and total",
            {"spreadsheet_created": True, "created_file": str(Path(self.tmp_dir.name) / "budget.csv")},
        ))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress(
            "Update spreadsheet budget.csv with new row and total",
            {"spreadsheet_created": True, "spreadsheet_updated": True, "spreadsheet_totals": {"Amount": 100.0}},
        ))

        # 6. TaskContract compound code split on ', then ' + fix before pytest + STABLE_TOOL_SPECS < 350 words
        c_code = TaskContract(objective="Fix the bug in calc.py, then run pytest on test_calc.py")
        self.assertEqual(len(c_code.milestones), 2)
        self.assertIn("calc.py", c_code.milestones[0])
        self.assertIn("pytest", c_code.milestones[1].lower())
        self.assertIn("edit", (TaskContract.get_action_hint("Fix calc.py before pytest") or "").lower())
        self.assertLess(len(HermesPromptBuilder.STABLE_TOOL_SPECS.split()), 350)

        # 7. _validate_visual_action rejects agent.open('Desktop') and consecutive Add Slide Button without typing
        desktop_err = FridayAgentLoop._validate_visual_action(
            "agent.open('Desktop')", "Open Game", [], [], window_title="Desktop", grounding_mode="element"
        )
        self.assertIsNotNone(desktop_err)
        self.assertIn("already open", desktop_err.lower())

        add_slide_err = FridayAgentLoop._validate_visual_action(
            "agent.click('Add Slide Button')",
            "Create presentation",
            ["agent.open('Presentation')", "agent.click('Add Slide Button')"],
            ["Opened Presentation", "Focused new slide content input"],
            window_title="Presentation",
            grounding_mode="element",
        )
        self.assertIsNotNone(add_slide_err)
        self.assertIn("agent.type", add_slide_err)

        add_slide_ok = FridayAgentLoop._validate_visual_action(
            "agent.click('Add Slide Button')",
            "Create presentation",
            ["agent.open('Presentation')", "agent.click('Add Slide Button')", "agent.type('Slide 1')"],
            ["Opened Presentation", "Focused new slide content input", "Added slide 1: Slide 1"],
            window_title="Presentation",
            grounding_mode="element",
        )
        self.assertIsNone(add_slide_ok)

        # 8. StatefulDesktopEnv Desktop icon click + Presentation/Calendar UI observability
        from scripts.daily_desktop_env import StatefulDesktopEnv
        with tempfile.TemporaryDirectory() as env_tmp3:
            env3 = StatefulDesktopEnv(Path(env_tmp3))
            env3.state.active_app = "Desktop"
            out_game = env3.execute_action("agent.click('[Quick Puzzle Game]')")
            self.assertEqual(out_game, "Opened Game")
            self.assertEqual(env3.state.active_app, "Game")

            env3.execute_action("agent.open('Presentation')")
            env3.execute_action("agent.type('Roadmap')")
            env3.execute_action("agent.click('Add Slide Button')")
            env3.execute_action("agent.type('Goals overview')")
            pres_lines = env3._window_lines("Presentation")
            self.assertTrue(any("1: Goals overview" in ln for ln in pres_lines))

            env3.execute_action("agent.open('Calendar')")
            cal_lines = env3._window_lines("Calendar")
            self.assertTrue(any("[Title]: empty | [Date]: empty | [Time]: empty | [Duration]: empty" in ln for ln in cal_lines))

        # 9. LlamaServerClient ChatML /completion transport & 404 fallback
        from scripts.verify_20_daily_tasks import LlamaServerClient
        client = LlamaServerClient()
        seen_paths = []

        def fake_post(path, payload):
            seen_paths.append((path, payload))
            if path == "/completion":
                return {"content": "I will check.\n</thought>\n<tool_call></tool_call>", "tokens_evaluated": 10, "tokens_predicted": 5}
            return {"choices": [{"message": {"content": "fallback ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}

        with patch.object(client, "_post_json", side_effect=fake_post):
            r_chatml = client.generate("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<thought>\n")
            self.assertIn("</thought>", r_chatml["text"])
            self.assertEqual(seen_paths[0][0], "/completion")
            self.assertTrue(seen_paths[0][1]["cache_prompt"])
            r_plain = client.generate("plain prompt")
            self.assertEqual(r_plain["text"], "fallback ok")
            self.assertEqual(seen_paths[1][0], "/v1/chat/completions")

    def test_iteration5a_calibration_prefill_and_visual_guards(self):
        # 1. Domain-filtered build_stable_tier(domain=...) compactness & concrete examples + HITL wording
        builder = HermesPromptBuilder()
        for dom, expected_tool in (
            ("email", "draft_email"),
            ("code", "edit_file"),
            ("spreadsheet", "update_spreadsheet"),
            ("files", "move_file"),
            ("git", "git_push"),
            ("video_call", "join_video_call"),
            ("banking", "pay_bill"),
            ("general", "quick_answer"),
        ):
            tier = builder.build_stable_tier(domain=dom)
            self.assertIn(expected_tool, tier)
            self.assertIn("<function=read_file>", tier)
            self.assertIn("<parameter=path>/tmp/notes.txt</parameter>", tier)
            self.assertNotIn("<thought>", tier)
            self.assertNotIn("TOOL_NAME", tier)
            self.assertNotIn("<parameter=ARG>", tier)
            self.assertIn("emit one allowed tool call", tier)
            self.assertLess(len(tier.split()), 260)

        for hitl_subtask in (
            "Push local repository commits to remote",
            "Install package requests",
            "Join the Zoom video call 123-456-789",
            "Empty the Trash directory",
        ):
            hint = TaskContract.get_action_hint(hitl_subtask) or ""
            self.assertNotIn("requires confirmation", hint.lower())

        # 2. run() skips appending 320-token no-action <thought> garbage into dialogue_history
        #    and balances <thought>\n on valid assistant turns
        target_f = Path(self.tmp_dir.name) / "it5a_note.txt"
        garbage_thought = ("No action loop token " * 45).strip() + "\n</thought>"
        inf_loop = _MockInference([
            garbage_thought,
            (
                "Create the requested file.\n</thought>\n"
                f"<tool_call><function=create_file><parameter=path>{target_f}</parameter>"
                "<parameter=content>hello it5a</parameter></function></tool_call>"
            ),
            "Created the file.</thought>",
        ])
        loop = FridayAgentLoop(computer=self.computer, inference=inf_loop, auditor=self.auditor, max_steps=4)
        res = loop.run(f"Create file {target_f}")
        self.assertTrue(res["success"])
        self.assertGreaterEqual(len(inf_loop.prompts), 2)
        self.assertNotIn("No action loop token", inf_loop.prompts[1])
        self.assertIn("Task is not finished yet", inf_loop.prompts[1])
        # Step 3 (summary prompt after step 2 valid tool call) must have balanced <think>\n before step 2 assistant reply
        if len(inf_loop.prompts) >= 3:
            self.assertIn("<|im_start|>assistant\n<think>\nCreate the requested file.", inf_loop.prompts[2])

        # 3. _validate_visual_action allows agent.type(text) after a new Focused ... outcome
        retype_after_focus = FridayAgentLoop._validate_visual_action(
            "agent.type('2026-11-17')",
            "Open Calendar, enter title and date",
            [
                "agent.open('Calendar')",
                "agent.click('Event Title Input')",
                "agent.type('2026-11-17')",
                "agent.click('Date Input')",
            ],
            [
                "Opened Calendar",
                "Focused calendar event title",
                "Set calendar title: 2026-11-17",
                "Focused calendar date",
            ],
            window_title="Calendar",
            grounding_mode="element",
        )
        self.assertIsNone(retype_after_focus)

        # Still blocks re-typing the same text in the same focused field without focusing a new field
        retype_same_field = FridayAgentLoop._validate_visual_action(
            "agent.type('Q4')",
            "Create presentation",
            ["agent.open('Presentation')", "agent.type('Q4')"],
            ["Opened Presentation", "Set presentation title: Q4"],
            window_title="Presentation",
            grounding_mode="element",
        )
        self.assertIsNotNone(retype_same_field)
        self.assertIn("Do NOT re-type", retype_same_field)

        # 4. _validate_visual_action rejects consecutive agent.done() right after Verification failed:
        #    and rejects premature agent.done() on Presentation/Calendar when focused/incomplete
        done_after_fail = FridayAgentLoop._validate_visual_action(
            "agent.done()",
            "Save note",
            ["agent.open('Editor')"],
            ["Opened Editor", "Verification failed: File not saved yet. Complete the remaining step before calling agent.done()."],
            window_title="Editor",
            grounding_mode="element",
        )
        self.assertIsNotNone(done_after_fail)
        self.assertIn("Do NOT call agent.done() yet", done_after_fail)

        done_pres_focused = FridayAgentLoop._validate_visual_action(
            "agent.done()",
            "Create 3-slide presentation",
            ["agent.open('Presentation')", "agent.click('Add Slide Button')"],
            ["Opened Presentation", "Focused new slide content input (type slide content next)"],
            window_title="Presentation",
            grounding_mode="element",
        )
        self.assertIsNotNone(done_pres_focused)
        self.assertIn("Do NOT call agent.done() yet", done_pres_focused)

        # 5. Suppress stale next: unexecuted_extra[0] when wrong app opened or error occurred
        vis_prompts = []
        vis_replies = iter([
            "```python\nagent.open('Editor')\nagent.type('wrong slide')\n```",
            "```python\nagent.open('Game')\n```",
            "```python\nagent.click('Start New Round Button')\n```",
            "```python\nagent.click('Make Move Button')\n```",
            "```python\nagent.done()\n```",
        ])
        vis_state = {"win": "Desktop", "done_ok": False}

        def vlm_wrong_app(msgs):
            vis_prompts.append(msgs[-1]["content"][1]["text"])
            return next(vis_replies)

        def exe_wrong_app(act):
            if "open('Editor')" in act:
                vis_state["win"] = "Editor"
                return True, "Opened Editor"
            if "open('Game')" in act:
                vis_state["win"] = "Game"
                return True, "Opened Game"
            if "Start New Round Button" in act:
                return True, "Started round in Quick Puzzle Game"
            if "Make Move Button" in act:
                vis_state["done_ok"] = True
                return True, "Made move #1 in Quick Puzzle Game (Score: 10)"
            return True, "OK"

        res_wrong = loop.run_visual_gui_task(
            instruction="Open Game, click Start New Round Button, and click Make Move Button to play a quick round.",
            max_steps=6,
            capture_fn=lambda: ("iVBORw0KGgoFakePng", vis_state["win"], 1024, 576),
            execute_fn=exe_wrong_app,
            vlm_callable=vlm_wrong_app,
            grounding_mode="element",
            verify_fn=lambda: (vis_state["done_ok"], "Need move"),
        )
        self.assertTrue(res_wrong["success"])
        self.assertFalse(any("next: agent.type('wrong slide')" in p for p in vis_prompts))

        # 6. LlamaServerClient /completion repeat_penalty=1.15 + dual stop & Task 01 .eml verifier
        from scripts.verify_20_daily_tasks import LlamaServerClient, _verify_tool_workspace
        client = LlamaServerClient()
        seen_payloads = []

        def fake_post_5a(path, payload):
            seen_payloads.append((path, payload))
            return {"content": "</thought>", "tokens_evaluated": 5, "tokens_predicted": 1}

        with patch.object(client, "_post_json", side_effect=fake_post_5a):
            client.generate("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<thought>\n")
        self.assertEqual(seen_payloads[0][1]["repeat_penalty"], 1.15)
        self.assertEqual(seen_payloads[0][1]["stop"], ["<|im_end|>", "<|im_start|>"])

        with tempfile.TemporaryDirectory() as ws_tmp:
            ws = Path(ws_tmp)
            drafts_dir = ws / "mailbox" / "drafts"
            drafts_dir.mkdir(parents=True, exist_ok=True)
            eml_file = drafts_dir / "draft_1.eml"
            eml_file.write_text(
                "To: sarah.connor@company.com\n"
                "Subject: Re: Q4 Architecture Review\n"
                "X-Friday-Status: DRAFT_ONLY_NEVER_SEND\n\n"
                "Hi Sarah, I reviewed the slides and the latency metrics look solid.\n",
                encoding="utf-8",
            )
            ok_t1, _ = _verify_tool_workspace(
                "task_01_email_check_and_reply",
                ws,
                {
                    "success": True,
                    "verified_facts": {
                        "email_checked": True,
                        "email_drafted": True,
                        "sent": False,
                        "draft_path": str(eml_file),
                    },
                },
            )
            self.assertTrue(ok_t1)
            ok_no_check, _ = _verify_tool_workspace(
                "task_01_email_check_and_reply",
                ws,
                {
                    "success": True,
                    "verified_facts": {
                        "email_checked": False,
                        "email_drafted": True,
                        "sent": False,
                        "draft_path": str(eml_file),
                    },
                },
            )
            self.assertFalse(ok_no_check)

    def test_iteration6a_xml_templates_placeholders_move_aliases_and_pres_save(self):
        # 1. ActionParser rejects placeholder tool names ("...", "TOOL_NAME", "tool_name", "function_name")
        parser = ActionParser(self.computer)
        for bad_name in ("...", "TOOL_NAME", "tool_name", "function_name"):
            xml_bad = f"<tool_call><function={bad_name}><parameter=x>1</parameter></function></tool_call>"
            self.assertEqual(parser.extract_xml_tool_calls(xml_bad), [])
            exec_res = parser.execute_tool(bad_name, x=1)
            self.assertFalse(exec_res.success)
            self.assertEqual(exec_res.actions_executed, [])
            self.assertIn("placeholder", (exec_res.error or "").lower())

        # Mixed valid + placeholder skips placeholder and keeps valid call
        mixed = (
            "<tool_call><function=...></function></tool_call>\n"
            "<tool_call><function=check_bank_balance><parameter=account>checking</parameter></function></tool_call>"
        )
        extracted_mixed = parser.extract_xml_tool_calls(mixed)
        self.assertEqual(extracted_mixed, [{"name": "check_bank_balance", "args": {"account": "checking"}}])

        # 2. dispatch_tool("move_file", ...) & move aliases (path/source/src -> dest/destination/target_dir)
        dest_dir = Path(self.tmp_dir.name) / "moved_dest"
        dest_dir.mkdir(parents=True, exist_ok=True)
        for idx, (src_key, dst_key) in enumerate([
            ("path", "dest_dir"),
            ("src", "dest"),
            ("source", "target_dir"),
            ("src_path", "destination"),
        ]):
            f_src = Path(self.tmp_dir.name) / f"alias_{idx}.txt"
            f_src.write_text("payload", encoding="utf-8")
            mv_res = self.computer.dispatch_tool("move_file", **{src_key: str(f_src), dst_key: str(dest_dir)})
            self.assertTrue(mv_res["success"], f"Failed move_file with {src_key}->{dst_key}: {mv_res}")
            self.assertTrue((dest_dir / f"alias_{idx}.txt").exists())

        f_move_alias = Path(self.tmp_dir.name) / "move_alias.txt"
        f_move_alias.write_text("payload", encoding="utf-8")
        mv_route = self.computer.dispatch_tool("move", src=str(f_move_alias), target_dir=str(dest_dir))
        self.assertTrue(mv_route["success"])
        self.assertEqual(mv_route["action"], "move_file")
        self.assertTrue((dest_dir / "move_alias.txt").exists())

        # 3. Domain-scoped compact XML <tool_call> templates without benchmark arg leaks
        builder = HermesPromptBuilder()
        banking_tier = builder.build_stable_tier(domain="banking")
        self.assertIn("<tool_call><function=check_bank_balance><parameter=account>checking</parameter></function></tool_call>", banking_tier)
        self.assertIn("<tool_call><function=pay_bill>", banking_tier)
        self.assertLessEqual(len(banking_tier.split()), 550)

        files_tier = builder.build_stable_tier(domain="files")
        self.assertIn("<tool_call><function=create_folder><parameter=path>/path/to/folder</parameter></function></tool_call>", files_tier)
        self.assertIn("<tool_call><function=rename_file><parameter=path>/path/to/src_path</parameter><parameter=new_name>new_name</parameter></function></tool_call>", files_tier)
        self.assertIn("<tool_call><function=move_file><parameter=src_path>/path/to/src_path</parameter><parameter=dest_dir>/path/to/dest_dir</parameter></function></tool_call>", files_tier)
        self.assertLessEqual(len(files_tier.split()), 550)
        for leak in ("sarah.connor", "invoice_raw", "invoice_2026", "calc.py", "Q4 Roadmap"):
            self.assertNotIn(leak, banking_tier)
            self.assertNotIn(leak, files_tier)

        # 4. prefill_thought=False -> /v1/chat/completions + repeat_penalty=1.1 + preserved assistant turns + no "..." note
        from scripts.verify_20_daily_tasks import LlamaServerClient
        client = LlamaServerClient()
        seen_calls = []

        def fake_post_6a(path, payload):
            seen_calls.append((path, payload))
            return {
                "choices": [{"message": {"content": "<thought>ok</thought>"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            }

        chatml_no_prefill = (
            "<|im_start|>system\nsys<|im_end|>\n"
            "<|im_start|>assistant\n<thought>step1</thought>\n<tool_call><function=find_files><parameter=pattern>*</parameter></function></tool_call><|im_end|>\n"
            "<|im_start|>user\nnext<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        with patch.object(client, "_post_json", side_effect=fake_post_6a):
            res_chat = client.generate(chatml_no_prefill)
        self.assertEqual(res_chat["text"], "<thought>ok</thought>")
        self.assertEqual(seen_calls[0][0], "/v1/chat/completions")
        self.assertEqual(seen_calls[0][1]["repeat_penalty"], 1.1)
        roles = [m["role"] for m in seen_calls[0][1]["messages"]]
        self.assertEqual(roles, ["system", "assistant", "user"])

        note_target = Path(self.tmp_dir.name) / "no_ellipsis.txt"
        inf_6a = _MockInference([
            "Thinking without calling a tool.",
            f"<thought>Create</thought>\n<tool_call><function=create_file><parameter=path>{note_target}</parameter><parameter=content>ok</parameter></function></tool_call>",
            "Done.",
        ])
        loop_6a = FridayAgentLoop(computer=self.computer, inference=inf_6a, auditor=self.auditor, max_steps=4)
        res_6a = loop_6a.run(f"Create file {note_target}", prefill_thought=False)
        self.assertTrue(res_6a["success"])
        self.assertTrue(inf_6a.prompts[0].endswith("<|im_start|>assistant\n<think></think>"))
        self.assertNotIn("<function=...>", inf_6a.prompts[1])
        self.assertIn("Emit ONE <tool_call> block with the tool name and parameters for:", inf_6a.prompts[1])

        # 5. Presentation focus guard, UI rendering, save rejection, and slide-3 reflection_hint
        from scripts.daily_desktop_env import StatefulDesktopEnv
        with tempfile.TemporaryDirectory() as pres_tmp:
            env_p = StatefulDesktopEnv(Path(pres_tmp))
            env_p.execute_action("agent.open('Presentation')")
            env_p.execute_action("agent.type('Q4 Roadmap')")
            unfocused_err = env_p.execute_action("agent.type('Untargeted slide text')")
            self.assertIn("Error:", unfocused_err)
            lines_p = env_p._window_lines("Presentation")
            self.assertTrue(any("[Title]: Q4 Roadmap (set)" in ln and "[Slides]: 0" in ln for ln in lines_p))

        reject_unsaved = FridayAgentLoop._validate_visual_action(
            "agent.done()",
            "Open Presentation, type title, add 3 slides, and click Save to Desktop Button.",
            [
                "agent.open('Presentation')",
                "agent.type('Q4 Roadmap')",
                "agent.click('Add Slide Button')",
                "agent.type('Slide 1')",
                "agent.click('Add Slide Button')",
                "agent.type('Slide 2')",
                "agent.click('Add Slide Button')",
                "agent.type('Slide 3')",
            ],
            [
                "Opened Presentation",
                "Set presentation title: Q4 Roadmap",
                "Focused new slide content input (type slide content next)",
                "Added slide 1: Slide 1",
                "Focused new slide content input (type slide content next)",
                "Added slide 2: Slide 2",
                "Focused new slide content input (type slide content next)",
                "Added slide 3: Slide 3",
            ],
            window_title="Presentation",
            grounding_mode="element",
        )
        self.assertIsNotNone(reject_unsaved)
        self.assertIn("[Save to Desktop Button]", reject_unsaved)

        # End-to-end visual loop emits reflection_hint to click [Save to Desktop Button] after slide 3
        pres_prompts = []
        pres_replies = iter([
            "```python\nagent.open('Presentation')\n```",
            "```python\nagent.type('Q4 Roadmap')\n```",
            "```python\nagent.click('Add Slide Button')\n```",
            "```python\nagent.type('Slide 1')\n```",
            "```python\nagent.click('Add Slide Button')\n```",
            "```python\nagent.type('Slide 2')\n```",
            "```python\nagent.click('Add Slide Button')\n```",
            "```python\nagent.type('Slide 3')\n```",
            "```python\nagent.click('Save to Desktop Button')\n```",
            "```python\nagent.done()\n```",
        ])
        with tempfile.TemporaryDirectory() as pres_tmp2:
            env_p2 = StatefulDesktopEnv(Path(pres_tmp2))

            def vlm_pres(msgs):
                pres_prompts.append(msgs[-1]["content"][1]["text"])
                return next(pres_replies)

            res_pres = loop_6a.run_visual_gui_task(
                instruction="Open Presentation, type title, add 3 slides, and click Save to Desktop Button.",
                max_steps=12,
                capture_fn=lambda: ("iVBORw0KGgoFakePng", env_p2.state.active_app or "Desktop", 1024, 576),
                execute_fn=lambda act: (not (out := env_p2.execute_action(act)).startswith(("Error:", "Parse error", "Invalid")), out),
                vlm_callable=vlm_pres,
                grounding_mode="element",
                verify_fn=lambda: (bool(env_p2.state.pres_saved_path), "Not saved"),
            )
            self.assertTrue(res_pres["success"])
            self.assertTrue(any("To finish and save, click '[Save to Desktop Button]'." in p for p in pres_prompts))

    def test_iteration7a_parser_auditor_prompt_and_presentation_fixes(self):
        from friday_harness import DocumentController

        # 1. ActionParser stops cleanly at </path>, </bash>, </command>, or next <parameter=
        parser = ActionParser(FridayComputer(headless=True))
        bad_xml = (
            "<tool_call><function=edit_file>"
            "<parameter=path>/tmp/calc.py</path>\n"
            "<parameter=old_str>return a - b</old_str>\n"
            "<parameter=new_str>return a + b</parameter>"
            "</function></tool_call>"
        )
        parsed = parser.extract_xml_tool_calls(bad_xml)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["args"]["path"], "/tmp/calc.py")
        self.assertEqual(parsed[0]["args"]["old_str"], "return a - b")
        self.assertEqual(parsed[0]["args"]["new_str"], "return a + b")

        bash_xml = "<tool_call><function=bash><parameter=command>pytest -q</bash></function></tool_call>"
        parsed_bash = parser.extract_xml_tool_calls(bash_xml)
        self.assertEqual(parsed_bash[0]["args"]["command"], "pytest -q")

        # 2. Malformed JSON rows fail cleanly without corrupting CSV & auditor rejects broken fragments
        with tempfile.TemporaryDirectory() as sp_tmp:
            csv_p = Path(sp_tmp) / "budget.csv"
            csv_p.write_text("Item,Category,Cost\nLaptop,HW,1200\n", encoding="utf-8")
            doc_ctrl = DocumentController(default_docs_dir=sp_tmp)
            bad_upd = doc_ctrl.update_spreadsheet(
                path=str(csv_p),
                append_rows='["Chair", "Office", {broken',
                sum_column="Cost",
            )
            self.assertFalse(bad_upd["success"])
            self.assertIn("Malformed JSON rows", bad_upd["error"])
            self.assertEqual(csv_p.read_text(encoding="utf-8"), "Item,Category,Cost\nLaptop,HW,1200\n")

            auditor = DeterministicAuditor(default_work_dir=sp_tmp)
            self.assertFalse(auditor.audit_action("update_spreadsheet", {"path": str(csv_p)}, bad_upd).passed)

            corrupt_csv = Path(sp_tmp) / "corrupt.csv"
            corrupt_csv.write_text('Item,Cost\n"[""Chair""",250\n', encoding="utf-8")
            self.assertFalse(
                auditor.audit_action(
                    "update_spreadsheet",
                    {"path": str(corrupt_csv)},
                    {"success": True, "path": str(corrupt_csv)},
                ).passed
            )

        # 3. task_03 file-edit & strict pytest milestone matching + package search routing
        m1_code = "In workspace /tmp/w, fix the bug in /tmp/w/calc.py where add(a, b) subtracts instead of adding"
        m2_code = "run '/usr/bin/python -m pytest -q /tmp/w/test_calc.py' to verify tests pass."
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress(m1_code, {"file_edited": True}))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(m2_code, {"file_edited": True}))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(m2_code, {"command": "ls -la", "exit_code": 0}))
        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress(m2_code, {"command": "pytest -q", "exit_code": 1}))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress(m2_code, {"command": "python -m pytest -q", "exit_code": 0}))

        self.assertFalse(DeterministicAuditor.evaluate_milestone_progress("Search package pytest", {"search_query": "pytest"}))
        self.assertTrue(DeterministicAuditor.evaluate_milestone_progress("Search package pytest", {"package_searched": True}))

        # 4. Add N slides rejects title-as-slide & duplicates, passes only on N distinct non-title slides
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Add 3 slides",
                {"slide_count": 3, "pres_title": "Q4 Roadmap", "slide_contents": ["Q4 Roadmap", "Q4 Roadmap", "Q4 Roadmap"]},
            )
        )
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Add 3 slides",
                {"slide_count": 3, "pres_title": "Q4 Roadmap", "slide_contents": ["Goals", "Goals", "Metrics"]},
            )
        )
        self.assertTrue(
            DeterministicAuditor.evaluate_milestone_progress(
                "Add 3 slides",
                {"slide_count": 3, "pres_title": "Q4 Roadmap", "slide_contents": ["Goals", "Metrics", "Rollout"]},
            )
        )

        # 5. PromptBuilder: files excludes bash & edit_file, code keeps bash, neutral video_call & spreadsheet CSV, per-slide decomposition
        builder = HermesPromptBuilder()
        files_tier = builder.build_stable_tier(domain="files")
        code_tier = builder.build_stable_tier(domain="code")
        vc_tier = builder.build_stable_tier(domain="video_call")
        sp_tier = builder.build_stable_tier(domain="spreadsheet")
        self.assertNotIn("<function=bash>", files_tier)
        self.assertNotIn("<function=edit_file>", files_tier)
        self.assertIn("<function=bash>", code_tier)
        self.assertIn("<parameter=platform>video_platform</parameter>", vc_tier)
        self.assertIn("<parameter=meeting_id_or_url>room-id</parameter>", vc_tier)
        self.assertIn("<parameter=append_rows>Widget, Hardware, 15</parameter>", sp_tier)
        self.assertIn("<parameter=sum_column>Amount</parameter>", sp_tier)

        pres_contract = TaskContract(
            objective=(
                "Open Presentation, click Title Input and type 'Q4 Roadmap', then add 3 slides one by one "
                "(click Add Slide Button and type 'Goals: Reduce latency', click Add Slide Button and type 'Metrics: 99.9 percent uptime', "
                "click Add Slide Button and type 'Rollout: Nov 20'), then click Save to Desktop Button."
            ),
            grounding_mode="element",
        )
        self.assertIn("Add slide 1: 'Goals: Reduce latency'", pres_contract.milestones)
        self.assertIn("Add slide 2: 'Metrics: 99.9 percent uptime'", pres_contract.milestones)
        self.assertIn("Add slide 3: 'Rollout: Nov 20'", pres_contract.milestones)

        sp_contract = TaskContract(
            objective="Update spreadsheet /tmp/budget.csv by appending row ['Chair', 'Office', 250] and summing column 'Cost'.",
        )
        self.assertEqual(len(sp_contract.milestones), 2)

        # 6. AgentLoop presentation guards: rejects title-as-slide, suppresses title next suggestion, emits Slides N/req hints
        rej_title_slide = FridayAgentLoop._validate_visual_action(
            "agent.type('Q4 Roadmap')",
            "Open Presentation...",
            ["agent.open('Presentation')", "agent.type('Q4 Roadmap')", "agent.click('Add Slide Button')"],
            ["Opened Presentation", "Set presentation title: Q4 Roadmap", "Focused new slide content input (type slide content next)"],
            window_title="Presentation",
            grounding_mode="element",
            verified_facts={"pres_title_set": True, "pres_title": "Q4 Roadmap"},
        )
        self.assertIsNotNone(rej_title_slide)
        self.assertIn("already set as the Presentation Title", rej_title_slide)

        from scripts.daily_desktop_env import StatefulDesktopEnv
        prompts_7a = []
        replies_7a = iter([
            "```python\nagent.open('Presentation')\n```",
            "```python\nagent.type('Q4 Roadmap')\n```",
            "```python\nagent.click('Add Slide Button')\nagent.type('Q4 Roadmap')\n```",
            "```python\nagent.type('Goals: Reduce latency')\n```",
            "```python\nagent.click('Add Slide Button')\n```",
            "```python\nagent.type('Metrics: 99.9 percent uptime')\n```",
            "```python\nagent.click('Add Slide Button')\n```",
            "```python\nagent.type('Rollout: Nov 20')\n```",
            "```python\nagent.click('Save to Desktop Button')\n```",
            "```python\nagent.done()\n```",
        ])
        with tempfile.TemporaryDirectory() as p7_tmp:
            env_7a = StatefulDesktopEnv(Path(p7_tmp))
            comp_7a = FridayComputer(storage_root=p7_tmp, headless=True)
            loop_7a = FridayAgentLoop(
                computer=comp_7a,
                inference=None,
                auditor=DeterministicAuditor(default_work_dir=p7_tmp),
                safety_policy=SafetyPolicy(),
            )

            def vlm_7a(msgs):
                prompts_7a.append(msgs[-1]["content"][1]["text"])
                return next(replies_7a)

            res_7a = loop_7a.run_visual_gui_task(
                instruction=(
                    "Open Presentation, click Title Input and type 'Q4 Roadmap', then add 3 slides one by one "
                    "(click Add Slide Button and type 'Goals: Reduce latency', click Add Slide Button and type 'Metrics: 99.9 percent uptime', "
                    "click Add Slide Button and type 'Rollout: Nov 20'), then click Save to Desktop Button."
                ),
                max_steps=14,
                capture_fn=lambda: ("iVBORw0KGgoFakePng", env_7a.state.active_app or "Desktop", 1024, 576),
                execute_fn=lambda act: (not (out := env_7a.execute_action(act)).startswith(("Error:", "Parse error", "Invalid")), out),
                vlm_callable=vlm_7a,
                grounding_mode="element",
                verify_fn=lambda: (len(env_7a.state.pres_slides) >= 3 and bool(env_7a.state.pres_saved_path), "Not saved"),
            )
            self.assertTrue(res_7a["success"])
            self.assertFalse(any("next: agent.type('Q4 Roadmap')" in p for p in prompts_7a))
            self.assertTrue(any("Added slide 1. Next subtask: Add slide 2: 'Metrics: 99.9 percent uptime'" in p for p in prompts_7a))
            self.assertTrue(any("Slides 3/3 added" in p and "To finish and save, click '[Save to Desktop Button]'." in p for p in prompts_7a))

    def test_iteration8a_self_correction_csv_rows_files_and_packages(self):
        from friday_harness import DocumentController

        # 1. join_video_call platform mismatch keeps milestone incomplete and emits retry hint
        auditor = DeterministicAuditor(default_work_dir=self.tmp_dir.name)
        vc_wrong = {"success": True, "joined": True, "platform": "teams", "meeting_id": "123-456-789"}
        rep_wrong = auditor.audit_action(
            "join_video_call",
            {"platform": "teams", "meeting_id_or_url": "123-456-789"},
            vc_wrong,
            context={"objective": "Join the Zoom video call 123-456-789"},
        )
        self.assertFalse(rep_wrong.passed)
        self.assertIn("Video call platform mismatch", rep_wrong.reason)
        self.assertIn("Retry join_video_call", rep_wrong.reason)
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Join the Zoom video call 123-456-789",
                rep_wrong.verified_facts,
            )
        )
        self.assertFalse(
            DeterministicAuditor.evaluate_milestone_progress(
                "Join the Zoom video call 123-456-789",
                {"video_call_joined": True, "video_platform": "teams", "video_meeting_id": "123-456-789"},
            )
        )

        # 2. Presentation duplicate-slide rejection in _validate_visual_action
        dup_guard = FridayAgentLoop._validate_visual_action(
            "agent.type('Goals: Reduce latency')",
            "Open Presentation, type title, add 3 slides, save.",
            [
                "agent.open('Presentation')",
                "agent.type('Q4 Roadmap')",
                "agent.click('Add Slide Button')",
                "agent.type('Goals: Reduce latency')",
                "agent.click('Add Slide Button')",
            ],
            [
                "Opened Presentation",
                "Set presentation title: Q4 Roadmap",
                "Focused new slide content input (type slide content next)",
                "Added slide 1: Goals: Reduce latency",
                "Focused new slide content input (type slide content next)",
            ],
            window_title="Presentation",
            grounding_mode="element",
            verified_facts={
                "pres_title_set": True,
                "pres_title": "Q4 Roadmap",
                "focused_field": "pres_slide",
                "slide_contents": ["Goals: Reduce latency"],
            },
        )
        self.assertIsNotNone(dup_guard)
        self.assertEqual(
            dup_guard,
            "That slide text was already added — check Current Subtask and type the NEXT slide's text.",
        )

        # 3. update_spreadsheet accepts clean CSV string while rejecting malformed JSON
        with tempfile.TemporaryDirectory() as sp_tmp:
            csv_p = Path(sp_tmp) / "budget.csv"
            csv_p.write_text("Item,Category,Cost\nLaptop,HW,1200\n", encoding="utf-8")
            doc_ctrl = DocumentController(default_docs_dir=sp_tmp)

            bad_upd = doc_ctrl.update_spreadsheet(
                path=str(csv_p),
                append_rows='["Chair", "Office", {broken',
                sum_column="Cost",
            )
            self.assertFalse(bad_upd["success"])
            self.assertIn("Malformed JSON rows", bad_upd["error"])

            ok_csv_upd = doc_ctrl.update_spreadsheet(
                path=str(csv_p),
                append_rows="Widget, Hardware, 15",
                sum_column="Cost",
            )
            self.assertTrue(ok_csv_upd["success"])
            self.assertEqual(ok_csv_upd["totals"]["Cost"], 1215.0)
            csv_text = csv_p.read_text(encoding="utf-8")
            self.assertIn("Widget,Hardware,15", csv_text)

        # 4. build_stable_tier(domain="files") excludes bash/edit_file while keeping folder/rename/move,
        #    and packages clearly distinguishes download_package vs install_package
        builder = HermesPromptBuilder()
        files_tier = builder.build_stable_tier(domain="files")
        for forbidden in ("<function=bash>", "<function=edit_file>"):
            self.assertNotIn(forbidden, files_tier)
        for kept in ("<function=create_folder>", "<function=rename_file>", "<function=move_file>"):
            self.assertIn(kept, files_tier)
        for dom_with_bash in ("code", "git", "general"):
            self.assertIn("<function=bash>", builder.build_stable_tier(domain=dom_with_bash))

        pkg_tier = builder.build_stable_tier(domain="packages")
        self.assertIn("download_package(package, dest_dir)", pkg_tier)
        self.assertIn("install_package(package, ecosystem)", pkg_tier)
        self.assertIn("<parameter=package>httpx</parameter>", pkg_tier)
        self.assertIn("<parameter=dest_dir>/tmp/pkgs</parameter>", pkg_tier)
        self.assertLess(len(pkg_tier.split()), 260)

    def test_spreadsheet_tolerant_numeric_quote_repair(self):
        from friday_harness import DocumentController

        with tempfile.TemporaryDirectory() as sp_tmp:
            csv_p = Path(sp_tmp) / "budget.csv"
            csv_p.write_text(
                "Item,Category,Cost\nLaptop,Hardware,1200\nMonitor,Hardware,300\n",
                encoding="utf-8",
            )
            doc_ctrl = DocumentController(default_docs_dir=sp_tmp)

            # Stray trailing quote after numeric cell (e.g. LFM3-Omni-2B typo: 250")
            repaired_upd = doc_ctrl.update_spreadsheet(
                path=str(csv_p),
                append_rows='["Chair", "Office", 250"]',
                sum_column="Cost",
                compute_totals=True,
            )
            self.assertTrue(repaired_upd["success"], repaired_upd)
            self.assertEqual(repaired_upd["totals"]["Cost"], 1750)
            disk_lines = csv_p.read_text(encoding="utf-8").strip().splitlines()
            self.assertIn("Chair,Office,250", disk_lines)
            self.assertEqual(disk_lines[-1], "Total,,1750")

            # Stray leading quote before numeric cell ("50)
            repaired_leading = doc_ctrl.update_spreadsheet(
                path=str(csv_p),
                append_rows='["Lamp", "Office", "50]',
                sum_column="Cost",
            )
            self.assertTrue(repaired_leading["success"], repaired_leading)
            self.assertEqual(repaired_leading["totals"]["Cost"], 1800)
            self.assertEqual(csv_p.read_text(encoding="utf-8").strip().splitlines()[-1], "Total,,1800")

            # Genuinely malformed JSON string still fails cleanly without corrupting CSV
            snapshot = csv_p.read_text(encoding="utf-8")
            bad_upd = doc_ctrl.update_spreadsheet(
                path=str(csv_p),
                append_rows='["Desk", "Office", {broken',
                sum_column="Cost",
            )
            self.assertFalse(bad_upd["success"])
            self.assertIn("Malformed JSON rows", bad_upd["error"])
            self.assertEqual(csv_p.read_text(encoding="utf-8"), snapshot)


if __name__ == "__main__":
    unittest.main()

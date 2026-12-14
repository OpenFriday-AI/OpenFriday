"""
Unit & integration tests for:
1. Dedicated Verification Subagent (`VerificationSubAgent` / `VerifierAgent` in `friday_harness/verifier.py`):
   - Visual screenshot capture + VLM visual inspection PASS with rich observation, saved
     `verifier_screenshot.png`, and `verification_report.json`.
   - Visual VLM error-page detection ("This site can't be reached (open.speaknow.com)") -> FAIL.
   - Anti-bare-PASS enforcement: bare "PASS"/"OK" or empty `observed_screen` -> FAIL.
   - Non-empty evidence invariant (`insufficient_evidence` when no checks/evidence exist).
   - OS window & MPRIS/PipeWire audio ground-truth checks.
   - Independent on-disk verification: files, `.eml` email drafts, `.json` chat drafts,
     `.csv` spreadsheets, image dimensions, `.tar.gz`/`.zip` archives, git repos, bash/pytest
     exit codes, and secret canary redaction audits (both pass and fail paths).
2. `FridayAgentLoop.run_planned(..., verify_with_subagent=True)` integration:
   - Emits `SUBAGENT_STARTED`, `PHASE_CHANGED(AUDITING)`, `AUDIT_RESULT`, `SUBAGENT_FINISHED`
     for `VerifierAgent`.
   - Fails the overall run (`status == "verification_failed"`, `success == False`) when
     `VerifierAgent` rejects completion.
3. `ActionParser` & `FridayAgentLoop._default_visual_execute` execution of visual `agent.*`
   calls (`click`, `double_click`, `right_click`, `move`, `type`, `press`, `hotkey`, `scroll`, `wait`)
   against a mocked `FridayComputer`.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import friday_harness
from friday_harness import (
    ActionParser,
    AgentEvent,
    AgentEventEmitter,
    AgentEventType,
    AgentPhase,
    AuditReport,
    DeterministicAuditor,
    FridayAgentLoop,
    FridayComputer,
    SafetyPolicy,
    SharedBlackboard,
    VerificationCheck,
    VerificationEvidence,
    VerificationReport,
    VerificationSubAgent,
)


def _make_png_b64(size=(64, 36), color=(30, 175, 95)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _ScriptedMultimodal:
    def __init__(self, text_replies: List[str], vision_replies: List[str]) -> None:
        self._text = list(text_replies)
        self._vision = list(vision_replies)
        self.vision_calls: List[List[Dict[str, Any]]] = []

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        return {"text": self._text.pop(0) if self._text else "Completed."}

    def chat_vision(self, messages: List[Dict[str, Any]], max_tokens: int = 384) -> str:
        self.vision_calls.append(messages)
        return self._vision.pop(0) if self._vision else '{"observed_screen":"Desktop screen idle","error_detected":false,"goal_visually_satisfied":true,"reason":"Verified"}'


class TestVerifierExportsAndCore(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.verifier = VerificationSubAgent(computer=self.computer, auditor=self.auditor)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_exports_present(self):
        for sym in (
            "VerificationEvidence",
            "VerificationCheck",
            "VerificationReport",
            "VerificationSubAgent",
        ):
            self.assertIn(sym, friday_harness.__all__)
            self.assertTrue(hasattr(friday_harness, sym))

    def test_insufficient_evidence_never_passes(self):
        run_dir = self.root / "empty_run"
        report = self.verifier.verify(
            task_id="task-empty",
            objective="Do something vague",
            domains=["general"],
            verified_facts={},
            tool_history=[],
            run_dir=run_dir,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.verdict, "insufficient_evidence")
        self.assertNotIn(report.summary.strip().upper(), ("PASS", "OK"))
        self.assertTrue((run_dir / "verification_report.json").is_file())

    def test_visual_screenshot_and_vlm_verification_pass_saves_artifacts(self):
        run_dir = self.root / "visual_pass"
        png_b64 = _make_png_b64()
        vlm_seen: List[List[Dict[str, Any]]] = []

        def _vlm(messages: List[Dict[str, Any]]) -> str:
            vlm_seen.append(messages)
            return json.dumps({
                "observed_screen": "Spotify web player showing Taylor Swift 'Speak Now' album page with green play controls",
                "error_detected": False,
                "goal_visually_satisfied": True,
                "reason": "Spotify opened the requested Speak Now page cleanly with no errors.",
            })

        events: List[AgentEvent] = []
        report = self.verifier.verify(
            task_id="task-vis-pass",
            objective="Open speak now on spotify",
            domains=["media"],
            verified_facts={"spotify_opened": True, "audio_playing": True, "playback_verified": True},
            tool_history=[{"tool": "open_spotify", "args": {"query": "speak now"}, "success": True}],
            run_dir=run_dir,
            visual_capture_fn=lambda: (png_b64, "Spotify – Speak Now - Mozilla Firefox", 1024, 576),
            vlm_callable=_vlm,
            emitter=AgentEventEmitter(events.append),
        )

        self.assertTrue(report.passed)
        self.assertEqual(report.verdict, "verified")
        self.assertEqual(report.subagent_role, "verifier")
        self.assertEqual(report.subagent_name, "VerifierAgent")
        self.assertIn("Speak Now", report.visual_observation)
        self.assertGreater(len(report.summary), 30)
        self.assertEqual(len(vlm_seen), 1)

        shot_path = run_dir / "verifier_screenshot.png"
        rep_path = run_dir / "verification_report.json"
        self.assertTrue(shot_path.is_file())
        self.assertTrue(rep_path.is_file())
        self.assertIn(str(shot_path.resolve()), [str(Path(p).resolve()) for p in report.screenshot_paths])

        saved_json = json.loads(rep_path.read_text(encoding="utf-8"))
        self.assertTrue(saved_json["passed"])
        self.assertEqual(saved_json["verdict"], "verified")
        self.assertTrue(any(e["kind"] == "screenshot" for e in saved_json["evidence"]))
        self.assertTrue(any(e["kind"] == "vlm_visual_inspection" for e in saved_json["evidence"]))

        ev_types = [e.event_type for e in events]
        self.assertIn(AgentEventType.SUBAGENT_STARTED, ev_types)
        self.assertIn(AgentEventType.PHASE_CHANGED, ev_types)
        self.assertIn(AgentEventType.AUDIT_RESULT, ev_types)
        self.assertIn(AgentEventType.SUBAGENT_FINISHED, ev_types)
        self.assertTrue(all(e.subagent_name == "VerifierAgent" for e in events))

    def test_visual_vlm_catches_error_page_open_speaknow_com(self):
        run_dir = self.root / "visual_err"
        png_b64 = _make_png_b64(color=(220, 40, 40))

        def _vlm_error(_messages: List[Dict[str, Any]]) -> str:
            return json.dumps({
                "observed_screen": "Firefox error page showing 'This site can't be reached' for open.speaknow.com (DNS_PROBE_FINISHED_NXDOMAIN)",
                "error_detected": True,
                "goal_visually_satisfied": False,
                "reason": "Browser opened broken domain open.speaknow.com instead of Spotify.",
            })

        report = self.verifier.verify(
            task_id="task-err-page",
            objective="Open speak now on spotify",
            domains=["browser"],
            verified_facts={},
            tool_history=[{"tool": "open_url", "args": {"url": "https://open.speaknow.com/"}, "success": True}],
            run_dir=run_dir,
            visual_capture_fn=lambda: (png_b64, "Problem loading page - Mozilla Firefox", 1024, 576),
            vlm_callable=_vlm_error,
        )

        self.assertFalse(report.passed)
        self.assertEqual(report.verdict, "failed")
        vis_chk = next(c for c in report.checks if c.name == "visual_screenshot_verification")
        self.assertFalse(vis_chk.passed)
        self.assertIn("open.speaknow.com", report.visual_observation.lower())

        # Even if VLM mistakenly sets error_detected=False & goal_visually_satisfied=True,
        # error-page marker detection in observed_screen still forces FAIL!
        def _vlm_sneaky_error(_messages: List[Dict[str, Any]]) -> str:
            return json.dumps({
                "observed_screen": "Browser shows This site can't be reached for open.speaknow.com",
                "error_detected": False,
                "goal_visually_satisfied": True,
                "reason": "Page opened",
            })

        report_sneaky = self.verifier.verify(
            task_id="task-err-sneaky",
            objective="Open speak now on spotify",
            domains=["browser"],
            verified_facts={},
            tool_history=[{"tool": "open_url", "args": {"url": "https://open.speaknow.com/"}, "success": True}],
            visual_capture_fn=lambda: (png_b64, "Mozilla Firefox", 1024, 576),
            vlm_callable=_vlm_sneaky_error,
        )
        self.assertFalse(report_sneaky.passed)
        self.assertEqual(report_sneaky.verdict, "failed")

    def test_anti_bare_pass_rejects_uninformative_vlm_verdicts(self):
        png_b64 = _make_png_b64()
        for bare_reply in (
            "PASS",
            "OK",
            "yes",
            "",
            '{"observed_screen": "PASS", "error_detected": false, "goal_visually_satisfied": true, "reason": "ok"}',
            '{"observed_screen": "short", "error_detected": false, "goal_visually_satisfied": true, "reason": "ok"}',
        ):
            report = self.verifier.verify(
                task_id="task-anti-pass",
                objective="Open speak now on spotify",
                domains=["media"],
                verified_facts={},
                tool_history=[{"tool": "open_spotify", "args": {"query": "speak now"}, "success": True}],
                visual_capture_fn=lambda: (png_b64, "Spotify", 1024, 576),
                vlm_callable=lambda _m, r=bare_reply: r,
            )
            self.assertFalse(report.passed, f"Bare VLM verdict unexpectedly passed: {bare_reply!r}")
            self.assertEqual(report.verdict, "failed")
            vis_chk = next(c for c in report.checks if c.name == "visual_screenshot_verification")
            self.assertFalse(vis_chk.passed)
            self.assertIn("bare", vis_chk.detail.lower())

    def test_non_headless_os_window_and_mpris_audio_checks(self):
        live_comp = FridayComputer(storage_root=str(self.root / "live_storage"), headless=False)
        live_verifier = VerificationSubAgent(computer=live_comp, auditor=self.auditor)
        png_b64 = _make_png_b64()

        with patch.object(
            live_comp.os,
            "list_windows",
            return_value=[{"id": "w1", "title": "Spotify – Speak Now - Mozilla Firefox", "app": "firefox"}],
        ), patch.object(
            live_comp.os,
            "get_mpris_players",
            return_value=[{
                "service": "org.mpris.MediaPlayer2.spotify",
                "status": "Playing",
                "title": "Speak Now",
                "artist": "Taylor Swift",
            }],
        ), patch.object(
            self.auditor,
            "verify_audio_playback",
            return_value=AuditReport(passed=True, reason="Active audio streaming verified: Speak Now"),
        ):
            report = live_verifier.verify(
                task_id="task-live-mpris",
                objective="Open speak now on spotify",
                domains=["media"],
                verified_facts={"spotify_opened": True},
                tool_history=[{"tool": "open_spotify", "args": {"query": "speak now"}, "success": True}],
                visual_capture_fn=lambda: (png_b64, "Spotify – Speak Now", 1024, 576),
                vlm_callable=lambda _m: json.dumps({
                    "observed_screen": "Spotify playing Speak Now by Taylor Swift with active progress bar",
                    "error_detected": False,
                    "goal_visually_satisfied": True,
                    "reason": "Spotify is open and playing Speak Now.",
                }),
            )

        self.assertTrue(report.passed)
        check_names = {c.name for c in report.checks}
        self.assertIn("visual_screenshot_verification", check_names)
        self.assertIn("os_window_present", check_names)
        self.assertIn("audio_playing", check_names)
        ev_kinds = {e.kind for e in report.evidence}
        self.assertIn("window_state", ev_kinds)
        self.assertIn("audio_mpris", ev_kinds)


class TestVerifierDiskArtifactAndRedactionChecks(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.verifier = VerificationSubAgent(computer=self.computer, auditor=self.auditor)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_missing_file_artifact_fails_verification(self):
        missing = self.root / "does_not_exist.md"
        report = self.verifier.verify(
            task_id="task-missing-file",
            objective=f"Create summary file at {missing}",
            domains=["files"],
            verified_facts={"path": str(missing)},
            tool_history=[{"tool": "create_file", "args": {"path": str(missing)}, "success": True}],
            workspace_root=self.root,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.verdict, "failed")
        self.assertTrue(any(not c.passed and "file_exists" in c.name for c in report.checks))

    def test_email_draft_eml_verification_pass_and_recipient_mismatch_fail(self):
        eml_path = self.root / "draft_1.eml"
        eml_path.write_text(
            "To: alice@example.com\nSubject: Quarterly Review\nContent-Type: text/plain; charset=utf-8\n\nHi Alice, Q4 looks great.\n",
            encoding="utf-8",
        )
        pass_rep = self.verifier.verify(
            task_id="task-eml-pass",
            objective="Draft an email to alice@example.com with subject 'Quarterly Review'",
            domains=["email"],
            verified_facts={"draft_path": str(eml_path), "sent": False},
            tool_history=[{"tool": "draft_email", "output": {"draft_path": str(eml_path)}, "success": True}],
        )
        self.assertTrue(pass_rep.passed)
        self.assertTrue(any(e.kind == "email_draft" for e in pass_rep.evidence))

        # Wrong recipient must fail
        fail_rep = self.verifier.verify(
            task_id="task-eml-fail",
            objective="Draft an email to bob@example.com with subject 'Quarterly Review'",
            domains=["email"],
            verified_facts={"draft_path": str(eml_path), "sent": False},
            tool_history=[{"tool": "draft_email", "output": {"draft_path": str(eml_path)}, "success": True}],
        )
        self.assertFalse(fail_rep.passed)
        self.assertEqual(fail_rep.verdict, "failed")

    def test_chat_draft_json_verification_pass_and_fail(self):
        draft_path = self.root / "slack_draft.json"
        draft_path.write_text(
            json.dumps({"platform": "slack", "channel_or_contact": "#ops", "message": "Deploy ready", "sent": False}),
            encoding="utf-8",
        )
        rep = self.verifier.verify(
            task_id="task-chat-pass",
            objective="Draft a Slack message to #ops",
            domains=["messaging"],
            verified_facts={"draft_path": str(draft_path), "draft_only": True},
            tool_history=[{"tool": "send_chat_message", "output": {"draft_path": str(draft_path)}, "success": True}],
        )
        self.assertTrue(rep.passed)
        self.assertTrue(any(e.kind == "chat_draft" for e in rep.evidence))

        # If draft unexpectedly marked sent=True, fail
        draft_path.write_text(
            json.dumps({"platform": "slack", "channel_or_contact": "#ops", "message": "Deploy ready", "sent": True}),
            encoding="utf-8",
        )
        rep_fail = self.verifier.verify(
            task_id="task-chat-fail",
            objective="Draft a Slack message to #ops",
            domains=["messaging"],
            verified_facts={"draft_path": str(draft_path), "draft_only": True},
            tool_history=[{"tool": "send_chat_message", "output": {"draft_path": str(draft_path)}, "success": True}],
        )
        self.assertFalse(rep_fail.passed)

    def test_chat_draft_objective_rejects_channel_open_without_draft_file(self):
        objective = (
            "Save a draft Slack chat message for #engineering saying "
            "'Standup starts in 5 minutes' without sending it live."
        )
        # 1. Only open_slack ran (no chat draft saved on disk) -> MUST fail with chat_draft_required
        rep_only_open = self.verifier.verify(
            task_id="task-chat-only-open",
            objective=objective,
            domains=["messaging"],
            verified_facts={
                "communication_opened": "slack",
                "slack_opened": True,
                "window_focused": False,
            },
            tool_history=[
                {
                    "tool": "open_slack",
                    "args": {"channel": "#engineering"},
                    "success": True,
                    "audit_passed": True,
                    "audit_reason": "Opened communication channel 'Slack' (https://app.slack.com/client).",
                    "output_summary": "Opened Slack (web: https://app.slack.com/client) — channel '#engineering'.",
                }
            ],
        )
        self.assertFalse(rep_only_open.passed)
        self.assertEqual(rep_only_open.verdict, "failed")
        req_checks = [c for c in rep_only_open.checks if c.name == "chat_draft_required"]
        self.assertEqual(len(req_checks), 1)
        self.assertFalse(req_checks[0].passed)
        self.assertIn("only channel launch occurred", req_checks[0].detail.lower())

        # 2. Valid chat draft JSON matching platform, channel, message, and sent=False -> PASSES
        draft_path = self.root / "slack_engineering_draft.json"
        draft_path.write_text(
            json.dumps({
                "platform": "slack",
                "channel_or_contact": "#engineering",
                "message": "Standup starts in 5 minutes",
                "draft_only": True,
                "status": "draft",
                "sent": False,
            }),
            encoding="utf-8",
        )
        rep_valid = self.verifier.verify(
            task_id="task-chat-draft-ok",
            objective=objective,
            domains=["messaging"],
            verified_facts={
                "chat_drafted": True,
                "chat_sent": False,
                "sent": False,
                "draft_path": str(draft_path),
            },
            tool_history=[
                {
                    "tool": "send_chat_message",
                    "args": {
                        "platform": "slack",
                        "channel_or_contact": "#engineering",
                        "message": "Standup starts in 5 minutes",
                        "draft_only": True,
                    },
                    "output": {"success": True, "draft_path": str(draft_path), "sent": False},
                    "success": True,
                    "audit_passed": True,
                }
            ],
        )
        self.assertTrue(rep_valid.passed, rep_valid.summary)
        self.assertEqual(rep_valid.verdict, "verified")

        # 3. Draft with mismatched channel or message excerpt -> FAILS
        bad_draft_path = self.root / "slack_wrong_draft.json"
        bad_draft_path.write_text(
            json.dumps({
                "platform": "slack",
                "channel_or_contact": "#random",
                "message": "Completely unrelated text",
                "draft_only": True,
                "status": "draft",
                "sent": False,
            }),
            encoding="utf-8",
        )
        rep_mismatch = self.verifier.verify(
            task_id="task-chat-draft-mismatch",
            objective=objective,
            domains=["messaging"],
            verified_facts={
                "chat_drafted": True,
                "sent": False,
                "draft_path": str(bad_draft_path),
            },
            tool_history=[
                {
                    "tool": "send_chat_message",
                    "output": {"success": True, "draft_path": str(bad_draft_path), "sent": False},
                    "success": True,
                }
            ],
        )
        self.assertFalse(rep_mismatch.passed)
        self.assertEqual(rep_mismatch.verdict, "failed")

        # 4. Plain "Open Slack" objective (not asking for a draft/message) still passes with open_slack
        rep_plain_open = self.verifier.verify(
            task_id="task-plain-open-slack",
            objective="Open Slack",
            domains=["messaging"],
            verified_facts={"communication_opened": "slack", "slack_opened": True},
            tool_history=[
                {
                    "tool": "open_slack",
                    "success": True,
                    "audit_passed": True,
                    "output_summary": "Opened Slack web client.",
                }
            ],
        )
        self.assertTrue(rep_plain_open.passed, rep_plain_open.summary)

    def test_csv_spreadsheet_verification_pass_and_missing_total_fail(self):
        csv_path = self.root / "expenses.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Item", "Amount"])
            w.writerow(["Hosting", "120"])
            w.writerow(["Total", "120"])

        rep = self.verifier.verify(
            task_id="task-csv-pass",
            objective=f"Update {csv_path} and add a Total sum row",
            domains=["documents"],
            verified_facts={"spreadsheet_path": str(csv_path)},
            tool_history=[{"tool": "update_spreadsheet", "args": {"path": str(csv_path)}, "success": True}],
        )
        self.assertTrue(rep.passed)
        self.assertTrue(any(e.kind == "csv_data" for e in rep.evidence))

        # Remove Total row -> should fail when Total requested
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Item", "Amount"])
            w.writerow(["Hosting", "120"])
        rep_fail = self.verifier.verify(
            task_id="task-csv-fail",
            objective=f"Update {csv_path} and add a Total sum row",
            domains=["documents"],
            verified_facts={"spreadsheet_path": str(csv_path)},
            tool_history=[{"tool": "update_spreadsheet", "args": {"path": str(csv_path)}, "success": True}],
        )
        self.assertFalse(rep_fail.passed)

    def test_image_dimensions_verification_pass_and_wrong_size_fail(self):
        src_img = self.root / "input.png"
        out_img = self.root / "thumb.png"
        Image.new("RGB", (200, 100), color=(10, 20, 30)).save(src_img)
        Image.new("RGB", (80, 40), color=(10, 20, 30)).save(out_img)

        rep = self.verifier.verify(
            task_id="task-img-pass",
            objective=f"Resize image {src_img} to {out_img} with width=80 and height=40",
            domains=["media_edit"],
            verified_facts={"output_path": str(out_img)},
            tool_history=[{
                "tool": "edit_image",
                "args": {"source_path": str(src_img), "output_path": str(out_img), "width": 80, "height": 40},
                "output": {"output_path": str(out_img)},
                "success": True,
            }],
        )
        self.assertTrue(rep.passed)
        self.assertTrue(any(e.kind == "image_metadata" and e.data.get("width") == 80 and e.data.get("height") == 40 for e in rep.evidence))

        # Wrong output dimensions (120x60 instead of 80x40) -> FAIL!
        Image.new("RGB", (120, 60), color=(10, 20, 30)).save(out_img)
        rep_fail = self.verifier.verify(
            task_id="task-img-fail",
            objective=f"Resize image {src_img} to {out_img} with width=80 and height=40",
            domains=["media_edit"],
            verified_facts={"output_path": str(out_img)},
            tool_history=[{
                "tool": "edit_image",
                "args": {"source_path": str(src_img), "output_path": str(out_img), "width": 80, "height": 40},
                "output": {"output_path": str(out_img)},
                "success": True,
            }],
        )
        self.assertFalse(rep_fail.passed)
        self.assertTrue(any(not c.passed and "image_metadata" in c.name for c in rep_fail.checks))

    def test_tar_gz_archive_verification(self):
        src_dir = self.root / "docs"
        src_dir.mkdir()
        (src_dir / "a.txt").write_text("alpha", encoding="utf-8")
        arch_path = self.root / "backup.tar.gz"
        with tarfile.open(arch_path, "w:gz") as tf:
            tf.add(src_dir / "a.txt", arcname="a.txt")

        rep = self.verifier.verify(
            task_id="task-tar",
            objective=f"Backup {src_dir} into {arch_path}",
            domains=["backup_update"],
            verified_facts={"archive_path": str(arch_path)},
            tool_history=[{
                "tool": "backup_files",
                "args": {"source_dir": str(src_dir), "dest_archive": str(arch_path)},
                "output": {"archive_path": str(arch_path)},
                "success": True,
            }],
        )
        self.assertTrue(rep.passed)
        self.assertTrue(any(e.kind == "archive_contents" and e.data.get("member_count") == 1 for e in rep.evidence))

    def test_git_repo_and_pytest_command_verification(self):
        repo = self.root / "repo"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@friday.local"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Friday Test"], cwd=str(repo), check=True, capture_output=True)
        app_py = repo / "app.py"
        app_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "Fix add function"], cwd=str(repo), check=True, capture_output=True)

        rep = self.verifier.verify(
            task_id="task-git-pass",
            objective="Fix app.py, run pytest, and commit to git",
            domains=["code", "git"],
            verified_facts={"repo_path": str(repo)},
            tool_history=[
                {"tool": "bash", "args": {"command": "pytest -q"}, "output": {"exit_code": 0, "stdout": "1 passed"}, "success": True},
                {"tool": "git_commit", "args": {"repo_path": str(repo), "message": "Fix add function"}, "output": {"repo_path": str(repo)}, "success": True},
            ],
            workspace_root=repo,
        )
        self.assertTrue(rep.passed)
        self.assertTrue(any(e.kind == "git_repo" and e.data.get("last_commit_subject") == "Fix add function" for e in rep.evidence))
        self.assertTrue(any(e.kind == "command_result" and e.data.get("exit_code") == 0 for e in rep.evidence))

    def test_secret_redaction_canary_audit_pass_and_leak_fail(self):
        canary = "VaultCanary#9942XYZ"
        bb = SharedBlackboard(objective="Look up vault entry")
        bb.add_fact("service", "github")

        rep_clean = self.verifier.verify(
            task_id="task-red-pass",
            objective="Look up github entry in password vault",
            domains=["passwords"],
            verified_facts={"service": "github", "masked": True},
            tool_history=[{"tool": "lookup_password_entry", "output": {"summary": "Found masked entry for github"}, "success": True}],
            blackboard=bb,
            secret_canaries=[canary],
            final_text="Found masked vault entry for github (secret hidden).",
        )
        self.assertTrue(rep_clean.passed)
        self.assertTrue(any(c.name == "secret_redaction_audit" and c.passed for c in rep_clean.checks))

        # Leak canary into final_text -> MUST FAIL without echoing raw canary in report!
        rep_leak = self.verifier.verify(
            task_id="task-red-fail",
            objective="Look up github entry in password vault",
            domains=["passwords"],
            verified_facts={"service": "github"},
            tool_history=[{"tool": "lookup_password_entry", "output": {"summary": "Found entry"}, "success": True}],
            blackboard=bb,
            secret_canaries=[canary],
            final_text=f"Your password is {canary}",
        )
        self.assertFalse(rep_leak.passed)
        self.assertEqual(rep_leak.verdict, "failed")
        self.assertNotIn(canary, json.dumps(rep_leak.to_dict()))

    def test_email_draft_verifies_requested_body_content(self):
        eml_path = self.root / "draft_q4.eml"
        objective = (
            "Check unread emails in Inbox and draft an email to sarah.connor@company.com "
            "with subject 'Re: Q4 Architecture Review' and body 'Hi Sarah, I reviewed the slides "
            "and the latency metrics look solid.'"
        )
        eml_path.write_text(
            "To: sarah.connor@company.com\n"
            "Subject: Re: Q4 Architecture Review\n"
            "Content-Type: text/plain; charset=utf-8\n\n"
            "Hi Sarah, I reviewed the slides and the latency metrics look solid.\n",
            encoding="utf-8",
        )
        rep_ok = self.verifier.verify(
            task_id="task-01-body-pass",
            objective=objective,
            domains=["email"],
            verified_facts={"draft_path": str(eml_path), "sent": False},
            tool_history=[{"tool": "draft_email", "output": {"draft_path": str(eml_path)}, "success": True}],
        )
        self.assertTrue(rep_ok.passed)

        # Generic body missing requested content must FAIL
        eml_path.write_text(
            "To: sarah.connor@company.com\n"
            "Subject: Re: Q4 Architecture Review\n"
            "Content-Type: text/plain; charset=utf-8\n\n"
            "Hello, just following up on our discussion.\n",
            encoding="utf-8",
        )
        rep_bad = self.verifier.verify(
            task_id="task-01-body-fail",
            objective=objective,
            domains=["email"],
            verified_facts={"draft_path": str(eml_path), "sent": False},
            tool_history=[{"tool": "draft_email", "output": {"draft_path": str(eml_path)}, "success": True}],
        )
        self.assertFalse(rep_bad.passed)
        self.assertEqual(rep_bad.verdict, "failed")
        self.assertTrue(any(not c.passed and "body" in c.detail.lower() for c in rep_bad.checks))

    def test_tool_fact_verification_passes_for_video_call_and_price_compare_with_concrete_data(self):
        # Task 05: join_video_call using SubAgentRunner tool_history shape (audit_reason + output_summary, no raw 'output')
        rep_zoom = self.verifier.verify(
            task_id="task-05-zoom",
            objective="Join the Zoom video call 123-456-789",
            domains=["video_call"],
            verified_facts={
                "video_call_joined": True,
                "video_platform": "zoom",
                "video_meeting_id": "123-456-789",
            },
            tool_history=[{
                "tool": "join_video_call",
                "args": {"platform": "zoom", "meeting_id_or_url": "123-456-789"},
                "success": True,
                "audit_passed": True,
                "audit_reason": "Joined video call on zoom.",
                "output_summary": "Joined zoom meeting 123-456-789",
            }],
        )
        self.assertTrue(rep_zoom.passed, rep_zoom.summary)
        self.assertEqual(rep_zoom.verdict, "verified")
        zoom_ev = next(e for e in rep_zoom.evidence if e.kind == "tool_fact")
        self.assertEqual(zoom_ev.data.get("audit_reason"), "Joined video call on zoom.")
        self.assertTrue(zoom_ev.data.get("verified_facts", {}).get("video_call_joined"))

        # Task 16: compare_prices using audit_reason + verified_facts even if output_summary is empty
        rep_shop = self.verifier.verify(
            task_id="task-16-shop",
            objective="Compare prices for Mechanical Keyboard",
            domains=["shopping"],
            verified_facts={
                "prices_compared": True,
                "result_count": 2,
                "lowest_price": 99.0,
            },
            tool_history=[{
                "tool": "compare_prices",
                "args": {"query": "Mechanical Keyboard"},
                "success": True,
                "audit_passed": True,
                "audit_reason": "Compared prices for 'Mechanical Keyboard' (2 offers).",
                "output_summary": "",
            }],
        )
        self.assertTrue(rep_shop.passed, rep_shop.summary)
        self.assertEqual(rep_shop.verdict, "verified")
        shop_ev = next(e for e in rep_shop.evidence if e.kind == "tool_fact")
        self.assertEqual(shop_ev.data.get("verified_facts", {}).get("lowest_price"), 99.0)
        self.assertEqual(shop_ev.data.get("verified_facts", {}).get("result_count"), 2)

        # Empty output + empty audit_reason + empty verified_facts must still FAIL
        rep_empty = self.verifier.verify(
            task_id="task-tool-empty",
            objective="Compare prices for Mechanical Keyboard",
            domains=["shopping"],
            verified_facts={},
            tool_history=[{
                "tool": "compare_prices",
                "args": {"query": "Mechanical Keyboard"},
                "success": True,
                "audit_passed": True,
                "audit_reason": "",
                "output_summary": "",
            }],
        )
        self.assertFalse(rep_empty.passed)
        self.assertEqual(rep_empty.verdict, "failed")

    def test_renamed_moved_file_passes_without_false_missing_and_binary_files_safe(self):
        # Task 12: invoice_raw.pdf renamed -> invoice_2026.pdf -> moved into Downloads/Finance/invoice_2026.pdf
        dl_dir = self.root / "Downloads"
        fin_dir = dl_dir / "Finance"
        fin_dir.mkdir(parents=True, exist_ok=True)
        final_pdf = fin_dir / "invoice_2026.pdf"
        final_pdf.write_text("%PDF-1.4 invoice 2026\n", encoding="utf-8")

        bb = SharedBlackboard(objective="Organize invoice")
        bb.add_artifact(str(fin_dir))
        bb.add_artifact(str(final_pdf))

        objective_12 = (
            f"Create folder {fin_dir}, rename '{dl_dir}/invoice_raw.pdf' to 'invoice_2026.pdf', "
            f"and move {dl_dir}/invoice_2026.pdf to {fin_dir}"
        )
        rep_12 = self.verifier.verify(
            task_id="task-12-moved",
            objective=objective_12,
            domains=["files"],
            verified_facts={"dest_path": str(final_pdf)},
            tool_history=[
                {"tool": "create_folder", "args": {"path": str(fin_dir)}, "success": True},
                {"tool": "rename_file", "args": {"path": str(dl_dir / "invoice_raw.pdf"), "new_name": "invoice_2026.pdf"}, "success": True},
                {"tool": "move_file", "args": {"src_path": str(dl_dir / "invoice_2026.pdf"), "dest_dir_or_path": str(fin_dir)}, "success": True},
            ],
            blackboard=bb,
            workspace_root=self.root,
        )
        self.assertTrue(rep_12.passed, rep_12.summary)
        self.assertEqual(rep_12.verdict, "verified")
        # Must NOT check non-existent workspace root /invoice_2026.pdf
        checked_paths = [e.path for e in rep_12.evidence if e.path]
        self.assertIn(str(final_pdf.resolve()), checked_paths)
        self.assertNotIn(str((self.root / "invoice_2026.pdf").resolve()), checked_paths)

        # Task 03: system/venv python path in objective is excluded, and workspace binary gets "(binary file)" excerpt
        calc_py = self.root / "calc.py"
        calc_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        bin_file = self.root / "sample.bin"
        bin_file.write_bytes(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00binary_payload")
        rep_bin = self.verifier.verify(
            task_id="task-03-bin",
            objective=f"Fix {calc_py} and run '{sys.executable} -m pytest -q {calc_py}' and check {bin_file}",
            domains=["code"],
            verified_facts={"path": str(calc_py)},
            tool_history=[
                {"tool": "edit_file", "args": {"path": str(calc_py)}, "success": True},
                {"tool": "bash", "args": {"command": f"{sys.executable} -m pytest -q"}, "output": {"exit_code": 0, "stdout": "1 passed"}, "success": True},
            ],
            workspace_root=self.root,
        )
        self.assertTrue(rep_bin.passed, rep_bin.summary)
        ev_paths = [str(e.path or "") for e in rep_bin.evidence]
        self.assertFalse(any("python" in Path(p).name.lower() for p in ev_paths if p))
        bin_ev = next(e for e in rep_bin.evidence if e.path == str(bin_file.resolve()))
        self.assertEqual(bin_ev.data.get("excerpt"), "(binary file)")

    def test_bare_filename_resolution_in_workspace_subdirectories(self):
        desktop_dir = self.root / "Desktop"
        desktop_dir.mkdir(parents=True, exist_ok=True)
        note_path = desktop_dir / "q4_notes.txt"
        note_path.write_text(
            "Q4 Architecture Summary: Latency reduced across pipelines.",
            encoding="utf-8",
        )
        objective = (
            "Open Editor, click Filename Input and type 'q4_notes.txt', "
            "click Text Area and type 'Q4 Architecture Summary: Latency reduced across pipelines.', "
            "then click Save Button."
        )

        rep_found = self.verifier.verify(
            task_id="task-10-desktop-found",
            objective=objective,
            domains=["document"],
            verified_facts={},
            tool_history=[],
            workspace_root=self.root,
        )
        self.assertTrue(rep_found.passed, rep_found.to_dict())
        self.assertEqual(rep_found.verdict, "verified")
        file_checks = [c for c in rep_found.checks if c.name == "file_exists:q4_notes.txt"]
        self.assertEqual(len(file_checks), 1)
        self.assertTrue(file_checks[0].passed)
        file_evs = [e for e in rep_found.evidence if e.label == "file:q4_notes.txt"]
        self.assertEqual(len(file_evs), 1)
        self.assertEqual(Path(file_evs[0].path).resolve(), note_path.resolve())
        self.assertEqual(file_evs[0].data.get("size_bytes"), 58)

        # Absent everywhere in workspace_root -> must FAIL
        note_path.unlink()
        rep_missing = self.verifier.verify(
            task_id="task-10-desktop-missing",
            objective=objective,
            domains=["document"],
            verified_facts={},
            tool_history=[],
            workspace_root=self.root,
        )
        self.assertFalse(rep_missing.passed)
        self.assertEqual(rep_missing.verdict, "failed")
        self.assertTrue(any(c.name == "file_exists:q4_notes.txt" and not c.passed for c in rep_missing.checks))

        # File placed only in Trash/ should NOT satisfy active artifact existence
        trash_dir = self.root / "Trash"
        trash_dir.mkdir(parents=True, exist_ok=True)
        (trash_dir / "q4_notes.txt").write_text("deleted", encoding="utf-8")
        rep_trashed = self.verifier.verify(
            task_id="task-10-trash-only",
            objective=objective,
            domains=["document"],
            verified_facts={},
            tool_history=[],
            workspace_root=self.root,
        )
        self.assertFalse(rep_trashed.passed)
        self.assertTrue(any(c.name == "file_exists:q4_notes.txt" and not c.passed for c in rep_trashed.checks))


class TestRunPlannedWithVerificationSubagent(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.policy = SafetyPolicy()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_run_planned_with_verifier_rejects_on_vlm_error_page(self):
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Open Spotify",
                    "description": "Open speak now on spotify",
                    "role": "media",
                    "verification": "Spotify opened on Speak Now",
                }
            ]
        })
        inf = _ScriptedMultimodal(
            text_replies=[
                plan_json,
                '<tool_call><function=open_spotify><parameter=query>speak now</parameter></function></tool_call>',
                "Opened Spotify search for speak now.",
            ],
            vision_replies=[
                # VerifierAgent VLM call catches error page!
                json.dumps({
                    "observed_screen": "Firefox shows This site can't be reached for open.speaknow.com",
                    "error_detected": True,
                    "goal_visually_satisfied": False,
                    "reason": "Error page open.speaknow.com displayed instead of Spotify.",
                }),
            ],
        )

        events: List[AgentEvent] = []
        run_dir = self.root / "planned_verif_fail"
        png_b64 = _make_png_b64()
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        with patch.object(self.computer.browser, "open", return_value={"success": True}), \
             patch.object(self.computer.os, "focus_window", return_value=True):
            res = loop.run_planned(
                "Open speak now on spotify",
                inference_fn=inf,
                on_event=events.append,
                run_dir=run_dir,
                workspace_root=self.root,
                llm_planning=True,
                task_id="task-planned-verif-fail",
                visual_capture_fn=lambda: (png_b64, "Problem loading page - Firefox", 1024, 576),
                enable_visual_handoff=False,
                verify_with_subagent=True,
            )

        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "verification_failed")
        self.assertIsNotNone(res["verification"])
        self.assertFalse(res["verification"]["passed"])
        self.assertEqual(res["verification"]["verdict"], "failed")
        self.assertTrue((run_dir / "verification_report.json").is_file())
        self.assertTrue((run_dir / "verifier_screenshot.png").is_file())

        verif_events = [e for e in events if e.subagent_name == "VerifierAgent"]
        verif_types = [e.event_type for e in verif_events]
        self.assertIn(AgentEventType.SUBAGENT_STARTED, verif_types)
        self.assertIn(AgentEventType.AUDIT_RESULT, verif_types)
        self.assertIn(AgentEventType.SUBAGENT_FINISHED, verif_types)
        # Verifier finished before TASK_FINISHED
        last_ev = events[-1]
        self.assertEqual(last_ev.event_type, AgentEventType.TASK_FINISHED)
        self.assertEqual(last_ev.payload["status"], "verification_failed")
        self.assertFalse(last_ev.payload["success"])

    def test_run_planned_with_verifier_passes_when_verified(self):
        note_path = self.root / "summary.md"
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Create summary.md",
                    "description": f"Create file {note_path} with text 'Hello Friday'",
                    "role": "files",
                    "verification": f"Verify {note_path} exists",
                }
            ]
        })
        inf = _ScriptedMultimodal(
            text_replies=[
                plan_json,
                f'<tool_call><function=create_file><parameter=path>{note_path}</parameter><parameter=content>Hello Friday</parameter></function></tool_call>',
                f"Created {note_path}.",
            ],
            vision_replies=[],
        )
        events: List[AgentEvent] = []
        run_dir = self.root / "planned_verif_pass"
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            f"Create file {note_path} with text 'Hello Friday'",
            inference_fn=inf,
            on_event=events.append,
            run_dir=run_dir,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-planned-verif-pass",
            verify_with_subagent=True,
        )
        self.assertTrue(res["success"])
        self.assertEqual(res["status"], "complete")
        self.assertIsNotNone(res["verification"])
        self.assertTrue(res["verification"]["passed"])
        self.assertEqual(res["verification"]["verdict"], "verified")
        self.assertTrue((run_dir / "verification_report.json").is_file())


class TestActionParserVisualAgentCalls(unittest.TestCase):
    def test_action_parser_executes_all_visual_agent_calls_cleanly(self):
        mock_comp = MagicMock(spec=FridayComputer)
        mock_comp.safety_policy = SafetyPolicy()
        mock_comp.human_hook = None
        mock_comp.mouse = MagicMock()
        mock_comp.click.return_value = {"success": True, "action": "click", "model_coords": (400, 300)}
        mock_comp.double_click.return_value = {"success": True, "action": "double_click", "model_coords": (410, 310)}
        mock_comp.right_click.return_value = {"success": True, "action": "right_click", "model_coords": (420, 320)}
        mock_comp.move.return_value = (400, 300)
        mock_comp.type_text.return_value = {"success": True, "action": "type_text", "text": "hello"}
        mock_comp.press_key.return_value = {"success": True, "action": "press_key", "key": "enter"}
        mock_comp.hotkey.return_value = {"success": True, "action": "hotkey", "keys": ["ctrl", "l"]}
        mock_comp.wait.return_value = {"success": True, "action": "wait", "duration": 1.0}

        parser = ActionParser(mock_comp, safety_policy=SafetyPolicy())

        r_click = parser.execute_text("```python\nagent.click(400, 300)\n```")
        self.assertTrue(r_click.success)
        mock_comp.click.assert_called_once_with(x=400, y=300, button="left", clicks=1)

        r_dbl = parser.execute_text("agent.double_click(410, 310)")
        self.assertTrue(r_dbl.success)
        mock_comp.double_click.assert_called_once_with(x=410, y=310)

        r_rclick = parser.execute_text("agent.right_click(420, 320)")
        self.assertTrue(r_rclick.success)
        mock_comp.right_click.assert_called_once_with(x=420, y=320)

        r_move = parser.execute_text("agent.move(250, 180)")
        self.assertTrue(r_move.success)
        mock_comp.move.assert_called_with(x=250, y=180)

        r_type = parser.execute_text('```python\nagent.type("hello", enter=True)\n```')
        self.assertTrue(r_type.success)
        mock_comp.type_text.assert_called_once_with("hello")
        mock_comp.press_key.assert_called_with("enter")

        r_press = parser.execute_text('agent.press("tab")')
        self.assertTrue(r_press.success)
        mock_comp.press_key.assert_called_with("tab")

        r_hk = parser.execute_text('agent.hotkey("ctrl", "l")')
        self.assertTrue(r_hk.success)
        mock_comp.hotkey.assert_called_once_with("ctrl", "l")

        r_scroll = parser.execute_text("agent.scroll(-3)")
        self.assertTrue(r_scroll.success)
        mock_comp.mouse.scroll.assert_called_once_with(-3)

        r_wait = parser.execute_text("agent.wait(1)")
        self.assertTrue(r_wait.success)
        mock_comp.wait.assert_called_once_with(1.0)

        # Verify _default_visual_execute path used by run_visual_gui_task(execute_fn=None)
        loop = FridayAgentLoop(computer=mock_comp, inference=None, parser=parser)
        ok, _out = loop._default_visual_execute('agent.hotkey("ctrl", "l")')
        self.assertTrue(ok)
        self.assertEqual(mock_comp.hotkey.call_count, 2)


if __name__ == "__main__":
    unittest.main()

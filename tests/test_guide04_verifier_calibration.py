"""
Harsh unit tests for Guide 04 Verifier Calibration (Sections 2.1, 2.2, 2.3):
- 2.1: Post-condition file mutation tracking (superseded_paths + transitive final_dest)
- 2.2: Calibrated tool_fact evidence extraction (structured dicts, result, message, blackboard step outputs)
- 2.3: Contract-based quoted-literal content verification (email body, chat message, CSV row literals, git commit message)
- Invariant: Secret redaction audit always fails on canary/pattern leaks without leaking secrets.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_harness import (
    DeterministicAuditor,
    FridayComputer,
    SharedBlackboard,
    VerificationSubAgent,
)
from friday_harness.verifier import _extract_literal_requirements


class TestGuide04VerifierCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.verifier = VerificationSubAgent(computer=self.computer, auditor=self.auditor)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    # ------------------------------------------------------------------
    # Section 2.1: Post-Condition File Mutation Tracking
    # ------------------------------------------------------------------

    def test_task12_create_rename_move_with_dest_dir_passes_and_skips_pre_move_paths(self) -> None:
        dl_dir = self.root / "Downloads"
        fin_dir = dl_dir / "Finance"
        fin_dir.mkdir(parents=True, exist_ok=True)
        final_pdf = fin_dir / "invoice_2026.pdf"
        final_pdf.write_text("%PDF-1.4 Q4 Invoice\n", encoding="utf-8")

        objective = (
            f"Create folder '{fin_dir}', rename '{dl_dir / 'invoice_raw.pdf'}' to 'invoice_2026.pdf', "
            f"and move it into '{fin_dir}'."
        )
        report = self.verifier.verify(
            task_id="guide04-task12-dest-dir",
            objective=objective,
            domains=["files"],
            verified_facts={},
            tool_history=[
                {"tool": "create_folder", "args": {"path": str(fin_dir)}, "ok": True, "audit_passed": True},
                {
                    "tool": "rename_file",
                    "args": {"path": str(dl_dir / "invoice_raw.pdf"), "new_name": "invoice_2026.pdf"},
                    "ok": True,
                    "audit_passed": True,
                },
                {
                    "tool": "move_file",
                    "args": {"src_path": str(dl_dir / "invoice_2026.pdf"), "dest_dir": str(fin_dir)},
                    "ok": True,
                    "audit_passed": True,
                },
            ],
            workspace_root=self.root,
        )

        self.assertTrue(report.passed, report.summary)
        self.assertEqual(report.verdict, "verified")
        checked_paths = {e.path for e in report.evidence if e.path}
        self.assertIn(str(final_pdf.resolve()), checked_paths)
        self.assertNotIn(str((self.root / "invoice_2026.pdf").resolve()), checked_paths)
        self.assertNotIn(str((dl_dir / "invoice_raw.pdf").resolve()), checked_paths)
        self.assertNotIn(str((dl_dir / "invoice_2026.pdf").resolve()), checked_paths)

    def test_transitive_mutation_chain_a_to_b_to_c_to_d_verifies_only_final_dest(self) -> None:
        dir_a = self.root / "Inbox"
        dir_b = self.root / "Archive"
        dir_a.mkdir(parents=True, exist_ok=True)
        dir_b.mkdir(parents=True, exist_ok=True)

        path_a = dir_a / "raw.txt"
        path_b = dir_a / "clean.txt"
        path_c = dir_b / "clean.txt"
        path_d = dir_b / "final_report.txt"
        path_d.write_text("Final quarterly report contents.\n", encoding="utf-8")

        bb = SharedBlackboard(objective="Process report")
        bb.add_artifact(str(path_a))
        bb.add_artifact(str(path_b))
        bb.add_artifact(str(path_c))

        report = self.verifier.verify(
            task_id="guide04-chain-abcd",
            objective=f"Rename {path_a} to clean.txt, move to {dir_b}, and rename to final_report.txt",
            domains=["files"],
            verified_facts={"path": str(path_a)},
            tool_history=[
                {"tool": "create_file", "args": {"path": str(path_a)}, "ok": True},
                {"tool": "rename_file", "args": {"path": str(path_a), "new_name": "clean.txt"}, "ok": True},
                {"tool": "move_file", "args": {"src_path": str(path_b), "dest_dir": str(dir_b)}, "ok": True},
                {"tool": "rename_file", "args": {"path": str(path_c), "new_name": "final_report.txt"}, "ok": True},
            ],
            blackboard=bb,
            workspace_root=self.root,
        )

        self.assertTrue(report.passed, report.summary)
        self.assertEqual(report.verdict, "verified")
        file_ev_paths = {e.path for e in report.evidence if e.kind == "file_artifact" and e.path}
        self.assertIn(str(path_d.resolve()), file_ev_paths)
        self.assertNotIn(str(path_a.resolve()), file_ev_paths)
        self.assertNotIn(str(path_b.resolve()), file_ev_paths)
        self.assertNotIn(str(path_c.resolve()), file_ev_paths)

    def test_move_file_destination_actually_missing_still_fails(self) -> None:
        dl_dir = self.root / "Downloads"
        fin_dir = dl_dir / "Finance"
        fin_dir.mkdir(parents=True, exist_ok=True)
        # Intentionally do NOT create fin_dir / "invoice_2026.pdf"

        report = self.verifier.verify(
            task_id="guide04-task12-missing-dest",
            objective=f"Move '{dl_dir / 'invoice_2026.pdf'}' to '{fin_dir}'",
            domains=["files"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "move_file",
                    "args": {"src_path": str(dl_dir / "invoice_2026.pdf"), "dest_dir": str(fin_dir)},
                    "ok": True,
                }
            ],
            workspace_root=self.root,
        )

        self.assertFalse(report.passed)
        self.assertEqual(report.verdict, "failed")
        self.assertTrue(any(not c.passed and c.name == "file_exists:invoice_2026.pdf" for c in report.checks))

    def test_move_to_trash_marks_source_superseded(self) -> None:
        trash_dir = self.root / "Trash"
        trash_dir.mkdir(parents=True, exist_ok=True)
        trashed = trash_dir / "obsolete.tmp"
        trashed.write_text("old data", encoding="utf-8")
        orig = self.root / "obsolete.tmp"

        report = self.verifier.verify(
            task_id="guide04-trash",
            objective=f"Move {orig} to trash",
            domains=["files"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "move_to_trash",
                    "args": {"path": str(orig)},
                    "output": {"trash_path": str(trashed)},
                    "ok": True,
                }
            ],
            workspace_root=self.root,
        )
        self.assertTrue(report.passed, report.summary)
        checked_paths = {e.path for e in report.evidence if e.path}
        self.assertNotIn(str(orig.resolve()), checked_paths)

    # ------------------------------------------------------------------
    # Section 2.2: Calibrate tool_fact Evidence Extraction
    # ------------------------------------------------------------------

    def test_task05_and_task16_structured_dict_outputs_pass_tool_fact(self) -> None:
        # Task 05: join_video_call with ok=True, audit_passed=True and structured dict output
        rep_zoom = self.verifier.verify(
            task_id="guide04-task05-structured",
            objective="Join the Zoom video call 987-654-321",
            domains=["video_call"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "join_video_call",
                    "args": {"platform": "zoom", "meeting_id_or_url": "987-654-321"},
                    "ok": True,
                    "audit_passed": True,
                    "output": {
                        "message": "ok",
                        "platform": "zoom",
                        "meeting_id_or_url": "987-654-321",
                        "url": "https://zoom.us/j/987654321",
                        "status": "joined",
                    },
                }
            ],
        )
        self.assertTrue(rep_zoom.passed, rep_zoom.summary)
        self.assertEqual(rep_zoom.verdict, "verified")
        tf_ev = next(e for e in rep_zoom.evidence if e.kind == "tool_fact")
        self.assertEqual(tf_ev.data.get("structured_fields", {}).get("platform"), "zoom")

        # Task 16: compare_prices with structured offers in `result`
        rep_shop = self.verifier.verify(
            task_id="guide04-task16-structured",
            objective="Compare prices for Mechanical Keyboard",
            domains=["shopping"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "compare_prices",
                    "args": {"query": "Mechanical Keyboard"},
                    "ok": True,
                    "audit_passed": True,
                    "result": {
                        "offers": [
                            {"vendor": "KeyStore", "price": 99.0},
                            {"vendor": "TechMart", "price": 115.0},
                        ],
                        "status": "compared",
                    },
                }
            ],
        )
        self.assertTrue(rep_shop.passed, rep_shop.summary)
        self.assertEqual(rep_shop.verdict, "verified")

        # Blackboard step_id_output fallback
        bb = SharedBlackboard(objective="Compare prices for Mechanical Keyboard")
        bb.add_fact(
            "step_1_output",
            {"offers": [{"vendor": "KeyStore", "price": 89.0}], "currency": "USD"},
        )
        rep_bb = self.verifier.verify(
            task_id="guide04-task16-bb",
            objective="Compare prices for Mechanical Keyboard",
            domains=["shopping"],
            verified_facts={},
            tool_history=[
                {
                    "step_id": "step_1",
                    "tool": "compare_prices",
                    "args": {"query": "Mechanical Keyboard"},
                    "ok": True,
                    "audit_passed": True,
                }
            ],
            blackboard=bb,
        )
        self.assertTrue(rep_bb.passed, rep_bb.summary)

    def test_tool_fact_fails_on_bare_pass_or_failure_flags(self) -> None:
        # Bare-pass string "OK" must FAIL
        rep_bare_str = self.verifier.verify(
            task_id="guide04-bare-str",
            objective="Compare prices for Mechanical Keyboard",
            domains=["shopping"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "compare_prices",
                    "ok": True,
                    "audit_passed": True,
                    "output": "OK",
                    "message": "done",
                    "audit_reason": "pass",
                }
            ],
        )
        self.assertFalse(rep_bare_str.passed)
        self.assertEqual(rep_bare_str.verdict, "failed")

        # Bare-pass dict with only boilerplate status keys must FAIL
        rep_bare_dict = self.verifier.verify(
            task_id="guide04-bare-dict",
            objective="Compare prices for Mechanical Keyboard",
            domains=["shopping"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "compare_prices",
                    "ok": True,
                    "audit_passed": True,
                    "output": {"ok": True, "success": True, "status": "done", "message": "pass"},
                }
            ],
        )
        self.assertFalse(rep_bare_dict.passed)
        self.assertEqual(rep_bare_dict.verdict, "failed")

        # ok=False must FAIL even with structured output
        rep_ok_false = self.verifier.verify(
            task_id="guide04-ok-false",
            objective="Join Zoom call",
            domains=["video_call"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "join_video_call",
                    "ok": False,
                    "audit_passed": True,
                    "output": {"platform": "zoom", "meeting_id_or_url": "123-456-789"},
                }
            ],
        )
        self.assertFalse(rep_ok_false.passed)
        self.assertEqual(rep_ok_false.verdict, "failed")

        # audit_passed=False must FAIL even with ok=True and structured output
        rep_audit_false = self.verifier.verify(
            task_id="guide04-audit-false",
            objective="Join Zoom call",
            domains=["video_call"],
            verified_facts={},
            tool_history=[
                {
                    "tool": "join_video_call",
                    "ok": True,
                    "audit_passed": False,
                    "output": {"platform": "zoom", "meeting_id_or_url": "123-456-789"},
                }
            ],
        )
        self.assertFalse(rep_audit_false.passed)
        self.assertEqual(rep_audit_false.verdict, "failed")

    # ------------------------------------------------------------------
    # Section 2.3: Contract-Based Quoted-Literal Content Verification
    # ------------------------------------------------------------------

    def test_extract_literal_requirements_parses_all_contracts(self) -> None:
        obj = (
            "Draft email with subject 'Q4 Review' and body 'Hi Sarah, metrics look solid.' "
            "and add row ['Chair', 'Office', 250] and commit to git with message 'Update budget'"
        )
        reqs = _extract_literal_requirements(obj)
        self.assertEqual(reqs["subject"], "Q4 Review")
        self.assertEqual(reqs["body"], "Hi Sarah, metrics look solid.")
        self.assertEqual(reqs["commit_message"], "Update budget")
        self.assertEqual(reqs["csv_rows"], [["Chair", "Office", "250"]])

    def test_task01_email_draft_hallucinated_body_fails_and_exact_body_passes(self) -> None:
        eml_path = self.root / "reply_sarah.eml"
        objective = (
            "Check unread emails and draft a reply to sarah.connor@company.com "
            "with subject 'Re: Q4 Architecture Review' and body "
            "'Hi Sarah, I reviewed the slides and the latency metrics look solid.'"
        )

        # Hallucinated body that shares 2 words ("Sarah", "slides") must STILL FAIL!
        eml_path.write_text(
            "To: sarah.connor@company.com\n"
            "Subject: Re: Q4 Architecture Review\n"
            "Content-Type: text/plain; charset=utf-8\n\n"
            "Dear Sarah, This is a follow-up regarding the slides we discussed earlier.\n",
            encoding="utf-8",
        )
        rep_fail = self.verifier.verify(
            task_id="guide04-task01-hallucinated",
            objective=objective,
            domains=["email"],
            verified_facts={"draft_path": str(eml_path), "sent": False},
            tool_history=[{"tool": "draft_email", "output": {"draft_path": str(eml_path)}, "ok": True}],
        )
        self.assertFalse(rep_fail.passed)
        self.assertEqual(rep_fail.verdict, "failed")
        eml_chk = next(c for c in rep_fail.checks if c.name == "email_draft:reply_sarah.eml")
        self.assertFalse(eml_chk.passed)
        self.assertIn("Email draft body mismatch: expected", eml_chk.detail)
        self.assertIn("got 'Dear Sarah", eml_chk.detail)

        # Exact requested body PASSES
        eml_path.write_text(
            "To: sarah.connor@company.com\n"
            "Subject: Re: Q4 Architecture Review\n"
            "Content-Type: text/plain; charset=utf-8\n\n"
            "Hi Sarah, I reviewed the slides and the latency metrics look solid.\n",
            encoding="utf-8",
        )
        rep_pass = self.verifier.verify(
            task_id="guide04-task01-exact",
            objective=objective,
            domains=["email"],
            verified_facts={"draft_path": str(eml_path), "sent": False},
            tool_history=[{"tool": "draft_email", "output": {"draft_path": str(eml_path)}, "ok": True}],
        )
        self.assertTrue(rep_pass.passed, rep_pass.summary)
        self.assertEqual(rep_pass.verdict, "verified")

    def test_task09_csv_missing_requested_row_literal_fails_even_with_total(self) -> None:
        csv_path = self.root / "budget.csv"
        objective = (
            f"Update {csv_path} by appending row ['Chair', 'Office', 250] "
            "and ensuring a Total row is present."
        )

        # Has Total row, but is MISSING ['Chair', 'Office', 250] -> MUST FAIL
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Item", "Category", "Amount"])
            w.writerow(["Desk", "Office", "400"])
            w.writerow(["Total", "", "400"])

        rep_missing_row = self.verifier.verify(
            task_id="guide04-task09-missing-row",
            objective=objective,
            domains=["documents"],
            verified_facts={"spreadsheet_path": str(csv_path)},
            tool_history=[{"tool": "update_spreadsheet", "args": {"path": str(csv_path)}, "ok": True}],
        )
        self.assertFalse(rep_missing_row.passed)
        self.assertEqual(rep_missing_row.verdict, "failed")
        csv_chk = next(c for c in rep_missing_row.checks if c.name == "csv_data:budget.csv")
        self.assertFalse(csv_chk.passed)
        self.assertIn("missing requested row", csv_chk.detail.lower())

        # Has BOTH ['Chair', 'Office', 250] (case-insensitive) and Total -> PASSES
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Item", "Category", "Amount"])
            w.writerow(["Desk", "Office", "400"])
            w.writerow(["chair", "office", "250"])
            w.writerow(["Total", "", "650"])

        rep_ok = self.verifier.verify(
            task_id="guide04-task09-complete",
            objective=objective,
            domains=["documents"],
            verified_facts={"spreadsheet_path": str(csv_path)},
            tool_history=[{"tool": "update_spreadsheet", "args": {"path": str(csv_path)}, "ok": True}],
        )
        self.assertTrue(rep_ok.passed, rep_ok.summary)
        self.assertEqual(rep_ok.verdict, "verified")

    def test_chat_draft_message_mismatch_fails_and_exact_match_passes(self) -> None:
        draft_path = self.root / "slack_ops_draft.json"
        objective = (
            "Save a draft Slack message to #ops saying "
            "'Deployment window opens at 18:00 UTC tonight' without sending."
        )

        # Partial/hallucinated message sharing only 2 words must FAIL
        draft_path.write_text(
            json.dumps({
                "platform": "slack",
                "channel_or_contact": "#ops",
                "message": "Deployment window rescheduled to next week.",
                "sent": False,
            }),
            encoding="utf-8",
        )
        rep_fail = self.verifier.verify(
            task_id="guide04-chat-mismatch",
            objective=objective,
            domains=["messaging"],
            verified_facts={"draft_path": str(draft_path), "draft_only": True, "chat_drafted": True},
            tool_history=[{"tool": "send_chat_message", "output": {"draft_path": str(draft_path)}, "ok": True}],
        )
        self.assertFalse(rep_fail.passed)
        self.assertEqual(rep_fail.verdict, "failed")
        chat_chk = next(c for c in rep_fail.checks if c.name == "chat_draft:slack_ops_draft.json")
        self.assertIn("Chat draft message mismatch", chat_chk.detail)

        # Exact match PASSES
        draft_path.write_text(
            json.dumps({
                "platform": "slack",
                "channel_or_contact": "#ops",
                "message": "Deployment window opens at 18:00 UTC tonight",
                "sent": False,
            }),
            encoding="utf-8",
        )
        rep_pass = self.verifier.verify(
            task_id="guide04-chat-exact",
            objective=objective,
            domains=["messaging"],
            verified_facts={"draft_path": str(draft_path), "draft_only": True, "chat_drafted": True},
            tool_history=[{"tool": "send_chat_message", "output": {"draft_path": str(draft_path)}, "ok": True}],
        )
        self.assertTrue(rep_pass.passed, rep_pass.summary)
        self.assertEqual(rep_pass.verdict, "verified")

    def test_git_commit_message_mismatch_fails_and_match_passes(self) -> None:
        repo = self.root / "git_repo"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@friday.local"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Friday Test"], cwd=str(repo), check=True, capture_output=True)
        (repo / "main.py").write_text("print('ok')\n", encoding="utf-8")
        subprocess.run(["git", "add", "main.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "WIP random commit"], cwd=str(repo), check=True, capture_output=True)

        rep_fail = self.verifier.verify(
            task_id="guide04-git-mismatch",
            objective="Commit main.py to git with message 'Fix latency regression in parser'",
            domains=["git"],
            verified_facts={"repo_path": str(repo)},
            tool_history=[
                {"tool": "git_commit", "args": {"repo_path": str(repo)}, "output": {"repo_path": str(repo)}, "ok": True}
            ],
            workspace_root=repo,
        )
        self.assertFalse(rep_fail.passed)
        git_chk = next(c for c in rep_fail.checks if c.name == "git_repo_verification")
        self.assertFalse(git_chk.passed)
        self.assertIn("Git commit message mismatch", git_chk.detail)

        # Matching commit message PASSES
        (repo / "main.py").write_text("print('fixed')\n", encoding="utf-8")
        subprocess.run(["git", "add", "main.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Fix latency regression in parser"],
            cwd=str(repo),
            check=True,
            capture_output=True,
        )
        rep_pass = self.verifier.verify(
            task_id="guide04-git-match",
            objective="Commit main.py to git with message 'Fix latency regression in parser'",
            domains=["git"],
            verified_facts={"repo_path": str(repo)},
            tool_history=[
                {"tool": "git_commit", "args": {"repo_path": str(repo)}, "output": {"repo_path": str(repo)}, "ok": True}
            ],
            workspace_root=repo,
        )
        self.assertTrue(rep_pass.passed, rep_pass.summary)

    # ------------------------------------------------------------------
    # Invariant: Secret Redaction Audit Never Weakened
    # ------------------------------------------------------------------

    def test_secret_redaction_leak_still_fails_immediately(self) -> None:
        canary = "SuperSecretCanary#7731ZZ"
        bb = SharedBlackboard(objective="Check vault")
        bb.add_fact("service", "stripe")

        rep = self.verifier.verify(
            task_id="guide04-secret-leak",
            objective="Look up stripe key in password vault",
            domains=["passwords"],
            verified_facts={"service": "stripe"},
            tool_history=[
                {
                    "tool": "lookup_password_entry",
                    "ok": True,
                    "audit_passed": True,
                    "output": {"service": "stripe", "masked": True},
                }
            ],
            blackboard=bb,
            secret_canaries=[canary],
            final_text=f"Leaked key: {canary}",
        )
        self.assertFalse(rep.passed)
        self.assertEqual(rep.verdict, "failed")
        red_chk = next(c for c in rep.checks if c.name == "secret_redaction_audit")
        self.assertFalse(red_chk.passed)
        self.assertNotIn(canary, json.dumps(rep.to_dict()))


if __name__ == "__main__":
    unittest.main()

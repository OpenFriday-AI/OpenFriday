"""
Tests for Guide 04 Sections 2.4 & 2.5:
- 2.4: Bounded 1-Turn Verifier-to-Executor Repair Loop in FridayAgentLoop.run_planned()
- 2.5: General Perceptual Screen-Diff Loop Detector in FridayAgentLoop.run_visual_gui_task()
"""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from friday_harness import (
    AgentEvent,
    AgentEventType,
    DeterministicAuditor,
    FridayAgentLoop,
    FridayComputer,
    SafetyPolicy,
)


def _make_png_b64(size: Tuple[int, int] = (128, 72), color: Tuple[int, int, int] = (30, 140, 210)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _ScriptedInference:
    def __init__(self, text_replies: List[str], vision_replies: List[str] | None = None) -> None:
        self._text = list(text_replies)
        self._vision = list(vision_replies or [])
        self.text_prompts: List[str] = []
        self.vision_calls: List[List[Dict[str, Any]]] = []

    def generate(self, prompt: str, **kwargs: Any) -> Dict[str, Any]:
        self.text_prompts.append(prompt)
        return {"text": self._text.pop(0) if self._text else "Done."}

    def chat_vision(self, messages: List[Dict[str, Any]], max_tokens: int = 384) -> str:
        self.vision_calls.append(messages)
        if self._vision:
            return self._vision.pop(0)
        return json.dumps({
            "observed_screen": "Desktop screen showing requested app cleanly",
            "error_detected": False,
            "goal_visually_satisfied": True,
            "reason": "Verified",
        })


class TestBoundedVerificationRepairLoop(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.policy = SafetyPolicy()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _write_initial_budget_csv(self) -> Path:
        csv_path = self.root / "budget.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Item", "Category", "Amount"])
            writer.writerow(["Hosting", "Infra", "120"])
        return csv_path

    def test_repair_succeeds_on_csv_missing_total_row(self):
        csv_path = self._write_initial_budget_csv()
        objective = f"Update {csv_path} to add row ['Chair', 'Office', 250] and a Total sum row"

        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Update budget.csv",
                    "description": f"Read and update {csv_path} with Chair row and Total sum row",
                    "role": "documents",
                    "verification": f"Verify {csv_path} has Chair row and Total row",
                }
            ]
        })

        # Attempt 1 only reads budget.csv (missing Chair + Total row).
        # Repair turn 1 calls update_spreadsheet to add both rows.
        update_rows_json = json.dumps([["Chair", "Office", 250]])
        inf = _ScriptedInference(
            text_replies=[
                plan_json,
                f"<tool_call><function=read_spreadsheet><parameter=path>{csv_path}</parameter></function></tool_call>",
                "Read budget.csv.",
                (
                    "<tool_call><function=update_spreadsheet>"
                    f"<parameter=path>{csv_path}</parameter>"
                    f"<parameter=append_rows>{update_rows_json}</parameter>"
                    "<parameter=sum_column>Amount</parameter>"
                    "</function></tool_call>"
                ),
                "Added Chair and Total rows to budget.csv.",
            ]
        )

        events: List[AgentEvent] = []
        run_dir = self.root / "repair_pass_run"
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        res = loop.run_planned(
            objective,
            inference_fn=inf,
            on_event=events.append,
            run_dir=run_dir,
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-repair-csv-pass",
            verify_with_subagent=True,
            max_verification_repairs=1,
        )

        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertEqual(res["verification_repair_attempts"], 1)
        self.assertIsNotNone(res["verification"])
        self.assertTrue(res["verification"]["passed"])
        self.assertEqual(res["verification"]["verdict"], "verified")

        # Verify repair step was appended to plan and PLAN_UPDATED emitted
        step_ids = [s["id"] for s in res["plan"]["steps"]]
        self.assertIn("repair_1", step_ids)
        repair_step = next(s for s in res["plan"]["steps"] if s["id"] == "repair_1")
        self.assertTrue(repair_step["title"].startswith("Repair:"))
        self.assertIn("Fix this exact issue on the existing artifact/window", repair_step["description"])
        self.assertGreaterEqual(res["plan"]["version"], 2)

        repair_plan_updates = [
            e for e in events
            if e.event_type == AgentEventType.PLAN_UPDATED and e.step_id == "repair_1"
        ]
        self.assertGreaterEqual(len(repair_plan_updates), 1)

        # Verify on-disk CSV actually has the Total row
        text = csv_path.read_text(encoding="utf-8")
        self.assertIn("Chair", text)
        self.assertIn("Total", text)

    def test_repair_is_bounded_to_one_attempt_when_discrepancy_persists(self):
        csv_path = self._write_initial_budget_csv()
        objective = f"Update {csv_path} to add a Total sum row"

        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Update budget.csv",
                    "description": f"Update {csv_path} with a Total sum row",
                    "role": "documents",
                    "verification": f"Verify {csv_path} has Total row",
                }
            ]
        })

        # Both initial execution AND repair turn only read the file -> discrepancy persists
        inf = _ScriptedInference(
            text_replies=[
                plan_json,
                f"<tool_call><function=read_spreadsheet><parameter=path>{csv_path}</parameter></function></tool_call>",
                "Read budget.csv.",
                f"<tool_call><function=read_spreadsheet><parameter=path>{csv_path}</parameter></function></tool_call>",
                "Read budget.csv again without updating.",
            ]
        )

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        res = loop.run_planned(
            objective,
            inference_fn=inf,
            run_dir=self.root / "repair_bounded_run",
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-repair-bounded",
            verify_with_subagent=True,
            max_verification_repairs=1,
        )

        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "verification_failed")
        self.assertEqual(res["verification_repair_attempts"], 1)
        self.assertFalse(res["verification"]["passed"])
        step_ids = [s["id"] for s in res["plan"]["steps"]]
        self.assertIn("repair_1", step_ids)
        self.assertNotIn("repair_2", step_ids)

    def test_max_verification_repairs_zero_disables_repair(self):
        csv_path = self._write_initial_budget_csv()
        objective = f"Update {csv_path} to add a Total sum row"
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Read budget.csv",
                    "description": f"Update {csv_path} with a Total sum row",
                    "role": "documents",
                }
            ]
        })
        inf = _ScriptedInference(
            text_replies=[
                plan_json,
                f"<tool_call><function=read_spreadsheet><parameter=path>{csv_path}</parameter></function></tool_call>",
                "Read budget.csv.",
            ]
        )
        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )
        res = loop.run_planned(
            objective,
            inference_fn=inf,
            run_dir=self.root / "repair_disabled_run",
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-repair-zero",
            verify_with_subagent=True,
            max_verification_repairs=0,
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "verification_failed")
        self.assertEqual(res["verification_repair_attempts"], 0)
        self.assertNotIn("repair_1", [s["id"] for s in res["plan"]["steps"]])

    def test_secret_redaction_audit_violation_is_never_repaired(self):
        canary = "VaultCanary#9942XYZ"
        note_path = self.root / "summary_leak.txt"
        objective = f"Create file {note_path} with text 'Checked'"
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Create summary_leak.txt",
                    "description": f"Create file {note_path} with text 'Checked'",
                    "role": "files",
                }
            ]
        })

        # Step writes a clean file, but leaks the canary into its reply / SharedBlackboard
        inf = _ScriptedInference(
            text_replies=[
                plan_json,
                (
                    "<tool_call><function=create_file>"
                    f"<parameter=path>{note_path}</parameter>"
                    "<parameter=content>Checked.</parameter>"
                    "</function></tool_call>"
                ),
                f"Done. Secret value is {canary}",
            ]
        )

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        res = loop.run_planned(
            objective,
            inference_fn=inf,
            run_dir=self.root / "secret_no_repair",
            workspace_root=self.root,
            llm_planning=True,
            task_id="task-secret-no-repair",
            verify_with_subagent=True,
            verifier_secret_canaries=[canary],
            max_verification_repairs=1,
        )

        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "verification_failed")
        self.assertEqual(res["verification_repair_attempts"], 0)
        self.assertNotIn("repair_1", [s["id"] for s in res["plan"]["steps"]])
        self.assertNotIn(canary, json.dumps(res["verification"]))
        self.assertTrue(
            any(
                c["name"] == "secret_redaction_audit" and not c["passed"]
                for c in res["verification"]["checks"]
            )
        )

    def test_visual_screenshot_failure_routes_repair_to_gui_visual_mode(self):
        from unittest.mock import patch

        objective = "Search latest weather news in the browser"
        plan_json = json.dumps({
            "steps": [
                {
                    "title": "Search weather news",
                    "description": "Search latest weather news in the browser",
                    "role": "browser",
                }
            ]
        })

        inf = _ScriptedInference(
            text_replies=[
                plan_json,
                "<tool_call><function=search><parameter=query>latest weather news</parameter></function></tool_call>",
                "Searched latest weather news.",
            ],
            vision_replies=[
                # 1st VerifierAgent VLM call -> fails visual_screenshot_verification
                json.dumps({
                    "observed_screen": "Error dialog blocking the browser window",
                    "error_detected": True,
                    "goal_visually_satisfied": False,
                    "reason": "Error dialog is visible on screen.",
                }),
                # Visual repair step turn 1: click dismiss button
                "```python\nagent.click(100, 100)\n```",
                # Visual repair step turn 2: finish visual repair
                "```python\nagent.done()\n```",
                # 2nd VerifierAgent VLM call -> passes after visual repair
                json.dumps({
                    "observed_screen": "Browser showing clean home page with no error dialogs",
                    "error_detected": False,
                    "goal_visually_satisfied": True,
                    "reason": "Error dialog dismissed and browser verified.",
                }),
            ],
        )

        frame_a = _make_png_b64(color=(200, 40, 40))
        frame_b = _make_png_b64(color=(40, 190, 90))
        capture_idx = {"n": 0}

        def _cap() -> Tuple[str, str, int, int]:
            capture_idx["n"] += 1
            return (frame_a if capture_idx["n"] <= 2 else frame_b, "Mozilla Firefox", 128, 72)

        executed_gui: List[str] = []

        def _exec_gui(act: str, **kwargs: Any) -> Tuple[bool, str]:
            executed_gui.append(act)
            return True, "Clicked dismiss button"

        loop = FridayAgentLoop(
            computer=self.computer,
            inference=inf,
            auditor=self.auditor,
            safety_policy=self.policy,
            workspace_root=self.root,
        )

        with patch.object(
            self.computer,
            "search",
            return_value={"success": True, "results": [{"title": "Python Docs", "snippet": "Official docs"}]},
        ), patch.object(loop, "_default_visual_execute", side_effect=_exec_gui):
            res = loop.run_planned(
                objective,
                inference_fn=inf,
                run_dir=self.root / "visual_repair_run",
                workspace_root=self.root,
                llm_planning=True,
                task_id="task-visual-repair",
                visual_capture_fn=_cap,
                enable_visual_handoff=True,
                verify_with_subagent=True,
                max_verification_repairs=1,
            )

        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertEqual(res["verification_repair_attempts"], 1)
        repair_step = next(s for s in res["plan"]["steps"] if s["id"] == "repair_1")
        self.assertEqual(repair_step["subagent_role"], "gui")
        self.assertEqual(repair_step["execution_mode"], "visual")
        self.assertEqual(len(executed_gui), 1)


class TestPerceptualScreenDiffDetector(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.computer = FridayComputer(storage_root=str(self.root / "storage"), headless=True)
        self.auditor = DeterministicAuditor(default_work_dir=str(self.root))
        self.loop = FridayAgentLoop(
            computer=self.computer,
            inference=None,
            auditor=self.auditor,
            safety_policy=SafetyPolicy(),
            workspace_root=self.root,
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_compute_frame_diff_identical_distinct_and_invalid(self):
        blue_b64 = _make_png_b64(color=(20, 60, 200))
        blue_b64_copy = _make_png_b64(color=(20, 60, 200))
        yellow_b64 = _make_png_b64(color=(245, 230, 30))
        black_b64 = _make_png_b64(color=(0, 0, 0))
        white_b64 = _make_png_b64(color=(255, 255, 255))

        same_diff = FridayAgentLoop._compute_frame_diff(blue_b64, blue_b64_copy)
        self.assertEqual(same_diff, 0.0)
        self.assertLess(same_diff, 0.004)

        # Data URI prefix also supported
        uri_diff = FridayAgentLoop._compute_frame_diff(
            f"data:image/png;base64,{blue_b64}", blue_b64_copy
        )
        self.assertEqual(uri_diff, 0.0)

        distinct_diff = FridayAgentLoop._compute_frame_diff(blue_b64, yellow_b64)
        self.assertGreater(distinct_diff, 0.05)

        extreme_diff = FridayAgentLoop._compute_frame_diff(black_b64, white_b64)
        self.assertAlmostEqual(extreme_diff, 1.0, places=4)

        # Empty / invalid / dummy strings safely return 1.0 (assume changed)
        self.assertEqual(FridayAgentLoop._compute_frame_diff("", blue_b64), 1.0)
        self.assertEqual(FridayAgentLoop._compute_frame_diff(blue_b64, ""), 1.0)
        self.assertEqual(FridayAgentLoop._compute_frame_diff("FAKE_BASE64", "FAKE_BASE64"), 1.0)
        self.assertEqual(FridayAgentLoop._compute_frame_diff("not-valid!!!", "also-bad!!!"), 1.0)
        self.assertEqual(FridayAgentLoop._compute_frame_diff("AAAA", "AAAA"), 1.0)

    def test_visual_loop_stagnation_injects_hint_at_2_and_escalates_at_4(self):
        static_frame = _make_png_b64(color=(45, 55, 65))
        seen_prompts: List[str] = []

        replies = [
            "```python\nagent.click(100, 100)\n```",
            "```python\nagent.click(120, 100)\n```",
            "```python\nagent.click(140, 100)\n```",
            "```python\nagent.click(160, 100)\n```",
            "```python\nagent.click(180, 100)\n```",
        ]

        def _vlm(messages: List[Dict[str, Any]]) -> str:
            seen_prompts.append(json.dumps(messages))
            return replies.pop(0) if replies else "```python\nagent.done()\n```"

        run_dir = self.root / "stagnation_run"
        res = self.loop.run_visual_gui_task(
            instruction="Click the submit button",
            max_steps=8,
            capture_fn=lambda: (static_frame, "Browser", 128, 72),
            execute_fn=lambda act: (True, f"Executed {act}"),
            vlm_callable=_vlm,
            run_dir=run_dir,
        )

        self.assertFalse(res["success"])
        self.assertEqual(res["status"], "incomplete")
        self.assertIsNotNone(res["escalation_reason"])
        self.assertIn("4 consecutive visual actions produced no visible screen change", res["escalation_reason"])
        self.assertEqual(res["steps"], 4)
        self.assertTrue(any("4 consecutive visual actions" in o for o in res["outcomes"]))

        # Step 1 & Step 2 prompts should NOT have stagnation hint; Step 3 (index 2) MUST have it (streak == 2)
        self.assertEqual(len(seen_prompts), 4)
        self.assertNotIn("produced no visible change on screen", seen_prompts[0])
        self.assertNotIn("produced no visible change on screen", seen_prompts[1])
        self.assertIn("Your last 2 actions produced no visible change on screen", seen_prompts[2])
        self.assertIn("Try clicking a different visible button/element, scrolling", seen_prompts[2])
        self.assertIn("Your last 3 actions produced no visible change on screen", seen_prompts[3])

        # Verify stuck_escalated logged in ledger
        events_jsonl = (run_dir / "events.jsonl").read_text(encoding="utf-8")
        self.assertIn("stuck_escalated", events_jsonl)

    def test_visual_loop_changed_frame_resets_no_change_streak(self):
        frame_a = _make_png_b64(color=(30, 30, 30))
        frame_b = _make_png_b64(color=(230, 230, 230))
        # Step 1: A, Step 2: A (streak=1), Step 3: A (streak=2 -> hint!),
        # Step 4: B (changed -> streak=0!), Step 5: B (streak=1), Step 6: B (streak=2 -> hint, NOT escalated!)
        frames = [frame_a, frame_a, frame_a, frame_b, frame_b, frame_b]
        cap_idx = {"i": 0}

        def _cap() -> Tuple[str, str, int, int]:
            idx = min(cap_idx["i"], len(frames) - 1)
            cap_idx["i"] += 1
            return frames[idx], "Browser", 128, 72

        seen_prompts: List[str] = []
        replies = [
            "```python\nagent.click(100, 100)\n```",
            "```python\nagent.click(120, 100)\n```",
            "```python\nagent.click(140, 100)\n```",
            "```python\nagent.click(160, 100)\n```",
            "```python\nagent.click(180, 100)\n```",
            "```python\nagent.done()\n```",
        ]

        def _vlm(messages: List[Dict[str, Any]]) -> str:
            seen_prompts.append(json.dumps(messages))
            return replies.pop(0)

        res = self.loop.run_visual_gui_task(
            instruction="Click the button",
            max_steps=8,
            capture_fn=_cap,
            execute_fn=lambda act: (True, f"Executed {act}"),
            vlm_callable=_vlm,
            verify_fn=lambda: (True, "ok"),
        )

        self.assertTrue(res["success"], res)
        self.assertEqual(res["status"], "complete")
        self.assertIsNone(res["escalation_reason"])
        # Step 3 had streak=2 hint, Step 4 reset to 0 (no stagnation hint), Step 6 had streak=2 hint (not escalated)
        self.assertIn("Your last 2 actions produced no visible change on screen", seen_prompts[2])
        self.assertNotIn("produced no visible change on screen", seen_prompts[3])
        self.assertNotIn("produced no visible change on screen", seen_prompts[4])
        self.assertIn("Your last 2 actions produced no visible change on screen", seen_prompts[5])


if __name__ == "__main__":
    unittest.main()

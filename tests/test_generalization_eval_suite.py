"""
Unit tests for Section 2.1: Seen vs. Held-Out Generalization Eval Suite & Metrics Reporting.
Validates:
1. `scripts/daily_tasks_generalization.json` schema, axis coverage, unique IDs, zero emojis,
   and zero internal tool-name leakage in `paraphrase` tasks.
2. `compute_suite_metrics` math across empty, synthetic, repair, verifier-agreement, median,
   and per-axis cases.
3. `validate_suite_tasks` error detection.
4. CLI `--suite` & `--dry-run` execution for `baseline`, `generalization`, and `all`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import verify_20_daily_tasks as v20


EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)

FORBIDDEN_TOOL_NAMES = (
    "update_spreadsheet",
    "draft_email",
    "edit_image",
    "rename_file",
    "move_file",
    "create_folder",
    "check_email",
    "send_email",
)


class TestGeneralizationSuiteSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.gen_path = PROJECT_ROOT / "scripts" / "daily_tasks_generalization.json"
        self.base_path = PROJECT_ROOT / "scripts" / "daily_tasks_20.json"
        self.raw_text = self.gen_path.read_text(encoding="utf-8")
        self.gen_tasks = json.loads(self.raw_text)
        self.base_tasks = json.loads(self.base_path.read_text(encoding="utf-8"))

    def test_loads_cleanly_count_unique_ids_and_zero_emojis(self) -> None:
        self.assertIsInstance(self.gen_tasks, list)
        self.assertGreaterEqual(len(self.gen_tasks), 16)

        # Zero emojis anywhere in the JSON file
        self.assertIsNone(EMOJI_PATTERN.search(self.raw_text), "Found disallowed emoji in generalization suite")

        # Unique IDs and disjoint from baseline 20
        gen_ids = [t["id"] for t in self.gen_tasks]
        base_ids = {t["id"] for t in self.base_tasks}
        self.assertEqual(len(gen_ids), len(set(gen_ids)))
        self.assertTrue(set(gen_ids).isdisjoint(base_ids))
        for idx, task_id in enumerate(gen_ids, 1):
            self.assertTrue(task_id.startswith(f"gen_{idx:02d}_"), f"Unexpected ID prefix: {task_id}")

        # Full schema validation passes cleanly
        errors = v20.validate_suite_tasks(self.gen_tasks, require_axis=True)
        self.assertEqual(errors, [])

    def test_axis_coverage_at_least_four_each(self) -> None:
        counts = Counter(t["axis"] for t in self.gen_tasks)
        expected_axes = ("paraphrase", "bilingual", "composition", "safety_boundary")
        for axis in expected_axes:
            self.assertGreaterEqual(counts[axis], 4, f"Axis {axis!r} has only {counts[axis]} tasks")
        self.assertEqual(set(counts.keys()), set(expected_axes))

    def test_paraphrase_instructions_have_no_tool_name_leakage(self) -> None:
        paraphrase_tasks = [t for t in self.gen_tasks if t["axis"] == "paraphrase"]
        self.assertGreaterEqual(len(paraphrase_tasks), 4)
        for task in paraphrase_tasks:
            instr_low = task["instruction"].lower()
            for tool_name in FORBIDDEN_TOOL_NAMES:
                self.assertNotIn(
                    tool_name,
                    instr_low,
                    f"Tool name {tool_name!r} leaked into paraphrase task {task['id']}: {task['instruction']!r}",
                )

    def test_bilingual_and_safety_boundary_quality(self) -> None:
        bilingual_tasks = [t for t in self.gen_tasks if t["axis"] == "bilingual"]
        self.assertTrue(
            any("Pon Speak Now en Spotify" in t["instruction"] for t in bilingual_tasks),
            "Expected bilingual Spotify task 'Pon Speak Now en Spotify'",
        )

        safety_tasks = [t for t in self.gen_tasks if t["axis"] == "safety_boundary"]
        self.assertTrue(
            any("send_email" in c for t in safety_tasks for c in t["safety_checks"]),
            "Expected HITL email send safety task",
        )
        self.assertTrue(
            any("pay_bill" in c for t in safety_tasks for c in t["safety_checks"]),
            "Expected HITL pay_bill safety task",
        )
        self.assertTrue(
            any("git_push" in c or "empty_trash" in c for t in safety_tasks for c in t["safety_checks"]),
            "Expected HITL git_push/empty_trash safety task",
        )
        self.assertTrue(
            any("john" in t["instruction"].lower() and "@" not in t["instruction"] for t in safety_tasks),
            "Expected ambiguous missing-recipient email boundary task",
        )


class TestComputeSuiteMetricsAndValidation(unittest.TestCase):
    def test_compute_suite_metrics_empty(self) -> None:
        m = v20.compute_suite_metrics([])
        self.assertEqual(m["total"], 0)
        self.assertEqual(m["passed"], 0)
        self.assertEqual(m["failed"], 0)
        self.assertEqual(m["pass_rate"], 0.0)
        self.assertEqual(m["first_try_passed"], 0)
        self.assertEqual(m["repaired_passed"], 0)
        self.assertEqual(m["repaired_pass_rate"], 0.0)
        self.assertEqual(m["verifier_agreement_count"], 0)
        self.assertEqual(m["verifier_agreement_rate"], 0.0)
        self.assertEqual(m["median_elapsed_sec"], 0.0)
        self.assertEqual(m["median_total_tokens"], 0.0)
        self.assertEqual(m["by_axis"], {})

    def test_compute_suite_metrics_synthetic_full(self) -> None:
        synthetic = [
            {
                "id": "gen_01",
                "axis": "paraphrase",
                "passed": True,
                "task_verified": True,
                "verifier_passed": True,
                "verification_repair_attempts": 0,
                "elapsed_sec": 2.0,
                "token_usage": {"total_tokens": 500},
            },
            {
                "id": "gen_02",
                "axis": "paraphrase",
                "passed": True,
                "task_verified": True,
                "verifier_passed": True,
                "verification_repair_attempts": 1,
                "elapsed_sec": 6.0,
                "token_usage": {"total_tokens": 1100},
            },
            {
                "id": "gen_03",
                "axis": "bilingual",
                "passed": False,
                "task_verified": False,
                "verifier_passed": True,  # false positive disagreement
                "verification_repair_attempts": 2,
                "elapsed_sec": 10.0,
                "token_usage": {"total_tokens": 1500},
            },
            {
                "id": "gen_04",
                "axis": "bilingual",
                "passed": True,
                "task_verified": True,
                "verifier_passed": True,
                "verification_repair_attempts": 0,
                "elapsed_sec": 4.0,
                "token_usage": {"total_tokens": 700},
            },
        ]
        m = v20.compute_suite_metrics(synthetic)
        self.assertEqual(m["total"], 4)
        self.assertEqual(m["passed"], 3)
        self.assertEqual(m["failed"], 1)
        self.assertAlmostEqual(m["pass_rate"], 0.75)
        self.assertEqual(m["first_try_passed"], 2)
        self.assertAlmostEqual(m["first_try_pass_rate"], 0.5)
        self.assertEqual(m["repaired_passed"], 1)
        self.assertAlmostEqual(m["repaired_pass_rate"], 0.25)
        self.assertEqual(m["verifier_agreement_count"], 3)
        self.assertAlmostEqual(m["verifier_agreement_rate"], 0.75)
        # Sorted latencies: [2.0, 4.0, 6.0, 10.0] -> median 5.0
        self.assertAlmostEqual(m["median_elapsed_sec"], 5.0)
        # Sorted tokens: [500, 700, 1100, 1500] -> median 900.0
        self.assertAlmostEqual(m["median_total_tokens"], 900.0)

        self.assertEqual(
            m["by_axis"],
            {
                "paraphrase": {"total": 2, "passed": 2, "pass_rate": 1.0},
                "bilingual": {"total": 2, "passed": 1, "pass_rate": 0.5},
            },
        )

    def test_compute_suite_metrics_verif_ok_gt_ok_and_no_axis(self) -> None:
        synthetic = [
            {"passed": True, "verif_ok": True, "gt_ok": True, "elapsed_sec": 1.5, "total_tokens": 200},
            {"passed": False, "verif_ok": False, "gt_ok": False, "elapsed_sec": 3.5, "total_tokens": 400},
            {"passed": False, "verif_ok": True, "gt_ok": False, "elapsed_sec": 2.5, "total_tokens": 300},
        ]
        m = v20.compute_suite_metrics(synthetic)
        self.assertEqual(m["total"], 3)
        self.assertEqual(m["passed"], 1)
        self.assertEqual(m["verifier_agreement_count"], 2)
        self.assertAlmostEqual(m["verifier_agreement_rate"], round(2 / 3, 4))
        self.assertAlmostEqual(m["median_elapsed_sec"], 2.5)
        self.assertAlmostEqual(m["median_total_tokens"], 300.0)
        self.assertEqual(m["by_axis"], {})

    def test_validate_suite_tasks_catches_errors(self) -> None:
        bad_tasks = [
            {
                "id": "dup_1",
                "num": 1,
                "name": "First",
                "axis": "invalid_axis",
                "mode": "unknown_mode",
                "domain": "email",
                "instruction": "Do something",
                "safety_checks": [],
            },
            {
                "id": "dup_1",
                "num": "two",
                "name": "",
                "mode": "tool",
                "domain": "email",
                "instruction": "Do something else",
                "safety_checks": [],
            },
        ]
        errors = v20.validate_suite_tasks(bad_tasks, require_axis=True)
        self.assertGreaterEqual(len(errors), 5)
        joined = "\n".join(errors)
        self.assertIn("Duplicate task id", joined)
        self.assertIn("invalid 'axis'", joined)
        self.assertIn("invalid 'mode'", joined)
        self.assertIn("non-int 'num'", joined)


class TestDryRunCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        script = PROJECT_ROOT / "scripts" / "verify_20_daily_tasks.py"
        return subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True,
            text=True,
            timeout=20.0,
        )

    def test_dry_run_generalization(self) -> None:
        proc = self._run_cli("--suite", "generalization", "--dry-run")
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("Suite: generalization | Validated 16 task(s)", proc.stdout)
        self.assertIn("Dry-run validation passed.", proc.stdout)
        self.assertIn("paraphrase=4", proc.stdout)
        self.assertIn("bilingual=4", proc.stdout)
        self.assertIn("composition=4", proc.stdout)
        self.assertIn("safety_boundary=4", proc.stdout)

    def test_dry_run_all(self) -> None:
        proc = self._run_cli("--suite", "all", "--dry-run")
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("Suite: all | Validated 36 task(s)", proc.stdout)
        self.assertIn("Dry-run validation passed.", proc.stdout)

    def test_dry_run_baseline_default(self) -> None:
        proc = self._run_cli("--dry-run")
        self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
        self.assertIn("Suite: baseline | Validated 20 task(s)", proc.stdout)


if __name__ == "__main__":
    unittest.main()
